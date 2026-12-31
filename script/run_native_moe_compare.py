# SPDX-License-Identifier: Apache-2.0
"""Build and validate opt-in native MTE updates against the existing MTE path.

Only the vllm serve arguments are read from test_graph2.sh; its shell prelude is
not executed. Uses the caller's activated environment. No original file edits.
"""

import argparse
import contextlib
import errno
import hashlib
import json
import os
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import regex as re
from analyze_native_pair_process import (
    ADAPTIVE_TRIAL,
    BASE_HIT_TRIALS,
    DYNAMIC_GUARD_TRIAL,
    EARLY_TRIALS,
    EVENT_ONLY_TRIAL,
    EXTRA_PREFETCH_LAYERS,
    GUARD_TRIAL,
    GUARD_TRIALS,
    HIT_TRIALS,
    LAYER_FENCES,
    LAYER_TRIALS,
    MARGIN_TRIAL,
    MARGIN_TRIALS,
    MERGE_TRIALS,
    MULTI_HIT_TRIALS,
    NEXT_EVENT_TRIALS,
    NEXT_TRIALS,
    PREFIX_TRIAL,
    PREP_TRIAL,
    SUM_HIT_TRIALS,
    TAIL2_EARLY_TRIAL,
    TAIL2_TRIALS,
    W13_TRIAL,
    WIDE_GUARD_TRIAL,
    WINDOW_LATE_TRIAL,
    WINDOW_TRIALS,
)
from guard_ranking import audit_request
from moe_host_affinity import read_host_affinity, resolve_host_cpus
from moe_host_memory import (
    after_service_memory,
    check_host_memory,
    log_memory,
)
from moe_tpot import streaming_completion, summarize_streams
from native_moe_artifacts import case_directory, saved_case_file, saved_timing_records
from native_moe_build import build_fingerprint, build_lock, cached_library, installed_artifacts, remember_build
from native_moe_profile import (
    check_timing_status,
    profile_cases,
    profile_command,
    report_native_scale_memory,
    report_profiles,
    verify_full_submit,
)
from native_startup_watchdog import POST_WEIGHT_IDLE_SECONDS, StartupProgress
from run_host_sync_stage2 import target_cmake_args
from run_verified_cpp_tests import request as control_request
from summarize_native_moe_results import SUMMARY_HEADER, rebuild, write_summary

ROOT = Path(__file__).resolve().parents[1]
PORT_RELEASE_TIMEOUT = 10
PORT_POLL_INTERVAL = 0.2
ROUTER_TRIALS = ("router", "router_staged")
STAGED_TRIALS = ("staged", "router_staged")
EVENT_TRIALS = ("event", "fast_event")
PARALLEL_TRIAL_MODES = (
    *BASE_HIT_TRIALS,
    *MULTI_HIT_TRIALS,
    *LAYER_TRIALS,
    "fast_event",
    "lean",
    "multi",
    "both",
    "serial_multi",
    "router",
    "staged",
    "router_staged",
    "event",
    "vote",
)
# One input token plus up to two MTP candidates in the test_graph2 decode graph.
PREDICTION_ROWS = 3


@contextlib.contextmanager
def route_capture(directory, enabled):
    if not enabled:
        yield
        return
    with (directory / "demand_rows.bin").open("r+b", buffering=0) as stream:
        if stream.read(24) != bytes(24):
            raise ValueError("route audit must start with fresh counters")
        stream.seek(0)
        stream.write((1).to_bytes(8, sys.byteorder))
        try:
            yield
        finally:
            stream.seek(0)
            stream.write(bytes(8))


def wait_port_free(port, timeout=0):
    """Allow closed TCP connections while rejecting a live listener/bound port."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.socket() as probe:
                probe.settimeout(0.5)
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    raise OSError(errno.EADDRINUSE, "listener is still accepting connections")
            with socket.socket() as sock:
                # Match the server's bind policy: TIME_WAIT alone is not a
                # live service. SO_REUSEPORT is deliberately not enabled.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("0.0.0.0", port))
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Port {port} is unavailable after {timeout}s: {exc}; "
                    "next service not started. Check the listener or choose --port; no unrelated process was stopped"
                ) from exc
            time.sleep(PORT_POLL_INTERVAL)


def handshake_configure_command(build, cann_root, soc):
    return [
        "cmake",
        "-S",
        str(ROOT / "csrc/host_sync_device"),
        "-B",
        str(build),
        f"-DASCEND_CANN_PACKAGE_PATH={cann_root.resolve()}",
        *target_cmake_args(soc),
        "-DCMAKE_BUILD_TYPE=Release",
    ]


def fresh_handshake_build(parent):
    """Keep artifacts outside results, but never reuse AscendC merge objects."""
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        candidate = parent / f"build_{number:02d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            number += 1


def validate_native_components(library, args, step):
    if not library.is_file():
        raise FileNotFoundError(library)
    if getattr(args, "host_cpus", "none") != "none":
        step(
            "Host thread affinity API check",
            [
                sys.executable,
                "-c",
                "import _vllm_ascend_host_sync as h; assert hasattr(h._Session,'worker_info'); "
                "import _vllm_ascend_lrc as l; assert hasattr(l.NativePipeline,'worker_info')",
            ],
        )
    # These checks still run when reusing binaries, before starting the model.
    step(
        "native API check",
        [
            sys.executable,
            "-c",
            "import _vllm_ascend_lrc as l; import vllm_ascend_host_sync as h; "
            "assert hasattr(l,'native_update_task'); assert hasattr(l.NativeTransfers,'enqueue_all'); "
            "assert hasattr(h.Session,'install_native_task')",
        ],
    )
    step("native CPU regression", [sys.executable, "-B", "tests/ut/expert_offload/test_native_update.py"])
    if getattr(args, "guard_audit", False) and args.parallel_trial in MARGIN_TRIALS:
        step(
            "second slot accounting regression",
            [
                sys.executable,
                "-B",
                "tests/ut/expert_offload/test_native_parallel_demand.py",
                "CompletedFastPath.test_second_slot_audit_preserves_real_mapping_and_replays_one_slot",
                "CompletedFastPath.test_dynamic_second_slot_live_and_diagnostic",
            ],
        )
    if getattr(args, "mtp_row_audit", False):
        step(
            "demand audit regression",
            [
                sys.executable,
                "-B",
                "tests/ut/expert_offload/test_native_parallel_demand.py",
                "CompletedFastPath.test_demand_audit_captures_ordered_rows_and_actual_post_prefetch_mapping",
                "CompletedFastPath.test_demand_audit_serial_and_parallel_share_arena",
            ],
        )
    step("original worker regression", [sys.executable, "-B", "tests/ut/expert_offload/test_worker_polling.py"])
    step("NPU scale byte-layout parity", [sys.executable, "-B", "script/test_native_scale_copy.py"])
    step(
        "NPU native strict graph and GIL independence",
        [
            sys.executable,
            "-B",
            "script/test_native_update_graph.py",
            "--library",
            str(library),
            *([] if args.skip_profile else ["--native-profile"]),
            *(["--reference-serial"] if getattr(args, "reference_serial_pair", False) else []),
        ],
        timeout=180,
    )
    if args.case in ("pipeline", "native_pipeline"):
        step(
            "pipeline API check",
            [
                sys.executable,
                "-c",
                "import _vllm_ascend_lrc as l; assert hasattr(l,'native_pipeline_task'); "
                "assert hasattr(l,'NativePipeline')",
            ],
        )
        step("pipeline CPU queue regression", [sys.executable, "-B", "tests/ut/expert_offload/test_native_pipeline.py"])
        step(
            "NPU early-prediction pipeline correctness and GIL independence",
            [
                sys.executable,
                "-B",
                "script/test_native_pipeline_graph.py",
                "--library",
                str(library),
                "--host-cpus",
                getattr(args, "host_cpus", "none"),
            ],
            timeout=180,
        )


def prepare_native_components(args, env, step, report):
    if args.skip_build:
        if args.library is None:
            raise ValueError("--skip-build requires --library")
        library = args.library.resolve()
        validate_native_components(library, args, step)
        return library
    parent = args.build_dir.resolve()
    with build_lock(parent):
        result = subprocess.run(
            [sys.executable, "-c", "import torch,torch_npu; print('SOC='+torch.npu.get_device_name(0).lower())"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        soc = next(line[4:] for line in result.stdout.splitlines() if line.startswith("SOC="))
        fingerprint = build_fingerprint(ROOT, args.cann_root, soc, env)
        library = cached_library(parent, fingerprint)
        if library is not None:
            report(f"BUILD_CACHE_HIT: validated native binaries reused; no pip install/CMake build; library={library}")
        else:
            report("BUILD_CACHE_MISS: no matching validated binaries; build once for current sources/environment")
            # Never rebuild AscendC's already-merged .o files in place.
            build = fresh_handshake_build(parent)
            library = build / "lib/libhost_sync_device.so"
            report(f"HANDSHAKE_BUILD={build}; fresh directory; existing builds retained")
            for extension in ("lrc_policy", "host_sync"):
                step(
                    f"build {extension}",
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        f"./csrc/{extension}",
                        "--no-build-isolation",
                        "--no-deps",
                        "--force-reinstall",
                    ],
                )
            step("configure handshake", handshake_configure_command(build, args.cann_root, soc))
            step("build handshake", ["cmake", "--build", str(build), "--verbose", "-j", "2"])
        report(f"HANDSHAKE_LIBRARY={library}; persistent path outside experiment results")
        artifacts = installed_artifacts(library)
        validate_native_components(library, args, step)
        if (
            build_fingerprint(ROOT, args.cann_root, soc, env) != fingerprint
            or installed_artifacts(library) != artifacts
        ):
            raise RuntimeError("Native sources/environment/binaries changed during preflight; no model started")
        # Only publish after all checks pass. Failed builds never become a cache hit.
        remember_build(parent, fingerprint, library)
        report("BUILD_CACHE_VERIFIED: sources/environment and binary hashes checked; runtime preflight passed")
        return library


def report_failed_step(log_path, start_offset, report):
    """Keep the last failing command visible without copying a whole build log."""
    with log_path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(start_offset, log.tell() - 32768))
        tail = log.read().decode("utf-8", errors="replace").splitlines()[-60:]
    report("FAILED_STEP_LOG_BEGIN (last at most 60 lines / 32 KiB of this step)")
    for line in tail:
        report(line)
    report("FAILED_STEP_LOG_END")


def selected_cases(case):
    if case == "pipeline":
        return ("python", "native", "native_pipeline")
    if case == "all":
        return ("python", "native", "native_full")
    return ("python", "native") if case == "both" else (case,)


def prepare_output(root, cases, *, append_single_case=False):
    """A standalone case may join an existing run, but may never replace a case."""
    if not append_single_case:
        root.mkdir(parents=True, exist_ok=False)
        return
    case = cases[0]
    occupied = (root / case, root / "profile" / case, root / f"{case}_command.json")
    if any(path.exists() for path in occupied):
        raise FileExistsError(f"Case {case} already exists in {root}; previous data retained")
    summary = root / "summary.txt"
    if summary.exists():
        with summary.open(encoding="utf-8") as source:
            for line in source:
                if line.startswith("RESULT ") and json.loads(line[7:]).get("case") == case:
                    raise FileExistsError(f"Completed result for {case} already exists in {root}")
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Unrecognized nonempty output directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    # Reserve before build/preflight so even a failed attempt cannot be overwritten.
    (root / case).mkdir()


def timing_row(case, timing, e2e_mean_ms):
    values = []
    for metric in ("decode_ms", "ttft_ms", "tpot_ms"):
        raw = timing[metric]["raw"]
        values.append("undefined" if raw is None else f"{raw['mean']:.3f}")
    return f"| {case} | {' | '.join(values)} | {e2e_mean_ms:.3f} |"


def load_completed_timing_run(directory, port, required_cases=("python", "native")):
    """Read completed cases; never treat partial samples as a baseline."""
    records, commands = saved_timing_records(directory), {}
    if not set(required_cases) <= set(records) or not set(records) <= {
        "python",
        "native",
        "native_full",
        "native_pipeline",
    }:
        raise ValueError(f"Profile continuation requires completed timing results for {','.join(required_cases)}")
    reference = None
    for case in required_cases:
        row = records[case]
        samples = row["stream_samples"]
        if not samples or len(samples) != row["requests"] or row.get("output_match") is not True:
            raise ValueError(f"Incomplete timing samples for {case}")
        outputs = [(sample["digest"], sample["usage"]) for sample in samples]
        if any(output != outputs[0] for output in outputs) or (reference is not None and outputs != reference):
            raise ValueError("Saved timing outputs/usage do not match")
        reference = outputs
        command = json.loads(saved_case_file(directory, case, "command.json").read_text(encoding="utf-8"))
        if not isinstance(command, list) or not all(isinstance(word, str) for word in command):
            raise ValueError("Saved command must be a string argv list")
        if command[1:4] != ["-m", "vllm.entrypoints.cli.main", "serve"]:
            raise ValueError("Saved command is not a native comparison vLLM service")
        if Path(command[0]).resolve() != Path(sys.executable).resolve():
            raise ValueError("Activate the original Python environment before continuing profiling")
        config = json.loads(command[command.index("--additional-config") + 1])["expert_offload_config"]
        if config.get("host_update_backend") != case or config.get("host_sync_backend") != "mte":
            raise ValueError("Saved command does not describe an unprofiled Python/native MTE timing case")
        if config.get("callback_timing_port") or config.get("callback_mstx_enabled") or "--profiler-config" in command:
            evidence = row.get("instrumentation", {})
            if evidence.get("mode") != "same_service_gated_v1":
                raise ValueError("Saved timing with profiling configured has no verified inactive measurement window")
            check_timing_status(evidence["before"], case)
            check_timing_status(evidence["after"], case, evidence["before"])
        if not Path(config["host_sync_library"]).is_file():
            raise FileNotFoundError(f"Saved handshake library is missing: {config['host_sync_library']}")
        command[command.index("--port") + 1] = str(port)
        commands[case] = command
    tokens = reference[0][1]["completion_tokens"]
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
        raise ValueError("Saved output token count is invalid")
    return records, commands, reference, tokens


def continue_profile(args, root, env, report):
    from native_moe_profile import profile_cases

    source = args.profile_only_from.resolve(strict=True)
    cases = selected_cases(args.profile_case)
    records, commands, reference, args.max_tokens = load_completed_timing_run(source, args.port, cases)
    report(f"TIMING_SOURCE={source}; completed earlier; timing requests and builds are NOT repeated")
    report(
        f"PROFILE_ONLY: max_tokens={args.max_tokens} from saved samples; physical_npu={args.npu}; "
        f"warmups={args.warmup_requests}; profile_requests={args.profile_requests}; cases={','.join(commands)}"
    )
    for case in commands:
        report("RESULT " + json.dumps(records[case]))
        artifacts = case_directory(root, case)
        (artifacts / "command.json").write_text(json.dumps(commands[case]), encoding="utf-8")
        (artifacts / "timing_result.json").write_text(json.dumps(records[case]), encoding="utf-8")
    report("| Version | Decode mean ms (primary) | TTFT mean ms | TPOT mean ms/token | HTTP E2E mean ms |")
    report("| --- | ---: | ---: | ---: | ---: |")
    for case in commands:
        samples = records[case]["stream_samples"]
        report(timing_row(case, summarize_streams(samples), statistics.mean(s["http_wall_us"] / 1000 for s in samples)))
    profile_cases(args, commands, root, env, report, wait_port_free, stop_process_group, reference)
    return 0


def output_difference(outputs, texts):
    """Compare against the most frequent signature, never accept a partial match or log generated text."""
    signatures = [(digest, json.dumps(usage, sort_keys=True)) for digest, usage in outputs]
    reference, count = Counter(signatures).most_common(1)[0]
    ref = signatures.index(reference)
    other = next(i for i, sig in enumerate(signatures) if sig != reference)
    details = [f"ref_request={ref + 1} count={count}/{len(outputs)}", f"other_request={other + 1}"]
    if len(texts) == len(outputs) and signatures[other][0] != reference[0]:
        a, b = texts[ref], texts[other]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        details.append(f"first_diff_char_1based={first + 1} lengths={len(a)}/{len(b)}")
    for field, index in (("text", 0), ("usage", 1)):
        indices = [str(i + 1) for i, sig in enumerate(signatures) if sig[index] != reference[index]]
        if indices:
            details.append(f"{field}_diff_requests={','.join(indices)}")
    return " ".join(details)


def startup_error(log_path):
    """Preserve the exact expert allocation failure when the engine exits before serving."""
    try:
        with log_path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                match = re.search(r"aclrtMallocHost expert allocation failed: code=\d+; bytes=\d+", line)
                if match:
                    return match.group()
    except OSError:
        pass
    return ""


def report_service_failure(case, log_path, samples, completed, proc, exc, report):
    """Preserve failure evidence before cleanup adds secondary shutdown errors."""
    report(
        f"SERVICE_FAILURE case={case}; completed_requests_including_warmup={completed}; "
        f"completed_timed_requests={len(samples)}; service_exit={proc.poll()}; "
        f"error={type(exc).__name__}: {exc}"
    )
    partial = log_path.with_name(f"{case}_partial.json")
    partial.write_text(
        json.dumps(dict(case=case, status="incomplete", stream_samples=samples), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report(f"PARTIAL_SAMPLES={partial}; incomplete comparison, no speedup claim")
    report(f"SERVICE_LOG_BEFORE_CLEANUP={log_path}")
    report_failed_step(log_path, 0, report)


def stop_process_group(proc):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=40)
    # A failed leader may leave compiler/engine children behind.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)


def base_trial(trial):
    if trial in BASE_HIT_TRIALS:
        return "serial_hits"
    if trial in LAYER_TRIALS or trial in MULTI_HIT_TRIALS:
        return "serial_multi" if trial.startswith("serial_") else "multi"
    return trial


def publication_stage(trial):
    if trial == TAIL2_EARLY_TRIAL:
        return "before_prefix"
    if trial == WINDOW_LATE_TRIAL:
        return "after_first"
    return "auto"


def verify_parallel_trial(trial, service_log):
    if ("[MOE-NATIVE] HIT_ADAPTIVE_CAPTURED" in service_log) != (trial == ADAPTIVE_TRIAL):
        raise RuntimeError("adaptive prefix capture does not match selected trial")
    if ("[MOE-NATIVE] HIT_WINDOW_CAPTURED" in service_log) != (trial in WINDOW_TRIALS):
        raise RuntimeError("demand window prefix capture does not match selected trial")
    if ("[MOE-NATIVE] HIT_TAIL2_CAPTURED" in service_log) != (trial in TAIL2_TRIALS):
        raise RuntimeError("demand tail2 prefix capture does not match selected trial")
    if ("[MOE-NATIVE] HIT_NEXT_PREFETCH_CAPTURED" in service_log) != (trial in NEXT_TRIALS):
        raise RuntimeError("next-layer prefetch capture does not match selected trial")
    if ("[MOE-NATIVE] HIT_NEXT_EVENT_CAPTURED" in service_log) != (trial in NEXT_EVENT_TRIALS):
        raise RuntimeError("next-layer event capture does not match selected trial")
    if ("[MOE-NATIVE] PREFETCH_GUARD_CAPTURED" in service_log) != (trial in GUARD_TRIALS):
        raise RuntimeError("prefetch guard capture does not match selected trial")
    if ("[MOE-NATIVE] GUARD_MARGIN=True" in service_log) != (trial in MARGIN_TRIALS):
        raise RuntimeError("guard ranking does not match selected trial")
    if trial in MARGIN_TRIALS:
        widths = set(re.findall(r"\[MOE-NATIVE\] GUARD_COLUMNS=(\d+)", service_log))
        if widths != ({"4"} if trial == WIDE_GUARD_TRIAL else {"2"}):
            raise RuntimeError("guard width does not match selected trial")
    if ("[MOE-NATIVE] GUARD_DYNAMIC=True" in service_log) != (trial == DYNAMIC_GUARD_TRIAL):
        raise RuntimeError("dynamic prefetch does not match selected trial")
    stage = publication_stage(trial)
    observed = {row.split()[0] for row in service_log.split("[MOE-NATIVE] HIT_NEXT_STAGE=")[1:] if row.strip()}
    if observed != (set() if stage == "auto" else {stage}):
        raise RuntimeError("next-layer publication stage does not match selected trial")
    if ("[MOE-NATIVE] HIT_W13_CAPTURED" in service_log) != (trial == W13_TRIAL):
        raise RuntimeError("W13 capture does not match selected trial")
    if ("[MOE-NATIVE] HIT_PREPARE_TAIL_CAPTURED" in service_log) != (trial == PREP_TRIAL):
        raise RuntimeError("tail dispatch capture does not match selected trial")
    if ("[MOE-NATIVE] HIT_PREFIX4_CAPTURED" in service_log) != (trial == PREFIX_TRIAL):
        raise RuntimeError("demand prefix capture does not match selected trial")
    marker = "[MOE-NATIVE] PREFETCH_EXTRA_LAYERS="
    observed = {line.split(marker, 1)[1].strip() for line in service_log.splitlines() if marker in line}
    if observed != ({str(list(EXTRA_PREFETCH_LAYERS))} if trial in LAYER_TRIALS else set()):
        raise RuntimeError("unexpected or missing layer-specific prefetch configuration")
    prefix = "[MOE-NATIVE] LAYER_FENCE="
    seen = {line.split(prefix, 1)[1].strip() for line in service_log.splitlines() if prefix in line}
    expected_layers = (
        {f"{LAYER_FENCES[trial]} layer={i}" for i in EXTRA_PREFETCH_LAYERS} if trial in LAYER_FENCES else set()
    )
    if seen != expected_layers:
        raise RuntimeError(f"unexpected layer fence records: {sorted(seen)}")
    if ("[MOE-NATIVE] SUM_PREFETCH_SCORES_CAPTURED" in service_log) != (trial in SUM_HIT_TRIALS):
        raise RuntimeError("multi-row ranking does not match the selected trial")
    if ("[MOE-NATIVE] HIT_OVERLAP_CAPTURED" in service_log) != (trial in HIT_TRIALS):
        raise RuntimeError("resident expert computation capture does not match the selected trial")
    if ("[MOE-NATIVE] HIT_MERGE_CAPTURED" in service_log) != (trial in MERGE_TRIALS):
        raise RuntimeError("resident merge preparation does not match the selected trial")
    if ("[MOE-NATIVE] HIT_EARLY_PREDICTION_CAPTURED" in service_log) != (trial in EARLY_TRIALS):
        raise RuntimeError("early prediction does not match the selected trial")
    if trial in BASE_HIT_TRIALS:
        # Single-row serial runs emit neither multi-row nor parallel markers.
        incompatible = ("[MOE-NATIVE] PARALLEL_DEMAND", "[MOE-NATIVE] SERIAL_PREDICTION_ROWS=")
        if any(flag in service_log for flag in incompatible):
            raise RuntimeError("baseline_hits requires single-row serial prefetch")
        return
    trial = base_trial(trial)
    reuse = trial in ("lean", "both")
    rows = PREDICTION_ROWS if trial in ("multi", "both", *ROUTER_TRIALS, "staged", "event", "vote") else 1
    expected = f"[MOE-NATIVE] PARALLEL_REUSE_PLAN={reuse} PREDICTION_ROWS={rows}"
    if trial == "fast_event":
        expected = "[MOE-NATIVE] COMPLETED_PREFETCH_FASTPATH=True"
        if "[MOE-NATIVE] PARALLEL_REUSE_PLAN=" in service_log:
            raise RuntimeError("expected single-row prediction without plan reuse")
    if trial == "serial_multi":
        expected = f"[MOE-NATIVE] SERIAL_PREDICTION_ROWS={PREDICTION_ROWS}"
    if not any(line.rstrip().endswith(expected) for line in service_log.splitlines()):
        raise RuntimeError(f"parallel trial not confirmed in service log: {expected}")
    for modes, flag in ((EVENT_TRIALS, "DEVICE_ORDERED"), (("vote",), "VOTE_THIRD")):
        if (f"[MOE-NATIVE] {flag}=True" in service_log) != (trial in modes):
            raise RuntimeError(f"unexpected or missing {flag} in captured graph")
    if ("[MOE-NATIVE] STAGED_DEMAND_COPY=True" in service_log) != (trial in STAGED_TRIALS):
        raise RuntimeError("unexpected or missing staged copy gate in captured graph")
    if ("[MOE-NATIVE] PREDICTION_ROUTER=" in service_log) != (trial in ROUTER_TRIALS):
        raise RuntimeError("unexpected or missing router prediction in captured graph")


def service_command(
    source,
    case,
    library,
    port,
    host_cpus=None,
    prefetch_experts=None,
    overlap_input=False,
    parallel_demand=False,
    reference_serial=False,
    completion_mode="stream_sync",
    completed_fastpath=False,
    expert_host_allocator="torch",
    parallel_trial=None,
    guard_audit_dir=None,
):
    match = re.search(r"(?m)^vllm\s+serve\s+", source)
    if match is None:
        raise ValueError("test script must contain vllm serve")
    # Match the established runner: test_graph2.sh may end in a continuation
    # backslash without a final newline. Keep quoted values/escapes intact.
    words = [word for word in shlex.split(source[match.start() :] + "\n", comments=True) if word.strip()]
    index = words.index("--additional-config") + 1
    config = json.loads(words[index])
    offload = config["expert_offload_config"]
    offload.update(
        expert_host_allocator=expert_host_allocator,
        native_reference_serial=reference_serial and case == "native",
        native_parallel_demand=parallel_demand,
        native_parallel_completed_fastpath=completed_fastpath,
        native_completion_mode=completion_mode,
        host_update_backend=case,
        host_sync_backend="mte",
        host_sync_load_stream="ordinary",
        host_sync_scan_mode="allocated",
        host_sync_idle_probe="atomic",
        host_sync_idle_mode="yield",
        host_sync_worker_cpu=host_cpus[0] if host_cpus is not None else -1,
        host_sync_dma_cpu=host_cpus[1] if host_cpus is not None and case == "native_pipeline" else -1,
        host_sync_demand_cpu=host_cpus[1] if host_cpus is not None and parallel_demand else -1,
        host_sync_library=str(library),
        cache_policy_backend="cpp",
        cache_policy_enabled=True,
        moe_offload_debug=False,
        callback_timing_port=0,
        callback_mstx_enabled=False,
        expert_trace_enabled=False,
        expert_prefetch_wait_timing=False,
        host_sync_diagnose_prefetch_wait_at_join=bool(offload.get("expert_prefetch_enabled")),
    )
    if prefetch_experts is not None:
        if not offload.get("expert_prefetch_enabled"):
            raise ValueError("prefetch comparison requires enabled expert prefetch")
        offload["expert_prefetch_num"] = prefetch_experts
        offload["native_overlap_input_quant"] = overlap_input
    if overlap_input:
        if case != "native":
            raise ValueError("input overlap comparison requires --case native")
        offload["native_overlap_input_quant"] = True
    if parallel_demand:
        if case != "native" or overlap_input or not offload.get("expert_prefetch_enabled"):
            raise ValueError("parallel demand requires native prefetch without input quantization overlap")
    if completed_fastpath and (not parallel_demand or case != "native" or reference_serial):
        raise ValueError("completed-prefetch fast path requires non-reference parallel native")
    if parallel_trial in MERGE_TRIALS:
        offload["native_hit_prepare_merge"] = True
    if parallel_trial in EARLY_TRIALS:
        offload["native_hit_early_prediction"] = True
    if parallel_trial in MULTI_HIT_TRIALS:
        allowed_caps = (1, 2) if parallel_trial == "serial_multi_combo_hits" else (2,)
        if prefetch_experts not in allowed_caps or offload.get("native_prefetch_extra_layers"):
            raise ValueError("unexpected prefetch cap or extra layers for fixed-budget hit overlap")
        offload["native_overlap_hits"] = True
        if parallel_trial == PREFIX_TRIAL:
            offload["native_hit_prefix4"] = True
        elif parallel_trial in (*TAIL2_TRIALS, *WINDOW_TRIALS, EVENT_ONLY_TRIAL):
            if parallel_trial in WINDOW_TRIALS:
                offload["native_hit_window"] = True
            elif parallel_trial == EVENT_ONLY_TRIAL:
                offload["native_hit_event_only"] = True
            else:
                offload["native_hit_tail2"] = True
            if parallel_trial in NEXT_TRIALS:
                offload["native_hit_next_prefetch"] = True
            if parallel_trial in NEXT_EVENT_TRIALS:
                offload["native_hit_next_event"] = True
            if parallel_trial in GUARD_TRIALS:
                offload["native_prefetch_guard"] = True
                if parallel_trial in MARGIN_TRIALS:
                    offload["native_guard_margin"] = True
                    offload["native_guard_columns"] = 4 if parallel_trial == WIDE_GUARD_TRIAL else 2
                if parallel_trial == DYNAMIC_GUARD_TRIAL:
                    offload["native_guard_dynamic"] = True
                if guard_audit_dir is not None:
                    offload["native_guard_audit_dir"] = str(guard_audit_dir)
                if publication_stage(parallel_trial) != "auto":
                    offload["native_hit_next_stage"] = publication_stage(parallel_trial)
            if parallel_trial == W13_TRIAL:
                offload["native_hit_w13"] = True
            if parallel_trial == PREP_TRIAL:
                offload["native_hit_prepare_tail"] = True
        elif parallel_trial == ADAPTIVE_TRIAL:
            offload["native_hit_adaptive"] = True
        if parallel_trial in SUM_HIT_TRIALS:
            offload["native_prefetch_sum_scores"] = True
        parallel_trial = base_trial(parallel_trial)
    if parallel_trial in LAYER_TRIALS:
        if prefetch_experts != 2:
            raise ValueError("layer-specific prefetch requires base cap 2")
        offload["native_prefetch_extra_layers"] = list(EXTRA_PREFETCH_LAYERS)
        if parallel_trial in LAYER_FENCES:
            offload["native_parallel_layer_fence"] = LAYER_FENCES[parallel_trial]
        if parallel_trial in HIT_TRIALS:
            offload["native_overlap_hits"] = True
        parallel_trial = base_trial(parallel_trial)
    if parallel_trial in BASE_HIT_TRIALS:
        if (
            case != "native"
            or prefetch_experts != 1
            or parallel_demand
            or overlap_input
            or reference_serial
            or completion_mode != "stream_sync"
            or offload.get("expert_prefetch_tokens", 1) != 1
            or offload.get("native_prefetch_extra_layers")
        ):
            raise ValueError("baseline_hits requires the cap-1 single-row native serial baseline")
        offload["native_overlap_hits"] = True
    elif parallel_trial == "serial_multi":
        if (
            case != "native"
            or parallel_demand
            or overlap_input
            or reference_serial
            or completion_mode != "stream_sync"
            or not offload.get("expert_prefetch_enabled")
        ):
            raise ValueError("multi-row serial control requires regular native serial prefetch")
        offload["expert_prefetch_tokens"] = PREDICTION_ROWS
    elif parallel_trial is not None:
        if parallel_trial not in PARALLEL_TRIAL_MODES or not completed_fastpath:
            raise ValueError("parallel trial requires the completed-prefetch fast path")
        if parallel_trial in ("lean", "both"):
            offload["native_parallel_reuse_plan"] = True
        if parallel_trial in ("multi", "both", *ROUTER_TRIALS, "staged", "event", "vote"):
            offload["expert_prefetch_tokens"] = PREDICTION_ROWS
        if parallel_trial in ROUTER_TRIALS:
            offload["native_prefetch_router_scores"] = True
        if parallel_trial in EVENT_TRIALS:
            offload["native_parallel_device_ordered"] = True
        if parallel_trial == "vote":
            if prefetch_experts != 3:
                raise ValueError("third-candidate voting requires prefetch cap 3")
            offload["native_parallel_vote_third"] = True
        if parallel_trial in STAGED_TRIALS:
            offload["native_parallel_stage_copy"] = True
    if completion_mode not in ("stream_sync", "stream_query") or (
        completion_mode != "stream_sync" and (case != "native" or reference_serial)
    ):
        raise ValueError("stream_query completion requires non-reference native")
    # Keep all other workload/cache/model settings from the original script.
    words[index] = json.dumps(config)
    words[words.index("--port") + 1] = str(port)
    if "--profiler-config" in words:
        index = words.index("--profiler-config")
        del words[index : index + 2]
    return [sys.executable, "-m", "vllm.entrypoints.cli.main", *words[1:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("all", "both", "pipeline", "python", "native", "native_full", "native_pipeline"),
        default="all",
        help="all: Python/native/native_full; pipeline: Python/native/native_pipeline; both: Python/native",
    )
    parser.add_argument("--prefetch-experts", type=int, choices=(1, 2, 3, 4, 6, 8), default=None)
    parser.add_argument("--overlap-input-quant", action="store_true")
    parser.add_argument("--parallel-demand", action="store_true")
    parser.add_argument("--parallel-completed-fastpath", action="store_true")
    parser.add_argument("--parallel-trial", choices=PARALLEL_TRIAL_MODES)
    parser.add_argument("--expert-host-allocator", choices=("torch", "acl_legacy"), default="torch")
    parser.add_argument("--diagnose-scheduler", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--completion-mode", choices=("stream_sync", "stream_query"), default="stream_sync")
    parser.add_argument(
        "--reference-serial-pair",
        action="store_true",
        help="Current-source original native vs Python MTE",
    )
    parser.add_argument("--npu", type=int, required=True)
    parser.add_argument(
        "--host-cpus",
        default="none",
        help="none, auto, or WORKER_CPU,SECOND_CPU; second binds parallel demand or pipeline DMA",
    )
    parser.add_argument("--port", type=int, default=8156)
    parser.add_argument("--test-script", type=Path, default=ROOT / "script/test_graph2.sh")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cann-root", type=Path, default=Path("/usr/local/Ascend/ascend-toolkit/latest"))
    parser.add_argument("--max-tokens", type=int, default=5)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--request-timeout", type=int, default=600)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--library", type=Path, help="existing handshake library, required with --skip-build")
    parser.add_argument("--guard-audit", action="store_true", help="Compare rankings on a separate untimed request")
    parser.add_argument("--mtp-row-audit", action="store_true", help="Record MTP row ownership on one audit request")
    parser.add_argument("--prefix-timeline", action="store_true", help="Collect MTP rows on the profiled request")
    parser.add_argument("--tail-screen", action="store_true", help="Record candidate projections in the MTP audit")
    parser.add_argument("--skip-profile", action="store_true", help="Timing only; omit the diagnostic capture phase")
    parser.add_argument(
        "--profile-only", action="store_true", help="Warm up and capture once per service; no timing run"
    )
    parser.add_argument(
        "--profile-only-from",
        type=Path,
        help="Continue profiling from completed saved timing results; no build or retiming",
    )
    parser.add_argument(
        "--profile-case",
        choices=("all", "both", "pipeline", "python", "native", "native_full", "native_pipeline"),
        default="both",
        help="With --profile-only-from, collect just one case or both sequentially (default)",
    )
    parser.add_argument("--timing-port", type=int, default=18156)
    parser.add_argument("--profile-timeout", type=int, default=180)
    # Accept older saved commands, but never enforce a free-space threshold.
    parser.add_argument("--min-profile-free-gib", type=float, help=argparse.SUPPRESS)
    parser.add_argument(
        "--bubble-stream-name",
        default="auto",
        help="Default: actual loading stream recorded in this capture; explicit name for legacy profiles",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=ROOT / "build/native_moe_handshake",
        help="Persistent parent for fresh numbered handshake builds, independent of results",
    )
    args = parser.parse_args()
    if args.parallel_completed_fastpath and (
        not args.parallel_demand or args.case != "native" or args.profile_only_from or args.reference_serial_pair
    ):
        parser.error("--parallel-completed-fastpath requires a fresh --case native --parallel-demand run")
    if base_trial(args.parallel_trial) in ("serial_multi", "serial_hits"):
        if args.case != "native" or args.parallel_demand or args.profile_only_from or args.reference_serial_pair:
            parser.error(f"{args.parallel_trial} requires a fresh --case native serial run")
    elif args.parallel_trial and not args.parallel_completed_fastpath:
        parser.error("--parallel-trial requires --parallel-completed-fastpath")
    if args.completion_mode != "stream_sync" and (
        args.case != "native" or args.reference_serial_pair or args.profile_only_from
    ):
        parser.error("--completion-mode stream_query requires a fresh --case native run")
    if args.reference_serial_pair:
        if args.profile_only_from or args.overlap_input_quant or args.parallel_demand or args.host_cpus != "none":
            parser.error("reference serial pair cannot combine with continuation, overlap, parallel or CPU binding")
        args.case, args.prefetch_experts = "both", 1
    if args.profile_only and (args.skip_profile or args.profile_only_from):
        parser.error("--profile-only cannot combine with --skip-profile or --profile-only-from")
    if args.guard_audit and not (
        args.skip_profile and args.case == "native" and args.parallel_trial in (GUARD_TRIAL, *MARGIN_TRIALS)
    ):
        parser.error("--guard-audit requires --skip-profile and one parallel guard or margin trial")
    if args.tail_screen and not args.mtp_row_audit:
        parser.error("--tail-screen requires --mtp-row-audit")
    if args.prefix_timeline and (
        not args.mtp_row_audit
        or args.case != "native"
        or args.skip_profile
        or args.profile_only
        or args.profile_only_from
        or args.tail_screen
        or args.guard_audit
        or args.requests != 2
    ):
        parser.error("--prefix-timeline requires --mtp-row-audit and two checks followed by a same-service profile")
    audit_routes = args.guard_audit or args.prefix_timeline
    if args.mtp_row_audit and not (audit_routes and args.parallel_trial == MARGIN_TRIAL and args.max_tokens == 128):
        parser.error("--mtp-row-audit requires the fixed margin Guard audit at 128 output tokens")
    same_service_profile = not args.skip_profile
    if args.profile_only_from and args.host_cpus != "none":
        parser.error("Profile continuation preserves saved CPU bindings; do not pass --host-cpus")
    try:
        host_cpus = resolve_host_cpus(args.host_cpus)
    except ValueError as exc:
        parser.error(str(exc))
    if host_cpus is not None:
        # Resolve auto once, shared by preflight and every measured service.
        args.host_cpus = ",".join(map(str, host_cpus))
    if args.profile_case != "both" and not args.profile_only_from:
        parser.error("--profile-case python/native requires --profile-only-from")
    if args.profile_only_from and args.case != "all":
        parser.error("--case selects a fresh complete run; use --profile-case with --profile-only-from")
    if args.profile_only_from and (args.skip_profile or args.skip_build or args.library):
        parser.error("--profile-only-from uses saved commands/libraries; do not combine with skip/library switches")
    if sys.platform != "linux" or args.npu < 0 or min(args.max_tokens, args.requests, args.warmup_requests) < 1:
        parser.error("requires Linux, a non-negative NPU and positive request/token counts")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not 1 <= args.timing_port <= 65535 or args.timing_port == args.port or args.profile_timeout <= 0:
        parser.error("requires a separate valid timing port and a positive profile timeout")
    args.profile_requests = 1
    cases = selected_cases(args.case)
    root = args.output_dir.resolve()
    prepare_output(root, cases, append_single_case=len(cases) == 1 and not args.profile_only_from)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.npu))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    write_summary(root, SUMMARY_HEADER + "\nRUNNING: 本次任务尚未完成，实时输出见 run_details.log。\n")
    summary = root / "run_details.log"

    def report(message):
        print(message, flush=True)
        with summary.open("a", encoding="utf-8") as out:
            out.write(message + "\n")

    def step(label, command, timeout=600):
        report(f"START {label}")
        log_path = root / "build.log"
        start_offset = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open("a", encoding="utf-8") as out:
            out.write("STEP_COMMAND " + json.dumps(command) + "\n")
            out.flush()
            proc = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = proc.wait(timeout=timeout)
                if code:
                    raise RuntimeError(f"{label} exit={code}; see {root / 'build.log'}")
            except BaseException:
                stop_process_group(proc)
                report_failed_step(log_path, start_offset, report)
                raise
        report(f"PASS {label}")

    def request(path, body=None, timeout=10):
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    exit_code, error = 1, "任务未正常结束"
    try:
        report(f"RUNTIME_DEVICE: physical_npu={args.npu}; logical_npu=0")
        report(f"EXPERT_HOST_ALLOCATOR={args.expert_host_allocator}; same setting required across comparison groups")
        report(
            "HOST_MEMORY_POLICY: after successful Python service exit, run echo 1 > /proc/sys/vm/drop_caches "
            "once; no RAM threshold; outside all measurement windows"
        )
        if not args.skip_profile:
            report("PROFILE_STORAGE: free-space/inode precheck disabled")
        if args.profile_only_from:
            exit_code = continue_profile(args, root, env, report)
            error = "" if exit_code == 0 else "profile 补采未完成"
            return exit_code
        report(
            f"CASES={','.join(cases)}; same_service_profile={same_service_profile}; "
            "profiler/MSTX inactive during timed requests. "
            "python=Python MTE; native=current shared-scale baseline; "
            "native_full=also C++ eager/prefill batch submission; "
            "native_pipeline=early prediction + separate DMA queue + device completion. All keep strict completion."
        )
        report(
            "PRIMARY=decode_ms (first to last content); TPOT=decode/(actual output tokens-1); "
            "HTTP E2E and TTFT retained. Five warmups by default; all samples in this summary."
        )
        build = args.build_dir.resolve()
        library = build / "lib/libhost_sync_device.so"
        if args.skip_build:
            if args.library is None:
                raise ValueError("--skip-build requires --library")
            library = args.library.resolve()
        # Parse selected commands before compiling or touching the NPU. A syntax
        # error in the local launch script must not waste the hardware checks.
        source = args.test_script.read_text(encoding="utf-8")
        commands = {
            case: service_command(
                source,
                case,
                library,
                args.port,
                host_cpus,
                args.prefetch_experts,
                args.overlap_input_quant,
                args.parallel_demand,
                args.reference_serial_pair,
                args.completion_mode,
                args.parallel_completed_fastpath,
                args.expert_host_allocator,
                args.parallel_trial,
                case_directory(root, case) if audit_routes else None,
            )
            for case in cases
        }
        report(f"HOST_CPUS={args.host_cpus}; second CPU binds parallel demand or native_pipeline DMA")
        report(f"PASS launch command parsing: {args.test_script}")
        wait_port_free(args.port)
        if not args.skip_profile:
            wait_port_free(args.timing_port)
        report(f"PASS initial port check: {args.port}")
        library = prepare_native_components(args, env, step, report)
        if args.expert_host_allocator == "acl_legacy":
            step(
                "legacy expert tensor lifetime/scale reuse/H2D parity",
                [sys.executable, "-B", "script/test_legacy_expert_allocator.py"],
            )
        if args.parallel_demand:
            step(
                "native parallel CPU regression",
                [sys.executable, "-B", "tests/ut/expert_offload/test_native_parallel_demand.py"],
            )
            step(
                "NPU parallel demand strict graph parity",
                [
                    sys.executable,
                    "-B",
                    "script/test_native_parallel_graph.py",
                    "--library",
                    str(library),
                    "--completion-mode",
                    args.completion_mode,
                    *(["--completed-fastpath"] if args.parallel_completed_fastpath else []),
                    *(["--reuse-plan"] if args.parallel_trial in ("lean", "both") else []),
                    *(["--vote"] if args.parallel_trial == "vote" else []),
                    *(["--hit-prefix4"] if args.parallel_trial == PREFIX_TRIAL else []),
                    *(["--hit-tail2"] if args.parallel_trial in TAIL2_TRIALS else []),
                    *(["--hit-window"] if args.parallel_trial in WINDOW_TRIALS else []),
                    "--next-stage",
                    publication_stage(args.parallel_trial),
                    *(["--hit-next-event"] if args.parallel_trial in NEXT_EVENT_TRIALS else []),
                    *(["--hit-w13"] if args.parallel_trial == W13_TRIAL else []),
                    *(["--hit-prepare-tail"] if args.parallel_trial == PREP_TRIAL else []),
                    *(["--hit-adaptive"] if args.parallel_trial == ADAPTIVE_TRIAL else []),
                    *(["--device-ordered"] if args.parallel_trial in (*EVENT_TRIALS, *LAYER_FENCES) else []),
                    *(["--scale-tail"] if LAYER_FENCES.get(args.parallel_trial) == "weights" else []),
                    *(["--stage-copy"] if args.parallel_trial in STAGED_TRIALS else []),
                ],
            )
        elif args.completion_mode != "stream_sync":
            step(
                "NPU query completion strict graph parity",
                [
                    sys.executable,
                    "-B",
                    "script/test_native_update_graph.py",
                    "--library",
                    str(library),
                    "--completion-mode",
                    args.completion_mode,
                ],
            )
        report(f"NATIVE_COMPLETION={args.completion_mode}; original streams/copy submission; strict completion")
        if args.overlap_input_quant:
            step("NPU input quantization parity", [sys.executable, "-B", "script/test_native_input_quant.py"])
        commands = {
            case: service_command(
                source,
                case,
                library,
                args.port,
                host_cpus,
                args.prefetch_experts,
                args.overlap_input_quant,
                args.parallel_demand,
                args.reference_serial_pair,
                args.completion_mode,
                args.parallel_completed_fastpath,
                args.expert_host_allocator,
                args.parallel_trial,
                case_directory(root, case) if audit_routes else None,
            )
            for case in cases
        }
        if args.profile_only:
            report("PROFILE_ONLY: each case starts once; warmup then capture; no formal latency measurements")
            for case, command in commands.items():
                (case_directory(root, case) / "command.json").write_text(json.dumps(command), encoding="utf-8")
            profile_cases(args, commands, root, env, report, wait_port_free, stop_process_group, None)
            exit_code, error = 0, ""
            return exit_code
        reference = None
        means = {}
        timings = {}
        profiles = {}
        for case in cases:
            wait_port_free(args.port)
            check_host_memory(f"before timing/{case}", report)
            command = commands[case]
            artifacts = case_directory(root, case)
            if args.mtp_row_audit:
                (artifacts / "mtp_rows.enabled").touch(exist_ok=False)
                if args.tail_screen:
                    (artifacts / "tail_screen.enabled").touch(exist_ok=False)
            if same_service_profile:
                directory = root / "profile" / case
                directory.mkdir(parents=True)
                command = profile_command(command, directory, args.timing_port)
                commands[case] = command
            # This exact argv preserves the original model and MTP settings.
            (artifacts / "command.json").write_text(json.dumps(command, ensure_ascii=False, indent=2), encoding="utf-8")
            log_path = artifacts / "inference.log"
            report(f"START service={case}; log={log_path}")
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                samples, completed, phase = [], 0, "timing"
                try:
                    deadline = time.monotonic() + args.startup_timeout
                    progress = StartupProgress(log_path)
                    while True:
                        if proc.poll() is not None:
                            cause = startup_error(log_path)
                            detail = f" {cause};" if cause else ""
                            raise RuntimeError(f"{case} service exited: {proc.returncode};{detail} see {log_path}")
                        try:
                            models = request("/v1/models")
                            if same_service_profile:
                                status = control_request(opener, args.timing_port, "/status")
                                check_timing_status(status, case)
                            break
                        except (OSError, ValueError, urllib.error.URLError):
                            if progress.stalled():
                                report(
                                    f"STARTUP_STALLED {case}: weight loading finished; "
                                    f"no new service log for {POST_WEIGHT_IDLE_SECONDS}s; cleaning up current group"
                                )
                                raise TimeoutError(f"{case} startup timeout")
                            if time.monotonic() >= deadline:
                                raise TimeoutError(f"{case} startup timeout")
                            time.sleep(2)
                    if args.overlap_input_quant and "INPUT_QUANT_OVERLAP_CAPTURED" not in log_path.read_text(
                        errors="replace"
                    ):
                        raise RuntimeError("requested input overlap is not active in the model graph")
                    host_affinity = read_host_affinity(log_path, case, host_cpus, parallel_demand=args.parallel_demand)
                    if host_affinity is not None:
                        report(f"HOST_AFFINITY_VERIFIED {case}: {json.dumps(host_affinity)}")
                    outputs, samples, timed_texts = [], [], []
                    body = dict(
                        model=models["data"][0]["id"],
                        prompt="The future of AI is",
                        max_tokens=args.max_tokens,
                        temperature=0,
                        ignore_eos=True,
                    )
                    timing_before = timing_after = None
                    for i in range(args.warmup_requests + args.requests):
                        if i == args.warmup_requests and same_service_profile:
                            timing_before = control_request(opener, args.timing_port, "/status")
                            check_timing_status(timing_before, case)
                        # Keep text only in memory for this batch. SSE chunk boundaries depend on MTP.
                        result = streaming_completion(
                            opener,
                            args.port,
                            body,
                            timeout=args.request_timeout,
                            text_sink=timed_texts.append if i >= args.warmup_requests and args.parallel_trial else None,
                        )
                        elapsed = result["http_wall_us"] / 1000
                        if result["usage"]["completion_tokens"] != args.max_tokens:
                            raise RuntimeError("unexpected completion count")
                        if i >= args.warmup_requests:
                            samples.append(result)
                            outputs.append((result["digest"], result["usage"]))
                        completed += 1
                        report(
                            f"REQUEST {case} {i + 1}/{args.warmup_requests + args.requests}; "
                            f"e2e_ms={elapsed:.3f}; decode_ms={result['decode_us'] / 1000:.3f}"
                        )
                    if same_service_profile:
                        timing_after = control_request(opener, args.timing_port, "/status")
                        check_timing_status(timing_after, case, timing_before)
                        report(f"TIMING_MSTX_ZERO {case}: collector_pid={timing_after['pid']}; marker_delta=0")
                    if case in (
                        "native",
                        "native_full",
                        "native_pipeline",
                    ) and "first native graph task completed without Python" not in log_path.read_text(
                        encoding="utf-8", errors="replace"
                    ):
                        raise RuntimeError("no confirmed native graph execution; refusing fallback-only comparison")
                    if case in ("native", "native_full", "native_pipeline"):
                        if (
                            args.reference_serial_pair
                            and "[MOE-NATIVE] REFERENCE_SERIAL active;"
                            not in log_path.read_text(encoding="utf-8", errors="replace")
                        ):
                            raise RuntimeError("original serial native path was not activated")
                        report_native_scale_memory(log_path, report)
                        if case in ("native_full", "native_pipeline"):
                            verify_full_submit(log_path)
                    if any(output != outputs[0] for output in outputs):
                        detail = output_difference(outputs, timed_texts)
                        raise RuntimeError(f"{case} outputs/usage differ between timed requests: {detail}")
                    timed_texts.clear()
                    if reference is None:
                        reference = outputs
                    elif outputs != reference:
                        raise RuntimeError("native outputs/usage differ from original MTE; no speedup claim")
                    means[case] = statistics.mean(sample["http_wall_us"] / 1000 for sample in samples)
                    timings[case] = summarize_streams(samples)
                    service_log = log_path.read_text(encoding="utf-8", errors="replace")
                    if args.parallel_trial:
                        verify_parallel_trial(args.parallel_trial, service_log)
                    for line in service_log.splitlines():
                        if "[MOE-NATIVE]" in line:
                            report(line)
                    result = dict(
                        case=case,
                        physical_npu=args.npu,
                        host_affinity=host_affinity,
                        expert_host_allocator=args.expert_host_allocator,
                        requests=len(samples),
                        mean_ms=means[case],
                        stream_samples=samples,
                        timing=timings[case],
                        instrumentation=dict(mode="same_service_gated_v1", before=timing_before, after=timing_after)
                        if same_service_profile
                        else dict(mode="disabled_at_launch"),
                        output_match=True,
                        output_match_scope="within_case" if len(cases) == 1 else "paired_run",
                        digest=hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
                    )
                    if args.parallel_trial:
                        result["parallel_trial"] = args.parallel_trial
                    (artifacts / "timing_result.json").write_text(json.dumps(result), encoding="utf-8")
                    report("RESULT " + json.dumps(result))
                    if args.guard_audit:
                        phase = "guard_audit"
                        with route_capture(artifacts, args.mtp_row_audit):
                            counts = audit_request(
                                artifacts,
                                lambda body=body: streaming_completion(
                                    opener, args.port, body, timeout=args.request_timeout
                                ),
                                outputs[0],
                            )
                        (artifacts / "guard_audit.json").write_text(json.dumps(counts), encoding="utf-8")
                        report("GUARD_AUDIT " + json.dumps(counts))
                    if same_service_profile:
                        phase = "profile"
                        report(f"PROFILE_PHASE {case}: reuse service pid={proc.pid}; timed requests saved")
                        profiles.update(
                            profile_cases(
                                args,
                                {case: command},
                                root,
                                env,
                                report,
                                wait_port_free,
                                stop_process_group,
                                outputs,
                                live_service=proc,
                                timing_status=timing_after,
                                audit_scope=route_capture(artifacts, True) if args.prefix_timeline else None,
                            )
                        )
                except Exception as exc:
                    try:
                        if phase == "timing":
                            report_service_failure(case, log_path, samples, completed, proc, exc, report)
                        elif phase == "guard_audit":
                            report(f"GUARD_AUDIT_FAILED {case}: {exc}; completed timing_result.json retained")
                        else:
                            report(f"PROFILE_FAILED {case}: {exc}; completed timing_result.json retained")
                        log_memory(f"failure {phase}/{case}/before_cleanup", report)
                    except Exception as diagnostic_error:
                        report(f"FAILURE_DIAGNOSTICS_UNAVAILABLE {type(diagnostic_error).__name__}: {diagnostic_error}")
                    raise
                finally:
                    stop_process_group(proc)
                    after_service_memory(f"after timing/{case}", report, proc.pid, drop_cache=case == "python")
            report(f"WAIT port release after service={case}; port={args.port}; timeout={PORT_RELEASE_TIMEOUT}s")
            wait_port_free(args.port, timeout=PORT_RELEASE_TIMEOUT)
            if not args.skip_profile:
                wait_port_free(args.timing_port, timeout=PORT_RELEASE_TIMEOUT)
            report(f"STOP service={case}; port={args.port} reusable")
        report("| Version | Decode mean ms (primary) | TTFT mean ms | TPOT mean ms/token | HTTP E2E mean ms |")
        report("| --- | ---: | ---: | ---: | ---: |")
        for case in cases:
            report(timing_row(case, timings[case], means[case]))
        if len(cases) > 1:
            for baseline, candidate in (
                ("python", "native"),
                ("python", "native_full"),
                ("native", "native_full"),
                ("native", "native_pipeline"),
                ("python", "native_pipeline"),
            ):
                if baseline not in timings or candidate not in timings:
                    continue
                before = timings[baseline]["decode_ms"]["raw"]["mean"]
                after = timings[candidate]["decode_ms"]["raw"]["mean"]
                change = f"{(after / before - 1) * 100:.3f}%" if before > 0 else "undefined (single content chunk)"
                report(
                    f"PASS finite output parity; {candidate} vs {baseline}; decode mean change={change}; "
                    f"E2E mean change={(means[candidate] / means[baseline] - 1) * 100:.3f}%; "
                    "single sequential service run, not stability acceptance"
                )
        else:
            report(
                f"SINGLE_CASE_TIMING_COMPLETE case={cases[0]}; within-case outputs match; "
                "cross-version output parity and speedup not evaluated"
            )
        if not args.skip_profile:
            report_profiles(profiles, root, report)
        else:
            report("OVERLAP_UNAVAILABLE: --skip-profile selected; no compute-boundary or Host interval samples")
        exit_code, error = 0, ""
    except Exception as exc:
        exit_code, error = 1, f"{type(exc).__name__}: {exc}"
        report(f"FAILED {error}")
    finally:
        active_cases = selected_cases(args.profile_case) if args.profile_only_from else cases
        for case in active_cases:
            (case_directory(root, case) / "run_status.json").write_text(
                json.dumps(dict(exit_code=exit_code, error=error, job_cases=active_cases)), encoding="utf-8"
            )
        try:
            text = rebuild(root)
            if args.profile_only:
                write_summary(root, "PROFILE_ONLY: 仅预热及采集；未测正式 Decode/TPOT，计时栏缺失属预期。\n" + text)
            print(f"SUMMARY_FILE={root / 'summary.txt'}", flush=True)
        except Exception as exc:
            report(f"SUMMARY_FAILED {type(exc).__name__}: {exc}; saved results retained")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
