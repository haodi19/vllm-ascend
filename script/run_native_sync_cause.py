# SPDX-License-Identifier: Apache-2.0
"""Real-model baseline/parallel1 completion diagnosis: warmup and one token128 capture."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from diagnose_native_synchronize import analyze, render
from moe_host_affinity import resolve_host_cpus
from moe_host_memory import drop_page_cache, group_members
from native_group_recovery import UnsafeRecovery, archive_attempt, verify_retryable
from native_scheduler_evidence import render_resources, require_schedstats
from run_native_moe_compare import wait_port_free
from run_native_overlap_suite import command as suite_command
from run_native_serial_baseline import next_output

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("baseline", "parallel1")
MAX_ATTEMPTS = 3
HOST_ALLOC_FAILURE_MARKER = "[MOE_HOST_ALLOC_FAILURE] "


def allocation_failure_summary(root):
    """Expose exception-time evidence even if no profile could be collected."""
    lines, seen = [], set()
    kib_per_gib = 1024**2
    for path in sorted(root.rglob("profile.log")):
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                if HOST_ALLOC_FAILURE_MARKER not in line:
                    continue
                try:
                    data = json.loads(line.split(HOST_ALLOC_FAILURE_MARKER, 1)[1])
                    failure = data["at_failure"]
                    key = (data["pid"], failure.get("wall_time_ns"), data["successful_allocation_calls"])
                    if key in seen:
                        continue
                    seen.add(key)
                    lines.append(f"HOST_ALLOC_FAILURE log={path}; pid={data['pid']}; tid={data['tid']}")
                    lines.append(
                        "ALLOCATION "
                        + json.dumps(
                            {
                                k: data[k]
                                for k in (
                                    "shape",
                                    "dtype",
                                    "requested_bytes",
                                    "successful_allocation_calls",
                                    "cumulative_requested_bytes",
                                    "unknown_size_calls",
                                )
                            },
                            ensure_ascii=False,
                        )
                    )
                    for stage in ("before_first_allocation", "at_failure"):
                        snapshot = data[stage]
                        memory = {"host": snapshot.get("host_kib", {}), **snapshot.get("nodes_kib", {})}
                        brief = {
                            location: {
                                k: round(v / kib_per_gib, 3)
                                for k, v in fields.items()
                                if k
                                in (
                                    "MemTotal",
                                    "MemFree",
                                    "MemAvailable",
                                    "Cached",
                                    "FilePages",
                                    "AnonPages",
                                    "Mlocked",
                                    "Unevictable",
                                    "SwapFree",
                                )
                            }
                            for location, fields in memory.items()
                        }
                        lines.append(f"MEMORY_GIB {stage}: " + json.dumps(brief))
                        for field in (
                            "wall_time_ns",
                            "process_status",
                            "memlock_limit",
                            "buddyinfo",
                            "vmstat",
                            "visible_mapping_policies",
                            "visible_mapping_node_kib",
                            "cgroup_memory",
                            "read_errors",
                            "snapshot_error",
                        ):
                            if field in snapshot:
                                lines.append(f"ALLOC_{field.upper()} {stage}: " + json.dumps(snapshot[field]))
                    lines.append("ALLOC_CALLERS " + json.dumps(data["callers"]))
                    lines.append("ALLOC_SCOPE " + data["scope"])
                except (ValueError, KeyError, TypeError) as exc:
                    lines.append(f"ALLOC_EVIDENCE_INVALID {path}: {exc}")
    return lines


def command(args, variant, output):
    if variant not in VARIANTS:
        raise ValueError("Only baseline and parallel1 belong to this diagnosis")
    result = suite_command(args, 128, variant, output)
    result[result.index("--requests") + 1] = "1"
    result.extend(("--profile-only", "--startup-timeout", "900", "--diagnose-scheduler"))
    return result


def finished(output):
    try:
        status = json.loads((output / "native/run_status.json").read_text(encoding="utf-8"))
        report = json.loads((output / "native/profile_report.json").read_text(encoding="utf-8"))
        return status["exit_code"] == 0 and report["scan"]["usable"] is True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def clear_after_exit(output, args):
    log = output / "run_details.log"
    if not log.exists():
        return
    groups = re.findall(r"^HOST_SERVICE_GROUP_EXITED pgid=(\d+)\s*$", log.read_text(encoding="utf-8"), re.MULTILINE)
    if not groups:
        return  # e.g. build failed before a service started
    if group_members(int(groups[-1])):
        raise UnsafeRecovery("Old service still alive; do not clear caches or start another group")
    wait_port_free(args.port, timeout=10)
    wait_port_free(args.timing_port, timeout=10)
    drop_page_cache()
    print("DROP_CACHES_PASS: service exited; echo 1 > /proc/sys/vm/drop_caches", flush=True)


def capture(args, root, variant):
    output = root / "token128" / variant
    if finished(output):
        print(f"SKIP_COMPLETED {variant}", flush=True)
        return
    if output.exists():
        raise RuntimeError(f"Incomplete existing group retained: {output}; use --analyze for saved captures")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        path = root / f"{variant}_attempt_{attempt:02d}.log"
        print(f"START {variant}: 5 warmups + 1 token128 profile; attempt={attempt}; log={path}", flush=True)
        with path.open("w", encoding="utf-8") as log:
            child = subprocess.Popen(command(args, variant, output), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            started = time.monotonic()
            try:
                while child.poll() is None:
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        print(f"WAIT {variant}: elapsed={time.monotonic() - started:.0f}s; log={path}", flush=True)
            except KeyboardInterrupt:
                # Ctrl-C also reaches the child, whose finally block owns service cleanup.
                child.wait()
                raise
        clear_after_exit(output, args)
        if child.returncode == 0 and finished(output):
            print(f"DONE {variant}", flush=True)
            return
        if attempt == MAX_ATTEMPTS:
            raise RuntimeError(f"{variant} incomplete; saved log={path}")
        try:
            verify_retryable(output, (args.port, args.timing_port))
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"{variant} stopped; {exc}; saved log={path}") from exc
        previous = archive_attempt(root, output, root / "retry_history" / variant, attempt)
        print(f"RETRY_STARTUP_ONLY {variant}; previous={previous}", flush=True)
        time.sleep(10)


def summarize(root):
    lines = [
        "REAL_MODEL_SYNC_CAUSE: baseline vs parallel1; original stream synchronization; cap1; token128.",
        "每组5次预热+1次真实模型采集；没有20次正式计时，不以此报告Decode/TPOT收益。",
        "本次目标：解释已确认的同步尾部增长。新增API墙钟、线程CPU、上下文切换与可用的运行队列等待证据。",
        "诊断读取仅在采集阶段启用，开销单列；保持原同步方式，不修改系统schedstats开关。",
    ]
    config_path = root / "diagnosis_config.json"
    if config_path.exists():
        lines.append("DIAGNOSIS_CONFIG " + config_path.read_text(encoding="utf-8"))
    else:
        lines.append("HOST_CPUS=none (original diagnostic runner)")
    lines.extend(allocation_failure_summary(root))
    signatures = {}
    complete = True
    for variant in VARIANTS:
        output = root / "token128" / variant
        try:
            traces = list((output / "profile").rglob("trace_view.json"))
            if len(traces) != 1:
                raise ValueError(f"expected one trace, found {len(traces)}")
            result = analyze(traces[0])
            (root / f"{variant}_sync_analysis.json").write_text(
                json.dumps(result, ensure_ascii=False), encoding="utf-8"
            )
            lines.extend(render(variant, result))
            lines.extend(render_resources(output / "native/scheduler_resources.json", result["rows"]))
            loaded = [r for r in result["rows"] if r["loaded"] > 0]
            evidence = [r for r in loaded if (r.get("completion") or {}).get("schedule") is not None]
            lines.append(f"SCHEDULING_COVERAGE {variant}: {len(evidence)}/{len(loaded)} nonzero-load calls")
            if not loaded or len(evidence) != len(loaded):
                complete = False
                lines.append("EVIDENCE_INCOMPLETE: missing scheduler markers; do not claim root cause")
            runqueue = [r for r in evidence if r["completion"]["schedule"].get("runqueue_us") is not None]
            lines.append(f"RUNQUEUE_COVERAGE {variant}: {len(runqueue)}/{len(loaded)} nonzero-load calls")
            if len(runqueue) != len(loaded):
                complete = False
                lines.append(
                    "EVIDENCE_INCOMPLETE: runqueue time unavailable; context-switch counts alone are insufficient"
                )
            samples = json.loads((output / "native/profile_samples.json").read_text(encoding="utf-8"))
            if len(samples) != 1 or samples[0]["completion_tokens"] != 128:
                raise ValueError("expected exactly one token128 capture")
            signatures[variant] = (samples[0]["digest"], json.dumps(samples[0]["usage"], sort_keys=True))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            complete = False
            lines.append(f"UNAVAILABLE {variant}: {type(exc).__name__}: {exc}")
    match = len(signatures) == 2 and len(set(signatures.values())) == 1
    lines.append(f"PROFILE_OUTPUT_USAGE_MATCH={match if len(signatures) == 2 else 'NOT_CHECKED'}")
    lines.append(
        "EVIDENCE_COLLECTION_COMPLETE" if complete and match else "DIAGNOSIS_INCOMPLETE; existing data retained"
    )
    return "\n".join(lines) + "\n", complete and match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=3)
    parser.add_argument("--port", type=int, default=8156)
    parser.add_argument("--timing-port", type=int, default=18156)
    parser.add_argument("--host-cpus", default="none", help="none, auto, or WORKER_CPU,DEMAND_CPU")
    parser.add_argument("--analyze", type=Path, help="Analyze an existing run without NPU/model/build")
    args = parser.parse_args()
    args.test_script = ROOT / "script/test_graph2.sh"
    if not args.analyze and (sys.platform != "linux" or args.npu < 0):
        parser.error("Run in the Linux NPU container; nonnegative physical NPU required")
    if not args.analyze:
        require_schedstats()  # Fail before building/loading a model if the key evidence is missing.
        cpus = resolve_host_cpus(args.host_cpus)
        if cpus is not None:
            args.host_cpus = ",".join(map(str, cpus))  # Resolve once; both services use the same core pair.
    prefix = "native_sync_cause" if args.host_cpus == "none" else "native_sync_affinity"
    root = args.analyze.resolve(strict=True) if args.analyze else next_output(ROOT, prefix)
    if not args.analyze:
        (root / "diagnosis_config.json").write_text(
            json.dumps(dict(host_cpus=args.host_cpus, npu=args.npu, completion_mode="stream_sync")), encoding="utf-8"
        )
        print(f"HOST_CPUS={args.host_cpus}; baseline=first core; parallel1=prefetch first, demand second", flush=True)
    print(f"RESULTS={root}; physical_npu={args.npu}; inherited NUMA policy; original completion API", flush=True)
    failure = ""
    if not args.analyze:
        try:
            for variant in VARIANTS:
                capture(args, root, variant)
        except Exception as exc:
            failure = f"CAPTURE_INCOMPLETE: {type(exc).__name__}: {exc}\n"
    text, complete = summarize(root)
    if failure:
        text = failure + text
        logs = sorted(root.glob("*_attempt_*.log"), key=lambda p: p.stat().st_mtime)
        if logs:
            text += (
                "LAST_RUNNER_LOG:\n"
                + "\n".join(logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
                + "\n"
            )
    (root / "summary.txt").write_text(text, encoding="utf-8")
    print(text + f"SUMMARY_FILE={root / 'summary.txt'}", flush=True)
    return 0 if complete and not failure else 1


if __name__ == "__main__":
    raise SystemExit(main())
