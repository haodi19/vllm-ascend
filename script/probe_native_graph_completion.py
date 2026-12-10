# SPDX-License-Identifier: Apache-2.0
"""Small real native graph diagnostic; fixed loads, strict gates, aligned profile."""

import argparse
import contextlib
import ctypes
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART_BYTES = (8 << 20, 4 << 20, 512 << 10, 256 << 10)
EXPERTS = 16
SLOTS = 8
REPLAYS = 6
WARMUPS = 3
COMPUTE_STEPS = (0, 32, 128)
CHILD_TIMEOUT = 180
CALIBRATION_SAMPLES = 12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def saved_library(root):
    record = json.loads((root / "build/native_moe_handshake/verified_build.json").read_text(encoding="utf-8"))
    path = Path(record["library"]).resolve(strict=True)
    if sha(path) != record["artifacts"]["handshake"]["sha256"]:
        raise ValueError("Saved handshake library hash changed")
    return path


def ensure_lrc(root, output):
    """Build only this small extension once per source/binary; no model/plugin build."""
    source = root / "csrc/lrc_policy"
    files = sorted(p for p in source.iterdir() if p.suffix in (".h", ".cpp", ".py", ".toml"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(sys.version.encode())
    directory = root / "build/native_completion_graph"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = directory / "lrc_build.json"
    spec = importlib.util.find_spec("_vllm_ascend_lrc")
    current = dict(source=digest.hexdigest(), binary=sha(spec.origin) if spec and spec.origin else None)
    if stamp.exists() and json.loads(stamp.read_text()) == current:
        print("BUILD_CACHE_HIT: native extension reused", flush=True)
        return
    print("BUILD: small LRC/native extension only; no vLLM/Ascend plugin rebuild", flush=True)
    run_bounded(
        [sys.executable, "-m", "pip", "install", str(source), "--no-build-isolation", "--no-deps", "--force-reinstall"],
        output / "build.log",
        os.environ.copy(),
        timeout=120,
    )
    importlib.invalidate_caches()
    spec = importlib.util.find_spec("_vllm_ascend_lrc")
    if not spec or not spec.origin:
        raise RuntimeError("Native extension missing after build")
    current["binary"] = sha(spec.origin)
    stamp.write_text(json.dumps(current), encoding="utf-8")


def stream_id(stream):
    acl = ctypes.CDLL("libascendcl.so")
    fn = acl.aclrtStreamGetId
    fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)], ctypes.c_int
    value = ctypes.c_int32()
    code = fn(int(stream.npu_stream), ctypes.byref(value))
    if code:
        raise RuntimeError(f"aclrtStreamGetId failed: {code}")
    return value.value


class Fixture:
    """Actual NativeUpdate tasks and worker sessions, with fixed cache misses."""

    def __init__(self, library, parallel):
        import _vllm_ascend_lrc as native
        import torch
        import vllm_ascend_host_sync as hs

        self.torch, self.parallel = torch, parallel
        self.compute, self.prefetch = torch.npu.Stream(), torch.npu.Stream()
        self.loads = [torch.npu.Stream() for _ in range(2 if parallel else 1)]
        self.library = ctypes.CDLL(str(library))
        self.publish = self.library.host_sync_publish_launch
        self.wait = self.library.host_sync_wait_strict_launch
        for fn in (self.publish, self.wait):
            fn.argtypes, fn.restype = [ctypes.c_void_p] * 3, None
        self.sources, self.targets = [], []
        for part, size in enumerate(PART_BYTES):
            src = torch.empty((EXPERTS, size), dtype=torch.uint8, pin_memory=True)
            for expert in range(EXPERTS):
                src[expert].fill_(expert * 4 + part)
            self.sources.append(src)
            self.targets.append(src[:SLOTS].to("npu"))
        self.initial = torch.tensor(list(range(SLOTS)) + [-1] * (EXPERTS - SLOTS), dtype=torch.int32).pin_memory()
        self.maps = [self.initial.clone().pin_memory() for _ in range(2)]
        self.device_map = self.initial.to("npu")
        self.ids = [torch.empty((1, width), dtype=torch.int64, pin_memory=True) for width in (1, 6)]
        self.device_ids = [torch.tensor([ids], device="npu") for ids in ([8], list(range(9, 15)))]
        self.states = [torch.zeros(4, dtype=torch.int64, device="npu") for _ in range(2)]
        self.compute_tensor = torch.zeros(256, device="npu")
        torch.npu.synchronize()
        self.ranges = native.NativeRanges()
        table = native.NativeTransfers(
            [[src[e].data_ptr() for src in self.sources] for e in range(EXPERTS)],
            [[dst[s].data_ptr() for dst in self.targets] for s in range(SLOTS)],
            list(PART_BYTES),
            int(self.loads[0].npu_stream),
            "",
            False,
        )
        table.set_profiler(self.ranges)
        self.tables = [table, table.fork_stream(int(self.loads[1].npu_stream)) if parallel else table]
        self.policy = native.Policy(1, EXPERTS, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)
        self.tasks = [
            native.native_update_task(
                self.policy,
                self.tables[i],
                0,
                self.ids[i].numpy(),
                None,
                self.maps[i].numpy(),
                i == 0,
                1,
                (self.sources, self.targets, self.ids, self.maps),
            )
            for i in range(2)
        ]
        self.pair = native.link_native_parallel_tasks(*self.tasks) if parallel else None
        self.sessions = [
            hs.Session(slots=1 if parallel else 2, backend="acl", device_id=0) for _ in range(2 if parallel else 1)
        ]
        for i, task in enumerate(self.tasks):
            session, slot = self.sessions[i if parallel else 0], 0 if parallel else i
            session.register_task(slot, self.forbidden)
            session.install_native_task(slot, task)
        aliases = []
        for session in self.sessions:
            session.configure_idle_probe("atomic")
            session.configure_polling("yield", False)
            session.configure_scan_slots([0] if parallel else [0, 1])
            session.start()
            aliases.append(session.begin_device_access())
        self.requests, self.completions, self.done, self.errors = [], [], [], []
        for i in range(2):
            si, slot = (i, 0) if parallel else (0, i)
            info = self.sessions[si].info()
            offset = slot * info["slot_stride"]
            self.requests.append(aliases[si] + offset + info["request_offset"])
            self.completions.append(aliases[si] + offset + info["done_offset"])
            self.done.append(ctypes.c_uint64.from_address(info["host_address"] + offset + info["done_offset"]))
            self.errors.append(ctypes.c_uint64.from_address(info["host_address"] + offset + info["error_offset"]))
        self.events, self.graphs, self.generation = [], {}, 0
        # Initialize eagerly before capture, with the SAME wait/transfer ordering.
        self.reset_cache()
        with torch.npu.stream(self.compute):
            self.enqueue(0)
        self.compute.synchronize()
        self.generation += 1
        self.check()
        for steps in COMPUTE_STEPS:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=self.compute):
                self.enqueue(steps)
            self.compute.synchronize()
            if any(d.value != self.generation for d in self.done):
                raise RuntimeError("Capture unexpectedly executed native tasks")
            self.graphs[steps] = graph
        self.streams = {
            "prefetch": stream_id(self.loads[0]),
            "reactive": stream_id(self.loads[-1]),
            "compute": stream_id(self.compute),
        }

    @staticmethod
    def forbidden():
        raise RuntimeError("Unexpected Python callback in native graph")

    def reset_cache(self):
        # Restore real resident bytes as well as mapping outside the measured replay.
        for src, dst in zip(self.sources, self.targets):
            dst.copy_(src[:SLOTS], non_blocking=True)
        self.device_map.copy_(self.initial, non_blocking=True)
        self.torch.npu.synchronize()

    def enqueue(self, steps):
        torch = self.torch
        self.ids[0].copy_(self.device_ids[0], non_blocking=True)
        self.maps[0].copy_(self.device_map, non_blocking=True)
        fork = self.compute.record_event()
        with torch.npu.stream(self.prefetch):
            self.prefetch.wait_event(fork)
            self.publish(int(self.prefetch.npu_stream), self.requests[0], self.states[0].data_ptr())
        # A bounded device-only interval; actual duration is read from the trace,
        # NOT treated as equivalent to real attention or a claimed fixed delay.
        for _ in range(steps):
            self.compute_tensor.add_(1.0)
        gate = self.compute.record_event()
        with torch.npu.stream(self.prefetch):
            self.prefetch.wait_event(gate)
            self.wait(int(self.prefetch.npu_stream), self.completions[0], self.states[0].data_ptr())
            pf_done = self.prefetch.record_event()
        if not self.parallel:
            self.compute.wait_event(pf_done)
            self.device_map.copy_(self.maps[0], non_blocking=True)
        self.ids[1].copy_(self.device_ids[1], non_blocking=True)
        self.maps[1].copy_(self.device_map, non_blocking=True)
        self.publish(int(self.compute.npu_stream), self.requests[1], self.states[1].data_ptr())
        self.wait(int(self.compute.npu_stream), self.completions[1], self.states[1].data_ptr())
        if self.parallel:
            self.compute.wait_event(pf_done)
        self.device_map.copy_(self.maps[1], non_blocking=True)
        self.events.extend((fork, gate, pf_done))

    def replay(self, steps):
        with self.torch.npu.stream(self.compute):
            self.graphs[steps].replay()
        self.compute.synchronize()  # releases the GIL; no busy Python loop
        self.generation += 1
        if any(d.value != self.generation for d in self.done) or any(e.value for e in self.errors):
            raise RuntimeError("Strict native completion failed")

    def check(self):
        torch = self.torch
        torch.testing.assert_close(self.device_map.cpu(), self.maps[1], rtol=0, atol=0)
        for expert in range(9, 15):
            slot = int(self.maps[1][expert])
            if slot < 0:
                raise RuntimeError("Demand expert missing")
            for src, dst in zip(self.sources, self.targets):
                torch.testing.assert_close(dst[slot].cpu(), src[expert], rtol=0, atol=0)
        if self.pair and self.pair.status()["consumed"] != self.generation:
            raise RuntimeError("Native pair generation mismatch")

    def close(self):
        for graph in self.graphs.values():
            graph.reset()
        for session in self.sessions:
            session.end_device_access(stream_synchronized=True)
            session.stop()
            session.close()


def child(output, library, case, round_number):
    import torch
    import torch_npu
    from calibrate_moe_profiler_clock import MARKER_PREFIX

    torch.npu.set_device(0)
    fixture = Fixture(library, case == "parallel")
    for steps in COMPUTE_STEPS:
        for _ in range(WARMUPS):
            fixture.reset_cache()
            fixture.replay(steps)
        fixture.check()
    unprofiled = []
    for steps in COMPUTE_STEPS if round_number == 1 else tuple(reversed(COMPUTE_STEPS)):
        for sample in range(REPLAYS):
            fixture.reset_cache()
            before = time.perf_counter_ns()
            fixture.replay(steps)
            elapsed = (time.perf_counter_ns() - before) / 1000
            fixture.check()
            unprofiled.append(
                dict(case=case, steps=steps, round=round_number, sample=sample, elapsed_us=elapsed, bytes_verified=True)
            )
    (output / "unprofiled.json").write_text(json.dumps(unprofiled), encoding="utf-8")
    calibration_stream = torch.npu.Stream()
    with torch.npu.stream(calibration_stream):
        calibration_tensor = torch.zeros(256, device="npu")
        for _ in range(5):
            calibration_tensor.add_(1.0)
    calibration_stream.synchronize()
    records, samples = [], []
    profiler = torch_npu.profiler.profile(
        schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(output / "profile")),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1, mstx=True
        ),
    )

    def calibrate(phase):
        def raw():
            return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)

        for _ in range(CALIBRATION_SAMPLES):
            index = len(samples)
            row = dict(sample=index, phase=phase, start_before_ns=raw())
            marker = torch_npu.npu.mstx.range_start(f"{MARKER_PREFIX}{index}")
            row["start_after_ns"] = raw()
            with torch.npu.stream(calibration_stream):
                row["submit_before_ns"] = raw()
                calibration_tensor.add_(1.0)
            calibration_stream.synchronize()
            row["sync_after_ns"] = raw()
            row["end_before_ns"] = raw()
            torch_npu.npu.mstx.range_end(marker)
            row["end_after_ns"] = raw()
            samples.append(row)
            time.sleep(0.02)

    profiler.start()
    profiler.step()
    calibrate("before")
    order = COMPUTE_STEPS if round_number == 1 else tuple(reversed(COMPUTE_STEPS))
    for steps in order:
        fixture.ranges.start()
        for sample in range(REPLAYS):
            fixture.reset_cache()
            key = f"case={case}|steps={steps}|round={round_number}|sample={sample}"
            marker = torch_npu.npu.mstx.range_start("completion_probe/replay|" + key)
            before = time.perf_counter_ns()
            fixture.replay(steps)
            elapsed = (time.perf_counter_ns() - before) / 1000
            torch_npu.npu.mstx.range_end(marker)
            fixture.check()
            records.append(
                dict(
                    case=case,
                    steps=steps,
                    round=round_number,
                    sample=sample,
                    elapsed_us=elapsed,
                    streams=fixture.streams,
                    bytes_verified=True,
                )
            )
        status = fixture.ranges.stop()
        if status["count"] != REPLAYS * 2 or status["marker_errors"]:
            raise RuntimeError(f"Native profiling incomplete: {status}")
        (output / "replays.json").write_text(json.dumps(records), encoding="utf-8")
        print(f"DONE {case} steps={steps} round={round_number}: {REPLAYS} verified replays", flush=True)
    calibrate("after")
    (output / "clock_samples.json").write_text(json.dumps(samples), encoding="utf-8")
    profiler.step()
    profiler.stop()
    fixture.close()
    print("CAPTURE_COMPLETE: fixed 1+6 expert loads; actual native workers and strict graph", flush=True)


def run_bounded(command, log_path, env, timeout=CHILD_TIMEOUT):
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start = time.monotonic()
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    print(f"WAIT diagnostic step: {time.monotonic() - start:.0f}s; log={log_path}", flush=True)
                if process.poll() is None and time.monotonic() - start >= timeout:
                    raise TimeoutError(f"Diagnostic step exceeded {timeout}s")
            if process.returncode:
                raise RuntimeError(f"Graph diagnostic child exit={process.returncode}")
        finally:
            # Also clean exporter descendants on timeout/failure; never other services.
            if process.poll() is None or process.returncode:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=3)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--analyze", type=Path, help="Reanalyze a saved diagnostic; no NPU or build")
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--child-case", choices=("serial", "parallel"), help=argparse.SUPPRESS)
    parser.add_argument("--child-round", type=int, choices=(1, 2), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child_output:
        try:
            child(args.child_output, args.library, args.child_case, args.child_round)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)  # do not destroy buffers still used by a failed strict wait
        return 0
    if args.analyze:
        from analyze_native_graph_completion import analyze, render

        output = args.analyze.resolve(strict=True)
        result = analyze(output)
        text = render(result)
        (output / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (output / "summary.txt").write_text(text, encoding="utf-8")
        print(text + f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
        return 0
    if sys.platform != "linux" or args.npu < 0:
        parser.error("Run in the Linux NPU container; --npu must be nonnegative")
    from analyze_native_graph_completion import analyze, render
    from run_native_serial_baseline import next_output

    output = next_output(ROOT, "native_graph_completion")
    print(f"RESULTS={output}; physical_npu={args.npu}; no model; original runtime defaults unchanged", flush=True)
    text = ""
    try:
        library = args.library.resolve(strict=True) if args.library else saved_library(ROOT)
        ensure_lrc(ROOT, output)
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.npu), PYTHONUNBUFFERED="1")
        for case, round_number in (("serial", 1), ("parallel", 1), ("parallel", 2), ("serial", 2)):
            capture = output / f"{case}_{round_number:02d}"
            capture.mkdir()
            print(f"START {case} round={round_number}; child timeout={CHILD_TIMEOUT}s", flush=True)
            run_bounded(
                [
                    sys.executable,
                    "-u",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--child-output",
                    str(capture),
                    "--library",
                    str(library),
                    "--child-case",
                    case,
                    "--child-round",
                    str(round_number),
                ],
                capture / "run.log",
                env,
            )
        result = analyze(output)
        (output / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        text = render(result)
        code = 0
    except Exception as exc:
        text += f"DIAGNOSTIC_INCOMPLETE: {type(exc).__name__}: {exc}\n"
        for path in [output / "build.log", *sorted(output.glob("*/run.log"))]:
            name = str(path.relative_to(output))
            if path.exists():
                text += (
                    f"{name} tail:\n"
                    + "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-18:])
                    + "\n"
                )
        code = 1
    (output / "summary.txt").write_text(text, encoding="utf-8")
    print(text + f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
