# SPDX-License-Identifier: Apache-2.0
"""Standalone native H2D reference. No model, profiling, cache eviction or system changes."""

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from probe_legacy_host_pool import COMPONENT_BYTES, MIB, LegacyPool, check
from run_native_serial_baseline import next_output

ROOT = Path(__file__).resolve().parents[1]
EXPERT_BYTES = sum(COMPONENT_BYTES)
PREFETCH = 3
DEMAND = 5
COUNT = PREFETCH + DEMAND
BATCH = COUNT * EXPERT_BYTES
BURST = 4
WARMUPS = 5
SAMPLES = 30
TIMEOUT_SECONDS = 150
SYNC_TIMEOUT_MS = 10000
ACL_EVENT_SYNC = 1


def probe_cases(prefetch):
    """Return name, experts per stream, repetitions before drain, contiguous and ordered flags."""
    demand = COUNT - prefetch
    return (
        ("bulk", (COUNT,), 1, True, False),
        ("bulk_burst", (COUNT,), BURST, True, False),
        ("bulk_dual", (COUNT // 2, COUNT // 2), BURST, True, False),
        (f"native_{prefetch}", (prefetch,), 1, False, False),
        (f"native_{demand}", (demand,), 1, False, False),
        ("native_8", (COUNT,), 1, False, False),
        ("native_dual", (prefetch, demand), 1, False, False),
        ("native_event", (prefetch, demand), 1, False, True),
    )


CASES = probe_cases(PREFETCH)


def measurements(results, prefetch=PREFETCH):
    for name, counts, repeat, _, _ in probe_cases(prefetch):
        groups = [r["ns"] for r in results if r["case"] == name]
        if len(groups) != 2 or any(len(g) != SAMPLES or min(g) <= 0 for g in groups):
            raise ValueError(f"incomplete or invalid samples for {name}")
        size = sum(counts) * EXPERT_BYTES * repeat
        samples = groups[0] + groups[1]
        mean = statistics.mean(samples)
        a, b = (size / statistics.mean(g) for g in groups)
        yield name, len(samples), size, mean, a, b


def summarize(results, prefetch=PREFETCH):
    lines = [
        f"各场景目标数据已核对。native_dual 与 native_event 模拟预取 {prefetch} 个、按需 {COUNT - prefetch} 个专家。",
        "有效 GB/s = 总有效字节 / Host 总耗时(ns)，从首次提交前到全部流同步返回。每轮先预热，正反序各一轮。",
        "单个 Host 线程提交。双流的时间只计一次。无模型，不含预测或路由，不能据此证明物理链路饱和。",
        "bulk 为连续块，native 为每专家四段独立锁页源。双流为两条独立加载流，event 让按需流等待预取。",
        "| 场景 | 次数 | 每次 MiB | 平均 μs | 有效 GB/s | 正序/反序 GB/s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rates = {}
    for name, n, size, mean, a, b in measurements(results, prefetch):
        rates[name] = size / mean
        lines.append(f"| {name} | {n} | {size / MIB:.2f} | {mean / 1000:.2f} | {rates[name]:.3f} | {a:.3f}/{b:.3f} |")
    ref = max(rates[name] for name in ("bulk", "bulk_burst", "bulk_dual"))
    lines.append(f"连续块最高组均值 {ref:.3f} GB/s，仅为同次实测参考。")
    for name in ("native_8", "native_dual", "native_event"):
        lines.append(f"{name} 为连续块参考的 {rates[name] / ref:.2%}")
    lines.append(f"同工作量 Event 相对双流耗时降低 {1 - rates['native_dual'] / rates['native_event']:.2%}")
    return "\n".join(lines)


def build_lanes(native, streams, source, target, counts, contiguous):
    lanes = []
    base = 0
    for stream, count in zip(streams, counts):
        if contiguous:
            sizes = [count * EXPERT_BYTES]
            src = [[source + base * EXPERT_BYTES]]
            dst = [[target + base * EXPERT_BYTES]]
        else:
            sizes = list(COMPONENT_BYTES)
            src = source[base : base + count]
            dst = [
                [target + i * EXPERT_BYTES + sum(sizes[:j]) for j in range(len(sizes))]
                for i in range(base, base + count)
            ]
        lanes.append(native.NativeTransfers(src, dst, sizes, stream, "", False))
        base += count
    return lanes


def run_once(acl, streams, lanes, repeat, event):
    start = time.perf_counter_ns()
    for _ in range(repeat):
        lanes[0].enqueue_all()
        if event:
            check(acl.aclrtRecordEvent(event, streams[0]), "record")
            check(acl.aclrtStreamWaitEvent(streams[1], event), "wait")
            check(acl.aclrtResetEvent(event, streams[1]), "reset")
        if len(lanes) == 2:
            lanes[1].enqueue_all()
    for stream in streams[: len(lanes)]:
        check(acl.aclrtSynchronizeStreamWithTimeout(stream, SYNC_TIMEOUT_MS), "sync")
    return time.perf_counter_ns() - start


def worker(prefetch=PREFETCH):
    import _vllm_ascend_lrc as native
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    owners = [torch.npu.Stream(), torch.npu.Stream()]
    streams = [int(s.npu_stream) for s in owners]
    if not all(streams) or streams[0] == streams[1]:
        raise RuntimeError("two independent loading streams required")
    acl = ctypes.CDLL("libascendcl.so")
    ptr = ctypes.c_void_p
    acl.aclrtSynchronizeStreamWithTimeout.argtypes = [ptr, ctypes.c_int32]
    acl.aclrtCreateEventWithFlag.argtypes = [ctypes.POINTER(ptr), ctypes.c_uint32]
    acl.aclrtDestroyEvent.argtypes = [ptr]
    for name in ("aclrtRecordEvent", "aclrtStreamWaitEvent", "aclrtResetEvent"):
        getattr(acl, name).argtypes = [ptr, ptr]
    pool = LegacyPool(acl)
    event = ptr()
    target = torch.empty(BATCH, dtype=torch.uint8, device="npu")
    check(acl.aclrtCreateEventWithFlag(ctypes.byref(event), ACL_EVENT_SYNC), "create event")
    bulk = pool.allocate(BATCH)
    parts = [[pool.allocate(n) for n in COMPONENT_BYTES] for _ in range(COUNT)]
    results = []
    tests = probe_cases(prefetch)
    for order, cases in enumerate((tests, reversed(tests)), 1):
        for name, counts, repeat, contiguous, ordered in cases:
            print(f"START round={order} {name}", flush=True)
            # Distinct component patterns make a stale or misaddressed copy detectable.
            offset = 0
            value = (order - 1) * COUNT * len(COMPONENT_BYTES)
            for row in parts:
                for pointer, size in zip(row, COMPONENT_BYTES):
                    value += 1
                    ctypes.memset(pointer, value, size)
                    ctypes.memset(bulk + offset, value, size)
                    offset += size
            lanes = build_lanes(native, streams, bulk if contiguous else parts, target.data_ptr(), counts, contiguous)
            target.zero_()
            torch.npu.synchronize()
            times = []
            for index in range(WARMUPS + SAMPLES):
                ns = run_once(acl, streams, lanes, repeat, event if ordered else None)
                if index >= WARMUPS:
                    times.append(ns)
            size = sum(counts) * EXPERT_BYTES
            if target[:size].cpu().numpy().tobytes() != ctypes.string_at(bulk, size):
                raise RuntimeError(f"{name}: H2D byte verification failed")
            results.append(dict(case=name, order=order, ns=times))
    # On an ACL failure the isolated process exits without explicit in-flight frees.
    check(acl.aclrtDestroyEvent(event), "destroy event")
    pool.close()
    print("SAMPLES_JSON=" + json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, required=True)
    parser.add_argument("--prefetch", type=int, choices=(2, 3), default=PREFETCH)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("requires Linux and a nonnegative physical NPU")
    if args.worker:
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.npu):
            parser.error("worker device selection mismatch")
        worker(args.prefetch)
        return 0
    output = args.output_dir
    if output is None:
        output = next_output(ROOT, "native_h2d")
    else:
        output.mkdir(parents=True, exist_ok=False)
    header = f"physical_npu={args.npu} logical_npu=0 allocator=acl_legacy pinned={2 * BATCH / MIB:.1f} MiB"
    print(header, output, flush=True)
    cmd = [
        sys.executable,
        "-u",
        "-B",
        str(Path(__file__).resolve()),
        "--npu",
        str(args.npu),
        "--worker",
        "--prefetch",
        str(args.prefetch),
    ]
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.npu))
    with (output / "run.log").open("w", encoding="utf-8") as log:
        try:
            code = subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_SECONDS
            ).returncode
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT after {TIMEOUT_SECONDS}s", file=log)
            code = 1
    lines = (output / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    raw = [s.partition("=")[2] for s in lines if s.startswith("SAMPLES_JSON=")]
    if not code and len(raw) == 1:
        (output / "samples.json").write_text(raw[0], encoding="utf-8")
        text = summarize(json.loads(raw[0]), args.prefetch)
    else:
        text = "PROBE_FAILED\n" + "\n".join(lines[-18:])
        code = 1
    summary = output / "summary.txt"
    summary.write_text(header + "\n" + text + "\n", encoding="utf-8")
    print(text, f"SUMMARY_FILE={summary}", sep="\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
