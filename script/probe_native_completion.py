# SPDX-License-Identifier: Apache-2.0
"""Bounded small-copy completion diagnostic: no model, graph, profile or service."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERT_BYTES = 1275 * 1024 * 1024 // 100
SAMPLES = 20
WARMUPS = 3
CASES = (
    ("single_sync", 1, False, 0),
    ("dual_sync", 2, False, 0),
    ("delayed_sync", 2, False, 400),
    ("single_query", 1, True, 0),
    ("dual_query", 2, True, 0),
    ("delayed_query", 2, True, 400),
)


class Sample(ctypes.Structure):
    _fields_ = [
        ("submit_start_ns", ctypes.c_int64),
        ("sync_start_ns", ctypes.c_int64),
        ("sync_end_ns", ctypes.c_int64),
        ("thread_cpu_ns", ctypes.c_int64),
        ("queries", ctypes.c_uint64),
    ]


def build_helper(root):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        raise RuntimeError("Missing c++/g++; only the small standalone diagnostic helper needs compilation")
    source = root / "script/probe_native_completion.cpp"
    header = root / "csrc/lrc_policy/native_completion.h"
    stamp = hashlib.sha256(source.read_bytes() + header.read_bytes() + platform.machine().encode()).hexdigest()[:20]
    directory = root / "build/native_completion_probe"
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / f"probe_{stamp}.so"
    if library.is_file():
        return library
    temporary = directory / f"probe_{stamp}_{os.getpid()}.so"
    try:
        result = subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-pthread",
                str(source),
                "-I",
                str(header.parent),
                "-ldl",
                "-o",
                str(temporary),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            raise RuntimeError("Diagnostic helper build failed: " + result.stderr[-4000:])
        temporary.replace(library)
    finally:
        temporary.unlink(missing_ok=True)
    return library


def sample_rows(values, workers, samples):
    rows = []
    for worker in range(workers):
        for index in range(samples):
            value = values[worker * samples + index]
            if not value.submit_start_ns <= value.sync_start_ns <= value.sync_end_ns:
                raise ValueError("invalid Host sample ordering")
            rows.append(
                dict(
                    worker=worker,
                    index=index,
                    submit_us=(value.sync_start_ns - value.submit_start_ns) / 1000,
                    sync_us=(value.sync_end_ns - value.sync_start_ns) / 1000,
                    cpu_us=value.thread_cpu_ns / 1000,
                    total_us=(value.sync_end_ns - value.submit_start_ns) / 1000,
                    queries=value.queries,
                    start_ns=value.submit_start_ns,
                    sync_start_ns=value.sync_start_ns,
                    end_ns=value.sync_end_ns,
                )
            )
    return rows


def child(library, result_path):
    # Import only in the bounded child, after physical device selection.
    import torch
    import torch_npu  # noqa: F401

    print("START NPU initialization; no model", flush=True)
    torch.npu.set_device(0)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    sources = [
        torch.full((EXPERT_BYTES * n,), 31 + i, dtype=torch.uint8, pin_memory=True) for i, n in enumerate((1, 6))
    ]
    destinations = [torch.zeros(s.shape, dtype=torch.uint8, device="npu") for s in sources]
    torch.npu.synchronize()
    acl = ctypes.CDLL("libascendcl.so")
    get_context = acl.aclrtGetCurrentContext
    get_context.argtypes, get_context.restype = [ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int
    context = ctypes.c_void_p()
    rc = get_context(ctypes.byref(context))
    if rc or not context.value:
        raise RuntimeError(f"aclrtGetCurrentContext failed: {rc}")
    helper = ctypes.CDLL(str(library))
    run = helper.probe_completion
    pointers = ctypes.c_void_p * 2
    run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        *([ctypes.c_int] * 5),
        ctypes.POINTER(Sample),
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
    ]
    run.restype = ctypes.c_int
    stream_ptrs = pointers(*(int(s.npu_stream) for s in streams))
    src_ptrs, dst_ptrs = (pointers(*(t.data_ptr() for t in tensors)) for tensors in (sources, destinations))
    results = []
    for round_index, cases in enumerate((CASES, tuple(reversed(CASES))), 1):
        for name, workers, query, delay in cases:
            print(f"START round={round_index} case={name}", flush=True)
            for tensor in destinations[:workers]:
                tensor.zero_()
            torch.npu.synchronize()
            values = (Sample * (workers * SAMPLES))()
            error = ctypes.create_string_buffer(2048)
            rc = run(
                context,
                stream_ptrs,
                src_ptrs,
                dst_ptrs,
                workers,
                SAMPLES,
                WARMUPS,
                int(query),
                delay,
                values,
                error,
                len(error),
            )
            if rc:
                raise RuntimeError(error.value.decode("utf-8", errors="replace"))
            for index in range(workers):
                torch.testing.assert_close(destinations[index].cpu(), sources[index], rtol=0, atol=0)
            results.append(
                dict(
                    case=name,
                    round=round_index,
                    workers=workers,
                    rows=sample_rows(values, workers, SAMPLES),
                    byte_check=True,
                )
            )
            result_path.write_text(json.dumps(results), encoding="utf-8")
            print(f"PASS round={round_index} case={name}; bytes verified", flush=True)


def render(results):
    lines = [
        "小规模完成等待排查：无模型、无组图、无profile；全部时间为Host时钟。",
        "每专家合成4段拷贝，共12.75MiB；A线程搬1个专家，B线程搬6个，缓冲相互独立。",
        "single=只有A；dual=两线程同时启动；delayed=B延迟约400us提交（实际间隔见下）。",
        "每轮3次预热、20次测量，正反顺序各一轮；不做IQR。CPU表示该线程消耗的CPU时间。",
        "| 场景 | 线程 | n | 提交均值us | 同步均值us | 同步中CPU均值us | 同步最大us | 总过程均值us | 两轮同步均值us |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, workers, _, _ in CASES:
        cases = [case for case in results if case["case"] == name]
        if not cases:
            continue
        for worker in range(workers):
            rows = [row for case in cases for row in case["rows"] if row["worker"] == worker]
            means = "/".join(
                f"{statistics.mean(r['sync_us'] for r in c['rows'] if r['worker'] == worker):.3f}" for c in cases
            )
            mean = lambda key, selected=rows: statistics.mean(r[key] for r in selected)
            lines.append(
                f"| {name} | {'A/1专家' if worker == 0 else 'B/6专家'} | {len(rows)} | "
                f"{mean('submit_us'):.3f} | {mean('sync_us'):.3f} | {mean('cpu_us'):.3f} | "
                f"{max(r['sync_us'] for r in rows):.3f} | {mean('total_us'):.3f} | {means} |"
            )
        if workers == 2:
            gaps, overlap = [], 0
            for case in cases:
                a = {r["index"]: r for r in case["rows"] if r["worker"] == 0}
                for b in (r for r in case["rows"] if r["worker"] == 1):
                    p = a[b["index"]]
                    gaps.append((b["start_ns"] - p["start_ns"]) / 1000)
                    overlap += p["sync_start_ns"] <= b["start_ns"] < p["end_ns"]
            lines.append(
                f"PAIR {name}: B相对A提交起点均值={statistics.mean(gaps):.3f}us; B提交时A仍在同步={overlap}/{len(gaps)}"
            )
    lines.append("只验证小规模搬运的完成等待；无设备时间线，不能测精确DMA尾部；未复现不排除模型/组图条件下的问题。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=3)
    parser.add_argument("--child-library", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("Run in the Linux container after source env.sh")
    if args.child_library:
        try:
            child(args.child_library, args.result)
        except BaseException as exc:
            print(f"PROBE_FAILED {type(exc).__name__}: {exc}", flush=True)
            os._exit(1)  # Never release buffers possibly still used by a failed ACL call.
        return 0
    from run_native_serial_baseline import next_output

    output = next_output(ROOT, "native_completion_probe")
    result_path = output / "samples.json"
    print(f"RESULTS={output}; physical_npu={args.npu}; child timeout=120s; model not loaded", flush=True)
    library = build_helper(ROOT)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.npu), PYTHONUNBUFFERED="1")
    with (output / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-B",
                str(Path(__file__).resolve()),
                "--child-library",
                str(library),
                "--result",
                str(result_path),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        start = time.monotonic()
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    print(f"WAIT small-copy probe: {time.monotonic() - start:.0f}s", flush=True)
                if process.poll() is None and time.monotonic() - start >= 120:
                    process.kill()
                    process.wait()
                    break
        except BaseException:
            process.kill()
            process.wait()
            raise
    results = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else []
    complete = process.returncode == 0 and len(results) == 2 * len(CASES)
    text = render(results) + ("PROBE_PASS\n" if complete else "PROBE_INCOMPLETE\n")
    if not complete:
        text += "\n".join((output / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-15:]) + "\n"
    (output / "summary.txt").write_text(text, encoding="utf-8")
    print(text + f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"PROBE_FAILED {type(error).__name__}: {error}", flush=True)
        raise SystemExit(1) from None
