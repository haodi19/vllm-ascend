# SPDX-License-Identifier: Apache-2.0
"""Inspect standard native H2D overlap and measure sustained two-stream throughput on one NPU."""

import argparse
import ctypes
import os
import subprocess
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import events, fields
from analyze_native_dma_overlap import calibration
from diagnose_native_long_bubbles import interval
from diagnose_native_synchronize import Activity
from export_moe_aligned_profile import aligned_trace_path
from inspect_moe_transfer_bandwidth import DIRECTION_KEYS, EXPLICIT_BYTE_KEYS, direction, normalized, positive_integer
from probe_native_h2d import (
    BATCH,
    COMPONENT_BYTES,
    COUNT,
    EXPERT_BYTES,
    SYNC_TIMEOUT_MS,
    LegacyPool,
    build_lanes,
    check,
)
from run_native_serial_baseline import next_output
from verify_memcpy_gaps import read_offload_header, select_loading_track

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("prefetch", "demand")
SPLIT = (2, 6)
PARTS = len(COMPONENT_BYTES)
ROUNDS = 6
BLOCKS = 32
TIMEOUT = 300
# 3 prefetch batches per demand batch keep the offered byte volumes equal.
REPEATS = (SPLIT[1] // SPLIT[0], 1)
TASKS = BLOCKS * SPLIT[1] * PARTS


def rate(size, us):
    if us <= 0:
        raise ValueError("empty device interval")
    return float(size / us) / 1000


def one_trace(folder):
    paths = list(folder.rglob("trace_view.json"))
    if len(paths) != 1:
        raise ValueError(f"{folder} expected one trace, found {len(paths)}")
    return paths[0]


def decode_windows(records, callbacks, limits):
    """Only native callbacks provide expert bytes. Prefill uses the same load stream."""
    windows = {role: [] for role in ROLES}
    seen = set()
    for callback in callbacks:
        call = callback["call"]
        kind = callback["kind"]
        role = {"reactive": "demand", "prefetch": "prefetch"}[kind]
        parts = records.get(call, {})
        required = {"load_submit", "synchronize", "expert_load_evidence"}
        if call in seen or set(parts) != required:
            raise ValueError(f"incomplete or duplicate Host call={call}, stages={sorted(parts)}")
        seen.add(call)
        for _, _, meta, tid in parts.values():
            if (meta["kind"], int(meta["layer"]), tid) != (kind, callback["layer"], callback["tid"]):
                raise ValueError(f"Host identity mismatch at call={call}")
        start, submitted = parts["load_submit"][:2]
        sync, end = parts["synchronize"][:2]
        if not limits[0] <= start <= submitted <= sync <= end <= limits[1]:
            raise ValueError(f"invalid or uncalibrated copy window at call={call}")
        data = parts["expert_load_evidence"][2]
        count = len([eid for eid in data["loaded"].split(",") if eid])
        if int(data["bytes"]) != EXPERT_BYTES * count:
            raise ValueError(f"unexpected expert size at call={call}")
        if count:
            windows[role].append((start, end, count * PARTS, call))
    if seen != set(records):
        raise ValueError("unpaired native evidence")
    return windows


def select_decode_rows(rows, windows, margin, role, *, by_call=None):
    """Require the same ordered assignment in both directions, including clock uncertainty."""
    starts = [a for a, _, _ in rows]
    ends = [b for _, b, _ in rows]
    candidates = []
    expected = sum(w[2] for w in windows)
    if not expected:
        raise ValueError(f"{role} has no nonempty decode loads")
    envelope_start = min(w[0] for w in windows) - margin
    envelope_end = max(w[1] for w in windows) + margin
    outer = bisect_right(ends, envelope_end) - bisect_left(starts, envelope_start)
    cursor = 0
    previous_end = None
    for start, end, n, call in sorted(windows):
        if previous_end is not None and start < previous_end:
            raise ValueError(f"{role} overlapping Host transfers at call={call}")
        previous_end = end
        left = bisect_left(starts, start - margin)
        right = bisect_right(ends, end + margin)
        first = max(cursor, left)
        if first + n > right:
            raise ValueError(
                f"{role} copies disagree at call={call}, need={n}, candidates={max(0, right - first)}, "
                f"full_lane={len(rows)}, expected_decode={expected}, envelope_count={outer}, margin_us={margin}, "
                f"start_offset={starts[first] - start if first < len(rows) else None}, "
                f"end_overrun={ends[first + n - 1] - end if first + n <= len(rows) else None}"
            )
        candidates.append((first, right, n, call))
        cursor = first + n
    cursor = len(rows)
    for first, right, n, call in reversed(candidates):
        last = min(cursor, right) - n
        if first != last:
            raise ValueError(f"{role} ambiguous at call={call}, earliest={first}, latest={last}, expected={n}")
        cursor = last
    if by_call is not None:
        for first, _, n, call in candidates:
            if call in by_call:
                raise ValueError(f"duplicate device batch for call={call}")
            by_call[call] = rows[first : first + n]
    selected = [row for first, _, n, _ in candidates for row in rows[first : first + n]]
    before = candidates[0][0]
    after = len(rows) - candidates[-1][0] - candidates[-1][2]
    between = len(rows) - expected - before - after
    info = (
        f"{role} 全流={len(rows)}，Decode匹配={len(selected)}/{expected}，"
        f"排除首批之前={before}、批次之间={between}、末批之后={after}"
    )
    return selected, info


def copies(
    trace, keys, *, callbacks=None, audit=None, by_call=None, observe_device=None, evidence=None, host_marks=None
):
    tasks = defaultdict(list)
    records = defaultdict(dict)
    if callbacks is not None:
        limits, margin, pids = calibration(trace)
        if {k[0] for k in keys} != pids or not callbacks:
            raise ValueError("device or callback mismatch")
        pid = callbacks[0]["pid"]
    if host_marks is not None and callbacks is None:
        raise ValueError("Host timing requires calibrated model callbacks")
    for e in events(trace, parse_float=Decimal):
        if e.get("ph") != "X":
            continue
        name = str(e.get("name", ""))
        key = (str(e.get("pid")), str(e.get("tid")))
        if host_marks is not None and key[0] == pid and name.startswith("moe_offload/host_callback|"):
            call = int(fields(e)["call"])
            if call in host_marks:
                raise ValueError(f"duplicate Host callback {call}")
            host_marks[call] = interval(e)
        if (
            callbacks is not None
            and key[0] == pid
            and name.startswith(
                ("moe_offload/expert_load_evidence|", "moe_offload/load_submit|", "moe_offload/synchronize|")
            )
        ):
            data = fields(e)
            call = int(data["call"])
            stage = name.split("|", 1)[0].split("/")[-1]
            if stage in records[call]:
                raise ValueError(f"duplicate {stage} for call={call}")
            records[call][stage] = (*interval(e), data, key[1])
        if callbacks is not None and observe_device is not None and key[0] in pids:
            observe_device(key, name, e)
        if key not in keys or "MEMCPY" not in name.upper():
            continue
        if "MEMCPY_ASYNC" not in name.upper():
            raise ValueError(f"unexpected copy on loading stream {name}")
        args = {normalized(k): v for k, v in (e.get("args") or {}).items()}
        sizes = {positive_integer(v) for k, v in args.items() if k in EXPLICIT_BYTE_KEYS} - {None}
        kinds = {direction(v) for k, v in args.items() if k in DIRECTION_KEYS} - {None}
        if kinds - {"H2D", "H2D_EX"} or len(sizes) > 1:
            raise ValueError("non-H2D or ambiguous copy")
        tasks[keys[key]].append((*interval(e), next(iter(sizes), None)))
    if callbacks is not None:
        windows = decode_windows(records, callbacks, limits)
        if host_marks is not None:
            if host_marks.keys() != records.keys():
                raise ValueError("incomplete Host planning intervals")
            for call, stages in records.items():
                start, end = host_marks[call]
                submit = stages["load_submit"][0]
                if not start <= submit <= end:
                    raise ValueError(f"submission outside callback {call}")
                host_marks[call] = start, submit
        if evidence is not None:
            evidence.update({call: stages["expert_load_evidence"][2] for call, stages in records.items()})
    roles = ROLES
    if callbacks is not None and set(keys.values()) == {"serial"}:
        roles = ("serial",)
        windows["serial"] = sorted(windows["prefetch"] + windows["demand"])
    result = []
    for role in roles:
        rows = sorted(tasks[role])
        if not rows or any(b <= a for a, b, _ in rows) or any(x[1] > y[0] for x, y in zip(rows, rows[1:])):
            raise ValueError(f"{role} missing or overlapping same-stream tasks")
        if callbacks is not None:
            rows, info = select_decode_rows(rows, windows[role], margin, role, by_call=by_call)
            if audit is not None:
                audit.append(info)
        result.append(rows)
    return result


def bounds(rows, peer):
    """Each expert's four adjacent ACL transfers have a known total, even if JSON omits sizes."""
    active = common = Decimal(0)
    exclusive_bytes = exclusive_us = lower = upper = 0
    if len(rows) % PARTS:
        raise ValueError("incomplete expert")
    for i in range(0, len(rows), PARTS):
        group = rows[i : i + PARTS]
        durations = [b - a for a, b, _ in group]
        overlaps = [peer.duration(a, b) for a, b, _ in group]
        active += sum(durations)
        common += sum(overlaps)
        if not any(overlaps):
            exclusive_bytes += EXPERT_BYTES
            exclusive_us += sum(durations)
        # Unknown individual sizes: only whole-expert evidence is safe.
        sizes = [v for _, _, v in group]
        if None in sizes:
            lower += EXPERT_BYTES if overlaps == durations else 0
            upper += EXPERT_BYTES if any(overlaps) else 0
        else:
            if sum(sizes) != EXPERT_BYTES:
                raise ValueError("device and Host bytes differ")
            lower += sum(v for v, x, d in zip(sizes, overlaps, durations) if x == d)
            upper += sum(v for v, x in zip(sizes, overlaps) if x > 0)
    return active, common, exclusive_bytes, exclusive_us, lower, upper


def read_model_rows(folder, *, serial=False, by_call=None, observe_device=None, evidence=None, host_marks=None):
    trace = aligned_trace_path(one_trace(folder / "profile"))
    markers = []
    counts, names, callbacks, _ = read_offload_header(trace, loading_streams=markers)
    roles = ("serial",) if serial else ROLES
    keys = {}
    for role in roles:
        selected = markers if serial else [m for m in markers if m.get("role") == role]
        keys[select_loading_track(counts, names, callbacks, selected, "auto")] = role
    if len(keys) != len(roles) or len({k[0] for k in keys}) != 1:
        raise ValueError(f"expected {len(roles)} distinct loading stream(s) on one NPU")
    audit = []
    rows = copies(
        trace,
        keys,
        callbacks=callbacks,
        audit=audit,
        by_call=by_call,
        observe_device=observe_device,
        evidence=evidence,
        host_marks=host_marks,
    )
    return rows, audit


def model_lines(folder):
    rows, audit = read_model_rows(folder)
    activities = [Activity([(a, b) for a, b, _ in lane]) for lane in rows]
    stats = [bounds(lane, activities[1 - i]) for i, lane in enumerate(rows)]
    common = stats[0][1]
    union = sum(s[0] for s in stats) - common
    if common != stats[1][1]:
        raise ValueError("invalid intersection")
    lines = [
        f"{folder.name} Decode 加载流（含首尾未配对）交集 {common:.2f} μs / 并集 {union:.2f} μs = {common / union:.2%}"
    ]
    lines.extend(audit)
    for role, (busy, _, size, us, low, high) in zip(ROLES, stats):
        solo = f"{rate(size, us):.3f}" if us else "—"
        overlap = f"{rate(low, common):.3f}～{rate(high, common):.3f}" if common else "—"
        lines.append(
            f"{role} 完全独占专家 {size // EXPERT_BYTES} 个，独占 {solo} GB/s，重叠占本流 {common / busy:.2%}，"
            f"重叠带宽界 {overlap} GB/s"
        )
    if common:
        low, high = [rate(sum(s[k] for s in stats), common) for k in (4, 5)]
        touched = sum(len(lane) // PARTS * EXPERT_BYTES - stat[2] for lane, stat in zip(rows, stats))
        touched_time = union - sum(stat[3] for stat in stats)
        lines.append(f"发生重叠的专家整段合计 {rate(touched, touched_time):.3f} GB/s（含独占首尾）。")
        lines.append(f"仅交集内合计带宽界 {low:.3f}～{high:.3f} GB/s。上界将跨界任务字节全部计入，不能当作实测值。")
    return lines


def capture(folder):
    import _vllm_ascend_lrc as native
    import torch
    import torch_npu

    torch.npu.set_device(0)
    owners = [torch.npu.Stream(), torch.npu.Stream()]
    streams = [int(s.npu_stream) for s in owners]
    if not all(streams) or streams[0] == streams[1]:
        raise RuntimeError("need two loading streams")
    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtSynchronizeStreamWithTimeout.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    pool = LegacyPool(lib)
    parts = [[pool.allocate(n) for n in COMPONENT_BYTES] for _ in range(COUNT)]
    expected = bytearray()
    for i, row in enumerate(parts):
        for j, (ptr, size) in enumerate(zip(row, COMPONENT_BYTES)):
            value = 1 + i * PARTS + j
            ctypes.memset(ptr, value, size)
            expected.extend(bytes([value]) * size)
    target = torch.zeros(BATCH, dtype=torch.uint8, device="npu")
    lanes = build_lanes(native, streams, parts, target.data_ptr(), SPLIT, False)
    torch.npu.synchronize()

    def block(order):
        for _ in range(BLOCKS):
            for index in order:
                for _ in range(REPEATS[index]):
                    lanes[index].enqueue_all()
        for index in order:
            check(lib.aclrtSynchronizeStreamWithTimeout(streams[index], SYNC_TIMEOUT_MS), "sync")

    block((0, 1))
    target.zero_()
    torch.npu.synchronize()
    prof = torch_npu.profiler.profile(
        schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(folder)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1
        ),
    )
    prof.start()
    prof.step()
    # An extra known prefix gives the two lanes distinct validated task counts.
    lanes[0].enqueue_all()
    check(lib.aclrtSynchronizeStreamWithTimeout(streams[0], SYNC_TIMEOUT_MS), "prefix")
    for i in range(ROUNDS):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        block((order[0],))
        block((order[1],))
        block(order)
    prof.step()
    prof.stop()
    if target.cpu().numpy().tobytes() != expected:
        raise RuntimeError("copy verification failed")
    pool.close()
    print("H2D_CHECK_PASS", torch.npu.get_device_name(0), flush=True)


def window_bytes(rows, start, end):
    low = high = 0
    for j, (a, b, reported) in enumerate(rows):
        size = COMPONENT_BYTES[j % PARTS]
        if reported not in (None, size):
            raise ValueError("unexpected device payload size")
        if a >= start and b <= end:
            low += size
        if a < end and b > start:
            high += size
    return low, high


def sustained(rows):
    solo = [Decimal(0), Decimal(0)]
    lower = [0, 0]
    upper = [0, 0]
    common = intersection = Decimal(0)
    end_previous = 0
    total = ROUNDS * TASKS * 2
    if any(len(r) != total for r in rows):
        raise ValueError("incomplete probe timeline")
    for i in range(ROUNDS):
        offset = i * 2 * TASKS
        both = []
        alone = []
        for idx, lane in enumerate(rows):
            one = lane[offset : offset + TASKS]
            alone.append((one[0][0], one[-1][1]))
            solo[idx] += one[-1][1] - one[0][0]
            both.append(lane[offset + TASKS : offset + 2 * TASKS])
        first = i % 2
        if i and end_previous > alone[first][0]:
            raise ValueError("overlapping test rounds")
        end_previous = max(lane[-1][1] for lane in both)
        if alone[first][1] > alone[1 - first][0] or max(b for _, b in alone) > min(lane[0][0] for lane in both):
            raise ValueError("unexpected solo/dual ordering")
        start = max(lane[0][0] for lane in both)
        end = min(lane[-1][1] for lane in both)
        if start >= end:
            raise ValueError("no common transfer window; cannot infer concurrent rates")
        common += end - start
        peer = Activity([(a, b) for a, b, _ in both[1]])
        intersection += sum(peer.duration(a, b) for a, b, _ in both[0])
        for idx, lane in enumerate(both):
            low, high = window_bytes(lane, start, end)
            lower[idx] += low
            upper[idx] += high
    return dict(
        solo=[rate(ROUNDS * TASKS // PARTS * EXPERT_BYTES, t) for t in solo],
        low=[rate(v, common) for v in lower],
        high=[rate(v, common) for v in upper],
        coverage=float(intersection / common),
        common_us=float(common),
    )


def probe_lines(folder):
    trace = one_trace(folder)
    counts, _, _, _ = read_offload_header(trace)
    total = ROUNDS * TASKS * 2
    prefix = SPLIT[0] * PARTS
    keys = {}
    for role, n in zip(ROLES, (total + prefix, total)):
        found = [key for key, count in counts.items() if count == n]
        if len(found) != 1:
            raise ValueError(f"{role} expected {n} tasks, found counts {list(counts.values())[:16]}")
        keys[found[0]] = role
    rows = copies(trace, keys)
    stats = sustained([rows[0][prefix:], rows[1]])
    lines = [
        f"独立专项 {ROUNDS} 轮，公共窗口 {stats['common_us'] / 1000:.2f} ms，"
        f"双流 MEMCPY 实际交集覆盖 {stats['coverage']:.2%}。"
    ]
    for i, role in enumerate(ROLES):
        lines.append(
            f"{role} 独占 {stats['solo'][i]:.3f} GB/s，公共窗口 {stats['low'][i]:.3f}～{stats['high'][i]:.3f} GB/s"
        )
    low, high = sum(stats["low"]), sum(stats["high"])
    ref = max(stats["solo"])
    lines.append(
        f"公共窗口合计 {low:.3f}～{high:.3f} GB/s，相对本轮最快独占分段搬运 {low / ref:.2%}～{high / ref:.2%}。"
    )
    lines.append("公共窗口以较晚首拷贝开始、较早末拷贝结束为界，包含内部间隙。交集覆盖低时不代表持续同时搬运。")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "bench_results/native_h2d_retest_02")
    parser.add_argument("--npu", type=int, default=3)
    parser.add_argument("--model-only", action="store_true", help="only read saved model traces; no NPU")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.npu < 0:
        parser.error("invalid NPU")
    if args.worker and args.model_only:
        parser.error("model-only cannot launch a probe")
    if args.worker:
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.npu):
            parser.error("worker physical NPU mismatch")
        capture(args.worker)
        return 0
    root = next_output(ROOT, "native_h2d_overlap")
    summary = root / "summary.txt"
    lines = [
        f"RUN={root} physical_npu={args.npu} MODEL_SOURCE={args.run}",
        "只读已有模型采集，不使用NPU。按每次提交至同步返回窗口匹配。"
        if args.model_only
        else "模型为原采集，专项为新测。",
    ]
    print(f"SUMMARY_FILE={summary}", flush=True)
    failed = False
    if not args.model_only:
        try:
            log = root / "probe.log"
            with log.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-B",
                        str(Path(__file__).resolve()),
                        "--npu",
                        str(args.npu),
                        "--worker",
                        str(root / "profile"),
                    ],
                    env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(args.npu)),
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=TIMEOUT,
                )
            if result.returncode:
                raise RuntimeError("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]))
            lines.extend(probe_lines(root / "profile"))
        except (OSError, ValueError, RuntimeError, KeyError, ArithmeticError, subprocess.TimeoutExpired) as e:
            lines.append(f"PROBE_UNAVAILABLE {e}")
            failed = True
    for name in ("parallel2_fast", "parallel2_fast_event"):
        summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Reading {name}", flush=True)
        try:
            lines.extend(model_lines(args.run / "model/token128" / name))
        except (OSError, ValueError, RuntimeError, KeyError, ArithmeticError) as e:
            failed = True
            lines.append(f"MODEL_UNAVAILABLE {name} {e}")
    text = "\n".join(lines) + "\n"
    summary.write_text(text, encoding="utf-8")
    print(text + f"SUMMARY_FILE={summary}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
