# SPDX-License-Identifier: Apache-2.0
"""Compare existing tail2 Event captures on each device's own clock, without a Host clock fit."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import fmean

from analyze_callback_gaps import MAX_INTERVALS, events, fields
from analyze_native_hit_overlap import HitTimeline, stage_summary
from analyze_native_pair_process import NEXT_EVENT_TRIAL, PREP_TRIAL
from audit_native_hit_prefix import timing
from check_moe_cover_window import stage_costs, tail_index
from diagnose_native_long_bubbles import interval
from measure_native_h2d_overlap import PARTS, one_trace
from verify_memcpy_gaps import select_loading_track

COMPUTE = (
    "发布结束至首轮末笔结束",
    "首轮末笔结束至最终等待入口",
    "最终等待",
    "等待返回至第二轮首笔 GMM 开始",
    "第二轮首笔开始至末笔结束",
    "首轮末笔结束至第二轮结束",
    "发布结束至第二轮结束",
)
TRANSFER = ("发布结束至首拷贝", "按需拷贝占用", "按需拷贝间隙", "末拷贝至最终等待返回", "最终等待返回至第二轮结束")


def scan(items):
    processes, names = {}, {}
    timelines = defaultdict(lambda: HitTimeline(prefix=True))
    copies = defaultdict(list)
    markers, callbacks = [], []
    kept = 0
    for event in items:
        pid, tid = str(event.get("pid")), str(event.get("tid"))
        name = str(event.get("name", ""))
        if event.get("ph") == "M" and name in ("process_name", "thread_name"):
            data, key = (processes, pid) if name == "process_name" else (names, (pid, tid))
            value = event["args"]["name"]
            if data.setdefault(key, value) != value:
                raise ValueError("conflicting device metadata")
        elif event.get("ph") == "X":
            if name.startswith("moe_offload/loading_stream|"):
                meta = fields(event)
                if meta.get("role") == "demand":
                    markers.append(dict(pid=pid, **meta))
            elif name.startswith("moe_offload/host_callback|"):
                callbacks.append(dict(pid=pid))
            elif "MEMCPY_ASYNC" in name.upper():
                copies[pid, tid].append(interval(event))
            elif (
                name.startswith("host_sync_")
                or "gmm" in name.lower()
                or "groupedmatmul" in name.lower().replace("_", "")
            ):
                timelines[pid].observe((pid, tid), name, event)
            else:
                continue
        else:
            continue
        kept += 1
        if kept > MAX_INTERVALS:
            raise ValueError("too many retained events")
    hardware = [pid for pid, name in processes.items() if name.strip().lower() == "ascend hardware"]
    if len(hardware) != 1:
        raise ValueError(f"expected one Ascend Hardware PID, found {hardware}")
    pid = hardware[0]
    timeline = timelines[pid]
    tracks = [
        t
        for t in timeline.tasks.values()
        if any(kind == "publish" for _, _, kind in t) and any(kind == "gmm" for _, _, kind in t)
    ]
    if len(tracks) != 1:
        raise ValueError("ambiguous demand compute stream")
    counts = Counter({key: len(rows) for key, rows in copies.items() if key[0] == pid})
    try:
        key = select_loading_track(counts, names, callbacks, markers, "auto", pid=pid)
        lane = sorted(copies[key])
        if any(a >= b for a, b in lane) or any(x[1] > y[0] for x, y in zip(lane, lane[1:])):
            raise ValueError("overlapping or empty copies")
    except ValueError as exc:
        print(f"仅分析计算流，无法确认按需流。{exc}")
        lane = None
    return timeline, lane


def summarize(timeline, lane):
    windows = sorted(timeline.hit_windows())
    if any(a[3] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("ambiguous demand windows")
    print(stage_summary(timeline).strip())
    tails = tail_index(timeline.tasks)
    starts = [a for a, _ in lane] if lane else []
    compute, grouped, excluded = [], defaultdict(list), Counter()
    for win in windows:
        start, first, wait, end, second = win
        ready = timeline.prefix_waits.get((start, wait))
        if ready is None or stage_costs(win, tails) is None:
            excluded["no_prefix_or_incomplete"] += 1
            continue
        last = tails[wait, end][0][-1][1]
        done = first[-1][1]
        row = (done - start, wait - done, end - wait, second - end, last - second, last - done, last - start)
        compute.append(row)
        if lane is None:
            continue
        left, right = bisect_left(starts, start), bisect_left(starts, end)
        batch = lane[left:right]
        if (left and lane[left - 1][1] > start) or (batch and batch[-1][1] > end):
            excluded["boundary_copy"] += 1
            continue
        if not batch or len(batch) % PARTS:
            excluded["empty_or_partial"] += 1
            continue
        busy = sum(b - a for a, b in batch)
        head, finish = batch[0][0], batch[-1][1]
        grouped[len(batch)].append(row + (head - start, busy, finish - head - busy, end - finish, last - end))
    if not compute:
        raise ValueError("no complete paired two-stage windows")
    print(f"双阶段窗口={len(compute)}，非空按需拷贝窗口={sum(map(len, grouped.values()))}，排除={dict(excluded)}")
    return compute, grouped


def compare(before, after):
    left, right = before[0], after[0]
    print(f"全部完整双阶段窗口 n={len(left)}/{len(right)}，各取均值，单位 μs。")
    for name, a, b in zip(COMPUTE, zip(*left), zip(*right)):
        print(f"{name} {fmean(a):.3f} → {fmean(b):.3f} Δ{fmean(b) - fmean(a):+.3f}")
    x, y = before[1], after[1]
    weights = {k: min(len(x[k]), len(y[k])) for k in x.keys() & y.keys()}
    n = sum(weights.values())
    if not n:
        print("无可比较的按需拷贝组，仅报告同流计算。")
        return
    print(f"仅按相同按需拷贝笔数分层，权重={n}。未控制层号、专家 ID、预取及机器负载。")
    print("前五项之和与末五项之和均为发布至第二轮结束。两种分解不能相加。")
    for i, name in enumerate(COMPUTE + TRANSFER):
        a, b = (sum(w * fmean(row[i] for row in side[k]) for k, w in weights.items()) / n for side in (x, y))
        print(f"{name} {a:.3f} → {b:.3f} Δ{b - a:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    folders = [args.root / "token128" / f"parallel2_{name}" for name in (NEXT_EVENT_TRIAL, PREP_TRIAL)]
    print("仅读取既有计时和设备流。Host 标记仅用于识别流，不跨时钟相减，不修改原采集或验收状态。")
    a, b = map(timing, folders)
    if a != b or len(a) != 20 or any(s != a[0] or s[1]["completion_tokens"] != 128 for s in a):
        raise ValueError("incomplete or inconsistent timed outputs")
    results = []
    for folder in folders:
        trace = one_trace(folder / "profile")
        print("READ", trace, flush=True)
        results.append(summarize(*scan(events(trace, parse_float=Decimal))))
    compare(*results)


if __name__ == "__main__":
    main()
