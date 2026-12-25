# SPDX-License-Identifier: Apache-2.0
"""Read tail2 Event and W13 traces even when the SQLite export did not finish."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from shutil import disk_usage
from statistics import fmean, median

from analyze_callback_gaps import events
from analyze_native_hit_overlap import (
    HitTimeline,
    adjacent_costs,
    check_next_event,
    compare_adjacent,
    prefix_summary,
    w13_windows,
)
from analyze_native_pair_process import NEXT_EVENT_TRIAL, W13_TRIAL
from analyze_native_parallel_gain import load_case, read
from audit_native_hit_prefix import timing
from audit_native_tail_prep import scan
from check_moe_cover_window import stage_costs, tail_index
from export_moe_aligned_profile import aligned_trace_path
from measure_native_h2d_overlap import PARTS, one_trace, read_model_rows

TRIALS = (NEXT_EVENT_TRIAL, W13_TRIAL)
TOKENS = 128
REQUESTS = 20
DEVICE_METRICS = (
    "发布至首拷贝",
    "按需拷贝占用",
    "按需拷贝间隙",
    "按需末笔结束至第二轮结束",
    "发布至第二轮结束",
    "第二轮首笔 GMM 起点减按需末笔结束",
    "第二轮首笔 GMM 与按需拷贝交集（含零）",
    "第二轮首笔 GMM 与按需拷贝重叠比例（%）",
)


def matched(folder, trial, *, observe_transition=None):
    trace = aligned_trace_path(one_trace(folder / "profile"))
    print("ALIGNED", trace, flush=True)
    case = load_case(folder, folder, TOKENS, trial, cache_only=False)
    pairs = case["pairs"]
    timeline = HitTimeline(prefix=True)
    batches = {}
    _, audit = read_model_rows(folder, by_call=batches, observe_device=timeline.observe)
    for line in audit:
        print(line)
    split = trial == W13_TRIAL
    if not split:
        prefix_summary(pairs, timeline, batches, tail2=True)
    groups = adjacent_costs(timeline, pairs, batches, w13=split, observe_transition=observe_transition)
    print(check_next_event(groups).strip())
    print(f"Host 配对 {len(pairs)}，可比较的相邻窗口 {sum(map(len, groups.values()))}")
    return groups


def device_windows(timeline, split):
    tracks = [track for track in timeline.tasks.values() if {"publish", "gmm"} <= {kind for _, _, kind in track}]
    if len(tracks) != 1:
        raise ValueError("expected one demand compute stream")
    if split:
        windows, barriers = w13_windows(tracks[0])
        for start, _, _, end, gate in windows:
            ready, w13, gate_end, last = barriers[start]
            yield start, ready, w13, end, gate, gate_end, last
    else:
        tails = tail_index(timeline.tasks)
        for win in sorted(timeline.hit_windows()):
            start, _, wait, end, gate = win
            ready = timeline.prefix_waits.get((start, wait))
            if ready is None or stage_costs(win, tails) is None:
                continue
            up, down = tails[wait, end][0]
            yield start, ready[1], end, end, gate, up[1], down[1]


def device_costs(timeline, lane, split):
    if not lane:
        raise ValueError("missing demand stream")
    starts = [a for a, _ in lane]
    grouped, excluded = defaultdict(list), Counter()
    previous = None
    for start, prefix_end, w13_end, end, gate, gate_end, last in device_windows(timeline, split):
        if previous is not None and previous > start:
            raise ValueError("overlapping demand windows")
        previous = last
        left, right = bisect_left(starts, start), bisect_left(starts, end)
        batch = lane[left:right]
        if (left and lane[left - 1][1] > start) or (batch and batch[-1][1] > end):
            excluded["boundary_copy"] += 1
            continue
        if not batch or len(batch) % PARTS:
            excluded["empty_or_partial"] += 1
            continue
        if len(batch) > 2 * PARTS and batch[-2 * PARTS - 1][1] > prefix_end:
            raise ValueError("prefix weight order mismatch")
        if split and batch[-3][1] > w13_end:
            raise ValueError("W13 scale finished after W13 wait")
        head, finish = batch[0][0], batch[-1][1]
        busy = sum(b - a for a, b in batch)
        overlap = sum(max(0, min(b, gate_end) - max(a, gate)) for a, b in batch)
        grouped[len(batch)].append(
            (
                head - start,
                busy,
                finish - head - busy,
                last - finish,
                last - start,
                gate - finish,
                overlap,
                100 * (overlap > 0),
            )
        )
    if not grouped:
        raise ValueError("no complete nonempty demand windows")
    print(f"设备可识别非空窗口 {sum(map(len, grouped.values()))}，排除 {dict(excluded)}")
    return grouped


def device_compare(before, after):
    weights = {k: min(len(before[k]), len(after[k])) for k in before.keys() & after.keys()}
    n = sum(weights.values())
    if not n:
        raise ValueError("no common demand copy counts")
    print(f"DEVICE_ONLY 仅按拷贝笔数分层，权重 {n}。未控制专家 ID、层号、预取和机器负载。")
    print("单位 μs，前四项之和为发布至第二轮结束，末三项单独观察。")
    for i, name in enumerate(DEVICE_METRICS):
        a, b = (sum(w * fmean(r[i] for r in side[k]) for k, w in weights.items()) / n for side in (before, after))
        print(f"{name} {a:.3f} → {b:.3f} Δ{b - a:+.3f}")


def audit(root):
    folders = [root / f"token{TOKENS}" / f"parallel2_{mode}" for mode in TRIALS]
    print("只读计时和已有 JSON，不启动 NPU、导出数据库或修改验收状态。")
    for path in (root, Path("/tmp")):
        if path.is_dir():
            print(f"当前可用空间 {path} {disk_usage(path).free / 2**30:.2f} GiB")
    before, after = map(timing, folders)
    if (
        before != after
        or len(before) != REQUESTS
        or any(s != before[0] or s[1]["completion_tokens"] != TOKENS for s in before)
    ):
        raise ValueError("incomplete or inconsistent timed results")
    for folder, trial in zip(folders, TRIALS):
        result = read(folder / "native/timing_result.json")
        if result.get("parallel_trial") != trial or result.get("output_match") is False:
            raise ValueError("trial or output mismatch")
        values = [r["decode_us"] / 1000 for r in result["stream_samples"]]
        print(f"{trial} Decode 中位数 {median(values):.3f} ms，最慢两次 {sorted(values)[-2:]}")
    try:
        groups = [matched(folder, trial) for folder, trial in zip(folders, TRIALS)]
        print(compare_adjacent(*groups, w13=True))
        return
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        print(f"MATCHED_UNAVAILABLE {exc}")
    print("降级诊断仅检查同一设备时钟上的可见交集，无法核对完整 Host 协议和跨层 Event。")
    results = []
    for folder, trial in zip(folders, TRIALS):
        trace = one_trace(folder / "profile")
        print("DEVICE_TRACE", trace, flush=True)
        timeline, lane = scan(events(trace, parse_float=Decimal))
        results.append(device_costs(timeline, lane, trial == W13_TRIAL))
    device_compare(*results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    try:
        audit(parser.parse_args().root.resolve(strict=True))
    except (OSError, KeyError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"AUDIT_UNAVAILABLE {error}") from error
