# SPDX-License-Identifier: Apache-2.0
"""Read a native combo_hits capture. No model, accelerator, or output files.

Place beside analyze_native_hit_overlap.py in the benchmark checkout.
This is a feasibility screen on recorded timings, not a speedup estimator.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

DEFAULT_GROUP = Path("bench_results/native_hit_overlap_06/token128/parallel2_multi_combo_hits")
PREFIXES = (1, 2, 3, 4)
EXTRA_COST_US = (0, 50, 100, 200)
GMMS_PER_STAGE = 2  # W13 and W2
TAIL_RESERVE = 2


def cache_counts(pairs):
    counts = Counter()
    for pair in pairs:
        demand = set(pair["requested"])
        loaded = set(pair["prefetch_loaded"])
        missing = set(pair["demand_loaded"])
        if not missing <= demand or loaded & missing or len(demand & loaded) != pair["supplied"]:
            raise ValueError("invalid load or hit evidence")
        counts["prefetched"] += len(loaded)
        counts["used"] += len(loaded & demand)
        counts["unused"] += len(loaded - demand)
        if pair.get("prefetch_evicted") is None:
            counts["unknown"] += 1
            continue
        victims = set(pair["prefetch_evicted"])
        if len(victims) != len(loaded) or victims & loaded or not (victims & demand) <= missing:
            raise ValueError("inconsistent victim records")
        reloaded = len(victims & missing)
        counts["reloads"] += reloaded
        counts["reload_pairs"] += int(reloaded > 0)
        counts["unused_and_reload"] += int(bool(loaded - demand) and reloaded > 0)
    return counts


def window_stats(pairs, batches, windows, parts, *, matched=None):
    """Use only one-to-one device matches. No rank inferred from sorted expert IDs."""
    matches = defaultdict(list)
    counts = Counter()
    room = defaultdict(list)
    for pair in pairs:
        rows = batches.get(pair["demand_call"], [])
        if len(rows) != parts * len(pair["demand_loaded"]):
            raise ValueError("demand copy count mismatch")
        if not rows:
            counts["zero"] += 1
            continue
        candidates = [
            i for i, (start, _, _, end, _) in enumerate(windows) if start <= rows[0][0] and rows[-1][1] <= end
        ]
        if len(candidates) != 1:
            counts["unmatched"] += 1
            continue
        matches[candidates[0]].append((pair, rows))
    for i, group in matches.items():
        if len(group) != 1:
            counts["unmatched"] += len(group)
            continue
        pair, rows = group[0]
        start, spans, wait_start, _, _ = windows[i]
        first_gmm = min(a for a, _ in spans)
        last = rows[-1][1]
        counts["matched"] += 1
        pf = batches.get(pair["prefetch_call"], [])
        if len(pf) != parts * len(pair["prefetch_loaded"]):
            raise ValueError("prefetch copy count mismatch")
        if pf and pair["old_hits"] > 0 and start < pf[-1][1] <= first_gmm:
            counts["old_hit_window"] += 1
        margins = {}
        for k in PREFIXES:
            if len(rows) <= parts * k:
                continue  # Retain at least one expert for stage two.
            ready = rows[parts * k - 1][1]
            # Shift from first GMM through wait entry as one unit. Extra
            # dispatch, readiness publication and GMM growth consume this margin.
            margins[k] = float(last - max(ready, first_gmm) - (wait_start - first_gmm))
            room[k].append(margins[k])
        if matched is not None:
            matched.append((pair, windows[i], margins))
    return counts, room


def tail_index(tasks):
    """Keep stream boundaries and stop at the next handshake. Reject ambiguous wait timestamps."""
    tails = defaultdict(list)
    for track in tasks.values():
        window = None
        for start, end, kind in sorted(track):
            if kind == "wait":
                window = []
                tails[start, end].append(window)
            elif kind == "publish":
                window = None
            elif kind == "gmm" and window is not None:
                window.append((start, end))
    return tails


def stage_costs(window, tails):
    _, first, wait_start, wait_end, next_gmm = window
    candidates = tails.get((wait_start, wait_end), [])
    if len(candidates) != 1 or len(first) != GMMS_PER_STAGE or len(candidates[0]) != GMMS_PER_STAGE:
        return None
    second = candidates[0]
    if second[0][0] != next_gmm or next_gmm < wait_end:
        return None
    for stage in (first, second):
        if any(a >= b for a, b in stage) or stage[0][1] > stage[1][0]:
            return None
    return (
        float(sum(b - a for a, b in first)),
        float(sum(b - a for a, b in second)),
        float(second[-1][1] - wait_end),
    )


def matched_costs(groups, k):
    """Compare natural variation within layer, row count and demand cardinality."""
    weight = 0
    deltas = [0.0, 0.0, 0.0]
    for (layer, rows, requested, missing), before in groups.items():
        after = groups.get((layer, rows, requested, missing - k))
        if not after:
            continue
        n = min(len(before), len(after))
        weight += n
        for i in range(len(deltas)):
            deltas[i] += n * (fmean(x[i] for x in after) - fmean(x[i] for x in before))
    return weight, [d / weight for d in deltas] if weight else None


def report_stages(matched, tasks):
    tails = tail_index(tasks)
    groups = defaultdict(list)
    by_count = defaultdict(list)
    for pair, window, _ in matched:
        costs = stage_costs(window, tails)
        if costs is None or not pair.get("demand_rows"):
            continue
        m = len(pair["demand_loaded"])
        groups[pair["layer"], pair["demand_rows"], len(pair["requested"]), m].append(costs)
        by_count[m].append(costs)
    n = sum(map(len, by_count.values()))
    print(f"SECOND_STAGE 同流 wait 前后各两笔 GMM 且有行数记录={n}/{len(matched)}，其余排除。单位 μs")
    print("按需专家数 | 对数 | 第一轮 GMM 均值 | 第二轮 GMM 均值 | 第二轮 GMM 中位数 | wait 返回至第二轮末笔结束均值")
    for m, values in sorted(by_count.items()):
        first, second, span = zip(*values)
        print(
            f"{m} | {len(values)} | {fmean(first):.2f} | {fmean(second):.2f} | {median(second):.2f} | {fmean(span):.2f}"
        )
    print("同层、同输入行数、同需求专家数，比较自然少加载 k 个的样本。组内按较小样本数加权，样本可复用。")
    print("差值为少加载组减多加载组。未控制每个专家的路由行数、专家 ID 和同时发生的其他任务，不能视为实测前移收益。")
    print("k | 共同权重 | Δ第一轮 GMM | Δ第二轮 GMM | Δwait 返回至第二轮末笔结束")
    for k in PREFIXES:
        weight, delta = matched_costs(groups, k)
        if delta is not None:
            print(f"{k} | {weight} | " + " | ".join(f"{value:+.2f}" for value in delta))
        else:
            print(f"{k} | 0 | — | — | —")
    print("保留至少两个按需专家，k=min(上限,max(按需数−2,0))。下表分母仅为实际计划前移的对数。")
    print("上限 | 前移对数 | " + " | ".join(f"增加 {x} μs 仍覆盖" for x in EXTRA_COST_US))
    for cap in PREFIXES:
        selected = []
        for pair, _, margins in matched:
            k = min(cap, len(pair["demand_loaded"]) - TAIL_RESERVE)
            if k > 0:
                selected.append(margins[k])
        if selected:
            print(
                f"{cap} | {len(selected)} | "
                + " | ".join(f"{sum(x >= cost for x in selected) / len(selected):.2%}" for cost in EXTRA_COST_US)
            )


def report(folder, *, second_stage=False):
    # Isolate the benchmark-specific trace readers from the pure analysis.
    from analyze_native_hit_overlap import PARTS, HitTimeline, read_model_rows, read_pairs
    from measure_native_h2d_overlap import EXPERT_BYTES

    if folder.name not in {"parallel2_multi_combo_hits", "prefetch2_multi_combo_hits"}:
        raise ValueError("expected the standard four-copy combo_hits variant")
    pairs = read_pairs(folder, cache_only=False)["pairs"]
    if not pairs or len({p["pid"] for p in pairs}) != 1:
        raise ValueError("expected one engine with paired expert evidence")
    for p in pairs:
        for role in ("prefetch", "demand"):
            if p[role + "_bytes"] != EXPERT_BYTES * len(p[role + "_loaded"]):
                raise ValueError("unexpected expert layout")
    c = cache_counts(pairs)
    print(f"READ_ONLY {folder} pairs={len(pairs)}", flush=True)
    print(f"预取={c['prefetched']} 当次使用={c['used']} 当次未用={c['unused']}", flush=True)
    if c["unknown"]:
        print(f"缺少驱逐信息的配对={c['unknown']}，跳过驱逐统计")
    else:
        print(
            f"驱逐后立即重载={c['reloads']} 涉及={c['reload_pairs']} 对 其中同时有未用预取={c['unused_and_reload']} 对"
        )
        print(
            f"固定每次起始缓存，若取消整批预取，当次按需加载数变化={c['used'] - c['reloads']:+d}，"
            f"两批合计变化={-c['unused'] - c['reloads']:+d}。不推演后续缓存，不代表时延。",
            flush=True,
        )
    timeline = HitTimeline()
    batches = {}
    read_model_rows(folder, serial=folder.name.startswith("prefetch"), by_call=batches, observe_device=timeline.observe)
    matched = [] if second_stage else None
    counts, room = window_stats(pairs, batches, list(timeline.hit_windows()), PARTS, matched=matched)
    n = counts["matched"]
    print(f"设备唯一配对={n} 零按需加载={counts['zero']} 无法唯一匹配={counts['unmatched']}")
    if not n:
        raise ValueError("no matched device windows")
    print(f"有旧命中且预取末笔结束在按需发布后、首个 GMM 前={counts['old_hit_window']}/{n}")
    print("余量为末笔按需结束减去前 k 个到齐后重放当前首个 GMM 至 wait 入口的预计结束时刻。")
    print("保持原拷贝时间，新增开销含分组、就绪通知和计算增长。覆盖率分母为全部唯一匹配的非空对。")
    print("k | 可保留第二轮对数 | 余量中位数 μs | " + " | ".join(f"增加 {x} μs" for x in EXTRA_COST_US))
    for k in PREFIXES:
        values = room[k]
        if values:
            shares = [f"{sum(v >= x for v in values) / n:.1%}" for x in EXTRA_COST_US]
            print(f"{k} | {len(values)} | {median(values):.1f} | " + " | ".join(shares))
    print("仅筛查前移窗口。第二轮能缩短多少、下一层等待及实际性能仍需另验。")
    if second_stage:
        report_stages(matched, timeline.tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT_GROUP)
    parser.add_argument("--second-stage", action="store_true", help="Compare GMM durations by observed miss count")
    args = parser.parse_args()
    report(args.folder.resolve(strict=True), second_stage=args.second_stage)
