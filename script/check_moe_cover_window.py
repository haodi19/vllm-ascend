# SPDX-License-Identifier: Apache-2.0
"""Read a native combo_hits capture. No model, accelerator, or output files.

Place beside analyze_native_hit_overlap.py in the benchmark checkout.
This is a feasibility screen on recorded timings, not a speedup estimator.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

DEFAULT_GROUP = Path("bench_results/native_hit_overlap_06/token128/parallel2_multi_combo_hits")
PREFIXES = (1, 2, 3, 4)
EXTRA_COST_US = (0, 50, 100, 200)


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


def window_stats(pairs, batches, windows, parts):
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
        for k in PREFIXES:
            if len(rows) <= parts * k:
                continue  # Retain at least one expert for stage two.
            ready = rows[parts * k - 1][1]
            # Shift from first GMM through wait entry as one unit. Extra
            # dispatch, readiness publication and GMM growth consume this margin.
            room[k].append(float(last - max(ready, first_gmm) - (wait_start - first_gmm)))
    return counts, room


def report(folder):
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
    counts, room = window_stats(pairs, batches, list(timeline.hit_windows()), PARTS)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT_GROUP)
    report(parser.parse_args().folder.resolve(strict=True))
