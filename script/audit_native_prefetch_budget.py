# SPDX-License-Identifier: Apache-2.0
"""Screen prefetch admission and deferred eviction using existing tail2 Event/W13 profiles.

Run from the checkout with python -B script/audit_native_prefetch_budget.py bench_results/native_hit_tail2_w13_01
No accelerator access or writes. Each decision starts from the recorded cache.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median

from analyze_native_parallel_gain import MIB, load_case
from audit_native_tail_w13 import TOKENS, TRIALS
from audit_native_w13_cycle import timing_report
from check_moe_cover_window import TAIL_RESERVE, cache_counts
from diagnose_native_synchronize import Activity
from measure_native_h2d_overlap import EXPERT_BYTES, PARTS, read_model_rows

CAP = 2
TOP_LAYERS = 6
SERVICE_FACTORS = (0.95, 1.0, 1.05)


@dataclass(frozen=True)
class Visit:
    layer: int
    prefetch: int
    useful: int
    demand: int
    reloads: int
    reload_exclusive_us: float
    lead_us: float | None


def measure(pair, batches, prefetch_lane):
    counts = cache_counts([pair])
    if counts["unknown"] or counts["prefetched"] > CAP:
        raise ValueError("missing victim evidence or unexpected cap")
    pf = batches.get(pair["prefetch_call"], ())
    demand = batches.get(pair["demand_call"], ())
    for role, batch in (("prefetch", pf), ("demand", demand)):
        ids = pair[f"{role}_loaded"]
        if (
            ids != sorted(set(ids))
            or len(batch) != PARTS * len(ids)
            or pair[f"{role}_bytes"] != len(ids) * EXPERT_BYTES
        ):
            raise ValueError(f"inconsistent {role} ID, copy count or bytes")
    missing = pair["demand_loaded"]
    if pair.get("shifted") != max(0, len(missing) - TAIL_RESERVE):
        raise ValueError("not a tail2 demand plan")
    # NativeUpdate::plan sorts missing IDs before submission. W13 reorders
    # fields only within the last expert. Victim order is NOT in the trace.
    victims = set(pair["prefetch_evicted"])
    exclusive = 0
    for i, expert in enumerate(missing):
        if expert in victims:
            for a, b, _ in demand[i * PARTS : (i + 1) * PARTS]:
                exclusive += b - a - prefetch_lane.duration(a, b)
    lead = float(demand[0][0] - pf[0][0]) if pf and demand else None
    return Visit(
        pair["layer"], counts["prefetched"], counts["used"], len(missing), counts["reloads"], float(exclusive), lead
    )


def reduction_bounds(row, service):
    """One shared work-conserving link, fixed demand release, equal expert cost."""
    if row.prefetch != CAP or row.lead_us is None or row.lead_us < 0 or service <= 0:
        raise ValueError("requires two prefetch loads and a nonnegative demand offset")
    # Both dropped rank and retained victim are unknown. The possible demand
    # delta is [min(use)-max(reload), max(use)-min(reload)] for this visit.
    low = int(row.useful == CAP) - int(row.reloads > 0)
    high = int(row.useful > 0) - int(row.reloads == CAP)
    exposed = max(CAP * service, row.lead_us) - max((CAP - 1) * service, row.lead_us)
    return exposed - high * service, exposed - low * service


def screen(rows, service):
    sample = [r for r in rows if r.prefetch == CAP and r.lead_us is not None and r.lead_us >= 0]
    if not sample:
        print("无可筛查的双专家预取窗口")
        return
    print(f"预取上限 2 改 1 可评估 {len(sample)}/{len(rows)}，仅含实搬两个、按需非空且预取先启动的配对。")
    print("固定按需首拷贝相对起点 S，共享链路每专家耗时 t，完成时间近似 max(预取数×t,S)+按需数×t。")
    print("缺少预测排名和驱逐顺序，枚举可能的当次按需增减范围。正值为预计缩短，区间仅限该假设。")
    print("t μs | 全部改为预取一个的节省均值范围 μs/对 | 下界为正 | 上界为负 | 其余")
    for factor in SERVICE_FACTORS:
        t = service * factor
        bounds = [reduction_bounds(r, t) for r in sample]
        lo, hi = zip(*bounds)
        good, bad = sum(x > 0 for x in lo), sum(x < 0 for x in hi)
        print(f"{t:.2f} | {fmean(lo):+.2f}～{fmean(hi):+.2f} | {good} | {bad} | {len(sample) - good - bad}")


def report(rows, service):
    total = len(rows)
    pf = sum(r.prefetch for r in rows)
    used = sum(r.useful for r in rows)
    demand = sum(r.demand for r in rows)
    reloaded = sum(r.reloads for r in rows)
    if not total or not pf or not demand:
        raise ValueError("incomplete capture")
    print(
        f"配对 {total}，含零按需 {sum(not r.demand for r in rows)}，预取 {pf}，当次使用 {used}，当次未用 {pf - used}。"
    )
    print(
        f"按需 {demand}，其中预取驱逐后立即重载 {reloaded} ({reloaded / demand:.2%})，"
        f"涉及 {sum(r.reloads > 0 for r in rows)} 对。"
    )
    print(f"若撤销整批预取，按需增量 {used - reloaded:+d}，总搬运增量 {used - reloaded - pf:+d} 个专家。")
    print("保留预取，假设能保住所有被误驱逐的专家且不引入新缺失，以下为当次可少搬的量。")
    print("末轮仍留两个要求去掉重载后按需至少两个。独占为重载拷贝扣除同期预取，分母为全部配对。")
    for label, group in (("全部", rows), ("末轮仍留两个", [r for r in rows if r.demand - r.reloads >= TAIL_RESERVE])):
        saved = sum(r.reloads for r in group)
        print(
            f"{label} 重载 {saved}，占两批总量 {saved / (pf + demand):.2%}，"
            f"{saved * EXPERT_BYTES / MIB / total:.3f} MiB/对，"
            f"实测重载独占 {sum(r.reload_exclusive_us for r in group) / total:.3f} μs/对。"
        )
    # One deferred victim per pair. The order of the two victims is not captured.
    lower = sum(r.reloads > 0 and r.reloads == r.prefetch for r in rows)
    upper = sum(r.reloads > 0 for r in rows)
    print(f"每对只暂存一个被驱逐专家，若能直接复用，按原驱逐集合可避免 {lower}～{upper} 次重载。")
    first, second = rows[: total // 2], rows[total // 2 :]

    def by_layer(visits):
        counts = defaultdict(int)
        for row in visits:
            counts[row.layer] += row.reloads
        return counts

    train, test = by_layer(first), by_layer(second)
    selected = sorted((k for k in train if train[k]), key=lambda k: (-train[k], k))[:TOP_LAYERS]
    print(
        f"仅按前半重载次数选层，层号/前半/后半 {[(k, train[k], test[k]) for k in selected]}，"
        f"后半覆盖 {sum(test[k] for k in selected)}/{sum(test.values())} 次重载。"
    )
    screen(rows, service)


def audit(root):
    timing_report(root)
    output = None
    for trial in TRIALS:
        folder = root / f"token{TOKENS}" / f"parallel2_{trial}"
        print("READ", folder, flush=True)
        case = load_case(folder, folder, TOKENS, trial, cache_only=False)
        if output is not None and case["output"] != output:
            raise ValueError("inconsistent profile output")
        output = case["output"]
        batches = {}
        (prefetch, demand), lines = read_model_rows(folder, by_call=batches)
        print(*lines, sep="\n")
        lane = Activity([(a, b) for a, b, _ in prefetch])
        isolated = []
        for i in range(0, len(demand), PARTS):
            group = demand[i : i + PARTS]
            if not any(lane.duration(a, b) for a, b, _ in group):
                isolated.append(float(sum(b - a for a, b, _ in group)))
        if not isolated:
            raise ValueError("no isolated demand experts")
        service = median(isolated)
        print(f"本组 Decode 未与预取交叠的按需专家 {len(isolated)} 个，拷贝占用中位数 {service:.2f} μs，另看 ±5%。")
        report([measure(p, batches, lane) for p in sorted(case["pairs"], key=lambda p: p["prefetch_call"])], service)
    print("逐对固定原始起始缓存。不推演后续缓存、计算与通知变化。独占时间和模型估算均不能直接换算 Decode 收益。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiled", type=Path)
    args = parser.parse_args()
    try:
        audit(args.profiled.resolve(strict=True))
    except (KeyError, ValueError, ArithmeticError, OSError) as exc:
        raise SystemExit(f"BUDGET_UNAVAILABLE {exc}") from exc
