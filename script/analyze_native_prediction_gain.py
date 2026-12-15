# SPDX-License-Identifier: Apache-2.0
"""Compare actual prefetch sets and replay a per-layer cap choice on saved Host pairs."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from analyze_native_parallel_gain import MIB, MULTI_ROWS, by_visit, case_name, load_case

TOKEN_COUNT = 128
SMALL_CAP = 2
LARGE_CAP = 3
GROUPS = (("串行", "serial", "serial_multi"), ("并行", "fast", "multi"))


def checked_pairs(folder, tokens, mode, cap):
    case = load_case(folder, folder, tokens, mode, cache_only=True)
    pairs = case["pairs"]
    limit = MULTI_ROWS if mode in ("multi", "serial_multi") else 1
    if case["excluded"].get("unpaired_prefetch"):
        raise ValueError("存在整层无法配对的预取，无法验证访问序号")
    for p in pairs:
        if not p.get("demand_rows") or p.get("prefetch_rows") != min(limit, p["demand_rows"]):
            raise ValueError("实测预测行数与配置不符")
        for field in ("prefetch_loaded", "requested", "demand_loaded", "prefetch_evicted"):
            if p.get(field) is None or len(set(p[field])) != len(p[field]):
                raise ValueError(f"{field} 缺失或重复")
        pf, demand, requested = map(set, (p["prefetch_loaded"], p["demand_loaded"], p["requested"]))
        if (
            len(pf) > cap
            or not demand <= requested
            or pf & demand
            or len(pf) != len(p["prefetch_evicted"])
            or not math.isfinite(p["span_us"])
            or p["span_us"] < 0
        ):
            raise ValueError("预取、按需或时长记录不一致")
    return case


def matched_visits(before, after):
    """Keep the original layer-local visit ordinals and both captures' time splits."""
    if before["output"] != after["output"]:
        raise ValueError("两组 profile 文本或 usage 不同")
    indices, first_halves = [], []
    for case in (before, after):
        pairs = sorted(case["pairs"], key=lambda p: int(p["prefetch_call"]))
        index = by_visit(pairs)
        indices.append(index)
        first_halves.append(set(list(index)[: len(pairs) // 2]))
    left, right = indices
    matches = []
    for key in left:
        if key not in right:
            continue
        phases = [key in first for first in first_halves]
        phase = "train" if all(phases) else "mixed" if any(phases) else "test"
        matches.append((left[key], right[key], phase))
    if not matches:
        raise ValueError("无同层同序同需求样本")
    return matches


def total_bytes(p):
    return p["prefetch_bytes"] + p["demand_bytes"]


def effect(matches):
    """Use ID sets, including misses newly created on the after side."""
    counts = Counter()
    for a, b, _ in matches:
        old, new = set(a["prefetch_loaded"]), set(b["prefetch_loaded"])
        dl, dr = set(a["demand_loaded"]), set(b["demand_loaded"])
        need = set(a["requested"])
        added = new - old
        counts.update(
            n=1,
            added=len(added),
            used=len(added & need),
            replaced=len(added & dl),
            removed=len(old - new),
            lost=len((old - new) & need),
            requests=len(need),
            saved=len(dl - dr),
            extra=len(dr - dl),
            reloaded_before=len(dl.intersection(a["prefetch_evicted"])),
            reloaded_after=len(dr.intersection(b["prefetch_evicted"])),
            bytes=total_bytes(b) - total_bytes(a),
            span=b["span_us"] - a["span_us"],
        )
        if old < new and len(added) == 1:
            counts.update(nested=1, nested_used=len(added & need), nested_replaced=len(added & dl))
    return counts


def holdout(matches):
    """Select cap3 on lower first-half mean Host span; evaluate on second-half observed rows only."""
    train, test = defaultdict(list), defaultdict(list)
    for a, b, phase in matches:
        if phase == "train":
            train[a["layer"]].append(b["span_us"] - a["span_us"])
        elif phase == "test":
            test[a["layer"]].append((a, b))
    eligible = train.keys() & test.keys()
    if not eligible:
        return None
    selected = {layer for layer in eligible if fmean(train[layer]) < 0}
    rows = [(a, b, b if layer in selected else a) for layer in eligible for a, b in test[layer]]
    confirmed = sum(fmean(b["span_us"] - a["span_us"] for a, b in test[layer]) < 0 for layer in selected)
    return dict(
        layers=len(eligible),
        selected=sorted(selected),
        confirmed=confirmed,
        n=len(rows),
        train_n=sum(len(train[layer]) for layer in eligible),
        spans=[fmean(p["span_us"] for p in col) for col in zip(*rows)],
        mib=fmean(total_bytes(c) - total_bytes(a) for a, _, c in rows) / MIB,
    )


def describe(label, before, after, compare_caps):
    matches = matched_visits(before, after)
    c = effect(matches)
    n = c["n"]
    net = c["saved"] - c["extra"]
    hit = f"{100 * net / c['requests']:+.3f}个百分点" if c["requests"] else "—"
    useful = f"{100 * c['used'] / c['added']:.2f}%" if c["added"] else "—"
    lines = [
        f"{label} 匹配 {n}（两组分别 {len(before['pairs'])}/{len(after['pairs'])}）",
        f"  新增预取 {c['added']}，当次使用 {c['used']}（{useful}），其中原需按需搬运 {c['replaced']}。"
        f"移除预取 {c['removed']}，其中当次需用 {c['lost']}。",
        f"  按需少搬 {c['saved']}，新增 {c['extra']}，净少搬 {net}（命中率 {hit}）。"
        f"预取驱逐后当次重载 {c['reloaded_before']}→{c['reloaded_after']}。"
        f"每对 H2D {c['bytes'] / n / MIB:+.3f} MiB，Host {c['span'] / n:+.3f} μs。",
    ]
    if compare_caps:
        lines.append(
            f"  完整保留并多预取一个 {c['nested']}/{n} 对，新增项当次使用 {c['nested_used']}，"
            f"其中原需按需搬运 {c['nested_replaced']}。"
        )
        h = holdout(matches)
        if h:
            small, large, mixed = h["spans"]
            lines.append(
                f"  前半 {h['train_n']} 对按层选 Host 均值更短的上限，{h['layers']} 层中选 3 的层 {h['selected']}，"
                f"后半仍占优 {h['confirmed']} 层。后半 {h['n']} 对固定2/固定3/按层 "
                f"{small:.2f}/{large:.2f}/{mixed:.2f} μs，按层较固定2 {mixed - small:+.2f} μs，"
                f"H2D {h['mib']:+.3f} MiB。"
            )
        else:
            lines.append("  无同层前后半样本，跳过分层检验。")
    return lines


def report(root, tokens):
    lines = [
        f"token{tokens} 仅读已有逐对缓存，按层、访问序号、需求行数及专家集合匹配。数量按每次访问去重后累加。",
        "新增和移除按实际预取 ID 集合求差。重载已计入按需。前后半按各自原顺序切分，跨半样本仅计入总体。",
        "分层结果拼合两次运行的观测值，未模拟缓存演化，不能当作实测 Decode 收益。",
    ]
    for label, single, multi in GROUPS:
        cases = {}
        for cap, mode in ((SMALL_CAP, single), (SMALL_CAP, multi), (LARGE_CAP, multi)):
            name = case_name(cap, mode)
            try:
                cases[cap, mode] = checked_pairs(root / f"token{tokens}" / name, tokens, mode, cap)
            except (KeyError, ValueError, TypeError, OSError) as exc:
                lines.append(f"UNAVAILABLE {name} {exc}")
        for a, b, title, compare_caps in (
            ((SMALL_CAP, single), (SMALL_CAP, multi), "上限2 单行→多行", False),
            ((SMALL_CAP, multi), (LARGE_CAP, multi), "多行 上限2→3", True),
        ):
            if a in cases and b in cases:
                try:
                    lines.extend(describe(label + title, cases[a], cases[b], compare_caps))
                except ValueError as exc:
                    lines.append(f"UNAVAILABLE {label}{title} {exc}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=TOKEN_COUNT)
    args = parser.parse_args()
    print(report(args.run_dir, args.tokens))
