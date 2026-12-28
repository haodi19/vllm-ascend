# SPDX-License-Identifier: Apache-2.0
"""One extra model request. Both rankings see the same misses and actual demand per pair."""

from struct import Struct

FIELDS = (
    "pairs",
    "requested",
    "prefetched",
    "loaded",
    "reloaded",
    "changed",
    "peak_hits",
    "margin_hits",
    "wins",
    "losses",
)
DYNAMIC_FIELDS = ("eligible", "reduced", "skipped_needed")
DYNAMIC = Struct("=" + "Q" * len(DYNAMIC_FIELDS))
FLAG = Struct("=Q")
TOTALS = Struct("=" + "Q" * len(FIELDS))
MARGIN_BANDS = ("[0,0.05)", "[0.05,0.10)", "[0.10,0.20)", "[0.20,0.40)", "[0.40,+∞)")
BUDGET = Struct("=" + "Q" * (len(MARGIN_BANDS) * 2 * 4))


def audit_request(directory, request, reference):
    path = directory / "guard_counts.bin"
    with path.open("r+b", buffering=0) as counters:
        size = path.stat().st_size
        base = FLAG.size + TOTALS.size
        if size not in (base, base + BUDGET.size, base + DYNAMIC.size) or counters.read() != bytes(size):
            raise ValueError("expected fresh, inactive ranking counters")
        counters.seek(0)
        counters.write(FLAG.pack(1))
        try:
            row = request()
        finally:
            counters.seek(0)
            counters.write(FLAG.pack(0))
        if (row["digest"], row["usage"]) != reference:
            raise ValueError("ranking audit output or usage differs from timed requests")
        counts = dict(zip(FIELDS, TOTALS.unpack(counters.read(TOTALS.size)), strict=True))
        if size == base + DYNAMIC.size:
            counts.update(zip(DYNAMIC_FIELDS, DYNAMIC.unpack(counters.read()), strict=True))
        elif size == base + BUDGET.size:
            counts["budget"] = list(BUDGET.unpack(counters.read()))
            budget_summary(counts)
    validate(counts)
    return counts


def validate(counts):
    if any(type(counts[key]) is not int or counts[key] < 0 for key in FIELDS) or not (
        counts["pairs"]
        and counts["requested"]
        and counts["wins"] + counts["losses"] <= counts["changed"] <= counts["pairs"]
        and counts["reloaded"] <= counts["loaded"] <= counts["requested"]
        and max(counts["peak_hits"], counts["margin_hits"]) <= counts["prefetched"] <= 2 * counts["pairs"]
        and -2 * counts["losses"] <= counts["margin_hits"] - counts["peak_hits"] <= 2 * counts["wins"]
    ):
        raise ValueError("missing or inconsistent guard ranking evidence")
    if any(key in counts for key in DYNAMIC_FIELDS):
        if not all(type(counts.get(key)) is int for key in DYNAMIC_FIELDS) or "budget" in counts:
            raise ValueError("invalid dynamic prefetch counters")
        eligible, reduced, needed = (counts[key] for key in DYNAMIC_FIELDS)
        singles = counts["prefetched"] - (2 * eligible - reduced)
        if not (
            0 <= needed <= reduced <= eligible <= counts["pairs"]
            and 0 <= singles <= counts["pairs"] - eligible
            and needed <= counts["loaded"]
        ):
            raise ValueError("inconsistent dynamic prefetch counts")


def summary(name, counts, *, margin):
    validate(counts)
    n = counts["pairs"]
    actual = counts["margin_hits" if margin else "peak_hits"]
    if actual + counts["loaded"] > counts["requested"]:
        raise ValueError("prefetch hits exceed observed demand hits")
    observed = (
        f"{name} 独立诊断，含零加载，仅含 Guard 配对 {n}。"
        f"请求 {counts['requested']}，实际预取 {counts['prefetched']}，当次未使用 {counts['prefetched'] - actual}，"
        f"驱逐后立即重载 {counts['reloaded']}，按需加载 {counts['loaded']}，"
        f"命中率 {1 - counts['loaded'] / counts['requested']:.2%}，"
        f"两批合计 {(counts['prefetched'] + counts['loaded']) / n:.3f} 个专家/对。\n"
    )
    if "eligible" in counts:
        return (
            observed + f"可预取两名 {counts['eligible']} 对，实际减到一名 {counts['reduced']} 对，"
            f"跳过的专家中当次仍需加载 {counts['skipped_needed']} 个。\n"
        )
    return observed + (
        f"同一初始缓存和需求下，选集改变 {counts['changed']} 对，"
        f"新排序胜/负 {counts['wins']}/{counts['losses']}，"
        f"原/新排序选中并被使用 {counts['peak_hits']}/{counts['margin_hits']}，"
        f"净增加 {counts['margin_hits'] - counts['peak_hits']:+d}。未模拟后续缓存变化。\n"
    )


def second_slot_estimate(counts):
    """Predict the gated trial from the fixed trial's low-margin histogram only."""
    budget_summary(counts)
    # The last margin band starts at the live threshold. Both frequency bins
    # contribute, with four demand outcomes per bin.
    low = counts["budget"][: (len(MARGIN_BANDS) - 1) * 2 * 4]
    reduced = sum(low)
    demand = sum(low[1::4]) - sum(low[2::4])
    return (
        f"固定组逐对保持起始缓存，分差低于 0.40 共 {reduced} 对。预计预取 {-reduced:+d}，"
        f"按需 {demand:+d}，两批合计 {demand - reduced:+d} 个专家。未推演后续缓存变化。\n"
    )


def budget_summary(counts):
    """Hold the cache fixed at each entry. Only the actual cap-2 policy runs."""
    validate(counts)
    cells = counts["budget"]
    if len(cells) != BUDGET.size // FLAG.size or any(type(v) is not int or v < 0 for v in cells):
        raise ValueError("invalid budget histogram")
    pairs = sum(cells)
    singles = counts["prefetched"] - 2 * pairs
    hits = sum(cells[1::4]) + sum(cells[3::4])
    reloads = sum(cells[2::4]) + sum(cells[3::4])
    if (
        singles < 0
        or singles + pairs > counts["pairs"]
        or not 0 <= counts["margin_hits"] - hits <= pairs + singles
        or not 0 <= counts["reloaded"] - reloads <= pairs + singles
    ):
        raise ValueError("budget histogram disagrees with actual loads")
    rows = [
        "固定每对起始缓存，假设预取上限由 2 降至 1。仅统计实搬两个的配对。",
        "第二候选是缩减预算后不再预取的专家。频次取额外被驱逐专家在预取前的 LRC 计数。",
        "分差 | 频次 | 对数 | 两者未用 | 仅用第二候选 | 仅用被驱逐者 | 两者都用 | Δ按需 | Δ两批合计",
    ]

    def append(label, frequency, values):
        neither, candidate, victim, both = values
        n = sum(values)
        delta = candidate - victim
        if n:
            rows.append(
                f"{label} | {frequency} | {n} | {neither} | {candidate} | {victim} | {both} | "
                f"{delta:+d} | {delta - n:+d}"
            )

    append("全部", "全部", [sum(cells[i::4]) for i in range(4)])
    for band, label in enumerate(MARGIN_BANDS):
        for index, freq in enumerate(("0", ">0")):
            start = (band * 2 + index) * 4
            append(label, freq, cells[start : start + 4])
    rows.append("差值为少预取一个后减原方案，单位为专家次数。未推演后续缓存、计算掩盖或实际时延。")
    return "\n".join(rows) + "\n"
