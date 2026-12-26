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
FLAG = Struct("=Q")
TOTALS = Struct("=" + "Q" * len(FIELDS))


def audit_request(directory, request, reference):
    path = directory / "guard_counts.bin"
    with path.open("r+b", buffering=0) as counters:
        if counters.read() != bytes(FLAG.size + TOTALS.size):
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
        counts = dict(zip(FIELDS, TOTALS.unpack(counters.read()), strict=True))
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


def summary(name, counts, *, margin):
    validate(counts)
    n = counts["pairs"]
    actual = counts["margin_hits" if margin else "peak_hits"]
    if actual + counts["loaded"] > counts["requested"]:
        raise ValueError("prefetch hits exceed observed demand hits")
    return (
        f"{name} 独立诊断，含零加载，仅含 Guard 配对 {n}。"
        f"请求 {counts['requested']}，实际预取 {counts['prefetched']}，当次未使用 {counts['prefetched'] - actual}，"
        f"驱逐后立即重载 {counts['reloaded']}，按需加载 {counts['loaded']}，"
        f"命中率 {1 - counts['loaded'] / counts['requested']:.2%}，"
        f"两批合计 {(counts['prefetched'] + counts['loaded']) / n:.3f} 个专家/对。\n"
        f"同一初始缓存和需求下，选集改变 {counts['changed']} 对，"
        f"新排序胜/负 {counts['wins']}/{counts['losses']}，"
        f"原/新排序选中并被使用 {counts['peak_hits']}/{counts['margin_hits']}，"
        f"净增加 {counts['margin_hits'] - counts['peak_hits']:+d}。未模拟后续缓存变化。\n"
    )
