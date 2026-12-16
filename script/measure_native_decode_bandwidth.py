# SPDX-License-Identifier: Apache-2.0
"""Measure simultaneous H2D using only a saved parallel2_fast Decode trace."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from heapq import merge
from pathlib import Path

from diagnose_native_synchronize import Activity
from measure_native_h2d_overlap import COMPONENT_BYTES, PARTS, ROOT, rate, read_model_rows
from run_native_serial_baseline import next_output

KIB = 1024
COVERAGE_PERCENT = (100, 99, 95, 90)


@dataclass(frozen=True)
class Copy:
    start: Decimal
    end: Decimal
    size: int
    common: Decimal

    @property
    def duration(self):
        return self.end - self.start


def classify(rows, peer):
    # DeepSeek-V4-Flash W4A8 single card. NativeTransfers::enqueue_impl
    # issues w13, w2, w13 scale and w2 scale in registration order.
    if not rows or len(rows) % PARTS:
        raise ValueError("incomplete expert copies")
    result = []
    for i, (start, end, reported) in enumerate(rows):
        size = COMPONENT_BYTES[i % PARTS]
        if reported is not None and reported != size:
            raise ValueError(f"unexpected Decode copy size at {i}: {reported} vs {size}")
        if start >= end or (i and rows[i - 1][1] > start):
            raise ValueError("invalid same-stream timeline")
        result.append(Copy(start, end, size, peer.duration(start, end)))
    return result


def totals(tasks):
    return sum(t.size for t in tasks), sum((t.duration for t in tasks), Decimal(0))


def fmt_rate(size, duration):
    return f"{rate(size, duration):.3f}" if duration else "—"


def lane_report(label, tasks, common):
    solo = defaultdict(list)
    full = defaultdict(list)
    partial = []
    for task in tasks:
        if not task.common:
            solo[task.size].append(task)
        elif task.common == task.duration:
            full[task.size].append(task)
        else:
            partial.append(task)

    whole = [task for group in full.values() for task in group]
    size, duration = totals(whole)
    lines = [
        f"{label}整笔处于重叠区的拷贝 {len(whole)} 笔，覆盖交集 {duration / common:.2%}，"
        f"实测 {fmt_rate(size, duration)} GB/s。跨界 {len(partial)} 笔另计。",
        "大小KiB | 独占笔数 | 独占GB/s | 全程重叠笔数 | 全程重叠GB/s",
    ]
    for part in COMPONENT_BYTES:
        lines.append(
            f"{part // KIB} | {len(solo[part])} | {fmt_rate(*totals(solo[part]))} | "
            f"{len(full[part])} | {fmt_rate(*totals(full[part]))}"
        )

    # Two distinct models for the unknown bytes on each crossing. Neither
    # assigns bytes from any other copy of the same expert to this interval.
    proportional = Decimal(size)
    residual = Decimal(size)
    solo_rates = {}
    for part, group in solo.items():
        if group:
            count_bytes, time = totals(group)
            solo_rates[part] = count_bytes / time
    conflicts = 0
    for task in partial:
        proportional += task.size * task.common / task.duration
        if task.size not in solo_rates:
            residual = None
        elif residual is not None:
            remaining = task.size - solo_rates[task.size] * (task.duration - task.common)
            if remaining < 0:
                conflicts += 1
            residual += remaining
    if conflicts:
        lines.append(f"{label} 有 {conflicts} 笔扣除独占段后余量为负，舍弃该假设，不截零。")
        residual = None
    return lines, (proportional, residual)


def common_windows(lanes):
    """Maximal connected groups of overlapping copies. No crossing at either outer edge."""
    ordered = merge(*([(t.start, side, t) for t in lane if t.common] for side, lane in enumerate(lanes)))
    begin = finish = None
    overlap = Decimal(0)
    sizes = [0, 0]
    for start, side, task in ordered:
        if finish is None or start >= finish:
            if finish is not None:
                yield finish - begin, overlap, sizes
            begin = finish = start
            overlap = Decimal(0)
            sizes = [0, 0]
        finish = max(finish, task.end)
        sizes[side] += task.size
        if side == 0:
            overlap += task.common
    if finish is not None:
        yield finish - begin, overlap, sizes


def window_report(lanes, common):
    windows = list(common_windows(lanes))
    if sum(w[1] for w in windows) != common:
        raise ValueError("lost intersection time")
    lines = [
        "同一窗口实测，整笔字节数除以共同窗口时长。仅 100% 行完全没有独占段。",
        "最低并发占比 | 窗口数 | 实际并发占比 | 覆盖总交集 | 预取GB/s | 按需GB/s | 合计GB/s",
    ]
    for pct in COVERAGE_PERCENT:
        selected = [(d, t, sizes) for d, t, sizes in windows if 100 * t >= pct * d]
        if not selected:
            lines.append(f"{pct}% | 0 | — | — | — | — | —")
            continue
        span = sum(w[0] for w in selected)
        both = sum(w[1] for w in selected)
        p, d = (sum(w[2][side] for w in selected) for side in (0, 1))
        lines.append(
            f"{pct}% | {len(selected)} | {both / span:.3%} | {both / common:.2%} | "
            f"{rate(p, span):.3f} | {rate(d, span):.3f} | {rate(p + d, span):.3f}"
        )
    return lines


def report(rows):
    activities = [Activity([(a, b) for a, b, _ in lane]) for lane in rows]
    lanes = [classify(lane, activities[1 - side]) for side, lane in enumerate(rows)]
    common, check = [sum(task.common for task in lane) for lane in lanes]
    if common != check:
        raise ValueError("unequal overlap durations")
    fallback = sum(n is None for lane in rows for _, _, n in lane)
    lines = [
        f"双流 MEMCPY 交集 {common:.3f} μs。{fallback} 笔缺少显式字节，按标准模型每专家 "
        f"{[x // KIB for x in COMPONENT_BYTES]} KiB 的提交顺序恢复。"
    ]
    if not common:
        return [*lines, "没有同时搬运区间，重叠带宽无定义。"]
    lines.extend(window_report(lanes, common))
    lines.append("单流实测只取全程被对侧搬运覆盖的任务。两侧的样本时段可能不同，不能相加。")
    estimates = []
    for label, lane in zip(("预取", "按需"), lanes):
        details, values = lane_report(label, lane, common)
        lines.extend(details)
        estimates.append(values)
    lines.append("全部交集估算（GB/s），跨界拷贝缺少中途进度。两种假设均用同一交集作分母。")
    for label, (p, d) in zip(("单笔内匀速", "按同流同大小独占均速扣除非重叠段"), zip(*estimates)):
        total = p + d if p is not None and d is not None else None
        rates = ["—" if n is None else fmt_rate(n, common) for n in (p, d, total)]
        lines.append(f"{label}估算  预取 {rates[0]}  按需 {rates[1]}  合计 {rates[2]}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "bench_results/native_h2d_retest_02")
    folder = parser.parse_args().run / "model/token128/parallel2_fast"
    summary = next_output(ROOT, "native_decode_bandwidth") / "summary.txt"
    print(f"SUMMARY_FILE={summary}", flush=True)
    lines = [f"MODEL={folder}", "只读真实模型 Decode 的两条设备加载流。单位为十进制 GB/s，— 表示无可用数据。"]
    result = 0
    try:
        rows, audit = read_model_rows(folder)
        lines.extend(audit)
        lines.extend(report(rows))
    except (OSError, ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
        lines.append(f"MODEL_UNAVAILABLE {exc}")
        result = 1
    text = "\n".join(lines) + "\n"
    summary.write_text(text, encoding="utf-8")
    print(text + f"SUMMARY_FILE={summary}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
