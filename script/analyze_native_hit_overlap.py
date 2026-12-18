# SPDX-License-Identifier: Apache-2.0
"""Measure GMM/H2D overlap in actual Decode captures, on the device clock only."""

from collections import defaultdict
from decimal import Decimal

from analyze_native_parallel_gain import read_pairs
from diagnose_mte_wait_timeline import HANDSHAKE
from diagnose_native_long_bubbles import interval
from diagnose_native_synchronize import Activity
from measure_native_h2d_overlap import PARTS, read_model_rows


class HitTimeline:
    def __init__(self):
        self.tasks = defaultdict(list)

    def observe(self, track, name, event):
        handshake = HANDSHAKE.fullmatch(name)
        if handshake:
            kind = handshake[1]
        else:
            normalized = name.lower().replace("_", "")
            if "groupedmatmul" not in normalized and "gmm" not in normalized:
                return
            kind = "gmm"
        self.tasks[track].append((*interval(event), kind))

    def hit_windows(self):
        # Only consecutive publish/wait markers on the same stream can
        # enclose a hit stage. A subsequent publish also ends the search
        # for the first post-wait GMM.
        for tasks in self.tasks.values():
            start = previous = None
            pending = []
            for a, b, kind in sorted(tasks):
                if previous is not None:
                    yield (*previous, a if kind == "gmm" and a >= previous[3] else None)
                    previous = None
                if kind == "publish":
                    start, pending = b, []
                elif kind == "wait":
                    if start is not None:
                        spans = [(x, y) for x, y in pending if start <= x < y <= a]
                        if spans:
                            previous = (start, spans, a, b)
                    start, pending = None, []
                elif start is not None:
                    pending.append((a, b))
            if previous is not None:
                yield (*previous, None)

    def inside_handshake(self):
        return Activity([span for _, spans, *_ in self.hit_windows() for span in spans])


def window_metrics(timeline, demand):
    windows = list(timeline.hit_windows())
    if not windows:
        raise ValueError("no identifiable GMM inside same-stream publish/wait")
    after = []
    before = tail = shared = wait = Decimal(0)
    for start, spans, wait_start, wait_end, next_gmm in windows:
        last = max(end for _, end in spans)
        before += wait_start - start
        tail += wait_start - last
        shared += demand.duration(last, wait_start)
        wait += wait_end - wait_start
        if next_gmm is not None:
            after.append((next_gmm - wait_end, next_gmm - start))
    n = len(windows)
    return dict(
        windows=n,
        before=before / n,
        tail=tail / n,
        shared=shared / n,
        wait=wait / n,
        following=len(after),
        after=sum(x for x, _ in after) / len(after) if after else None,
        total=sum(x for _, x in after) / len(after) if after else None,
    )


def report(folder):
    pairs = read_pairs(folder, cache_only=True)["pairs"]
    if not pairs:
        raise ValueError("no paired Decode calls")
    timeline = HitTimeline()
    batches = {}
    read_model_rows(
        folder, serial=not folder.name.startswith("parallel"), by_call=batches, observe_device=timeline.observe
    )
    active = timeline.inside_handshake()
    if not active.spans:
        raise ValueError("no identifiable GMM inside same-stream publish/wait")
    demand = Activity([(a, b) for p in pairs for a, b, _ in batches.get(p["demand_call"], [])])
    metrics = window_metrics(timeline, demand)
    count = 0
    shared = total = Decimal(0)
    for pair in pairs:
        rows = batches.get(pair["demand_call"], [])
        if len(rows) != PARTS * len(pair["demand_loaded"]):
            raise ValueError("demand copy count mismatch")
        common = sum((active.duration(a, b) for a, b, _ in rows), Decimal(0))
        count += int(common > 0)
        shared += common
        total += sum((b - a for a, b, _ in rows), Decimal(0))
    fraction = f"{shared / total:.2%}" if total else "无按需搬运"
    following = (
        f"wait 结束至下一笔 GMM 开始 {metrics['after']:.3f}，publish 结束至该 GMM 开始 {metrics['total']:.3f}"
        if metrics["following"]
        else "未识别后续 GMM"
    )
    return (
        f"HIT_DEVICE {folder.name} 同流 publish 至 wait 之间的 GMM 与按需 H2D "
        f"有交集 {count}/{len(pairs)}，平均交集 {shared / len(pairs):.3f} μs/对（含零加载），"
        f"占按需 H2D {fraction}。只计可识别的设备 GMM，交集不等于净收益。\n"
        f"HIT_WINDOW {folder.name} 全部含 GMM 的同流窗口 n={metrics['windows']}，均值 μs。"
        f"publish 结束至 wait 开始 {metrics['before']:.3f}，其中最后一个 GMM 后 {metrics['tail']:.3f}"
        f"（与已配对按需 H2D 交集 {metrics['shared']:.3f}），wait 算子 {metrics['wait']:.3f}。"
        f"后续同流可识别 n={metrics['following']}，{following}。窗口含其他算子与空闲。"
    )
