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

    def inside_handshake(self):
        # Bind locally on each stream. A missing marker must never make
        # an open interval extend into the following layer.
        spans = []
        for tasks in self.tasks.values():
            start = None
            pending = []
            for a, b, kind in sorted(tasks):
                if kind == "publish":
                    start, pending = b, []
                elif kind == "wait":
                    if start is not None:
                        spans.extend((x, y) for x, y in pending if start <= x < y <= a)
                    start, pending = None, []
                elif start is not None:
                    pending.append((a, b))
        return Activity(spans)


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
    return (
        f"HIT_DEVICE {folder.name} 同流 publish 至 wait 之间的 GMM 与按需 H2D "
        f"有交集 {count}/{len(pairs)}，平均交集 {shared / len(pairs):.3f} μs/对（含零加载），"
        f"占按需 H2D {fraction}。只计可识别的设备 GMM，交集不等于净收益。"
    )
