# SPDX-License-Identifier: Apache-2.0
"""Dual loading-stream/Host analysis; never discard overlaps as invalid gaps."""

import collections
import json
from decimal import Decimal

from analyze_callback_gaps import MAX_INTERVALS, events, fields
from analyze_native_pair_process import callback_identity, verified_trailing_prefetch
from inspect_moe_profile import _stats
from offload_bubble_stats import activity_window_gaps
from verify_memcpy_gaps import read_offload_header, select_loading_track


def host_pairs(callbacks, *, trailing=None):
    grouped = collections.defaultdict(list)
    for row in callbacks:
        grouped[row["kind"], row["layer"]].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: row["start"])
    results = {}
    for direction, shift in (("prefetch->reactive", 0), ("reactive->prefetch", 1)):
        left_kind, right_kind = direction.split("->")
        signed, overlaps, unmatched = [], [], 0
        for (kind, layer), left in grouped.items():
            if kind != left_kind:
                continue
            if trailing and left_kind == "prefetch" and layer == trailing[2]:
                left = [row for row in left if row.get("call") != trailing[1]]
                unmatched += 1
            right = grouped.get((right_kind, layer + shift), [])
            if len(left) != len(right):
                unmatched += len(left)
                continue
            for a, b in zip(left, right):
                signed.append(float(b["start"] - a["end"]))
                overlaps.append(float(max(Decimal(0), min(a["end"], b["end"]) - max(a["start"], b["start"]))))
        results[direction] = dict(
            signed_gap=_stats(signed),
            overlap=_stats(overlaps),
            overlapping_pairs=sum(v > 0 for v in overlaps),
            unmatched=unmatched,
        )
    return results


def analyze_parallel(trace, scan, report):
    markers = []
    counts, names, callbacks, _ = read_offload_header(trace, loading_streams=markers)
    keys = {}
    for role in ("prefetch", "demand"):
        selected = [row for row in markers if row.get("role") == role]
        keys[role] = select_loading_track(counts, names, callbacks, selected, "auto")
    if keys["prefetch"] == keys["demand"]:
        raise ValueError("parallel profile did not identify two distinct loading streams")
    tasks = {role: [] for role in keys}
    host, stages = [], collections.defaultdict(list)
    execution = collections.Counter()
    host_ids, execution_ids = [], []
    # Work relative to one origin, preserving sub-microsecond JSON precision.
    origin = None
    retained = 0
    for event in events(trace, parse_float=Decimal):
        if event.get("ph") != "X":
            continue
        name = str(event.get("name", ""))
        track = str(event.get("pid")), str(event.get("tid"))
        if track not in keys.values() and not name.startswith("moe_offload/"):
            continue
        start = Decimal(str(event["ts"]))
        duration = Decimal(str(event["dur"]))
        if origin is None:
            origin = start
        start -= origin
        end = start + duration
        retained += 1
        if retained > MAX_INTERVALS:
            raise ValueError("parallel profile exceeds interval limit")
        for role, key in keys.items():
            if track == key:
                tasks[role].append(dict(start=float(start), end=float(end)))
        if name.startswith("moe_offload/"):
            metadata = fields(event)
            kind = metadata.get("kind")
            if kind not in ("prefetch", "reactive"):
                continue
            stage = name.split("|", 1)[0].split("/", 1)[1]
            stages[kind, stage].append(float(duration))
            if stage == "parallel_execution":
                if metadata.get("parallel") == "1":
                    execution_ids.append(callback_identity(*track, metadata))
                execution["pairs"] += 1
                for key in ("planned_inflight", "copied_inflight", "slot_fallback", "reused_inflight", "demand_loads"):
                    execution[key] += int(metadata[key])
            if stage == "host_callback":
                identity = callback_identity(*track, metadata)
                host_ids.append(identity)
                host.append(dict(kind=kind, layer=identity[2], call=identity[1], start=start, end=end))
    expected_pairs = sum(row["kind"] == "prefetch" for row in host)
    demands = [row for row in host_ids if row[3] == "reactive" and row[5]]
    if any(row[5] for row in host_ids) or execution_ids:
        if collections.Counter(demands) != collections.Counter(execution_ids) or len(demands) != execution["pairs"]:
            raise ValueError("parallel execution markers differ from parallel demand identities")
    trailing = verified_trailing_prefetch(host_ids, execution_ids)
    if not execution["pairs"] or execution["pairs"] + int(trailing is not None) != expected_pairs:
        raise ValueError(
            f"parallel execution evidence count differs from prefetch callbacks: "
            f"execution={execution['pairs']} prefetch={expected_pairs} no verified trailing call"
        )
    if trailing:
        execution["excluded_tail_call"] = trailing[1]
        execution["excluded_tail_layer"] = trailing[2]
    pairs = host_pairs(host, trailing=trailing)
    timings = {f"{kind}/{stage}": _stats(values) for (kind, stage), values in stages.items()}
    # Old sequential gap/restat logic excludes negative gaps and is not a valid
    # measure of a concurrent pair. Keep signed gaps AND actual overlap instead.
    scan["host_gaps"] = []
    scan["parallel_demand"] = dict(pairs=pairs, host_timings=timings, execution=dict(execution))
    lines = []
    for role, values in [*tasks.items(), ("both_streams_union", tasks["prefetch"] + tasks["demand"])]:
        row = dict(scope=f"{role}/full_capture", **activity_window_gaps(values, lower_us=10, long_us=5000))
        lines.append("TARGET_GAPS_US " + json.dumps(row))
    for line in lines:
        report(line)
    scan["loading_track"] = dict(name=" + ".join(names[key] for key in keys.values()), loaded_batches=None)
    for line in render_parallel(scan["parallel_demand"]):
        report(line)
    return scan, "\n".join(lines)


def render_parallel(data):
    lines = [
        "并行 Host：按同层/下一层访问次序配对；有符号间隔保留负值，负值表示回调重叠，不是负时延。",
        "| 方向 | 配对n | 有符号间隔均值μs | 实际重叠n | 重叠均值μs（含0） | 无法配对n |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for direction, row in data["pairs"].items():
        lines.append(
            f"| {direction} | {row['signed_gap']['count']} | {row['signed_gap']['mean_us']} | "
            f"{row['overlapping_pairs']} | {row['overlap']['mean_us']} | {row['unmatched']} |"
        )
    lines.append("PARALLEL_EXECUTION " + json.dumps(data.get("execution", {})))
    if "excluded_tail_call" in data.get("execution", {}):
        lines.append("末次预取未采到同层按需，仅从同层配对中排除。单项耗时和全窗口空泡保留。")
    lines.append(
        "planned_inflight=预取尚在途时完成按需规划；copied_inflight=预取尚在途时按需独立搬运已完成；"
        "slot_fallback=槽位不足退回等待；reused_inflight=复用在途预取的专家总数。"
    )
    lines.extend(["Host函数与依赖等待（嵌套项不能相加）：", "| 分项 | n | 均值μs |", "| --- | --- | --- |"])
    for name, stat in sorted(data["host_timings"].items()):
        if name.split("/")[1] in (
            "host_callback",
            "update_weights",
            "load_submit",
            "synchronize",
            "prefetch_plan_wait",
            "prefetch_slot_wait",
            "prefetch_copy_gate",
            "prefetch_dependency_wait",
        ):
            lines.append(f"| {name} | {stat['count']} | {stat['mean_us']} |")
    lines.append(
        "原两种串行Host间隔重统计：不适用于此并行协议；计算早/晚分类暂不可用，不以0填充。"
        "加载流同时给出各流及两流占用区间并集的空泡；并集空泡不是整卡空闲。"
    )
    return lines
