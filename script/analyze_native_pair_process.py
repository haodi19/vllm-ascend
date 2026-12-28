# SPDX-License-Identifier: Apache-2.0
"""Pair Host spans with expert evidence, without Torch/NPU or new captures."""

import argparse
import collections
import json
import math
import statistics
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import MAX_INTERVALS, events, fields

SCHEMA = 4
FILENAME = "pair_process.json"
MARKER = "\nNATIVE_PAIR_PROCESS\n"
MULTI_ABLATIONS = ("router", "staged", "router_staged", "event")
# Fixed before the new runs using the earlier cap-2 vs cap-3 multi-row capture.
EXTRA_PREFETCH_LAYERS = (1, 2, 10, 22, 24, 30, 38, 42)
LAYER_FENCES = {"layered_full": "full", "layered_tail": "weights"}
LAYER_COMBO_TRIALS = ("serial_layered_combo_hits", "layered_combo_hits")
LAYER_HIT_TRIALS = ("serial_layered_hits", "layered_hits", *LAYER_COMBO_TRIALS)
BASE_HIT_TRIALS = ("serial_hits", "serial_merge_hits", "serial_early_hits", "serial_combo_hits")
SUM_HIT_TRIALS = ("serial_sum_combo_hits", "sum_combo_hits")
PREFIX_TRIAL = "multi_prefix4_combo_hits"
TAIL2_TRIAL = "multi_tail2_combo_hits"
ADAPTIVE_TRIAL = "multi_adaptive_combo_hits"
NEXT_TRIAL = "multi_tail2_next_combo_hits"
NEXT_EVENT_TRIAL = "multi_tail2_next_event_combo_hits"
PREP_TRIAL = "multi_tail2_next_event_prep_combo_hits"
W13_TRIAL = "multi_tail2_next_event_w13_combo_hits"
GUARD_TRIAL = "multi_tail2_next_event_guard_combo_hits"
MARGIN_TRIAL = "multi_tail2_next_event_guard_margin_combo_hits"
WIDE_GUARD_TRIAL = "multi_tail2_next_event_guard_margin_wide_combo_hits"
DYNAMIC_GUARD_TRIAL = "multi_tail2_next_event_guard_margin_dynamic_combo_hits"
MARGIN_TRIALS = (MARGIN_TRIAL, WIDE_GUARD_TRIAL, DYNAMIC_GUARD_TRIAL)
EVENT_ONLY_TRIAL = "multi_next_event_combo_hits"
WINDOW_TRIAL = "multi_window_next_event_guard_combo_hits"
TAIL2_EARLY_TRIAL = "multi_tail2_next_event_guard_early_combo_hits"
WINDOW_LATE_TRIAL = "multi_window_next_event_guard_late_combo_hits"
WINDOW_TRIALS = (WINDOW_TRIAL, WINDOW_LATE_TRIAL)
GUARD_TRIALS = (GUARD_TRIAL, *MARGIN_TRIALS, TAIL2_EARLY_TRIAL, *WINDOW_TRIALS)
NEXT_EVENT_TRIALS = (NEXT_EVENT_TRIAL, PREP_TRIAL, W13_TRIAL, EVENT_ONLY_TRIAL, *GUARD_TRIALS)
NEXT_TRIALS = (NEXT_TRIAL, *NEXT_EVENT_TRIALS)
TAIL2_TRIALS = (
    TAIL2_TRIAL,
    NEXT_TRIAL,
    NEXT_EVENT_TRIAL,
    PREP_TRIAL,
    W13_TRIAL,
    GUARD_TRIAL,
    *MARGIN_TRIALS,
    TAIL2_EARLY_TRIAL,
)
PREFIX_TRIALS = (PREFIX_TRIAL, *TAIL2_TRIALS, ADAPTIVE_TRIAL, *WINDOW_TRIALS)
MULTI_HIT_TRIALS = ("serial_multi_combo_hits", "multi_combo_hits", EVENT_ONLY_TRIAL, *PREFIX_TRIALS, *SUM_HIT_TRIALS)
HIT_TRIALS = (*BASE_HIT_TRIALS, *LAYER_HIT_TRIALS, *MULTI_HIT_TRIALS)
MERGE_TRIALS = ("serial_merge_hits", "serial_combo_hits", *LAYER_COMBO_TRIALS, *MULTI_HIT_TRIALS)
EARLY_TRIALS = ("serial_early_hits", "serial_combo_hits", *LAYER_COMBO_TRIALS, *MULTI_HIT_TRIALS)
MULTI_HIT_COMPARISONS = (
    (f"parallel2_{MARGIN_TRIAL}", f"parallel2_{DYNAMIC_GUARD_TRIAL}"),
    (f"parallel2_{MARGIN_TRIAL}", f"parallel2_{WIDE_GUARD_TRIAL}"),
    (f"parallel2_{GUARD_TRIAL}", f"parallel2_{MARGIN_TRIAL}"),
    ("parallel2_multi_combo_hits", f"parallel2_{EVENT_ONLY_TRIAL}"),
    (f"parallel2_{EVENT_ONLY_TRIAL}", f"parallel2_{NEXT_EVENT_TRIAL}"),
    (f"parallel2_{NEXT_TRIAL}", f"parallel2_{NEXT_EVENT_TRIAL}"),
    (f"parallel2_{GUARD_TRIAL}", f"parallel2_{WINDOW_TRIAL}"),
    (f"parallel2_{GUARD_TRIAL}", f"parallel2_{TAIL2_EARLY_TRIAL}"),
    (f"parallel2_{GUARD_TRIAL}", f"parallel2_{WINDOW_LATE_TRIAL}"),
    (f"parallel2_{TAIL2_EARLY_TRIAL}", f"parallel2_{WINDOW_TRIAL}"),
    (f"parallel2_{WINDOW_LATE_TRIAL}", f"parallel2_{WINDOW_TRIAL}"),
    *((f"parallel2_{TAIL2_TRIAL}", f"parallel2_{trial}") for trial in (NEXT_TRIAL, NEXT_EVENT_TRIAL)),
    (f"parallel2_{NEXT_EVENT_TRIAL}", f"parallel2_{PREP_TRIAL}"),
    (f"parallel2_{NEXT_EVENT_TRIAL}", f"parallel2_{W13_TRIAL}"),
    (f"parallel2_{NEXT_EVENT_TRIAL}", f"parallel2_{GUARD_TRIAL}"),
    (f"parallel2_{TAIL2_TRIAL}", f"parallel2_{ADAPTIVE_TRIAL}"),
    (f"parallel2_{PREFIX_TRIAL}", f"parallel2_{TAIL2_TRIAL}"),
    ("parallel2_multi_combo_hits", f"parallel2_{TAIL2_TRIAL}"),
    ("parallel2_multi_combo_hits", f"parallel2_{PREFIX_TRIAL}"),
    ("baseline_combo_hits", "prefetch1_multi_combo_hits"),
    ("prefetch2_multi", "prefetch2_multi_combo_hits"),
    ("parallel2_multi", "parallel2_multi_combo_hits"),
    ("prefetch2_multi_combo_hits", "parallel2_multi_combo_hits"),
    ("prefetch2_sum_combo_hits", "parallel2_sum_combo_hits"),
    ("prefetch2_multi_combo_hits", "prefetch2_sum_combo_hits"),
    ("parallel2_multi_combo_hits", "parallel2_sum_combo_hits"),
    ("prefetch2_multi_combo_hits", "prefetch2_layered_combo_hits"),
    ("parallel2_multi_combo_hits", "parallel2_layered_combo_hits"),
)
HIT_COMPARISONS = (
    *MULTI_HIT_COMPARISONS,
    ("baseline", "baseline_hits"),
    ("prefetch2_layered", "prefetch2_layered_hits"),
    ("parallel2_layered", "parallel2_layered_hits"),
    ("baseline_hits", "baseline_merge_hits"),
    ("baseline_hits", "baseline_early_hits"),
    ("baseline_hits", "baseline_combo_hits"),
    ("baseline_merge_hits", "baseline_combo_hits"),
    ("baseline_early_hits", "baseline_combo_hits"),
    ("prefetch2_layered_hits", "parallel2_layered_hits"),
    ("prefetch2_layered_hits", "prefetch2_layered_combo_hits"),
    ("parallel2_layered_hits", "parallel2_layered_combo_hits"),
    ("prefetch2_layered_combo_hits", "parallel2_layered_combo_hits"),
    ("baseline", "baseline_combo_hits"),
)
LAYER_TRIALS = ("serial_layered", "layered", *LAYER_FENCES, *LAYER_HIT_TRIALS)
FENCE_GROUPS = ("parallel2_layered", *(f"parallel2_{m}" for m in LAYER_FENCES))
FENCE_COMPARISONS = tuple((a, b) for i, a in enumerate(FENCE_GROUPS) for b in FENCE_GROUPS[i + 1 :])
PARALLEL_TRIALS = {
    "prefetch1_multi_combo_hits": (1, "serial_multi_combo_hits"),
    "prefetch2_multi_combo_hits": (2, "serial_multi_combo_hits"),
    "parallel2_multi_combo_hits": (2, "multi_combo_hits"),
    **{f"parallel2_{trial}": (2, trial) for trial in (*PREFIX_TRIALS, EVENT_ONLY_TRIAL)},
    "prefetch2_sum_combo_hits": (2, "serial_sum_combo_hits"),
    "parallel2_sum_combo_hits": (2, "sum_combo_hits"),
    **{mode.replace("serial_", "baseline_"): (1, mode) for mode in BASE_HIT_TRIALS},
    "prefetch2_layered_combo_hits": (2, "serial_layered_combo_hits"),
    "parallel2_layered_combo_hits": (2, "layered_combo_hits"),
    "prefetch2_layered": (2, "serial_layered"),
    "prefetch2_layered_hits": (2, "serial_layered_hits"),
    "parallel2_layered_hits": (2, "layered_hits"),
    "parallel2_layered": (2, "layered"),
    **{f"parallel2_{m}": (2, m) for m in LAYER_FENCES},
    "parallel2_fast_event": (2, "fast_event"),
    "parallel3_vote": (3, "vote"),
    **{f"parallel{cap}_{mode}": (cap, mode) for cap in (1, 2, 3) for mode in ("lean", "multi", "both")},
    **{f"prefetch{cap}_multi": (cap, "serial_multi") for cap in (1, 2, 3)},
    **{f"parallel{cap}_{mode}": (cap, mode) for cap in (2, 3) for mode in MULTI_ABLATIONS},
}
VARIANTS = (
    "baseline",
    "prefetch2",
    "prefetch3",
    "parallel1",
    "parallel1_fast",
    "parallel2",
    "parallel2_fast",
    "parallel3",
    "parallel3_fast",
    "query1",
    "query2",
    "parallel_query1",
    "parallel_query2",
    *PARALLEL_TRIALS,
)
SERIAL_PARALLEL_COMPARISONS = (
    ("baseline", "parallel1_fast"),
    ("prefetch2", "parallel2_fast"),
    ("prefetch3", "parallel3_fast"),
)
TRIAL_COMPARISONS = tuple(
    (base, trial)
    for cap in (1, 2, 3)
    for base, trial in (
        (f"parallel{cap}_fast", f"parallel{cap}_lean"),
        (f"parallel{cap}_fast", f"parallel{cap}_multi"),
        (f"parallel{cap}_fast", f"parallel{cap}_both"),
        (f"parallel{cap}_lean", f"parallel{cap}_both"),
        (f"parallel{cap}_multi", f"parallel{cap}_both"),
        ("baseline" if cap == 1 else f"prefetch{cap}", f"parallel{cap}_both"),
        ("baseline" if cap == 1 else f"prefetch{cap}", f"prefetch{cap}_multi"),
        (f"prefetch{cap}_multi", f"parallel{cap}_multi"),
        (f"parallel{cap}_multi", f"parallel{cap}_router"),
        (f"parallel{cap}_multi", f"parallel{cap}_staged"),
        (f"parallel{cap}_multi", f"parallel{cap}_event"),
        (f"parallel{cap}_router", f"parallel{cap}_router_staged"),
        (f"parallel{cap}_staged", f"parallel{cap}_router_staged"),
    )
) + (
    ("parallel2_fast", "parallel2_fast_event"),
    ("prefetch2_multi", "prefetch2_layered"),
    ("parallel2_multi", "parallel2_layered"),
    ("prefetch2_layered", "parallel2_layered"),
    *FENCE_COMPARISONS,
    *HIT_COMPARISONS,
    ("parallel2_multi", "parallel3_vote"),
    ("parallel3_multi", "parallel3_vote"),
)
STAGES = (
    "host_callback",
    "expert_load_evidence",
    "synchronize",
    "parallel_execution",
    "load_submit",
    "prefetch_plan_wait",
    "prefetch_dependency_wait",
    "prefetch_slot_wait",
    "prefetch_copy_gate",
    "completion_evidence",
)
HOST_COST_PARTS = (
    ("before_submit", "Host开始→提交开始（规划等）"),
    ("submit", "load_submit（拷贝提交）"),
    ("before_sync", "提交结束→同步开始（含采样）"),
    ("after_sync", "同步结束→Host结束（提交缓存等）"),
)
HOST_COST_HINTS = (
    ("plan_range", "规划标记范围（含规划与等待）"),
    ("dependency_range", "完成依赖标记范围（含commit）"),
    ("schedule_probe", "同步前后调度诊断采样"),
)
ACTIVITY_LABELS = (
    "同层Host未重叠",
    "两线程提交范围重叠",
    "提交与另一线程同步重叠",
    "仅两线程同步范围重叠",
    "仅其他Host阶段重叠",
)
COMPONENTS = (
    ("prefetch_sync", "预取 synchronize"),
    ("prefetch_other", "预取 Host 非 synchronize"),
    ("demand_sync", "按需 synchronize"),
    ("demand_other", "按需 Host 非 synchronize"),
    ("gap", "两段 Host 之间的正间隔"),
    ("overlap", "Host 重叠（负值计入）"),
)
# Local arithmetic tolerance on saved microsecond durations, not a clock margin.
DECOMPOSITION_TOLERANCE_US = 1e-6


def callback_identity(pid, tid, meta):
    return str(pid), int(meta["call"]), int(meta["layer"]), meta["kind"], str(tid), meta.get("parallel") == "1"


def verified_trailing_prefetch(hosts, executions):
    """Recognize only a lone final prefetch after a complete parallel prefix.

    The two workers can enter in either order. With early next-layer
    publication both callbacks must have started (prefetch joined and
    demand prefix signalled), though demand can still be running.
    """
    ordered = sorted(hosts, key=lambda row: row[1])
    if not ordered or len({row[0] for row in ordered}) != 1:
        return None
    if any(row[1] != i for i, row in enumerate(ordered, 1)):
        return None
    tail = ordered[-1]
    if tail[3] != "prefetch" or not tail[5] or not executions:
        return None
    demands = [r for r in ordered if r[3] == "reactive" and r[5]]
    if collections.Counter(demands) != collections.Counter(executions):
        return None
    index = 0
    next_layer = 0
    while index < len(ordered) - 1:
        current = ordered[index]
        if current[2] == 0:
            if current[3] != "reactive" or current[5]:
                return None
            next_layer = 1
            index += 1
            continue
        other = ordered[index + 1]
        if current[2] != next_layer or other[2] != next_layer or not (current[5] and other[5]):
            return None
        if {current[3], other[3]} != {"prefetch", "reactive"}:
            return None
        next_layer += 1
        index += 2
    return tail if index == len(ordered) - 1 and tail[2] == next_layer else None


def analyze(items):
    records = {}
    for event in items:
        name = str(event.get("name", ""))
        stage = name.split("|", 1)[0].removeprefix("moe_offload/")
        if not name.startswith("moe_offload/") or event.get("ph") != "X" or stage not in STAGES:
            continue
        meta = fields(event)
        if meta.get("kind") not in ("prefetch", "reactive"):
            continue
        key = str(event["pid"]), int(meta["call"])
        record = records.setdefault(key, {})
        if stage in record:
            raise ValueError(f"duplicate call/stage: {key}/{stage}")
        start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
        if not start.is_finite() or not duration.is_finite() or duration < 0:
            raise ValueError("invalid Host timestamp")
        record[stage] = dict(start=start, end=start + duration, meta=meta, tid=str(event.get("tid")))
        if len(records) > MAX_INTERVALS:
            raise ValueError("too many Host calls")

    def identities(stage):
        return [
            callback_identity(key[0], row[stage]["tid"], row[stage]["meta"])
            for key, row in records.items()
            if stage in row
        ]

    tail = verified_trailing_prefetch(identities("host_callback"), identities("parallel_execution"))
    groups = collections.defaultdict(list)
    pairs, excluded = [], collections.Counter()
    for key, row in records.items():
        if tail and key == tail[:2]:
            excluded["trailing_prefetch"] += 1
            continue
        if "host_callback" in row:
            meta = row["host_callback"]["meta"]
            groups[key[0], int(meta["layer"])].append((key, row))
    for (pid, layer), visits in groups.items():
        by_kind = {
            kind: sorted(
                [(key, row) for key, row in visits if row["host_callback"]["meta"]["kind"] == kind],
                key=lambda item: item[1]["host_callback"]["start"],
            )
            for kind in ("prefetch", "reactive")
        }
        prefetch, demand = by_kind["prefetch"], by_kind["reactive"]
        if len(prefetch) != len(demand):
            if prefetch:
                excluded["unpaired_prefetch"] += len(prefetch)
            if demand:
                excluded["unpaired_demand"] += len(demand)
            continue
        previous_end = None
        for (pf_key, pf), (key, row) in zip(prefetch, demand):
            p, host = pf["host_callback"], row["host_callback"]
            first = min(p["start"], host["start"])
            last = max(p["end"], host["end"])
            if previous_end is not None and first < previous_end:
                raise ValueError(f"ambiguous overlapping layer visits: {pid}/{layer}")
            previous_end = last
            if not all("expert_load_evidence" in r and "synchronize" in r for r in (pf, row)):
                excluded["missing_evidence_or_sync"] += 1
                continue
            p, d = pf["host_callback"], host
            pe, de = pf["expert_load_evidence"]["meta"], row["expert_load_evidence"]["meta"]
            if any(e["layer"] != h["meta"]["layer"] or e["kind"] != h["meta"]["kind"] for e, h in ((pe, p), (de, d))):
                raise ValueError("expert evidence metadata differs from Host call")
            ids = lambda value: {int(x) for x in value.split(",") if x}
            need, pl, dl = ids(de["requested"]), ids(pe["loaded"]), ids(de["loaded"])
            useful = need & pl
            if not dl <= need or useful & dl:
                raise ValueError("inconsistent paired expert loads")
            inflight = int(row.get("parallel_execution", {}).get("meta", {}).get("reused_inflight", 0))
            if not 0 <= inflight <= len(useful):
                raise ValueError("invalid in-flight reuse count")
            pairs.append(
                dict(
                    layer=layer,
                    pid=pid,
                    prefetch_call=pf_key[1],
                    demand_call=key[1],
                    requested=sorted(need),
                    prefetch_loaded=sorted(pl),
                    demand_loaded=sorted(dl),
                    **({"shifted": int(de["shifted"])} if "shifted" in de else {}),
                    **({"lrc_victims": sorted(ids(pe["lrc_victims"]))} if "lrc_victims" in pe else {}),
                    prefetch_evicted=sorted(ids(pe["evicted"])) if "evicted" in pe else None,
                    prefetch_rows=int(p["meta"]["rows"]) if "rows" in p["meta"] else None,
                    demand_rows=int(d["meta"]["rows"]) if "rows" in d["meta"] else None,
                    old_hits=len(need - useful - dl),
                    supplied=len(useful),
                    inflight_reused=inflight,
                    event_wait=row.get("parallel_execution", {}).get("meta", {}).get("event_wait"),
                    scale_tail=row.get("parallel_execution", {}).get("meta", {}).get("scale_tail"),
                    third=int(pe["third"]) if "third" in pe else None,
                    votes=int(pe["votes"]) if "votes" in pe else None,
                    completed_fastpath=row.get("parallel_execution", {}).get("meta", {}).get("completed_fastpath"),
                    prefetch_bytes=int(pe["bytes"]),
                    demand_bytes=int(de["bytes"]),
                    span_us=float(max(p["end"], d["end"]) - min(p["start"], d["start"])),
                    signed_gap_us=float(d["start"] - p["end"]),
                    overlap_us=float(max(Decimal(0), min(p["end"], d["end"]) - max(p["start"], d["start"]))),
                    prefetch_host_us=float(p["end"] - p["start"]),
                    demand_host_us=float(d["end"] - d["start"]),
                    prefetch_sync_us=float(pf["synchronize"]["end"] - pf["synchronize"]["start"]),
                    demand_sync_us=float(row["synchronize"]["end"] - row["synchronize"]["start"]),
                    prefetch_cost=host_cost(pf),
                    demand_cost=host_cost(row),
                )
            )
    if not pairs:
        raise ValueError("no complete pairs with expert evidence")
    pairs.sort(key=lambda p: (p["pid"], p["prefetch_call"]))
    return dict(pairs=pairs, excluded=dict(excluded))


def host_cost(record):
    """Partition nonsync Host time without counting nested copy/wait ranges twice."""
    try:
        host, submit, sync = (record[k] for k in ("host_callback", "load_submit", "synchronize"))
        for event in (submit, sync):
            if event["tid"] != host["tid"] or any(event["meta"][k] != host["meta"][k] for k in ("layer", "kind")):
                raise ValueError("Host stage thread/metadata mismatch")
        stamps = (host["start"], submit["start"], submit["end"], sync["start"], sync["end"], host["end"])
        if any(a > b for a, b in zip(stamps, stamps[1:])):
            raise ValueError("Host stage order/nesting mismatch")
        cost = dict(
            before_submit=float(submit["start"] - host["start"]),
            submit=float(submit["end"] - submit["start"]),
            before_sync=float(sync["start"] - submit["end"]),
            after_sync=float(host["end"] - sync["end"]),
        )
        parallel = host["meta"].get("parallel") == "1" or "parallel_execution" in record
        reactive = host["meta"]["kind"] == "reactive"
        gate = record.get("prefetch_copy_gate")
        if gate:
            if not (
                parallel
                and reactive
                and gate["tid"] == host["tid"]
                and host["start"] <= gate["start"] <= gate["end"] <= submit["start"]
            ):
                raise ValueError("invalid demand copy gate")
            cost["copy_gate"] = float(gate["end"] - gate["start"])
        for name, stage, lo, hi in (
            ("plan_range", "prefetch_plan_wait", host["start"], submit["start"]),
            ("dependency_range", "prefetch_dependency_wait", sync["end"], host["end"]),
        ):
            event = record.get(stage)
            cost[name] = None if parallel and reactive else 0.0
            if event and event["tid"] == host["tid"] and lo <= event["start"] <= event["end"] <= hi:
                cost[name] = float(event["end"] - event["start"])
        probe_ns = int(record.get("completion_evidence", {}).get("meta", {}).get("schedule_probe_ns", -1))
        cost["schedule_probe"] = probe_ns / 1000 if probe_ns >= 0 else None
        return cost
    except (KeyError, ValueError) as exc:
        # Missing/invalid detail does not discard an otherwise valid Host pair.
        return dict(error=str(exc))


def analyze_group(folder):
    traces = list((folder / "profile").rglob("trace_view.json"))
    if len(traces) != 1:
        raise ValueError(f"expected one trace, found {len(traces)}")
    trace = traces[0]
    stamp = dict(path=str(trace.resolve()), size=trace.stat().st_size, mtime_ns=trace.stat().st_mtime_ns)
    output = folder / "native" / FILENAME
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("schema") == SCHEMA and previous.get("source") == stamp:
            return previous
    print(f"PAIR_TRACE_SCAN {trace}: 补读Host提交/依赖标记，完成后缓存；不启动解析器/NPU。", flush=True)
    data = dict(schema=SCHEMA, source=stamp, **analyze(events(trace, parse_float=Decimal)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def work_key(pair):
    # Compare the same layer and load/hit counts, not arbitrary mean hit rates.
    return (
        pair["layer"],
        len(pair["requested"]),
        pair["old_hits"],
        pair["supplied"],
        len(pair["prefetch_loaded"]),
        len(pair["demand_loaded"]),
        pair["prefetch_bytes"],
        pair["demand_bytes"],
    )


def matched(before, after, metric=lambda pair: pair["span_us"]):
    groups = []
    for pairs in (before, after):
        buckets = collections.defaultdict(list)
        for pair in pairs:
            buckets[work_key(pair)].append(metric(pair))
        groups.append(buckets)
    weight = total_a = total_b = 0
    for key in groups[0].keys() & groups[1].keys():
        a, b = groups[0][key], groups[1][key]
        w = min(len(a), len(b))
        weight += w
        total_a += w * statistics.mean(a)
        total_b += w * statistics.mean(b)
    return dict(weight=weight, before=total_a / weight if weight else None, after=total_b / weight if weight else None)


def span_components(pair):
    """Exact Host-envelope accounting; overlap is not a counterfactual saving."""
    p, d = pair["prefetch_host_us"], pair["demand_host_us"]
    ps, ds = pair["prefetch_sync_us"], pair["demand_sync_us"]
    overlap, span = pair["overlap_us"], pair["span_us"]
    gap = span - p - d + overlap
    if (
        not all(math.isfinite(v) for v in (p, d, ps, ds, overlap, span))
        or min(p, d, ps, ds, overlap, span, gap, p - ps, d - ds) < -DECOMPOSITION_TOLERANCE_US
        or overlap > min(p, d) + DECOMPOSITION_TOLERANCE_US
        or (gap > DECOMPOSITION_TOLERANCE_US and overlap > DECOMPOSITION_TOLERANCE_US)
    ):
        raise ValueError("invalid saved Host span decomposition")
    return dict(prefetch_sync=ps, prefetch_other=p - ps, demand_sync=ds, demand_other=d - ds, gap=gap, overlap=-overlap)


def render_decomposition(before, after, label):
    # Copy small saved rows only. No trace scan or change to the load strata.
    enriched = [[dict(p, components=span_components(p)) for p in ps] for ps in (before, after)]
    total = matched(*enriched)
    if not total["weight"]:
        return []
    lines = [
        f"MATCHED_HOST_DECOMPOSITION {label}: 同上述共同分层及权重n={total['weight']}；单位μs。",
        "总过程=预取同步+预取其他+按需同步+按需其他+正间隔−重叠。",
        "非同步包含规划、提交、锁/依赖等待和采集开销，不能全部归因于锁；",
        "重叠是Host范围交集，不等于DMA重叠或可直接兑现的性能收益；正间隔包含计算推进等等待。",
        "| 分项 | 对照组 | 比较组 | 比较组−对照组 |",
        "| --- | --- | --- | --- |",
    ]
    for key, title in COMPONENTS:
        row = matched(*enriched, metric=lambda p, key=key: p["components"][key])
        lines.append(f"| {title} | {row['before']:.3f} | {row['after']:.3f} | {row['after'] - row['before']:+.3f} |")
    lines.append(f"| 总过程 | {total['before']:.3f} | {total['after']:.3f} | {total['after'] - total['before']:+.3f} |")
    return lines


def render_host_cost(before, after, label):
    common = {work_key(p) for p in before} & {work_key(p) for p in after}
    populations = [[p for p in ps if work_key(p) in common] for ps in (before, after)]
    total = matched(*populations)
    if not total["weight"]:
        return []
    lines = [
        f"MATCHED_HOST_NON_SYNC {label}: 同一共同分层及权重n={total['weight']}；单位μs。",
        "每种Host的前四项相加=非synchronize总时间；辅助标记是其中子集，不能再相加。",
        "before/after区间含调度与采集开销；不能直接等同CPU计算或纯锁等待。",
        "prefetch_plan_wait包含映射复制/槽位检查/plan；prefetch_dependency_wait包含commit；均不是纯等待。",
        "schedule_probe仅profile开启，正式计时不执行；其墙钟耗时也可能包含被调度出去的时间。",
        "| Host | 分项 | 对照组 | 比较组 | 比较组−对照组 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for kind, title in (("prefetch", "预取"), ("demand", "按需")):
        field = kind + "_cost"
        errors = [
            collections.Counter(
                p.get(field, {}).get("error", "missing detail")
                for p in ps
                if not all(k in p.get(field, {}) for k, _ in HOST_COST_PARTS)
            )
            for ps in populations
        ]
        if any(errors):
            lines.append(f"HOST_COST_UNAVAILABLE {kind}: {list(map(dict, errors))}; 不丢弃样本重新匹配或补零。")
            continue
        for key, name in HOST_COST_PARTS + (("total", "非同步合计"),) + HOST_COST_HINTS:
            if key != "total" and any(p[field].get(key) is None for ps in populations for p in ps):
                counts = [sum(p[field].get(key) is not None for p in ps) for ps in populations]
                lines.append(f"| {title} | {name} | — | — | 标记不完整：{counts}/{list(map(len, populations))} |")
                continue
            metric = (
                (lambda p, f=field: sum(p[f][k] for k, _ in HOST_COST_PARTS))
                if key == "total"
                else (lambda p, f=field, k=key: p[f][k])
            )
            row = matched(*populations, metric=metric)
            lines.append(
                f"| {title} | {name} | {row['before']:.3f} | {row['after']:.3f} | {row['after'] - row['before']:+.3f} |"
            )
    return lines


def transfer_parts(pair):
    costs = [pair[k + "_cost"] for k in ("prefetch", "demand")]
    # Continuous Host submit-to-sync-return envelopes, NOT device DMA durations.
    transfer = sum(
        cost["submit"] + cost["before_sync"] + pair[k + "_sync_us"] for k, cost in zip(("prefetch", "demand"), costs)
    )
    outside = sum(cost["before_submit"] + cost["after_sync"] for cost in costs)
    components = span_components(pair)
    if (
        abs(transfer + outside + components["gap"] + components["overlap"] - pair["span_us"])
        > DECOMPOSITION_TOLERANCE_US
    ):
        raise ValueError("saved Host costs do not sum to pair span")
    return dict(
        span=pair["span_us"],
        transfer=transfer,
        outside=outside,
        submit=sum(c["submit"] for c in costs),
        gap=components["gap"],
        overlap=components["overlap"],
    )


def pair_activity(pair):
    """Reconstruct relative Host ranges only; no absolute/cross-device clocks."""
    transfer_parts(pair)
    if pair["overlap_us"] <= DECOMPOSITION_TOLERANCE_US:
        return ACTIVITY_LABELS[0]
    submit, sync = [], []
    for kind, start in (("prefetch", 0.0), ("demand", pair["prefetch_host_us"] + pair["signed_gap_us"])):
        cost = pair[kind + "_cost"]
        first = start + cost["before_submit"]
        last = first + cost["submit"]
        submit.append((first, last))
        first = last + cost["before_sync"]
        sync.append((first, first + pair[kind + "_sync_us"]))
    overlaps = lambda a, b: min(a[1], b[1]) - max(a[0], b[0]) > DECOMPOSITION_TOLERANCE_US
    if overlaps(*submit):
        return ACTIVITY_LABELS[1]
    if overlaps(submit[0], sync[1]) or overlaps(submit[1], sync[0]):
        return ACTIVITY_LABELS[2]
    if overlaps(*sync):
        return ACTIVITY_LABELS[3]
    return ACTIVITY_LABELS[4]


def activity_costs(before, after):
    groups = []
    for rows in (before, after):
        buckets = collections.defaultdict(list)
        for p in rows:
            buckets[work_key(p)].append(p)
        groups.append(buckets)
    result = {}
    for key in groups[0].keys() & groups[1].keys():
        a, b = groups[0][key], groups[1][key]
        pa = [transfer_parts(p) for p in a]
        means = {k: statistics.mean(p[k] for p in pa) for k in pa[0]}
        # Preserve the ORIGINAL common-stratum weight, including across categories.
        # Re-matching each category would change weights and invalidate attribution.
        weight = min(len(a), len(b)) / len(b)
        for p in b:
            mode, parts = pair_activity(p), transfer_parts(p)
            row = result.setdefault(
                mode, dict(n=0, weight=0.0, before=collections.Counter(), after=collections.Counter())
            )
            row["n"] += 1
            row["weight"] += weight
            for field, value in parts.items():
                row["before"][field] += weight * means[field]
                row["after"][field] += weight * value
    return result


def render_activity(before, after, label):
    rows = activity_costs(before, after)
    weight = sum(row["weight"] for row in rows.values())
    if not weight:
        return []
    lines = [
        f"MATCHED_SUBMISSION_ACTIVITY {label}: 原分层权重总和={weight:.3f}；仅用已有逐对JSON。",
        "按并行组同层Host阶段重叠分类（从上到下优先互斥）；串行参照仍是原分层均值，不重新匹配。",
        "各类贡献之和=原总体差值；分类依赖测得时长，不能单凭相关性证明运行库争锁。",
        "搬运过程=提交开始至同步返回（两线程相加，含中间采样），不是设备DMA忙碌时间；其他=两Host其余部分。",
        "不检查其他层/其他进程；Host提交范围重叠也不证明两个ACL调用同时执行。",
        "以下均为并行−串行，单位μs；负值表示缩短。",
        "| 并行组类别 | 共同分层内样本n | 权重占比 | 提交变化 | 搬运过程变化 | 其他Host变化 | "
        "正间隔变化 | 重叠项变化 | 总过程变化 | 对总体差值贡献 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in ACTIVITY_LABELS:
        if name not in rows:
            continue
        row = rows[name]
        delta = {k: (row["after"][k] - row["before"][k]) / row["weight"] for k in row["before"]}
        values = [delta[k] for k in ("submit", "transfer", "outside", "gap", "overlap", "span")]
        values.append(delta["span"] * row["weight"] / weight)
        lines.append(
            f"| {name} | {row['n']} | {row['weight'] / weight:.2%} | " + " | ".join(f"{v:+.3f}" for v in values) + " |"
        )
    return lines


def render_suite(root, *, sources=None):
    sources = sources or {}
    lines = [
        MARKER,
        "同层总过程=较晚Host结束−较早Host开始（通常为预取开始）；同一Host时钟，含零加载，不做IQR。",
        "不是整层计算或设备可消费时延。同进程同层按访问序号配对，数量不同的层不强行配对。",
        "缓存分类：旧缓存直接满足 / 本次预取提供 / 按需自行加载；在途复用是本次预取提供的子集。",
    ]
    for tokens in (5, 128):
        data = {}
        for name in VARIANTS:
            folder = sources.get((tokens, name), root / f"token{tokens}" / name)
            if (tokens, name) in sources:
                lines.append(
                    f"PROFILE_REPLACEMENT token{tokens}/{name}: {folder.resolve()}; "
                    "仅使用补采profile进行逐对比较；正式计时和原始采集保持不变，属于不同次采集。"
                )
            saved = folder / "native" / FILENAME
            if saved.exists():
                data[name] = json.loads(saved.read_text(encoding="utf-8"))
            elif saved.parent.parent.exists():
                lines.append(f"PAIR_PROCESS_UNAVAILABLE token{tokens}/{name}: 尚无完整逐对分析")
        if not data:
            continue
        lines += [
            f"token{tokens}: 每次配对均值，单位μs；字节单位MiB。",
            "| 组 | 配对n | 总过程 | 重叠 | 请求专家 | 旧缓存命中 | 预取提供 | "
            "预取加载 | 按需加载 | H2D MiB | 预取同步 | 按需同步 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, result in data.items():
            ps = result["pairs"]
            mean = lambda fn, ps=ps: statistics.mean(fn(p) for p in ps)
            values = [mean(lambda p, k=k: p[k]) for k in ("span_us", "overlap_us")]
            values += [
                mean(lambda p: len(p["requested"])),
                mean(lambda p: p["old_hits"]),
                mean(lambda p: p["supplied"]),
                mean(lambda p: len(p["prefetch_loaded"])),
                mean(lambda p: len(p["demand_loaded"])),
                mean(lambda p: (p["prefetch_bytes"] + p["demand_bytes"]) / 2**20),
            ]
            values += [mean(lambda p, k=k: p[k]) for k in ("prefetch_sync_us", "demand_sync_us")]
            lines.append(f"| {name} | {len(ps)} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
            lines.append(
                f"PAIR_EXCLUDED {name}: {result['excluded']}; inflight_reused_total="
                f"{sum(p['inflight_reused'] for p in ps)}"
            )
            fastpath = [p.get("completed_fastpath") for p in ps if p.get("completed_fastpath") in ("0", "1")]
            lines.append(f"COMPLETED_FASTPATH {name}: markers={len(fastpath)}/{len(ps)}; used={fastpath.count('1')}")
            overlaps = sum(p["overlap_us"] > 0 for p in ps)
            requested = sum(len(p["requested"]) for p in ps)
            hits = sum(p["old_hits"] + p["supplied"] for p in ps)
            hit_pct = f"{100 * hits / requested:.3f}%" if requested else "N/A"
            lines.append(
                f"PARALLEL_EFFECT {name}: host_overlap_pairs={overlaps}/{len(ps)} "
                f"({100 * overlaps / len(ps):.3f}%); demand_hits={hits}/{requested} ({hit_pct}); "
                "hits include this prefetch, including in-flight reuse; Host overlap is not DMA overlap."
            )
        lines += [
            "同工作量分层比较：同层、相同需求数/旧命中数/预取提供数/两阶段加载数及字节数；",
            "共同分层按两组较小样本数加权。不是逐请求配对，未控制专家ID、完整缓存状态及服务器状态。",
            "| 对照 | 共同权重n | 覆盖率(前/后) | 总过程前μs | 总过程后μs | 变化 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for a, b in (
            ("baseline", "prefetch2"),
            ("baseline", "parallel1"),
            ("baseline", "parallel1_fast"),
            ("prefetch2", "parallel2"),
            ("parallel2", "parallel2_fast"),
            ("parallel3", "parallel3_fast"),
            ("prefetch2", "parallel2_fast"),
            ("prefetch3", "parallel3_fast"),
            ("baseline", "parallel2"),
            ("baseline", "query1"),
            ("parallel1", "parallel_query1"),
            ("query1", "parallel_query1"),
            ("prefetch2", "query2"),
            ("parallel2", "parallel_query2"),
            ("query2", "parallel_query2"),
            *TRIAL_COMPARISONS,
        ):
            if a not in data or b not in data:
                continue
            pa, pb = data[a]["pairs"], data[b]["pairs"]
            row = matched(pa, pb)
            if row["weight"]:
                change = f"{100 * (row['after'] / row['before'] - 1):+.2f}%" if row["before"] else "—"
                lines.append(
                    f"| {a}→{b} | {row['weight']} | {row['weight'] / len(pa):.1%}/{row['weight'] / len(pb):.1%} | "
                    f"{row['before']:.3f} | {row['after']:.3f} | {change} |"
                )
            else:
                lines.append(f"| {a}→{b} | 0 | 0/0 | — | — | 无共同分层 |")
            routing = [[(p["layer"], p["requested"]) for p in pairs] for pairs in (pa, pb)]
            lines.append(f"SAME_DEMAND_SEQUENCE {a}/{b}: {routing[0] == routing[1]}")
        for a, b in (
            ("baseline", "parallel1"),
            ("prefetch2", "parallel2"),
            ("parallel2", "parallel2_fast"),
            ("parallel3", "parallel3_fast"),
            *SERIAL_PARALLEL_COMPARISONS,
        ):
            if a in data and b in data:
                try:
                    lines.extend(render_decomposition(data[a]["pairs"], data[b]["pairs"], f"{a}→{b}"))
                    lines.extend(render_host_cost(data[a]["pairs"], data[b]["pairs"], f"{a}→{b}"))
                except (ValueError, KeyError) as exc:
                    lines.append(f"HOST_DECOMPOSITION_UNAVAILABLE {a}/{b}: {exc}")
                try:
                    if (a, b) in SERIAL_PARALLEL_COMPARISONS or b not in ("parallel2_fast", "parallel3_fast"):
                        lines.extend(render_activity(data[a]["pairs"], data[b]["pairs"], f"{a}→{b}"))
                except (ValueError, KeyError) as exc:
                    lines.append(f"SUBMISSION_ACTIVITY_UNAVAILABLE {a}/{b}: {exc}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prefetch2-source", type=Path, help="Use a replacement token128/prefetch2 capture directory")
    args = parser.parse_args()
    sources = {}
    if args.prefetch2_source:
        source = args.prefetch2_source.resolve(strict=True)
        profiles = json.loads((source / "native/profile_report.json").read_text(encoding="utf-8"))
        samples = json.loads((source / "native/profile_samples.json").read_text(encoding="utf-8"))
        if (
            profiles.get("scan", {}).get("usable") is not True
            or len(samples) != 1
            or samples[0]["completion_tokens"] != 128
        ):
            parser.error("Replacement must have one accepted token128 profile")
        sources[128, "prefetch2"] = source
    print("只读已有profile；不加载模型/NPU；写逐对分析JSON及summary附表。", flush=True)
    failed = False
    for tokens in (5, 128):
        for name in VARIANTS:
            folder = sources.get((tokens, name), args.root / f"token{tokens}" / name)
            if not folder.exists():
                continue
            print(f"PAIR_PROCESS token{tokens}/{name} START", flush=True)
            try:
                analyze_group(folder)
            except (OSError, ValueError, KeyError) as exc:
                failed = True
                print(f"UNAVAILABLE token{tokens}/{name}: {exc}", flush=True)
    report = render_suite(args.root, sources=sources)
    path = args.root / "summary.txt"
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(original.split(MARKER)[0] + report, encoding="utf-8")
    print(report, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
