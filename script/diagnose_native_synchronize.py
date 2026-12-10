# SPDX-License-Identifier: Apache-2.0
"""Partition existing native synchronize windows by loading-stream activity."""

import argparse
import bisect
import collections
import json
import statistics
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import MAX_INTERVALS, events, fields
from diagnose_native_long_bubbles import interval, merge
from export_moe_aligned_profile import aligned_trace_path
from verify_memcpy_gaps import read_offload_header, select_host_callbacks, select_loading_track

VARIANTS = ("baseline", "prefetch2", "parallel1", "parallel2")
QUERY_VARIANTS = ("query1", "query2", "parallel_query1", "parallel_query2")
STAGES = ("host_callback", "load_submit", "synchronize", "expert_load_evidence")
EXAMPLE_LIMIT = 5


def completion_evidence(stages):
    row = stages.get("completion_evidence")
    if row is None:
        return None
    meta = row["meta"]
    mode = meta["mode"]
    wall, cpu, queries = (int(meta[key]) for key in ("wall_ns", "cpu_ns", "queries"))
    if mode not in ("stream_sync", "stream_query") or wall < 0 or cpu < -1 or queries < 0:
        raise ValueError("invalid completion CPU evidence")
    result = dict(mode=mode, wall_us=wall / 1000, cpu_us=cpu / 1000 if cpu >= 0 else None, queries=queries)
    keys = ("voluntary_switches", "involuntary_switches", "runqueue_ns", "schedule_probe_ns")
    if any(key in meta for key in keys):
        values = {key: int(meta[key]) for key in keys}
        if any(value < -1 for value in values.values()) or values["schedule_probe_ns"] < 0:
            raise ValueError("invalid completion scheduler evidence")
        result["schedule"] = {
            "voluntary_switches": values["voluntary_switches"] if values["voluntary_switches"] >= 0 else None,
            "involuntary_switches": values["involuntary_switches"] if values["involuntary_switches"] >= 0 else None,
            "runqueue_us": values["runqueue_ns"] / 1000 if values["runqueue_ns"] >= 0 else None,
            "probe_us": values["schedule_probe_ns"] / 1000,
        }
    return result


class Activity:
    """Merged intervals; queries never double-count nested device/API events."""

    def __init__(self, spans):
        self.spans = merge(spans)
        self.ends = [b for _, b in self.spans]

    def pieces(self, start, end):
        index = bisect.bisect_right(self.ends, start)
        result = []
        while index < len(self.spans) and self.spans[index][0] < end:
            a, b = self.spans[index]
            result.append((max(a, start), min(b, end)))
            index += 1
        return result

    def duration(self, start, end):
        return sum((b - a for a, b in self.pieces(start, end)), Decimal(0))

    def tail(self, start, end):
        pieces = self.pieces(start, end)
        return end - pieces[-1][1] if pieces else end - start


def measure(sync, own, copies, other, waits, margin):
    """Coordinate occupancy, NOT inferred task ownership or exact DMA completion."""
    start, end = sync
    duration = end - start
    busy = own.duration(start, end)
    copy = copies.duration(start, end)
    shifted_busy = [own.duration(start + shift, end + shift) for shift in (-margin, Decimal(0), margin)]
    shifted_tail = [own.tail(start + shift, end + shift) for shift in (-margin, Decimal(0), margin)]
    result = dict(
        sync_us=duration,
        copy_busy_us=copy,
        noncopy_busy_us=busy - copy,
        stream_idle_us=duration - busy,
        trailing_idle_us=own.tail(start, end),
        idle_shift_min_us=duration - max(shifted_busy),
        idle_shift_max_us=duration - min(shifted_busy),
        tail_shift_min_us=min(shifted_tail),
        tail_shift_max_us=max(shifted_tail),
        other_loading_busy_us=other.duration(start, end),
        device_wait_busy_us=waits.duration(start, end),
    )
    return {k: float(v) for k, v in result.items()}


def validate_host(records):
    valid, excluded = [], collections.Counter()
    for (pid, call), stages in records.items():
        if not all(stage in stages for stage in STAGES):
            excluded["missing_host_stage"] += 1
            continue
        host = stages["host_callback"]
        meta = host["meta"]
        for stage, row in stages.items():
            if (
                row["tid"] != host["tid"]
                or row["meta"].get("layer") != meta.get("layer")
                or row["meta"].get("kind") != meta.get("kind")
                or not host["span"][0] <= row["span"][0] <= row["span"][1] <= host["span"][1]
            ):
                raise ValueError(f"invalid exact Host nesting/identity: {pid}/{call}/{stage}")
        if stages["load_submit"]["span"][1] > stages["synchronize"]["span"][0]:
            raise ValueError(f"submit overlaps synchronize on same Host call: {call}")
        evidence = stages["expert_load_evidence"]["meta"]
        if "loaded" not in evidence or "bytes" not in evidence:
            excluded["missing_load_evidence"] += 1
            continue
        valid.append(dict(pid=pid, call=call, stages=stages))
    if not valid:
        raise ValueError("no complete Host synchronize calls")
    return valid, dict(excluded)


def pair_submission_order(valid):
    """Host-clock evidence: can the same demand submission precede PF sync delay?"""
    layers = collections.defaultdict(lambda: collections.defaultdict(list))
    for item in valid:
        meta = item["stages"]["host_callback"]["meta"]
        layers[item["pid"], meta["layer"]][meta["kind"]].append(item)
    pairs, excluded = [], 0
    for kinds in layers.values():
        pf, demand = (
            sorted(kinds[k], key=lambda x: x["stages"]["host_callback"]["span"][0]) for k in ("prefetch", "reactive")
        )
        if len(pf) != len(demand):
            excluded += len(pf) + len(demand)
            continue
        previous_end = None
        for p, d in zip(pf, demand):
            a, b = p["stages"], d["stages"]
            start = min(a["host_callback"]["span"][0], b["host_callback"]["span"][0])
            end = max(a["host_callback"]["span"][1], b["host_callback"]["span"][1])
            if previous_end is not None and start < previous_end:
                raise ValueError("ambiguous layer visit order")
            previous_end = end
            s, e = a["synchronize"]["span"]
            demand_start = b["load_submit"]["span"][0]
            before = max(Decimal(0), min(e, demand_start) - s)
            pairs.append(
                dict(
                    prefetch_call=p["call"],
                    demand_call=d["call"],
                    loaded=len({v for v in a["expert_load_evidence"]["meta"]["loaded"].split(",") if v}),
                    pf_sync_before_demand_submit_us=float(before),
                    pf_sync_after_demand_submit_us=float(e - s - before),
                    demand_submit_before_pf_submit_end=demand_start < a["load_submit"]["span"][1],
                    demand_submit_before_pf_sync_end=demand_start < e,
                    demand_submit_relative_to_pf_start_us=float(demand_start - a["host_callback"]["span"][0]),
                )
            )
    return dict(rows=pairs, unmatched_calls=excluded)


def analyze(trace):
    trace = aligned_trace_path(trace)
    calibration = json.loads(trace.with_name("clock_alignment.json").read_text(encoding="utf-8"))
    widths = calibration.get("endpoint_mapping_envelope_width_us")
    if not widths or len(widths) != 2:
        raise ValueError("missing calibration envelope; cannot report clock sensitivity")
    margin = max(Decimal(str(v)) for v in widths) + 1
    if not margin.is_finite() or margin < 1:
        raise ValueError("invalid calibration envelope")
    markers = []
    counts, names, callbacks, _ = read_offload_header(trace, loading_streams=markers)
    _, host_pid = select_host_callbacks(callbacks)
    parallel = any(m.get("role") == "demand" and m["pid"] == host_pid for m in markers)
    keys = {}
    for role in ("prefetch", "demand") if parallel else ("serial",):
        selected = [m for m in markers if m.get("role") == role] if parallel else markers
        keys[role] = select_loading_track(counts, names, callbacks, selected, "auto")
    if parallel and len(set(keys.values())) != 2:
        raise ValueError("parallel loading streams are not distinct")
    device_pids = {pid for pid, _ in keys.values()}
    records, tasks, apis, waits = {}, collections.defaultdict(list), collections.defaultdict(list), []
    api_names = collections.Counter()
    retained = 0
    for number, event in enumerate(events(trace, parse_float=Decimal), 1):
        if number % 500000 == 0:
            print(f"READ events={number}", flush=True)
        if event.get("ph") != "X":
            continue
        name = str(event.get("name", ""))
        track = str(event.get("pid")), str(event.get("tid"))
        stage = name.split("|", 1)[0].removeprefix("moe_offload/")
        keep = False
        if track in keys.values():
            tasks[track].append((interval(event), name))
            keep = True
        if track[0] in device_pids and "host_sync_wait" in name.lower():
            waits.append(interval(event))
            keep = True
        if track[0] == host_pid:
            if name.startswith("moe_offload/") and stage in (*STAGES, "completion_evidence"):
                meta = fields(event)
                if meta.get("kind") not in ("prefetch", "reactive"):
                    continue
                key = (track[0], int(meta["call"]))
                row = records.setdefault(key, {})
                if stage in row:
                    raise ValueError(f"duplicate Host stage: {key}/{stage}")
                row[stage] = dict(span=interval(event), tid=track[1], meta=meta)
                keep = True
            elif "synchroniz" in name.lower() and not name.startswith("moe_offload/"):
                apis[track].append(interval(event))
                api_names[name] += 1
                keep = True
        retained += int(keep)
        if retained > MAX_INTERVALS:
            raise ValueError("retained interval limit exceeded")
    valid, excluded = validate_host(records)
    activity = {key: Activity([span for span, _ in values]) for key, values in tasks.items()}
    copies = {key: Activity([s for s, n in values if "MEMCPY" in n.upper()]) for key, values in tasks.items()}
    api_activity = {key: Activity(values) for key, values in apis.items()}
    wait_activity = Activity(waits)
    rows = []
    for item in valid:
        stages = item["stages"]
        host, sync = stages["host_callback"], stages["synchronize"]
        kind = host["meta"]["kind"]
        key = keys["prefetch" if kind == "prefetch" else "demand"] if parallel else keys["serial"]
        other = Activity([]) if not parallel else activity[next(k for k in keys.values() if k != key)]
        evidence = stages["expert_load_evidence"]["meta"]
        loaded = len({int(v) for v in evidence["loaded"].split(",") if v})
        api = api_activity.get((item["pid"], host["tid"]))
        rows.append(
            dict(
                call=item["call"],
                tid=host["tid"],
                layer=int(host["meta"]["layer"]),
                kind=kind,
                loaded=loaded,
                bytes=int(evidence["bytes"]),
                sync_start_us=str(sync["span"][0]),
                sync_end_us=str(sync["span"][1]),
                submit_us=float(stages["load_submit"]["span"][1] - stages["load_submit"]["span"][0]),
                host_us=float(host["span"][1] - host["span"][0]),
                api_coverage_us=float(api.duration(*sync["span"])) if api else None,
                completion=completion_evidence(stages),
                **measure(sync["span"], activity[key], copies[key], other, wait_activity, margin),
            )
        )
    first = min(item["stages"]["host_callback"]["span"][0] for item in valid)
    last = max(item["stages"]["host_callback"]["span"][1] for item in valid)
    device_stats = {}
    for role, key in keys.items():
        by_name = collections.defaultdict(list)
        for (a, b), name in tasks[key]:
            if first <= a and b <= last:
                by_name[name].append(float(b - a))
        device_stats[role] = {
            name: dict(n=len(v), mean_us=statistics.mean(v), total_us=sum(v)) for name, v in sorted(by_name.items())
        }
    return dict(
        trace=str(trace),
        streams={r: names[k] for r, k in keys.items()},
        margin_us=float(margin),
        calibration_status=calibration["status"],
        outside_calibration_span=calibration.get("outside_calibration_span"),
        excluded=excluded,
        api_names=dict(api_names),
        device_tasks=device_stats,
        rows=rows,
        submission_order=pair_submission_order(valid),
    )


def render(label, data):
    lines = [
        f"CASE={label}; streams={data['streams']}; shift_sensitivity_us=±{data['margin_us']:.3f}",
        f"CALIBRATION status={data['calibration_status']}; outside_calibration_span={data['outside_calibration_span']}",
        f"EXCLUDED={data['excluded']}; API_NAMES={data['api_names']}",
        "| 类型/加载数 | n | sync | MEMCPY占用 | 其他任务占用 | 流空闲 | 尾部空闲 | "
        "空闲平移敏感性 | 另一加载流占用 | 设备wait占用 | API覆盖n/均值 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in ("prefetch", "reactive"):
        for bucket in ("all", "0", "1", "2+"):
            rows = [
                r
                for r in data["rows"]
                if r["kind"] == kind and (bucket == "all" or (str(r["loaded"]) if r["loaded"] < 2 else "2+") == bucket)
            ]
            if not rows:
                continue
            mean = lambda field, selected=rows: statistics.mean(r[field] for r in selected)
            api = [r["api_coverage_us"] for r in rows if r["api_coverage_us"] is not None]
            values = " | ".join(
                f"{mean(k):.3f}"
                for k in ("sync_us", "copy_busy_us", "noncopy_busy_us", "stream_idle_us", "trailing_idle_us")
            )
            lines.append(
                f"| {kind}/{bucket} | {len(rows)} | {values} | "
                f"{mean('idle_shift_min_us'):.3f}～{mean('idle_shift_max_us'):.3f} | "
                f"{mean('other_loading_busy_us'):.3f} | {mean('device_wait_busy_us'):.3f} | "
                f"{len(api)}/{statistics.mean(api) if api else 'unavailable'} |"
            )
            completion = [r["completion"] for r in rows if r.get("completion") is not None]
            cpu = [r for r in completion if r["cpu_us"] is not None]
            if completion:
                lines.append(
                    "COMPLETION_CPU "
                    + json.dumps(
                        dict(
                            kind=kind,
                            loads=bucket,
                            n=len(completion),
                            modes=sorted({r["mode"] for r in completion}),
                            wall_mean_us=statistics.mean(r["wall_us"] for r in completion),
                            cpu_n=len(cpu),
                            cpu_mean_us=statistics.mean(r["cpu_us"] for r in cpu) if cpu else None,
                            wall_minus_cpu_mean_us=statistics.mean(r["wall_us"] - r["cpu_us"] for r in cpu)
                            if cpu
                            else None,
                            query_count_mean=statistics.mean(r["queries"] for r in completion),
                        )
                    )
                )
                scheduling = [r["schedule"] for r in completion if "schedule" in r]
                if scheduling:
                    summary = dict(kind=kind, loads=bucket, n=len(scheduling))
                    for key in ("voluntary_switches", "involuntary_switches", "runqueue_us", "probe_us"):
                        available = [r[key] for r in scheduling if r[key] is not None]
                        summary[key + "_n"] = len(available)
                        summary[key + "_mean"] = statistics.mean(available) if available else None
                    lines.append("COMPLETION_SCHEDULING " + json.dumps(summary))
                runqueue = [r for r in cpu if r.get("schedule", {}).get("runqueue_us") is not None]
                if runqueue:
                    lines.append(
                        "COMPLETION_RUNQUEUE "
                        + json.dumps(
                            dict(
                                kind=kind,
                                loads=bucket,
                                n=len(runqueue),
                                wall_mean_us=statistics.mean(r["wall_us"] for r in runqueue),
                                cpu_mean_us=statistics.mean(r["cpu_us"] for r in runqueue),
                                runqueue_mean_us=statistics.mean(r["schedule"]["runqueue_us"] for r in runqueue),
                                residual_mean_us=statistics.mean(
                                    r["wall_us"] - r["cpu_us"] - r["schedule"]["runqueue_us"] for r in runqueue
                                ),
                                scope=(
                                    "Runqueue bracket includes probe reads outside API. "
                                    "Signed residual is not exact blocking time."
                                ),
                            )
                        )
                    )
    order = data["submission_order"]
    lines.append(
        f"HOST_SUBMISSION_ORDER unmatched_calls={order['unmatched_calls']}; "
        "仅Host时钟；分割点=本层按需load_submit开始，不代表设备拷贝开始。"
    )
    for bucket in ("all", "0", "1", "2+"):
        selected = [
            r for r in order["rows"] if bucket == "all" or (str(r["loaded"]) if r["loaded"] < 2 else "2+") == bucket
        ]
        if selected:
            lines.append(
                "SUBMIT_ORDER "
                + json.dumps(
                    dict(
                        pf_loaded=bucket,
                        n=len(selected),
                        **{
                            k: statistics.mean(r[k] for r in selected)
                            for k in (
                                "pf_sync_before_demand_submit_us",
                                "pf_sync_after_demand_submit_us",
                                "demand_submit_relative_to_pf_start_us",
                            )
                        },
                        demand_submit_before_pf_submit_end=sum(
                            r["demand_submit_before_pf_submit_end"] for r in selected
                        ),
                        demand_submit_before_pf_sync_end=sum(r["demand_submit_before_pf_sync_end"] for r in selected),
                    ),
                    ensure_ascii=False,
                )
            )
    for kind in ("prefetch", "reactive"):
        top = sorted((r for r in data["rows"] if r["kind"] == kind), key=lambda r: r["sync_us"], reverse=True)
        for row in top[:EXAMPLE_LIMIT]:
            lines.append("LONG_SYNC " + json.dumps(row, ensure_ascii=False))
    lines.append("DEVICE_TASK_DURATION " + json.dumps(data["device_tasks"], ensure_ascii=False))
    lines.append(
        "COMPLETION_CPU: same Host call/thread clocks; wall-cpu includes blocking and descheduling, "
        "not a precise driver-wakeup time; absent on older captures, never filled with zero."
    )
    lines.append(
        "COMPLETION_SCHEDULING: switches/runqueue bracket the API plus diagnostic reads; "
        "probe_us reports added overhead outside synchronize. Voluntary switches alone do not prove a driver cause. "
        "Disabled/unavailable kernel schedstats are null, not zero; no system settings changed."
    )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    number = 1
    while True:
        output = root / f"synchronize_diagnosis_{number:02d}"
        try:
            output.mkdir()
            break
        except FileExistsError:
            number += 1
    lines = [
        "只读已有对齐profile；不启动模型/NPU、不修改原结果。单位μs；含零加载，不做IQR。",
        "sync=MEMCPY占用+其他加载流任务占用+流空闲；尾部空闲是流空闲的子集，不相加。",
        "任务占用只表示同步区间内该流的活动，不按时间包含猜测任务归属；尾部空闲不直接等于驱动唤醒延迟。",
        "±校准包络宽度+1μs仅作三点平移敏感性，不是完整误差界。API缺失不是耗时0。",
        "另一加载流/设备wait占用可重叠，不与上述分解相加。设备任务耗时按Host总窗口筛选，不按调用归属。",
    ]
    print(f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    print("\n".join(lines), flush=True)
    failed = False
    selected = [name for name in (*VARIANTS, *QUERY_VARIANTS) if (root / "token128" / name).is_dir()]
    if not selected:
        raise ValueError("no native comparison groups found")
    for variant in selected:
        folder = root / "token128" / variant
        try:
            traces = list((folder / "profile").rglob("trace_view.json"))
            if len(traces) != 1:
                raise ValueError(f"expected one trace, found {len(traces)}")
            print(f"START {variant}", flush=True)
            data = analyze(traces[0])
            (output / f"{variant}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            case_lines = render(variant, data)
        except Exception as error:
            failed = True
            case_lines = [f"UNAVAILABLE {variant}: {type(error).__name__}: {error}"]
        lines.extend(case_lines)
        print("\n".join(case_lines), flush=True)
        (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
