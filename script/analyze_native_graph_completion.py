# SPDX-License-Identifier: Apache-2.0
"""Exact-decimal analysis of the small native graph diagnostic, without Torch."""

import collections
import json
import statistics
from decimal import Decimal
from pathlib import Path

from align_moe_profile_clock import fit_alignment, transform_event, write_aligned_trace
from analyze_callback_gaps import events

EXPERT_BYTES = (8 << 20) + (4 << 20) + (512 << 10) + (256 << 10)


def fields(event):
    return dict(item.split("=", 1) for item in event["name"].split("|")[1:] if "=" in item)


def bounds(event):
    start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
    if not start.is_finite() or not duration.is_finite() or duration < 0:
        raise ValueError("Invalid trace timestamp/duration")
    return start, start + duration


def interval_coverage(intervals, left, right):
    merged = []
    for start, end in sorted((max(left, a), min(right, b)) for a, b in intervals if b > left and a < right):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum((b - a for a, b in merged), Decimal(0))


def completion_row(sync, submit, evidence, copies, margin):
    left, right = bounds(sync)
    intervals = [bounds(e) for e in copies]
    if not intervals:
        raise ValueError("Missing ordinal-matched copies")
    last = max(b for _, b in intervals)
    tail = right - last  # keep negative values; do not conceal alignment violations
    observed = fields(evidence)
    cpu = int(observed["cpu_ns"])
    if cpu < 0:
        raise ValueError("Thread CPU clock unavailable")
    wall = int(observed["wall_ns"])
    if wall < 0 or wall / 1000 > float(right - left) + 1:
        raise ValueError("API timing does not fit synchronize marker")
    return dict(
        submit_us=float(bounds(submit)[1] - bounds(submit)[0]),
        sync_us=float(right - left),
        api_wall_us=wall / 1000,
        cpu_us=cpu / 1000,
        noncpu_us=(wall - cpu) / 1000,
        dma_batch_us=float(sum((b - a for a, b in intervals), Decimal(0))),
        dma_in_sync_us=float(interval_coverage(intervals, left, right)),
        tail_us=float(tail),
        tail_low_us=float(tail - margin),
        tail_high_us=float(tail + margin),
        device_after_sync=tail < -margin,
    )


def one(items, label):
    if len(items) != 1:
        raise ValueError(f"{label}: expected one, got {len(items)}")
    return items[0]


def analyze_events(trace, records, mapping):
    wrappers = {}
    host = []
    hardware = {str(pid) for pid in mapping["device_pids"]}
    stream_names, device = {}, []
    margin = max(Decimal(x) for x in mapping["endpoint_mapping_envelope_width_us"]) + 1
    for event in trace:
        name = str(event.get("name", ""))
        key = (str(event.get("pid")), str(event.get("tid")))
        if event.get("ph") == "M" and name == "thread_name":
            stream_names[key] = str(event.get("args", {}).get("name", ""))
        if event.get("ph") != "X":
            continue
        if name.startswith("completion_probe/replay|"):
            info = fields(event)
            identity = (info["case"], int(info["steps"]), int(info["round"]), int(info["sample"]))
            if identity in wrappers:
                raise ValueError("Duplicate replay wrapper")
            wrappers[identity] = event
        elif name.startswith("moe_offload/"):
            host.append(event)
        elif key[0] in hardware:
            device.append(event)
    expected = {(r["case"], r["steps"], r["round"], r["sample"]) for r in records}
    if set(wrappers) != expected or len(expected) != len(records):
        raise ValueError("Replay wrapper count/identity mismatch")
    # Select exact runtime stream ID via metadata; never assume tid == stream ID.
    track = {}
    for record in records:
        for kind in ("prefetch", "reactive"):
            identity = (record["case"], kind)
            matches = [
                key
                for key, name in stream_names.items()
                if key[0] in hardware and name == f"Stream {record['streams'][kind]}"
            ]
            key = one(matches, f"runtime loading/compute stream {identity}")
            if identity in track and track[identity] != key:
                raise ValueError("Stream identity changed within fixture")
            track[identity] = key
    copies = collections.defaultdict(list)
    for event in device:
        if "MEMCPY" in event["name"].upper():
            copies[(str(event["pid"]), str(event["tid"]))].append(event)
    for items in copies.values():
        items.sort(key=lambda e: bounds(e)[0])
    # Captured compute nodes may run on graph-internal streams. Exclude the
    # independently identified calibration Add lane, then use checked ordinal
    # batches instead of assuming the original compute stream's runtime ID.
    calibration_lane = tuple(str(x) for x in mapping.get("calibration_stream", ()))
    compute_adds = sorted(
        (
            e
            for e in device
            if "ADD" in e["name"].upper() and (str(e["pid"]), str(e["tid"]), e["name"]) != calibration_lane
        ),
        key=lambda e: bounds(e)[0],
    )
    if len(compute_adds) != sum(r["steps"] for r in records):
        raise ValueError("Device compute Add count mismatch after excluding calibration lane")
    compute_cursor = 0
    cursors, results = collections.Counter(), []
    for record in records:
        identity = (record["case"], record["steps"], record["round"], record["sample"])
        wrapper = wrappers[identity]
        left, right = bounds(wrapper)
        contained = [e for e in host if left <= bounds(e)[0] and bounds(e)[1] <= right]
        pair = {}
        for kind, expert_count in (("prefetch", 1), ("reactive", 6)):
            stages = collections.defaultdict(list)
            for event in contained:
                if fields(event).get("kind") == kind:
                    stages[event["name"].split("|", 1)[0].split("/", 1)[1]].append(event)
            selected = {
                stage: one(stages[stage], f"{identity}/{kind}/{stage}")
                for stage in (
                    "host_callback",
                    "load_submit",
                    "synchronize",
                    "completion_evidence",
                    "expert_load_evidence",
                )
            }
            calls = {fields(e).get("call") for e in selected.values()}
            if len(calls) != 1 or None in calls:
                raise ValueError("Native stages do not belong to the same call")
            proof = fields(selected["expert_load_evidence"])
            loaded = [x for x in proof["loaded"].split(",") if x]
            if len(loaded) != expert_count or int(proof["bytes"]) != expert_count * EXPERT_BYTES:
                raise ValueError("Fixed load evidence failed; do not compare unequal work")
            key = track[(record["case"], kind)]
            count = expert_count * 4
            start = cursors[key]
            batch = copies[key][start : start + count]
            cursors[key] += count
            if len(batch) != count:
                raise ValueError("Missing copies in ordinal batch")
            # Ordinal allocation is checked against independent Host brackets.
            submit_start = bounds(selected["load_submit"])[0]
            sync_end = bounds(selected["synchronize"])[1]
            if min(bounds(e)[0] for e in batch) < submit_start - margin:
                raise ValueError("Ordinal copy batch starts before submission beyond alignment margin")
            row = completion_row(
                selected["synchronize"], selected["load_submit"], selected["completion_evidence"], batch, margin
            )
            row.update(
                case=record["case"],
                steps=record["steps"],
                round=record["round"],
                sample=record["sample"],
                kind=kind,
                loads=expert_count,
                replay_us=record["elapsed_us"],
                no_profile_replay_us=record["no_profile_elapsed_us"],
                copies=count,
                host_us=float(bounds(selected["host_callback"])[1] - bounds(selected["host_callback"])[0]),
            )
            if max(bounds(e)[1] for e in batch) > right + margin:
                raise ValueError("Ordinal batch outside synchronized replay")
            pair[kind] = (row, selected, submit_start, sync_end, max(bounds(e)[1] for e in batch))
            results.append(row)
        pf, demand = pair["prefetch"], pair["reactive"]
        pf_start, pf_end = bounds(pf[1]["synchronize"])
        d_start, d_end = bounds(demand[1]["synchronize"])
        pf[0]["demand_submit_relative_us"] = float(demand[2] - pf[2])
        pf[0]["demand_starts_during_pf_sync"] = pf_start <= demand[2] < pf_end
        pf[0]["demand_after_pf_dma_before_sync"] = pf_start <= demand[2] < pf_end and pf[4] + margin <= demand[2]
        pf[0]["sync_before_demand_submit_us"] = float(max(Decimal(0), min(pf_end, demand[2]) - pf_start))
        pf[0]["sync_after_demand_submit_us"] = float(max(Decimal(0), pf_end - max(pf_start, demand[2])))
        pf[0]["sync_overlap_us"] = float(max(Decimal(0), min(pf_end, d_end) - max(pf_start, d_start)))
        adds = compute_adds[compute_cursor : compute_cursor + record["steps"]]
        compute_cursor += record["steps"]
        if any(bounds(e)[0] < left - margin or bounds(e)[1] > right + margin for e in adds):
            raise ValueError("Ordinal compute Add batch outside synchronized replay")
        pf[0]["compute_span_us"] = (
            float(max(bounds(e)[1] for e in adds) - min(bounds(e)[0] for e in adds)) if adds else 0.0
        )
    for key in set(track.values()):
        if cursors[key] != len(copies[key]):
            raise ValueError(f"Unassigned loading-stream copies: {key}: {len(copies[key]) - cursors[key]}")
    return dict(
        rows=results,
        margin_us=float(margin),
        aligned_trace=mapping["aligned_trace"],
        order_violations=sum(r["device_after_sync"] for r in results),
        scope="fixed-load synthetic graph; not model latency or proof of driver root cause",
    )


def analyze_capture(output):
    roots = list((output / "profile").rglob("ASCEND_PROFILER_OUTPUT/trace_view.json"))
    root = one(roots, "profile trace").parent.parent
    records = json.loads((output / "replays.json").read_text(encoding="utf-8"))
    unprofiled = json.loads((output / "unprofiled.json").read_text(encoding="utf-8"))
    timed = {(r["case"], r["steps"], r["round"], r["sample"]): r for r in unprofiled}
    if len(timed) != 18 or len(unprofiled) != 18 or any(not r["bytes_verified"] for r in unprofiled):
        raise ValueError("Unprofiled control incomplete")
    for record in records:
        record["no_profile_elapsed_us"] = timed[(record["case"], record["steps"], record["round"], record["sample"])][
            "elapsed_us"
        ]
    samples = json.loads((output / "clock_samples.json").read_text(encoding="utf-8"))
    if len(records) != 18 or len(samples) != 24 or any(not r["bytes_verified"] for r in records):
        raise ValueError("Incomplete diagnostic workload")
    mapping = fit_alignment(root, samples)
    aligned = root / "ASCEND_PROFILER_OUTPUT/trace_view_aligned.json"
    if not aligned.exists():
        write_aligned_trace(Path(mapping["source"]), aligned, mapping)
    mapping["aligned_trace"] = str(aligned)
    (output / "clock_alignment.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    # Analyze exact raw Host decimals; aligned visualization's JSON serialization
    # must not introduce epoch-sized float rounding into Host nesting checks.
    counts = collections.Counter()
    transformed = (transform_event(e, mapping, counts) for e in events(Path(mapping["source"]), parse_float=Decimal))
    return analyze_events(transformed, records, mapping)


def analyze(output):
    results = [
        analyze_capture(output / f"{case}_{round_number:02d}")
        for case, round_number in (("serial", 1), ("parallel", 1), ("parallel", 2), ("serial", 2))
    ]
    return dict(
        rows=[row for result in results for row in result["rows"]],
        margin_us=max(result["margin_us"] for result in results),
        order_violations=sum(result["order_violations"] for result in results),
        aligned_trace="\n".join(result["aligned_trace"] for result in results),
        scope=results[0]["scope"],
    )


def render(result):
    rows = result["rows"]
    lines = [
        "真实native任务小规模组图排查；无模型；每轮固定预取1专家、按需6专家（每专家12.75MiB）。",
        "serial=单worker/单加载流；parallel=实际并行任务/双worker/双加载流；均为allocated/atomic/yield。",
        "两组均有NPU publish/strict wait；合成Add仅改变请求间设备计算量，不代表真实attention。",
        "每组3次预热；正反顺序各6次采集；含MSTX/profile开销，不作为Decode/TPOT收益。",
        "同进程先测无profiler/MSTX的整对过程，再采集分项；两阶段独立测量，用于检查采集扰动。",
        "拷贝按独占加载流顺序配对，核对4/24个拷贝及实际专家加载证据；未按时间包含猜测归属。",
        f"同次时钟校准通过；包络宽度+1us={result['margin_us']:.3f}us（非完整误差界）；无IQR。",
        "| 组 | 计算Add数 | 任务 | n | 提交μs | 同步μs | 同步APIμs | 同步CPUμs | 搬运总占用μs | 搬运结束→同步返回μs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["case"], row["steps"], row["kind"])].append(row)
    for (case, steps, kind), values in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0], item[0][2])):
        keys = ("submit_us", "sync_us", "api_wall_us", "cpu_us", "dma_batch_us", "tail_us")
        means = " | ".join(f"{statistics.mean(r[k] for r in values):.3f}" for k in keys)
        lines.append(f"| {case} | {steps} | {kind} | {len(values)} | {means} |")
    lines.extend(
        [
            "",
            "| 组 | Add数 | 实测计算跨度μs | 整对过程μs 无采集/采集 | 按需提交落在预取同步中 | "
            "其中预取搬运已完成 | 两同步重叠μs | 两轮预取同步μs |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for (case, steps, kind), values in sorted(grouped.items()):
        if kind != "prefetch":
            continue
        means = {
            key: statistics.mean(r[key] for r in values)
            for key in ("compute_span_us", "replay_us", "no_profile_replay_us", "sync_overlap_us")
        }
        rounds = "/".join(
            f"{statistics.mean(r['sync_us'] for r in values if r['round'] == index):.3f}" for index in (1, 2)
        )
        lines.append(
            f"| {case} | {steps} | {means['compute_span_us']:.3f} | "
            f"{means['no_profile_replay_us']:.3f}/{means['replay_us']:.3f} | "
            f"{sum(r['demand_starts_during_pf_sync'] for r in values)}/{len(values)} | "
            f"{sum(r['demand_after_pf_dma_before_sync'] for r in values)} | "
            f"{means['sync_overlap_us']:.3f} | {rounds} |"
        )
    overlap = [
        r
        for r in rows
        if r["case"] == "parallel" and r["kind"] == "prefetch" and r["steps"] > 0 and r["demand_starts_during_pf_sync"]
    ]
    lines.append(
        f"延后按需提交且仍处于预取同步内的样本：{len(overlap)}；"
        + ("已覆盖此时序条件。" if overlap else "时序覆盖不足，不能据此排除该条件下的问题。")
    )
    lines.append(f"设备搬运结束晚于同步返回且超过诊断余量：{result['order_violations']} 条。")
    if result["order_violations"]:
        lines.append("CROSS_CLOCK_UNRESOLVED：保留Host结果；尾部时间不能用于定因。")
    else:
        lines.append("MEASUREMENT_COMPLETE：测量/配对检查通过，不等于已复现原异常或已解决问题。")
    lines.extend(
        [
            "同步墙钟−CPU时间包含阻塞与被调度出去的时间，不能单独认定为驱动唤醒延迟。",
            "若未出现真实实验中的长尾，应回到短模型profile，不能据此排除模型/计算负载条件。",
            f"ALIGNED_TRACE={result['aligned_trace']}",
        ]
    )
    return "\n".join(lines) + "\n"
