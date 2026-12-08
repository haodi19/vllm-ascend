# SPDX-License-Identifier: Apache-2.0
"""Read existing serial native profiles to locate 2--4 ms loading-stream gaps."""

import argparse
import collections
import json
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import MAX_INTERVALS, events, fields
from export_moe_aligned_profile import aligned_trace_path
from verify_memcpy_gaps import read_offload_header, select_host_callbacks, select_loading_track

ROOT = Path(__file__).resolve().parents[1]
STAGES = frozenset(("host_callback", "synchronize", "load_submit", "expert_load_evidence"))
MAX_EXAMPLES = 20


def interval(event):
    start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
    if not start.is_finite() or not duration.is_finite() or duration < 0:
        raise ValueError("Invalid trace interval")
    return start, start + duration


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def coverage(intervals, start, end):
    return sum((max(Decimal(0), min(b, end) - max(a, start)) for a, b in merge(intervals)), Decimal(0))


def measure_gap(start, end, records):
    """Coordinate coverage only: no inference about copy ownership or CPU scheduling."""
    host = coverage([(r["start"], r["end"]) for r in records if r["stage"] == "host_callback"], start, end)
    sync = coverage([(r["start"], r["end"]) for r in records if r["stage"] == "synchronize"], start, end)
    submit = coverage([(r["start"], r["end"]) for r in records if r["stage"] == "load_submit"], start, end)
    return dict(
        gap_us=end - start,
        host_overlap_us=host,
        sync_overlap_us=sync,
        submit_overlap_us=submit,
        outside_host_us=end - start - host,
    )


def choose_trace(run, root=ROOT):
    if run is None:
        runs = []
        for prefix in ("native_serial_", "native_baseline_", "native_parallel_"):
            runs.extend(p for p in (root / "bench_results").glob(prefix + "*") if p.is_dir())
        if not runs:
            raise ValueError("No baseline run found under bench_results; pass --run <result directory>")
        run = max(runs, key=lambda p: p.stat().st_mtime_ns)
        print(f"AUTO_SELECTED_RUN={run}; newest run directory; no fallback to older runs", flush=True)
    run = run.resolve(strict=True)
    if run.is_file():
        return aligned_trace_path(run)
    if (run / "token5/baseline").is_dir():
        run = run / "token5/baseline"
    candidates = [
        p
        for p in run.rglob("trace_view.json")
        if p.parent.name == "ASCEND_PROFILER_OUTPUT" and not any(x in p.parts for x in ("retry_history", "token128"))
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one baseline trace under {run}, found {len(candidates)}; pass --run explicitly")
    return aligned_trace_path(candidates[0])


def read_exact(trace, key, host_pid):
    tasks, records = [], []
    for number, event in enumerate(events(trace, parse_float=Decimal), 1):
        if number % 500000 == 0:
            print(f"READ_EXACT events={number}", flush=True)
        if event.get("ph") != "X":
            continue
        pid, tid = str(event.get("pid")), str(event.get("tid"))
        name = str(event.get("name", ""))
        if (pid, tid) == key:
            tasks.append(interval(event))  # ALL tasks occupy the stream, including Transpose and waits.
        elif pid == host_pid and name.startswith("moe_offload/"):
            stage = name.split("|", 1)[0].removeprefix("moe_offload/")
            if stage in STAGES:
                meta = fields(event)
                if not meta.get("call", "").isdecimal():
                    raise ValueError("Host stage missing call identity")
                start, end = interval(event)
                records.append(dict(stage=stage, start=start, end=end, tid=tid, meta=meta))
        if len(tasks) + len(records) > MAX_INTERVALS:
            raise ValueError("Too many retained intervals; use a single token5 capture")
    callbacks = sorted((r for r in records if r["stage"] == "host_callback"), key=lambda r: r["start"])
    if not callbacks or any(b["start"] < a["end"] for a, b in zip(callbacks, callbacks[1:])):
        raise ValueError("Missing or overlapping Host callbacks; this diagnostic requires serial native")
    owners = {}
    for cb in callbacks:
        identity = (cb["tid"], cb["meta"]["call"])
        if identity in owners:
            raise ValueError("Duplicate Host callback identity")
        owners[identity] = cb
    for record in records:
        owner = owners.get((record["tid"], record["meta"]["call"]))
        if owner is None or not owner["start"] <= record["start"] <= record["end"] <= owner["end"]:
            raise ValueError("Host stage identity/nesting mismatch in exact decimal coordinates")
    return merge(tasks), records, callbacks


def emit(label, data):
    print(label + " " + json.dumps(data, ensure_ascii=False, default=str), flush=True)


def diagnose(trace):
    print(f"TRACE={trace}", flush=True)
    mapping = json.loads(trace.with_name("clock_alignment.json").read_text(encoding="utf-8"))
    emit(
        "CLOCK_SCOPE",
        {
            k: mapping.get(k)
            for k in ("status", "endpoint_mapping_envelope_width_us", "outside_calibration_span", "host_span_us")
        },
    )
    print("READ_HEADER: runtime stream identity; do not select stream by copy count", flush=True)
    markers = []
    counts, names, callbacks, _ = read_offload_header(trace, loading_streams=markers)
    _, host_pid = select_host_callbacks(callbacks)
    key = select_loading_track(counts, names, callbacks, markers, "auto")
    tasks, records, callbacks = read_exact(trace, key, host_pid)
    start, end = callbacks[0]["start"], callbacks[-1]["end"]
    gaps = [(a[1], b[0]) for a, b in zip(tasks, tasks[1:]) if b[0] > a[1]]
    inside = [(a, b) for a, b in gaps if a >= start and b <= end]
    target = [(a, b) for a, b in inside if Decimal(2000) <= b - a < Decimal(4000)]
    emit(
        "GAP_COUNTS",
        dict(
            stream=names[key],
            callbacks=len(callbacks),
            callback_window_us=end - start,
            full_capture_2_to_4ms=sum(2000 <= b - a < 4000 for a, b in gaps),
            callback_window_2_to_3ms=sum(2000 <= b - a < 3000 for a, b in inside),
            callback_window_3_to_4ms=sum(3000 <= b - a < 4000 for a, b in inside),
            callback_window_at_least_4ms=sum(b - a >= 4000 for a, b in inside),
            crossing_callback_window=sum(a < end and b > start and (a < start or b > end) for a, b in gaps),
        ),
    )
    metrics = [measure_gap(a, b, records) for a, b in target]
    emit(
        "ALL_TARGET_GAPS_COVERAGE_US",
        {
            k: sum((r[k] for r in metrics), Decimal(0))
            for k in ("gap_us", "host_overlap_us", "sync_overlap_us", "submit_overlap_us", "outside_host_us")
        },
    )
    grouped = collections.defaultdict(list)
    for record in records:
        grouped[record["tid"], record["meta"]["call"]].append(record)
    origin = tasks[0][0]
    for ordinal, ((a, b), metric) in enumerate(zip(target[:MAX_EXAMPLES], metrics[:MAX_EXAMPLES]), 1):
        emit("GAP", dict(index=ordinal, start_us=a, end_us=b, relative_start_us=a - origin, **metric))
        overlapping = [c for c in callbacks if c["start"] < b and c["end"] > a]
        before = [c for c in callbacks if c["end"] <= a]
        after = [c for c in callbacks if c["start"] >= b]
        nearby = before[-1:] + overlapping + after[:1]
        for cb in nearby[:8]:
            parts = grouped[cb["tid"], cb["meta"]["call"]]
            detail = dict(call=cb["meta"]["call"], layer=cb["meta"].get("layer"), kind=cb["meta"].get("kind"))
            for stage in ("host_callback", "load_submit", "synchronize"):
                selected = [p for p in parts if p["stage"] == stage]
                detail[stage + "_relative_to_gap_start_us"] = [[p["start"] - a, p["end"] - a] for p in selected]
            evidence = [p for p in parts if p["stage"] == "expert_load_evidence"]
            detail["loaded_experts"] = (
                len([x for x in evidence[0]["meta"].get("loaded", "").split(",") if x])
                if len(evidence) == 1 and "loaded" in evidence[0]["meta"]
                else None
            )
            emit("HOST_NEAR_GAP", detail)
        if len(nearby) > 8:
            print(f"HOST_EXAMPLES_OMITTED={len(nearby) - 8}", flush=True)
    print(f"EXAMPLES={min(len(target), MAX_EXAMPLES)}/{len(target)}; aggregates cover ALL target gaps.", flush=True)
    print(
        "Overlap with synchronize is a timeline observation, not proof of CPU descheduling or DMA completion. "
        "Task ownership is not inferred from timestamp containment. Cross-clock residuals remain; "
        "this is loading-stream inactivity, not whole-device idle.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    print("只读已有对齐profile；不运行模型/NPU，不写文件。保留精确小数时间戳；不改原统计。", flush=True)
    diagnose(choose_trace(args.run))


if __name__ == "__main__":
    main()
