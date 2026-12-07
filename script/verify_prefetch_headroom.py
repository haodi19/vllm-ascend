# SPDX-License-Identifier: Apache-2.0
"""Offline partial-capture pairing and prefetch overrun bounds; no timestamp edits."""

import argparse
import bisect
import collections
import json
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import events
from analyze_prefetch_compute_overlap import consumer_boundary
from diagnose_mte_wait_timeline import read_trace, record, task_pairs
from inspect_moe_profile import _stats


def match_hosts(hosts, pairs, margin):
    """Match only unique causal-window candidates, never shift ordinal indexes."""
    starts = [p[0]["start"] for p in pairs]
    candidates = {}
    owners = collections.Counter()
    for h in hosts:
        matches = []
        stop = bisect.bisect_right(starts, h["start"] + margin)
        # Previous publish cannot still own a Host beginning after the next
        # publish on this serial handshake stream, except within clock margin.
        begin = max(0, bisect.bisect_left(starts, h["start"] - margin) - 1)
        for i in range(begin, stop):
            pub, wait = pairs[i]
            sync = h["sync"]
            if sync and sync["end"] <= wait["end"] + margin and h["start"] <= wait["end"] + margin:
                matches.append(i)
        candidates[h["index"]] = matches
        owners.update(matches)
    return {idx: v[0] for idx, v in candidates.items() if len(v) == 1 and owners[v[0]] == 1}, candidates


def bounds_summary(rows, margin):
    groups = collections.Counter()
    overrun_low, overrun_high = [], []
    for row in rows:
        if "readiness_bounds" not in row:
            groups["unmapped"] += 1
            continue
        low, high = row["readiness_bounds"]
        # Positive overrun means prefetch finishes AFTER compute readiness.
        low, high = row["prefetch_end"] - high - margin, row["prefetch_end"] - low + margin
        groups["prefetch_late" if low > 0 else "prefetch_not_late" if high < 0 else "uncertain"] += 1
        overrun_low.append(max(0, low))
        overrun_high.append(max(0, high))
    n = len(rows)
    return dict(total=n, counts=dict(groups),
                percentages={k: 100 * groups[k] / n if n else None for k in
                             ("prefetch_late", "prefetch_not_late", "uncertain", "unmapped")},
                overrun_lower_us=_stats(overrun_low), overrun_upper_us=_stats(overrun_high))


def analyze(path):
    clock = json.loads(path.with_name("clock_alignment.json").read_text(encoding="utf-8"))
    if clock.get("status") != "calibration_validated" or clock.get("calibration_layout") != "model_request_brackets":
        raise ValueError("missing same-capture validated clock brackets")
    if Path(clock["aligned_trace"]).resolve() != path.resolve():
        raise ValueError("clock metadata belongs to another trace")
    origin = Decimal(clock["trace_origin_us"])
    margin = max(map(float, clock["endpoint_mapping_envelope_width_us"])) + 1
    span = list(map(float, clock["host_span_us"]))
    data = read_trace(path, time_origin=origin)
    if data["issues"] or data["invalid_kinds"]:
        raise ValueError(f"invalid Host identities/nesting: {data['issues']}")
    streams = {}
    for stream, tasks in data["tasks"].items():
        pairs, reason = task_pairs(tasks, 1)
        if reason != "ok":
            raise ValueError(f"malformed device handshake {stream}: {reason}")
        streams[stream] = pairs
    if len(streams) != 2:
        raise ValueError(f"need two handshake streams, found {len(streams)}")
    keys = list(streams)
    matches = {(kind, stream): match_hosts(data["groups"][kind], streams[stream], margin)[0]
               for kind in ("prefetch", "reactive") for stream in keys}
    assignments = []
    for a, b in (keys, keys[::-1]):
        score = len(matches["prefetch", a]) + len(matches["reactive", b])
        if matches["prefetch", a] and matches["reactive", b]:
            assignments.append((score, a, b))
    assignments.sort(reverse=True)
    if not assignments or (len(assignments) > 1 and assignments[0][0] == assignments[1][0]):
        raise ValueError("ambiguous stream roles from causal windows")
    _, pf_stream, demand_stream = assignments[0]
    pf_match, demand_match = matches["prefetch", pf_stream], matches["reactive", demand_stream]
    tasks = [record(e, i, time_origin=origin) for i, e in enumerate(events(path, parse_float=Decimal))
             if e.get("ph") == "X" and (str(e.get("pid")), str(e.get("tid"))) == demand_stream]
    tasks.sort(key=lambda t: (t["start"], t["index"]))
    positions = {t["index"]: i for i, t in enumerate(tasks)}
    rows = []
    for left, right in zip(data["all_hosts"], data["all_hosts"][1:]):
        if (left["context"]["kind"], right["context"]["kind"]) != ("prefetch", "reactive"):
            continue
        if left["context"]["layer"] != right["context"]["layer"]:
            continue
        row = dict(layer=left["context"]["layer"], prefetch_call=left["context"]["call"],
                   reactive_call=right["context"]["call"], prefetch_end=left["end"])
        rows.append(row)
        pi, ri = pf_match.get(left["index"]), demand_match.get(right["index"])
        if pi is None or ri is None:
            row["reason"] = "no_unique_causal_window_match"
            continue
        pub, _ = streams[demand_stream][ri]
        start = positions[streams[demand_stream][ri - 1][1]["index"]] + 1 if ri else 0
        segment = tasks[start:positions[pub["index"]]]
        boundary, reason = consumer_boundary(segment)
        if boundary is None:
            row.update(reason=reason, tail_names=[t["name"] for t in segment[-8:]])
            continue
        compute, join = boundary
        pf_wait = streams[pf_stream][pi][1]
        low, high = compute["end"], min(join["start"], pf_wait["start"])
        if join["end"] + 1 < pf_wait["end"] or not span[0] <= low <= high <= span[1]:
            row["reason"] = "invalid_device_boundary_or_outside_calibration"
            continue
        row.update(readiness_bounds=[low, high], compute_name=compute["name"],
                   publish_index=pub["index"], prefetch_wait_index=pf_wait["index"])
    return dict(source=str(path), margin_us=margin,
                pairing_basis="unique causal windows with clock envelope; conditional, not independent IDs",
                stream_roles=dict(prefetch=list(pf_stream), reactive=list(demand_stream)),
                host_counts={k: len(v) for k, v in data["groups"].items()},
                device_pair_counts={str(k): len(v) for k, v in streams.items()},
                matched_counts=dict(prefetch=len(pf_match), reactive=len(demand_match)),
                reasons=dict(collections.Counter(r["reason"] for r in rows if "reason" in r)), rows=rows,
                direct=bounds_summary(rows, 0), conservative=bounds_summary(rows, margin))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    lines = ["PREFETCH_HEADROOM: positive overrun = prefetch ends AFTER compute readiness.",
             "Partial matching uses aligned causal windows, not equal counts. Original reports/timestamps unchanged.",
             "Clock envelope is a sensitivity bound, not certified physical clock accuracy.",
             "Overrun mean/P95 intervals include zero overruns, over mapped samples only; unknowns are excluded.",
             "| tokens/cap | mode | n | prefetch not late % | prefetch late % | uncertain % | unmapped % | "
             "overrun mean bounds us | overrun P95 bounds us |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    failed = False
    for tokens in (5, 128):
        for case in ("baseline", "prefetch2", "prefetch3", "prefetch4", "prefetch6", "prefetch8"):
            folder = args.root / f"token{tokens}" / case
            if not folder.exists():
                continue
            print(f"START token{tokens}/{case}", flush=True)
            try:
                traces = list((folder / "profile").rglob("trace_view.json"))
                if len(traces) != 1:
                    raise ValueError(f"expected one trace, found {len(traces)}")
                result = analyze(traces[0])
                (folder / "prefetch_headroom.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                for mode in ("direct", "conservative"):
                    s = result[mode]
                    pct = s["percentages"]
                    lo, hi = s["overrun_lower_us"], s["overrun_upper_us"]
                    columns = ("prefetch_not_late", "prefetch_late", "uncertain", "unmapped")
                    percentages = " | ".join(str(pct[k]) for k in columns)
                    lines.append(f"| {tokens}/{case} | {mode} | {s['total']} | {percentages} | "
                                 f"{lo.get('mean_us')} .. {hi.get('mean_us')} | "
                                 f"{lo.get('p95_us')} .. {hi.get('p95_us')} |")
                lines.append(f"AUDIT {tokens}/{case}: hosts={result['host_counts']}; "
                             f"device={result['device_pair_counts']}; matched={result['matched_counts']}; "
                             f"reasons={result['reasons']}; margin_us={result['margin_us']}")
            except (ValueError, KeyError, OSError) as exc:
                failed = True
                lines.append(f"UNAVAILABLE {tokens}/{case}: {exc}")
    report = "\n".join(lines) + "\n"
    summary = args.root / "summary.txt"
    marker = "\nPREFETCH_HEADROOM_RECHECK\n"
    old = summary.read_text(encoding="utf-8") if summary.exists() else ""
    summary.write_text(old.split(marker)[0] + marker + report, encoding="utf-8")
    print(report, flush=True)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
