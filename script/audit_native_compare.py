# SPDX-License-Identifier: Apache-2.0
"""Read-only token128 audit. Never turn a failed profile into an accepted one."""

import argparse
import collections
import contextlib
import json
import sqlite3
import statistics
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import MAX_INTERVALS, events, fields
from analyze_native_pair_process import (
    SERIAL_PARALLEL_COMPARISONS,
    analyze,
    callback_identity,
    matched,
    verified_trailing_prefetch,
)
from export_moe_aligned_profile import DB_NAME
from recheck_native_bound_results import calibration_inventory

EXAMPLE_LIMIT = 4
HOST = "moe_offload/host_callback"
EXECUTION = "moe_offload/parallel_execution"
EVIDENCE = "moe_offload/expert_load_evidence"
SYNC = "moe_offload/synchronize"


def key(event):
    meta = fields(event)
    return str(event["pid"]), int(meta["call"]), int(meta["layer"]), meta["kind"], str(event["tid"])


def audit(items, samples):
    """Inspect callback identity separately from the original aggregate count check."""
    selected = []
    phases = collections.Counter()
    counts = collections.defaultdict(collections.Counter)

    def scan():
        for event in items:
            stage = str(event.get("name", "")).partition("|")[0]
            if stage in (HOST, EXECUTION, EVIDENCE, SYNC):
                if stage == EXECUTION:
                    phases[str(event.get("ph"))] += 1
                if event.get("ph") == "X" and fields(event).get("kind") in ("prefetch", "reactive"):
                    if len(selected) >= MAX_INTERVALS:
                        raise ValueError("too many Host events")
                    selected.append(event)
                    counts[stage][key(event)] += 1
            yield event

    clock = calibration_inventory(scan(), samples)
    hosts = [e for e in selected if e["name"].partition("|")[0] == HOST]
    pf = collections.Counter((k[0], k[2]) for k in map(key, hosts) if k[3] == "prefetch")
    demand = collections.Counter(
        key(e) for e in hosts if fields(e).get("parallel") == "1" and fields(e)["kind"] == "reactive"
    )
    by_layer = collections.Counter((k[0], k[2]) for k in demand.elements())
    markers = counts[EXECUTION]
    missing, extra = demand - markers, markers - demand
    host_ids = [callback_identity(e["pid"], e["tid"], fields(e)) for e in hosts]
    execution_ids = [
        callback_identity(e["pid"], e["tid"], fields(e)) for e in selected if e["name"].partition("|")[0] == EXECUTION
    ]
    tail = verified_trailing_prefetch(host_ids, execution_ids)
    info = dict(
        callbacks=len(hosts),
        prefetch=sum(pf.values()),
        parallel_demand=sum(demand.values()),
        execution=sum(markers.values()),
        execution_phases=dict(phases),
        missing=sum(missing.values()),
        extra=sum(extra.values()),
        duplicate_execution=sum(max(n - 1, 0) for n in markers.values()),
        missing_calls=sorted(missing)[:EXAMPLE_LIMIT],
        extra_calls=sorted(extra)[:EXAMPLE_LIMIT],
        layer_deltas=[(k, pf[k], by_layer[k]) for k in sorted(pf.keys() | by_layer.keys()) if pf[k] != by_layer[k]][
            :EXAMPLE_LIMIT
        ]
        if demand
        else [],
        missing_expert=sum((counts[HOST] - counts[EVIDENCE]).values()),
        missing_sync=sum((counts[HOST] - counts[SYNC]).values()),
        last_calls=[k[1:4] for k in sorted(host_ids)[-EXAMPLE_LIMIT:]],
        verified_tail=tail,
    )
    if samples:
        info["clock"] = {
            k: clock[k]
            for k in (
                "samples",
                "unique_complete_markers",
                "missing_count",
                "duplicate_count",
                "extra_count",
                "exact_count_candidate_count",
            )
        }
        info["clock"]["missing_first"] = clock["missing_first"][:EXAMPLE_LIMIT]
    return info, selected


def host_only(selected, expected, *, details=None):
    """Keep Host spans and load counts independent of missing parallel_execution markers."""
    rows = {stage: {} for stage in (HOST, EVIDENCE, SYNC)}
    for event in selected:
        stage = event["name"].partition("|")[0]
        if stage not in rows:
            continue
        identity = key(event)
        if identity in rows[stage]:
            raise ValueError(f"duplicate {stage} {identity}")
        start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
        if not start.is_finite() or not duration.is_finite() or duration < 0:
            raise ValueError(f"invalid Host timestamp {stage} {identity}")
        rows[stage][identity] = dict(event, ts=start, dur=duration)
    ids = sorted(k[1] for k in rows[HOST])
    if not ids or len(ids) != expected or ids != list(range(1, expected + 1)) or len({k[0] for k in rows[HOST]}) != 1:
        raise ValueError("incomplete or ambiguous Host call sequence")
    for stage in (EVIDENCE, SYNC):
        if rows[stage].keys() != rows[HOST].keys():
            raise ValueError(f"{stage} identities differ from callbacks")
        for identity, event in rows[stage].items():
            host = rows[HOST][identity]
            if not host["ts"] <= event["ts"] <= event["ts"] + event["dur"] <= host["ts"] + host["dur"]:
                raise ValueError(f"invalid nesting {stage} {identity}")
    # Reuse the original expert accounting. No missing execution marker is counted as zero reuse.
    execution = [e for e in selected if e["name"].partition("|")[0] == EXECUTION]
    demands = [k for k, e in rows[HOST].items() if k[3] == "reactive" and fields(e).get("parallel") == "1"]
    complete = bool(demands) and collections.Counter(demands) == collections.Counter(map(key, execution))
    if complete:
        rows[EXECUTION] = {key(e): e for e in execution}
    result = analyze(e for stage in rows.values() for e in stage.values())
    if details is not None:
        details["excluded"] = result["excluded"]
        if complete:
            details["inflight_reused"] = sum(p["inflight_reused"] for p in result["pairs"])
    for pair in result["pairs"]:
        pair.pop("inflight_reused", None)
        pair.pop("completed_fastpath", None)
    return result["pairs"]


def database_events(path):
    """Read a single exported Host table. Keep the DB thread identity opaque."""
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal")):
        raise ValueError("database has a WAL or journal")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        query = (
            "SELECT s.value, m.startNs, m.endNs, m.globalTid FROM MSTX_EVENTS m "
            "JOIN STRING_IDS s ON s.id=m.message WHERE s.value LIKE 'moe_offload/%'"
        )
        for name, start, end, tid in db.execute(query):
            if name.partition("|")[0] not in (HOST, EVIDENCE, SYNC, EXECUTION):
                continue
            if not isinstance(start, int) or not isinstance(end, int) or tid is None:
                raise ValueError("incomplete MSTX row")
            yield dict(
                name=name, ph="X", pid="db", tid=str(tid), ts=Decimal(start) / 1000, dur=Decimal(end - start) / 1000
            )


def recover_db(trace, selected, expected):
    paths = [p for p in trace.parent.iterdir() if DB_NAME.fullmatch(p.name)]
    if len(paths) != 1:
        raise ValueError(f"expected one exported profiler DB, found {len(paths)}")
    info, recovered = audit(database_events(paths[0]), [])
    print("DB_HOST", paths[0].name, info["callbacks"], "/", expected, flush=True)

    # Never splice events across sources. Verify common call identities and
    # exact durations before using the DB as an independent Host timeline.
    def signature(event):
        return event["name"], Decimal(str(event["dur"]))

    if not selected or collections.Counter(map(signature, selected)) - collections.Counter(map(signature, recovered)):
        raise ValueError("trace and database event identities or durations disagree")
    return recovered


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_group(folder, *, timing_folder=None):
    native = folder / "native"
    traces = list((folder / "profile").rglob("trace_view.json"))
    if len(traces) != 1:
        raise ValueError(f"expected one profile, got {len(traces)}")
    trace = traces[0]
    counters = read(native / "profile_counters.json")
    clock = native / "clock_samples.json"
    samples = read(clock) if clock.exists() else []
    info, selected = audit(
        events(trace, parse_float=Decimal), samples.get("samples", []) if isinstance(samples, dict) else samples
    )
    print("AUDIT", folder.name, "expected=", counters["count"], json.dumps(info), flush=True)
    if any(counters[k] for k in ("mstx_errors", "errors", "dropped")):
        raise ValueError("runtime reported missing or failed markers")
    timed = read((timing_folder or folder) / "native/timing_result.json")["stream_samples"]
    captured = read(native / "profile_samples.json")
    if (
        len(captured) != 1
        or not timed
        or any((s["digest"], s["usage"]) != (captured[0]["digest"], captured[0]["usage"]) for s in timed)
    ):
        raise ValueError("profile output mismatch")
    if info["callbacks"] != counters["count"]:
        selected = recover_db(trace, selected, counters["count"])
    details = {}
    pairs = host_only(selected, counters["count"], details=details)
    scope = "HOST_PARTIAL" if details["excluded"].get("unpaired_prefetch") else "HOST_ONLY"
    requested = sum(len(p["requested"]) for p in pairs)
    hits = sum(p["old_hits"] + p["supplied"] for p in pairs)
    print(
        f"{scope} {folder.name} pairs={len(pairs)} overlap={sum(p['overlap_us'] > 0 for p in pairs)} "
        f"hits={hits}/{requested} mean_us={statistics.mean(p['span_us'] for p in pairs):.3f} {details}"
    )
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--baseline-source", type=Path, help="Supplementary baseline profile, checked against original timing output"
    )
    args = parser.parse_args()
    root = args.root / "token128"
    print("只读现有数据，仅核对 Host 配对，不修改 profile、计时或验收结果。")
    for serial, parallel in SERIAL_PARALLEL_COMPARISONS:
        folders = [root / serial, root / parallel]
        if all((folder / "native/profile_report.json").is_file() for folder in folders):
            continue
        results = []
        for folder in folders:
            source = args.baseline_source if folder.name == "baseline" and args.baseline_source else folder
            print("READ", source, flush=True)
            try:
                results.append(inspect_group(source, timing_folder=folder))
            except (OSError, KeyError, TypeError, ValueError, ArithmeticError, sqlite3.Error) as exc:
                print("HOST_UNAVAILABLE", folder.name, str(exc)[:250])
        if len(results) == 2:
            route = [[(p["layer"], p["requested"]) for p in ps] for ps in results]
            comparison = matched(*results)
            if comparison["before"]:
                comparison["reduction_pct"] = round(100 * (1 - comparison["after"] / comparison["before"]), 3)
            print("MATCHED_HOST_US", serial, parallel, "same_demand=", route[0] == route[1], comparison)


if __name__ == "__main__":
    main()
