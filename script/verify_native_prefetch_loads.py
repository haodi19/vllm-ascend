# SPDX-License-Identifier: Apache-2.0
"""Read capture-only native expert evidence; append counts to the suite summary."""

import argparse
import json
from pathlib import Path

MARKER = "\nNATIVE_PREFETCH_LOAD_VERIFICATION\n"


def hit_statistics(pairs):
    requested = hits = useful = 0
    for pair in pairs:
        need = set(pair["requested"])
        missing = set(pair["reactive_loaded"])
        supplied = set(pair["useful"])
        if not missing <= need or not supplied <= need - missing:
            raise ValueError("inconsistent demand/hit evidence")
        pair["demand_hits"] = len(need - missing)
        pair["demand_hit_rate"] = len(need - missing) / len(need) if need else None
        requested += len(need)
        hits += len(need - missing)
        useful += len(supplied)
    return dict(requested=requested, hits=hits, prefetch_hits=useful,
                other_hits=hits - useful, hit_pct=100 * hits / requested if requested else None,
                prefetch_hit_pct=100 * useful / requested if requested else None)


def analyze(events):
    records = {}
    for event in events:
        name = event.get("name", "")
        if not name.startswith("moe_offload/expert_load_evidence|") or event.get("ph") not in ("X", "B"):
            continue
        fields = dict(part.split("=", 1) for part in name.split("|")[1:])
        call = int(fields["call"])
        if call in records:
            raise ValueError("duplicate call ID: multiple captures/processes cannot be merged")
        for key in ("requested", "loaded", "evicted"):
            fields[key] = {int(x) for x in fields[key].split(",") if x}
        fields["bytes"] = int(fields["bytes"])
        records[call] = fields
    if not records:
        raise ValueError("no native expert evidence; capture with the updated extension")
    pending = {}
    pairs = []
    unmatched_reactive = 0
    for call, row in sorted(records.items()):
        layer = row["layer"]
        if row["kind"] == "prefetch":
            if layer in pending:
                raise ValueError("two prefetches without an intervening demand")
            pending[layer] = (call, row)
        else:
            if layer not in pending:
                unmatched_reactive += 1
                continue
            pf_call, pf = pending.pop(layer)
            useful = pf["loaded"] & row["requested"]
            if useful & row["loaded"]:
                raise ValueError("prefetched expert reloaded before paired demand; inspect mapping")
            pairs.append(dict(layer=layer, prefetch_call=pf_call, reactive_call=call,
                              requested=sorted(row["requested"]), prefetch_loaded=sorted(pf["loaded"]),
                              useful=sorted(useful), unused_this_demand=sorted(pf["loaded"] - useful),
                              reactive_loaded=sorted(row["loaded"]), prefetch_evicted=sorted(pf["evicted"]),
                              prefetch_bytes=pf["bytes"], reactive_bytes=row["bytes"]))
    if not pairs:
        raise ValueError("no complete prefetch/demand pairs")
    stats = {key: sum(len(p[key]) for p in pairs) for key in
             ("prefetch_loaded", "useful", "unused_this_demand", "reactive_loaded")}
    stats.update(pairs=len(pairs), unmatched_prefetch=len(pending), unmatched_reactive=unmatched_reactive,
                 prefetch_bytes=sum(p["prefetch_bytes"] for p in pairs),
                 reactive_bytes=sum(p["reactive_bytes"] for p in pairs))
    return stats, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--saved-pairs", action="store_true", help="Read existing small verification JSON only")
    args = parser.parse_args()
    lines = ["Native paired expert loads; profile requests only, not timed requests.",
             "Counts are per-call unique experts, summed across matched layer visits.",
             "Unused means unused by the paired demand, not necessarily useless to future steps.",
             "| tokens | case | pairs | prefetch loads | used by demand | unused by demand | demand loads | H2D MiB |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    failed = False
    for tokens in (5, 128):
        workloads = {}
        for case in ("baseline", "prefetch2", "prefetch3", "prefetch4", "prefetch6", "prefetch8"):
            folder = args.root / f"token{tokens}" / case
            if not folder.exists():
                continue
            try:
                saved = folder / "prefetch_load_verification.json"
                if args.saved_pairs:
                    data = json.loads(saved.read_text(encoding="utf-8"))
                    stats, pairs, source = data["stats"], data["pairs"], data["source"]
                else:
                    traces = list((folder / "profile").rglob("trace_view.json"))
                    if len(traces) != 1:
                        raise ValueError(f"expected one profile trace, found {len(traces)}")
                    data = json.loads(traces[0].read_text(encoding="utf-8"))
                    stats, pairs = analyze(data if isinstance(data, list) else data["traceEvents"])
                    source = str(traces[0])
                hits = hit_statistics(pairs)
                stats.update(hits)
                workloads[case] = [(p["layer"], p["requested"]) for p in pairs]
                (folder / "prefetch_load_verification.json").write_text(
                    json.dumps(dict(source=source, stats=stats, pairs=pairs), indent=2), encoding="utf-8")
                s = stats
                lines.append(f"| {tokens} | {case} | {s['pairs']} | {s['prefetch_loaded']} | {s['useful']} | "
                             f"{s['unused_this_demand']} | {s['reactive_loaded']} | "
                             f"{(s['prefetch_bytes'] + s['reactive_bytes']) / 2**20:.3f} |")
                lines.append(f"Unpaired {tokens}/{case}: prefetch={s['unmatched_prefetch']}, "
                             f"reactive={s['unmatched_reactive']} (excluded from paired totals).")
                lines.append(f"HIT_RATE token{tokens}/{case}: demand={hits['requested']}; "
                             f"hits={hits['hits']}; hit_pct={hits['hit_pct']}; "
                             f"prefetch_hits={hits['prefetch_hits']}; "
                             f"prefetch_hit_pct={hits['prefetch_hit_pct']}; other_hits={hits['other_hits']}")
            except (ValueError, KeyError, OSError) as exc:
                failed = True
                lines.append(f"UNAVAILABLE {tokens}/{case}: {exc}")
        if "baseline" in workloads:
            for case in workloads:
                if case != "baseline":
                    lines.append(f"token{tokens}/{case} SAME_LAYER_DEMAND_SEQUENCE="
                                 f"{workloads['baseline'] == workloads[case]}; "
                                 "if False, aggregate counts alone cannot establish load reduction "
                                 "on identical routing.")
    report = MARKER + "\n".join(lines) + "\n"
    summary = args.root / "summary.txt"
    original = summary.read_text(encoding="utf-8") if summary.exists() else ""
    summary.write_text(original.split(MARKER)[0] + report, encoding="utf-8")
    print(report)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
