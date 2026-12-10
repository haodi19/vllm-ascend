# SPDX-License-Identifier: Apache-2.0
"""Recover Host-only pair statistics and inventory failed clock probes offline."""

import argparse
import collections
import json
import sqlite3
from decimal import Decimal, InvalidOperation
from pathlib import Path

from analyze_callback_gaps import events
from analyze_native_pair_process import MARKER, analyze_group, render_suite
from calibrate_moe_profiler_clock import MARKER_PREFIX
from inspect_moe_profiler_clocks import mstx_db_paths, read_mstx_tables

GROUPS = ("baseline", "prefetch2", "parallel2")
MAX_DETAILS = 24
SOURCE_MARKER = "\nMSTX_SOURCE_AUDIT\n"


def complete_db_rows(rows):
    valid = []
    for row in rows:
        try:
            start, end = Decimal(str(row[1])), Decimal(str(row[2]))
            if start.is_finite() and end.is_finite() and start >= 0 and end >= start:
                valid.append(row)
        except InvalidOperation:
            continue
    return valid


def source_inventory(capture, samples):
    """Inspect existing parsed MSTX databases, never reparse or change a capture."""
    records = []
    expected = {f"{MARKER_PREFIX}{row['sample']}" for row in samples}
    paths = mstx_db_paths(capture)
    for path in paths:
        try:
            clocks = read_mstx_tables(path, prefix=MARKER_PREFIX)
            callbacks = read_mstx_tables(path)
            if not clocks:
                records.append(dict(path=str(path), status="unsupported_tables"))
            for table, rows in clocks.items():
                valid = complete_db_rows(rows)
                names = collections.Counter(row[0] for row in valid)
                host = callbacks.get(table, [])
                records.append(
                    dict(
                        path=str(path),
                        table=table,
                        calibration_rows=len(rows),
                        complete_calibration_rows=len(valid),
                        unique_complete_calibration=len(names),
                        missing_count=len(expected - names.keys()),
                        missing_first=sorted(expected - names.keys())[:MAX_DETAILS],
                        duplicates=sum(n > 1 for n in names.values()),
                        callback_rows=len(host),
                        complete_callback_rows=len(complete_db_rows(host)),
                        expected_calibration_complete=bool(expected)
                        and expected <= names.keys()
                        and all(names[name] == 1 for name in expected),
                    )
                )
        except (OSError, ValueError, sqlite3.Error) as exc:
            records.append(dict(path=str(path), status="unavailable", error=f"{type(exc).__name__}: {exc}"))
    return dict(
        databases=len(paths),
        records=records,
        scope="Existing parsed databases only; absent rows do not prove raw binary data was lost.",
    )


def audit_sources(root):
    notes = []
    for group in GROUPS:
        folder = root / "token128" / group
        if not folder.exists() or (folder / "native/profile_report.json").exists():
            continue
        try:
            traces = list((folder / "profile").rglob("trace_view.json"))
            if len(traces) != 1:
                raise ValueError(f"expected one trace, found {len(traces)}")
            payload = json.loads((folder / "native/clock_samples.json").read_text(encoding="utf-8"))
            samples = payload["samples"] if isinstance(payload, dict) else payload
            data = source_inventory(traces[0].parent.parent, samples)
            notes.append(f"MSTX_SOURCE {group}: " + json.dumps(data, ensure_ascii=False))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"MSTX_SOURCE_UNAVAILABLE {group}: {exc}")
    report = SOURCE_MARKER + "\n".join(notes) + "\n"
    report += "数据库完整则继续离线恢复导出；数据库也缺失则需检查原始采集，不能伪造标记或接受残缺样本。\n"
    path = root / "summary.txt"
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(original.split(SOURCE_MARKER)[0] + report, encoding="utf-8")
    print(report + f"SUMMARY_FILE={path}", flush=True)


def calibration_inventory(items, samples):
    """Report the exact marker/count checks used by fit_alignment, without relaxing them."""
    processes, markers = {}, collections.Counter()
    marker_phases, adds = collections.Counter(), collections.Counter()
    for event in items:
        name, pid = str(event.get("name", "")), str(event.get("pid"))
        phase = event.get("ph")
        if phase == "M" and name == "process_name":
            processes[pid] = event.get("args", {}).get("name", "")
        if name.startswith(MARKER_PREFIX):
            marker_phases[str(phase)] += 1
            if phase == "X":
                markers[name] += 1
        elif phase == "X" and "add" in name.lower():
            adds[pid, str(event.get("tid")), name] += 1
    expected = {f"{MARKER_PREFIX}{row['sample']}" for row in samples}
    hardware = {pid for pid, name in processes.items() if str(name).strip().lower() == "ascend hardware"}
    lanes = [dict(pid=pid, tid=tid, name=name, count=n) for (pid, tid, name), n in adds.items() if pid in hardware]
    candidates = [lane for lane in lanes if lane["count"] == len(samples)]
    missing, extra = sorted(expected - markers.keys()), sorted(markers.keys() - expected)
    duplicate = {name: n for name, n in markers.items() if n != 1}
    return dict(
        samples=len(samples),
        sample_phases=dict(collections.Counter(row.get("phase") for row in samples)),
        sample_sequence_valid=[row["sample"] for row in samples] == list(range(len(samples))),
        hardware_pids=sorted(hardware),
        marker_event_phases=dict(marker_phases),
        unique_complete_markers=len(markers),
        missing_count=len(missing),
        missing_first=missing[:MAX_DETAILS],
        extra_count=len(extra),
        extra_first=extra[:MAX_DETAILS],
        duplicate_count=len(duplicate),
        duplicate_first=dict(list(duplicate.items())[:MAX_DETAILS]),
        exact_count_candidates=candidates[:MAX_DETAILS],
        exact_count_candidate_count=len(candidates),
        add_lane_count=len(lanes),
        add_lanes=sorted(lanes, key=lambda lane: abs(lane["count"] - len(samples)))[:MAX_DETAILS],
        scope="Inventory only; no clock fitted, no timestamps changed, no alignment accepted.",
    )


def recheck(root):
    notes, failed = [], False
    for group in GROUPS:
        folder = root / "token128" / group
        if not folder.exists():
            continue
        print(f"HOST_ONLY {group} START", flush=True)
        try:
            result = analyze_group(folder)
            notes.append(f"HOST_ONLY {group}: pairs={len(result['pairs'])}; excluded={result['excluded']}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failed = True
            notes.append(f"HOST_ONLY_UNAVAILABLE {group}: {type(exc).__name__}: {exc}")
        # Successful groups already have accepted alignment evidence; inspect the failed group only.
        if (folder / "native/profile_report.json").exists():
            continue
        try:
            traces = list((folder / "profile").rglob("trace_view.json"))
            if len(traces) != 1:
                raise ValueError(f"expected one trace, found {len(traces)}")
            payload = json.loads((folder / "native/clock_samples.json").read_text(encoding="utf-8"))
            samples = payload["samples"] if isinstance(payload, dict) else payload
            print(f"CALIBRATION_INVENTORY {group} START", flush=True)
            inventory = calibration_inventory(events(traces[0]), samples)
            notes.append(f"CALIBRATION_SOURCE {group}: {traces[0]}")
            notes.append(f"CALIBRATION_INVENTORY {group}: " + json.dumps(inventory, ensure_ascii=False))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failed = True
            notes.append(f"CALIBRATION_INVENTORY_UNAVAILABLE {group}: {type(exc).__name__}: {exc}")
    report = render_suite(root)
    report += "\nOFFLINE_HOST_RECOVERY_AND_CLOCK_INVENTORY\n" + "\n".join(notes) + "\n"
    report += "仅恢复Host同层过程/缓存计数；原设备时间轴未修复，原profile失败状态保持不变。\n"
    summary = root / "summary.txt"
    original = summary.read_text(encoding="utf-8") if summary.exists() else ""
    summary.write_text(original.split(MARKER)[0] + report, encoding="utf-8")
    print(report + f"SUMMARY_FILE={summary}", flush=True)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--source-audit-only", action="store_true", help="Read existing MSTX databases; no large trace rescan"
    )
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.source_audit_only:
        print("只读既有MSTX数据库；不扫描大trace、不启动解析器/模型/NPU；结果合入原summary。", flush=True)
        audit_sources(root)
        return 0
    print("只读已有profile和校准记录；不导入Torch、不启动模型/NPU；更新逐对JSON及原summary附表。", flush=True)
    return recheck(root)


if __name__ == "__main__":
    raise SystemExit(main())
