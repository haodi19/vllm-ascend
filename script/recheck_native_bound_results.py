# SPDX-License-Identifier: Apache-2.0
"""Recover Host-only pair statistics and inventory failed clock probes offline."""

import argparse
import collections
import json
from pathlib import Path

from analyze_callback_gaps import events
from analyze_native_pair_process import MARKER, analyze_group, render_suite
from calibrate_moe_profiler_clock import MARKER_PREFIX

GROUPS = ("baseline", "prefetch2", "parallel2")
MAX_DETAILS = 24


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
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    print("只读已有profile和校准记录；不导入Torch、不启动模型/NPU；更新逐对JSON及原summary附表。", flush=True)
    return recheck(root)


if __name__ == "__main__":
    raise SystemExit(main())
