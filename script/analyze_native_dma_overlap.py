# SPDX-License-Identifier: Apache-2.0
"""Compare loading-stream occupancy in matched native Host windows, without an NPU."""

import argparse
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import fmean, pstdev

from analyze_callback_gaps import MAX_INTERVALS, events, fields
from analyze_native_pair_process import DECOMPOSITION_TOLERANCE_US, work_key
from analyze_native_parallel_gain import MULTI_ROWS, early_submission, load_case, read, timeline
from analyze_native_prediction_gain import report as prediction_report
from diagnose_native_long_bubbles import interval
from diagnose_native_synchronize import Activity
from export_moe_aligned_profile import aligned_trace_path
from verify_memcpy_gaps import read_offload_header, select_loading_track

ROLES = ("prefetch", "demand")
SHIFTS = (-1, 0, 1)
CAPS = (2, 3)
TOKENS = 128
ZERO = Decimal(0)
HEADER = (
    "只读同次校准通过的 token128 采集，按层、命中和加载工作量匹配。单位 μs/对，含零加载。",
    "设备 MEMCPY 为指定加载流的时间线占用，双流交集按同层两段提交至同步返回的公共窗口统计。",
    "同步=MEMCPY+其他任务+空闲。尾空闲为最后一个可见流任务结束至同步返回，计入空闲。无可见任务另列。",
    "窗口不证明任务归属、物理带宽、驱动锁或唤醒原因。敏感性为两组各自平移 ±(校准包络宽度+1μs) 与原值的组合。",
)


def calibration(trace):
    """Require a verified, bracketed same-capture alignment."""
    mapping = read(trace.with_name("clock_alignment.json"))
    widths = [Decimal(str(v)) for v in mapping["endpoint_mapping_envelope_width_us"]]
    origin = Decimal(mapping["trace_origin_us"])
    bounds = [origin + Decimal(str(v)) for v in mapping["host_span_us"]]
    if (
        mapping["calibration_layout"] != "model_request_brackets"
        or len(widths) != 2
        or len(bounds) != 2
        or not all(v.is_finite() for v in widths + bounds)
        or min(widths) < 0
        or bounds[0] >= bounds[1]
    ):
        raise ValueError("invalid model capture calibration")
    return bounds, max(widths) + 1, set(map(str, mapping["device_pids"]))


def scan(trace, pid, parallel, device_pids):
    """Read only task intervals on the runtime-identified streams plus Host stage boundaries."""
    markers = []
    counts, names, callbacks, _ = read_offload_header(trace, loading_streams=markers)
    keys = {}
    for role in ROLES if parallel else ("serial",):
        records = [r for r in markers if r.get("role") == role] if parallel else markers
        keys[role] = select_loading_track(counts, names, callbacks, records, "auto")
    if len(set(keys.values())) != len(keys) or {k[0] for k in keys.values()} != device_pids:
        raise ValueError("loading streams are ambiguous or outside the calibrated device")
    spans, copies = {k: [] for k in keys.values()}, {k: [] for k in keys.values()}
    host, candidates = {}, {}
    retained = 0
    for event in events(trace, parse_float=Decimal):
        if event.get("ph") != "X":
            continue
        track = str(event.get("pid")), str(event.get("tid"))
        name = str(event.get("name", ""))
        if track in spans:
            span = interval(event)
            spans[track].append(span)
            if "MEMCPY" in name.upper():
                copies[track].append(span)
        elif track[0] == pid and name.startswith("moe_offload/synchronize|"):
            meta = fields(event)
            call = int(meta["call"])
            if call in host:
                raise ValueError(f"duplicate synchronize {call}")
            host[call] = (int(meta["layer"]), meta["kind"], *interval(event))
        elif track[0] == pid and name.startswith("moe_offload/expert_load_evidence|"):
            meta = fields(event)
            if meta["kind"] != "prefetch":
                continue
            call = int(meta["call"])
            if call in candidates:
                raise ValueError(f"duplicate prefetch evidence {call}")
            candidates[call] = (int(meta["layer"]), {int(x) for x in meta["requested"].split(",") if x})
        else:
            continue
        retained += 1
        if retained > MAX_INTERVALS:
            raise ValueError("too many retained intervals")
    tracks = {role: (Activity(spans[k]), Activity(copies[k])) for role, k in keys.items()}
    if not parallel:
        tracks = dict.fromkeys(ROLES, tracks["serial"])
    info = {role: dict(name=names[k], tasks=len(spans[k]), copies=len(copies[k])) for role, k in keys.items()}
    return host, tracks, info, candidates


def prediction_stats(pairs, candidates):
    """Visit-local unique IDs, counted once per visit even if multiple rows predict them."""
    requested = predicted = correct = loaded = used = 0
    for p in pairs:
        layer, forecast = candidates[p["prefetch_call"]]
        demand, copies = set(p["requested"]), set(p["prefetch_loaded"])
        if layer != p["layer"] or not copies <= forecast or len(copies & demand) != p["supplied"]:
            raise ValueError("inconsistent prefetch candidates and loads")
        requested += len(demand)
        predicted += len(forecast)
        correct += len(demand & forecast)
        loaded += len(copies)
        used += len(copies & demand)
    return dict(requested=requested, predicted=predicted, correct=correct, loaded=loaded, used=used)


def ratio(n, d):
    return f"{n}/{d} ({100 * n / d:.2f}%)" if d else "—"


def windows(pair, host, tracks, bounds, margin):
    """Recover submit start from validated Host durations without rounding epoch timestamps."""
    result = {}
    for role in ROLES:
        call = pair[f"{role}_call"]
        layer, kind, sync, end = host[call]
        cost = pair[f"{role}_cost"]
        if "error" in cost:
            raise ValueError(f"invalid Host stages {call}: {cost['error']}")
        submit = sync - Decimal(str(cost["submit"])) - Decimal(str(cost["before_sync"]))
        if (
            layer != pair["layer"]
            or kind != ("reactive" if role == "demand" else "prefetch")
            or not bounds[0] <= submit <= sync <= end <= bounds[1]
            or abs(float(end - sync) - pair[f"{role}_sync_us"]) > DECOMPOSITION_TOLERANCE_US
        ):
            raise ValueError(f"uncalibrated or mismatched Host window at call {call}")
        if pair[f"{role}_loaded"] and not tracks[role][1].duration(submit - margin, end + margin):
            raise ValueError(f"missing device MEMCPY around nonempty {role} call {call}")
        result[role] = submit, sync, end
    return result


def partition(activity, copies, start, end):
    """Measure union occupancy. A fully empty window has no observed completion boundary."""
    tasks = activity.pieces(start, end)
    busy = sum((b - a for a, b in tasks), ZERO)
    copy = copies.duration(start, end)
    duration = end - start
    if not ZERO <= copy <= busy <= duration:
        raise ValueError("invalid stream occupancy")
    return {
        "total": duration,
        "copy": copy,
        "other": busy - copy,
        "idle": duration - busy,
        "tail": end - tasks[-1][1] if tasks else ZERO,
        "empty": ZERO if tasks else duration,
    }


def occupancy(pair, spans, tracks, shift, parallel):
    """A common clock shift moves both Host windows together, never one device lane alone."""
    values = {}
    for role in ROLES:
        start, sync, end = (v + shift for v in spans[role])
        for stage, left in (("transfer", start), ("sync", sync)):
            parts = partition(*tracks[role], left, end)
            values.update({f"{role}_{stage}_{key}": float(value) for key, value in parts.items()})
    left = max(s[0] for s in spans.values()) + shift
    right = min(s[2] for s in spans.values()) + shift
    common = waiting_on_peer = ZERO
    if parallel and left < right and all(pair[f"{role}_loaded"] for role in ROLES):
        for a, b in tracks["prefetch"][1].pieces(left, right):
            common += tracks["demand"][1].duration(a, b)
            # Disjoint from demand-stream busy time. Restrict the comparison
            # to the common transfer window and the demand sync itself.
            a = max(a, spans["demand"][1] + shift)
            if b > a:
                waiting_on_peer += b - a - tracks["demand"][0].duration(a, b)
    values.update(copy_overlap=float(common), has_overlap_pct=100.0 if common > 0 else 0.0)
    values["demand_idle_during_prefetch_copy"] = float(waiting_on_peer)
    values["copy_union"] = values["prefetch_transfer_copy"] + values["demand_transfer_copy"] - float(common)
    values["noncopy_span"] = pair["span_us"] - values["copy_union"]
    return values


def timing_check(folder):
    path = folder / "native/timing_result.json"
    if not path.is_file():
        return None
    samples = read(path)["stream_samples"]
    values = [float(s["decode_us"]) / 1000 for s in samples]
    if not all(math.isfinite(v) and v > 0 for v in values) or len(values) < 2:
        raise ValueError("invalid decode sample")
    half = len(values) // 2
    return dict(
        n=len(values), mean=fmean(values), sd=pstdev(values), first=fmean(values[:half]), last=fmean(values[half:])
    )


def analyze_case(folder, parallel, cap, trial=None):
    traces = list((folder / "profile").rglob("trace_view.json"))
    if len(traces) != 1:
        raise ValueError(f"expected one trace, got {len(traces)}")
    trace = aligned_trace_path(traces[0])
    bounds, margin, pids = calibration(trace)
    mode = trial or ("multi" if parallel else "serial_multi")
    case = load_case(folder, folder, TOKENS, mode, cache_only=False)
    pairs = case["pairs"]
    rows = 1 if mode in ("fast", "fast_event") else MULTI_ROWS
    if mode == "fast" and any(p.get("event_wait") is not None for p in pairs):
        raise ValueError("unexpected device ordering in standard parallel group")
    if mode == "staged" and any(early_submission(p) is not False for p in pairs):
        raise ValueError("staged group has early or unverifiable demand submissions")
    if any(
        not p["demand_rows"] or p["prefetch_rows"] != min(rows, p["demand_rows"]) or len(p["prefetch_loaded"]) > cap
        for p in pairs
    ):
        raise ValueError("prediction row count or prefetch cap mismatch")
    host, tracks, info, candidates = scan(trace, pairs[0]["pid"], parallel, pids)
    prediction = prediction_stats(pairs, candidates)
    for pair in pairs:
        spans = windows(pair, host, tracks, bounds, margin)
        pair["activity"] = {k: occupancy(pair, spans, tracks, margin * k, parallel) for k in SHIFTS}
        position = timeline(pair)
        # Aggregate bytes and times with exactly the same work-stratum weights.
        loaded = [role for role in ROLES if pair[f"{role}_loaded"]]
        transfer_us = float(max(spans[r][2] for r in loaded) - min(spans[r][0] for r in loaded)) if loaded else 0.0
        for values in pair["activity"].values():
            values.update(demand_submit=position["submission"], span=position["span"])
            values["h2d_bytes"] = pair["prefetch_bytes"] + pair["demand_bytes"]
            values["transfer_wall_us"] = transfer_us
            # A shifted empty window can include a neighbouring copy. Never credit it.
            values["h2d_busy_us"] = sum(values[f"{r}_transfer_copy"] for r in loaded) - values["copy_overlap"]
            values["missing_copy"] = float(any(values[f"{r}_transfer_copy"] <= 0 for r in loaded))
    quality = dict(
        trace=str(trace),
        streams=info,
        margin_us=float(margin),
        pairs=len(pairs),
        excluded=case["excluded"],
        prediction=prediction,
        timing=timing_check(folder),
        all_pairs={
            shift: {
                metric: fmean(pair["activity"][shift][metric] for pair in pairs)
                for metric in (
                    "h2d_bytes",
                    "transfer_wall_us",
                    "span",
                    "h2d_busy_us",
                    "missing_copy",
                    "has_overlap_pct",
                )
            }
            for shift in SHIFTS
        },
    )
    return pairs, case["output"], quality


def matched_activity(before, after):
    """Use the original common strata weights, also for clock sensitivity."""
    groups = []
    for pairs in (before, after):
        buckets = defaultdict(list)
        for p in pairs:
            buckets[work_key(p)].append(p["activity"])
        groups.append(buckets)
    left, right = groups
    weights = {k: min(len(left[k]), len(right[k])) for k in sorted(left.keys() & right.keys())}
    n = sum(weights.values())
    if not n:
        raise ValueError("no common work strata")
    means = []
    for buckets in groups:
        sums = {s: defaultdict(float) for s in SHIFTS}
        for key, weight in weights.items():
            fraction = weight / (n * len(buckets[key]))
            for activity in buckets[key]:
                for shift in SHIFTS:
                    for metric, value in activity[shift].items():
                        sums[shift][metric] += fraction * value
        means.append(sums)
    serial, parallel = means
    delta = {}
    for metric in serial[0]:
        changes = [parallel[i][metric] - serial[j][metric] for i in SHIFTS for j in SHIFTS]
        delta[metric] = [parallel[0][metric] - serial[0][metric], min(changes), max(changes)]
    return dict(weight=n, before_n=len(before), after_n=len(after), serial=serial, parallel=parallel, delta=delta)


def render(result):
    a, b, diff = result["serial"][0], result["parallel"][0], result["delta"]
    lines = [
        f"同工作量 n={result['weight']}（前后各 {result['before_n']}/{result['after_n']}），"
        f"按需提交相对起点变化={diff['demand_submit'][0]:+.3f}，"
        f"Host总过程变化={diff['span'][0]:+.3f}。",
        f"双流MEMCPY重叠占比={a['has_overlap_pct']:.2f}%→{b['has_overlap_pct']:.2f}%，"
        f"含未重叠样本均值={a['copy_overlap']:.3f}→{b['copy_overlap']:.3f}。",
        f"两侧提交至同步返回窗口内 MEMCPY 并集={a['copy_union']:.3f}→{b['copy_union']:.3f}，"
        f"变化 {diff['copy_union'][0]:+.3f}，Host总过程扣除并集后变化 {diff['noncopy_span'][0]:+.3f}。",
        f"按需同步中本流空闲且预取流在搬运={a['demand_idle_during_prefetch_copy']:.3f}"
        f"→{b['demand_idle_during_prefetch_copy']:.3f}。",
        "| 范围 | 前组 | 后组 | 差值 | ΔMEMCPY | Δ其他 | Δ空闲 | 其中Δ尾空闲 | 其中Δ全空窗口 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    sensitivity = []
    for role, label in (("prefetch", "预取"), ("demand", "按需")):
        for stage, title in (("transfer", "提交至同步返回"), ("sync", "仅同步")):
            prefix = f"{role}_{stage}_"
            key = prefix + "total"
            parts = " | ".join(
                f"{diff[prefix + m][0]:+.3f}" for m in ("total", "copy", "other", "idle", "tail", "empty")
            )
            lines.append(f"| {label}{title} | {a[key]:.3f} | {b[key]:.3f} | {parts} |")
        sensitivity.append(
            f"{label}同步差值敏感性 "
            + "，".join(
                f"{name} [{values[1]:+.3f}, {values[2]:+.3f}]"
                for name, values in ((k, diff[f"{role}_sync_{k}"]) for k in ("copy", "idle", "tail"))
            )
        )
    sensitivity.append("MEMCPY 并集差值敏感性 [{:+.3f}, {:+.3f}]".format(*diff["copy_union"][1:]))
    return lines + sensitivity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--caps", nargs="+", type=int, choices=CAPS, default=CAPS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fast-event", action="store_true", help="single-row fast path vs device ordering")
    modes.add_argument("--event", action="store_true", help="compare early submission with device ordering")
    modes.add_argument("--staged", action="store_true", help="compare parallel early submission with staged copies")
    args = parser.parse_args(argv)
    root = args.run_dir.resolve(strict=True)
    lines, report, failed = list(HEADER), {}, False
    target = "event" if args.event else "staged" if args.staged else None
    if args.fast_event:
        target = "fast_event"
        args.caps = [2]
    if not target:
        lines.extend(prediction_report(root, TOKENS).splitlines())
    for cap in args.caps:
        prediction = "单行预测" if args.fast_event else "多行预测"
        lines.append(f"\n{prediction}，预取上限 {cap}")
        report[cap] = {}
        try:
            cases = []
            groups = (f"prefetch{cap}_multi", f"parallel{cap}_multi")
            if args.fast_event:
                groups = ("parallel2_fast", "parallel2_fast_event")
            elif target:
                groups = (f"parallel{cap}_multi", f"parallel{cap}_{target}")
            lines.append(" → ".join(groups))
            for group in groups:
                print(f"READ {group}", flush=True)
                trial = target if group == groups[1] else ("fast" if args.fast_event else None)
                folder = root / "token128" / group
                pairs, output, quality = analyze_case(folder, group.startswith("parallel"), cap, trial)
                cases.append((pairs, output))
                report[cap][group] = quality
                streams = ", ".join(s["name"] for s in quality["streams"].values())
                lines.append(f"{group} 配对={len(pairs)}，{streams}，敏感性余量={quality['margin_us']:.3f}")
                timing = quality["timing"]
                if timing:
                    lines.append(
                        f"正式 Decode n={timing['n']} 均值/标准差={timing['mean']:.2f}/{timing['sd']:.2f} ms，"
                        f"前后半均值={timing['first']:.2f}/{timing['last']:.2f} ms"
                    )
                stats = quality["prediction"]
                lines.append(
                    f"全部配对候选覆盖需求(含缓存)={ratio(stats['correct'], stats['requested'])}，"
                    f"候选预测准确率={ratio(stats['correct'], stats['predicted'])}，"
                    f"实际预取有效率={ratio(stats['used'], stats['loaded'])}"
                )
            if cases[0][1] != cases[1][1]:
                raise ValueError("profile output or usage mismatch")
            result = matched_activity(cases[0][0], cases[1][0])
            report[cap]["matched"] = result
            lines.extend(render(result))
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            failed = True
            report[cap]["error"] = f"{type(exc).__name__}: {exc}"
            lines.append(f"UNAVAILABLE {report[cap]['error']}")
    summary = root / (f"dma_{target}.txt" if target else "dma_overlap.txt")
    summary.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), f"SUMMARY_FILE={summary}", sep="\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
