# SPDX-License-Identifier: Apache-2.0
"""Read existing native profiles and separate earlier demand from changes in expert loading."""

import argparse
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import fmean

from analyze_callback_gaps import events
from analyze_native_pair_process import (
    BASE_HIT_TRIALS,
    DECOMPOSITION_TOLERANCE_US,
    EXTRA_PREFETCH_LAYERS,
    FENCE_COMPARISONS,
    FILENAME,
    GUARD_TRIAL,
    HIT_COMPARISONS,
    LAYER_FENCES,
    LAYER_TRIALS,
    MULTI_ABLATIONS,
    MULTI_HIT_COMPARISONS,
    MULTI_HIT_TRIALS,
    PARALLEL_TRIALS,
    SCHEMA,
    analyze,
    work_key,
)

CAPS = (1, 2, 3)
MODES = ("serial", "serial_multi", "fast", "lean", "multi", "both")
MULTI_MODES = (*LAYER_TRIALS, *MULTI_HIT_TRIALS, "vote", "multi", "both", "serial_multi", *MULTI_ABLATIONS)
MULTI_ROWS = 3
MIB = 1024**2
MARKER = "NATIVE_PARALLEL_GAIN"
PARTS = ("relative", "origin", "before_submit", "submit", "before_sync", "sync", "after_sync", "tail")


def case_name(cap, mode):
    if mode == "serial":
        return "baseline" if cap == 1 else f"prefetch{cap}"
    if mode in BASE_HIT_TRIALS:
        return mode.replace("serial_", "baseline_")
    if (mode in LAYER_TRIALS or mode in MULTI_HIT_TRIALS) and mode.startswith("serial_"):
        return f"prefetch{cap}_{mode.removeprefix('serial_')}"
    if mode == "serial_multi":
        return f"prefetch{cap}_multi"
    return f"parallel{cap}_{mode}"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_pairs(folder, *, cache_only):
    traces = list((folder / "profile").rglob("trace_view.json"))
    if len(traces) != 1:
        raise ValueError(f"expected one trace, found {len(traces)}")
    trace = traces[0]
    stat = trace.stat()
    stamp = dict(path=str(trace.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    cache = folder / "native" / FILENAME
    if cache.is_file():
        saved = read(cache)
        if saved.get("schema") == SCHEMA and saved.get("source") == stamp:
            return saved
    if cache_only:
        raise ValueError("缺少有效的逐对缓存")
    print(f"READ {trace}", flush=True)
    return analyze(events(trace, parse_float=Decimal))


def load_case(folder, timing_folder, tokens, mode, *, cache_only):
    native = folder / "native"
    counters = read(native / "profile_counters.json")
    if any(counters[k] for k in ("errors", "dropped", "mstx_errors")):
        raise ValueError("Host 采集报错或丢失")
    samples = read(native / "profile_samples.json")
    if len(samples) != 1 or samples[0]["usage"]["completion_tokens"] != tokens:
        raise ValueError("需要单次、指定输出长度的 profile")
    output = (samples[0]["digest"], samples[0]["usage"])
    timing = "—"
    saved = timing_folder / "native/timing_result.json"
    if saved.is_file():
        result = read(saved)
        if result.get("output_match") is False or result.get("requests") not in (None, len(result["stream_samples"])):
            raise ValueError("正式计时不完整或输出不一致")
        if mode in ("lean", "fast_event", *BASE_HIT_TRIALS, *MULTI_MODES) and result.get("parallel_trial") != mode:
            raise ValueError("正式计时未确认本组优化配置")
        timed = result["stream_samples"]
        if not timed or any((s["digest"], s["usage"]) != output for s in timed):
            raise ValueError("正式请求与采集输出不一致")
        stats = result["timing"]
        timing = f"{len(timed)} / {stats['decode_ms']['raw']['mean']:.3f} / {stats['tpot_ms']['raw']['mean']:.3f}"
    data = read_pairs(folder, cache_only=cache_only)
    pairs, excluded = data["pairs"], data["excluded"]
    count = 2 * len(pairs) + sum(excluded.values())
    if (
        not pairs
        or count != counters["count"]
        or set(excluded) - {"trailing_prefetch", "unpaired_demand", "unpaired_prefetch"}
    ):
        raise ValueError(f"Host 记录不完整 {count}/{counters['count']} {excluded}")
    if len({p["pid"] for p in pairs}) != 1:
        raise ValueError("多进程 profile 无法按单卡访问顺序比较")
    parallel = not mode.startswith("serial")
    if any((p.get("completed_fastpath") in ("0", "1")) != parallel for p in pairs):
        raise ValueError("并行执行标记与组名不符或不完整")
    if mode in ("event", "fast_event") and any(
        p.get("event_wait") != str(int(bool(p["prefetch_loaded"]))) for p in pairs
    ):
        raise ValueError("设备等待标记与预取加载不一致")
    if mode in LAYER_FENCES:
        for p in pairs:
            selected = p["layer"] in EXTRA_PREFETCH_LAYERS
            wait = str(int(bool(p["prefetch_loaded"]))) if selected else None
            tail = "1" if selected and LAYER_FENCES[mode] == "weights" else None
            if p.get("event_wait") != wait or p.get("scale_tail") != tail:
                raise ValueError(f"设备事件位置或层号不符 layer={p['layer']}")
    if mode == "vote":
        vote_report(pairs)
    return dict(pairs=pairs, output=output, timing=timing, excluded=excluded)


def vote_report(pairs):
    """Measure actual routing of retained and skipped candidates in this capture."""
    kept = skipped = kept_used = skipped_needed = 0
    for p in pairs:
        third, votes = p.get("third"), p.get("votes")
        loaded = p["prefetch_loaded"]
        if third is None or votes is None or third < -1 or not 0 <= votes <= p["prefetch_rows"]:
            raise ValueError("第三候选记录缺失或非法")
        if third == -1:
            if votes or len(loaded) > 2:
                raise ValueError("第三候选为空却发生投票或加载")
            continue
        keep = votes >= 2
        if not votes or len(loaded) != 2 + int(keep) or (third in loaded) != keep:
            raise ValueError("第三候选投票与预取结果不符")
        if keep:
            kept += 1
            kept_used += third in p["requested"]
        else:
            skipped += 1
            skipped_needed += third in p["requested"]
    return (
        f"第三候选保留 {kept} 次，其中本次按需使用 {kept_used} 次。"
        f"跳过 {skipped} 次，其中本次按需仍需要 {skipped_needed} 次，未使用 {skipped - skipped_needed} 次。"
    )


def timeline(p):
    """Anchor to the earlier Host entry, including demand-first and nested cases."""
    demand = p["demand_cost"]
    if "error" in demand:
        raise ValueError(demand["error"])
    relative = p["prefetch_host_us"] + p["signed_gap_us"]
    origin = max(0.0, -relative)
    tail = max(0.0, p["prefetch_host_us"] - relative - p["demand_host_us"])
    parts = {k: demand[k] for k in ("before_submit", "submit", "before_sync", "after_sync")}
    parts.update(relative=relative, origin=origin, sync=p["demand_sync_us"], tail=tail)
    if not math.isclose(sum(parts.values()), p["span_us"], rel_tol=0, abs_tol=DECOMPOSITION_TOLERANCE_US):
        raise ValueError("Host 总过程与分项之和不符")
    parts["start"] = origin + relative
    parts["submission"] = parts["start"] + parts["before_submit"]
    parts["transfer"] = parts["submit"] + parts["before_sync"] + parts["sync"]
    parts["span"] = p["span_us"]
    return parts


def work_comparison(before, after):
    """Use the same weights as matched() for every timestamp and duration."""
    groups = []
    for pairs in (before, after):
        slots = defaultdict(list)
        for p in pairs:
            slots[work_key(p)].append(p)
        groups.append(slots)
    left, right = groups
    weights = {k: min(len(left[k]), len(right[k])) for k in left.keys() & right.keys()}
    n = sum(weights.values())
    if not n:
        raise ValueError("无相同工作量分层")
    means = []
    for slots in groups:
        totals = defaultdict(float)
        for key, weight in weights.items():
            for p in slots[key]:
                for metric, value in timeline(p).items():
                    totals[metric] += value * weight / len(slots[key])
        means.append({k: total / n for k, total in totals.items()})
    a, b = means
    return n, a, b, {k: b[k] - a[k] for k in a}


def by_visit(pairs):
    # Assign layer-local ordinals before testing demand identity. Never re-pair after a mismatch.
    visits = Counter()
    index = {}
    for p in pairs:
        layer = p["layer"]
        visits[layer] += 1
        key = (layer, visits[layer], p.get("demand_rows"), tuple(sorted(p["requested"])))
        index[key] = p
    return index


def expert_metrics(pairs):
    demand = sum(len(p["requested"]) for p in pairs)
    hits = sum(p["old_hits"] + p["supplied"] for p in pairs)
    reloaded = None
    if all(p.get("prefetch_evicted") is not None for p in pairs):
        reloaded = fmean(len(set(p["prefetch_evicted"]).intersection(p["demand_loaded"])) for p in pairs)
    return dict(
        hit_pct=100 * hits / demand if demand else None,
        old=fmean(p["old_hits"] for p in pairs),
        supplied=fmean(p["supplied"] for p in pairs),
        loaded=fmean(len(p["prefetch_loaded"]) for p in pairs),
        unused=fmean(len(p["prefetch_loaded"]) - p["supplied"] for p in pairs),
        reloaded=reloaded,
        demand=fmean(len(p["demand_loaded"]) for p in pairs),
        mib=fmean((p["prefetch_bytes"] + p["demand_bytes"]) / MIB for p in pairs),
        pf=fmean(p["prefetch_host_us"] for p in pairs),
        reactive=fmean(p["demand_host_us"] for p in pairs),
        gap=fmean(
            max(0, p["signed_gap_us"], -p["signed_gap_us"] - p["prefetch_host_us"] - p["demand_host_us"]) for p in pairs
        ),
        overlap=fmean(p["overlap_us"] for p in pairs),
        span=fmean(p["span_us"] for p in pairs),
    )


def route_comparison(before, after):
    a, b = by_visit(before), by_visit(after)
    keys = a.keys() & b.keys()
    if not keys:
        raise ValueError("无同层同序同需求样本")
    old, new = [expert_metrics([index[key] for key in keys]) for index in (a, b)]
    delta = {k: new[k] - old[k] if None not in (new[k], old[k]) else None for k in old}
    return len(keys), old, new, delta


def guard_comparison(before, after):
    """Count both avoided and newly introduced demand copies on equal routes."""
    left, right = by_visit(before), by_visit(after)
    shared = left.keys() & right.keys()
    if not shared:
        raise ValueError("no common demand visits for guard comparison")
    saved = added = changed = guarded = preserved = displaced = 0
    reloads = [0, 0]
    traffic = [0, 0]
    for key in shared:
        a, b = left[key], right[key]
        if "lrc_victims" in b:
            original = set(b["lrc_victims"])
            actual = set(b.get("prefetch_evicted") or ())
            need = set(b["requested"])
            if len(original) != len(actual) or len(actual) != len(b["prefetch_loaded"]):
                raise ValueError("invalid victim count")
            guarded += 1
            changed += len(original - actual)
            preserved += len((original - actual) & need)
            displaced += len((actual - original) & need)
        old, new = set(a["demand_loaded"]), set(b["demand_loaded"])
        saved += len(old - new)
        added += len(new - old)
        for i, pair in enumerate((a, b)):
            if pair.get("prefetch_evicted") is None:
                raise ValueError("missing prefetch victim IDs")
            reloads[i] += len(set(pair["prefetch_evicted"]).intersection(pair["demand_loaded"]))
            traffic[i] += pair["demand_bytes"] + pair["prefetch_bytes"]
    if not guarded:
        raise ValueError("no guarded prefetch evidence")
    return (
        f"PREFETCH_GUARD 同层同序同需求 {len(shared)}/{len(left)},{len(shared)}/{len(right)} 对，"
        f"保护标记 {guarded} 对，替换对象调整 {changed} 次。"
        f"实验组固定每次起始缓存，保住当次需要的专家 {preserved} 个，另误驱逐 {displaced} 个。"
        f"两组实测立即重载 {reloads[0]}→{reloads[1]}，按需少搬 {saved}，新增 {added}，净变化 {added - saved:+d} 个。"
        f"两批合计 H2D 变化 {(traffic[1] - traffic[0]) / MIB / len(shared):+.3f} MiB/对。"
        "重载已计入按需，含此前访问留下的缓存差异。"
    )


def changed_prefetch(label, before, after):
    """Compare actual copies, not candidate ranks. Earlier cache changes may affect these sets."""
    a, b = by_visit(before), by_visit(after)
    keys = a.keys() & b.keys()
    changed = added = removed = new_used = old_used = demand_delta = 0
    for key in keys:
        old, new = a[key], b[key]
        need = set(old["requested"])
        x, y = set(old["prefetch_loaded"]), set(new["prefetch_loaded"])
        changed += x != y
        added += len(y - x)
        removed += len(x - y)
        new_used += len((y - x) & need)
        old_used += len((x - y) & need)
        demand_delta += len(new["demand_loaded"]) - len(old["demand_loaded"])
    return (
        f"PREFETCH_CHANGE {label} 同需求 {len(keys)} 对，实搬集合变化 {changed} 对，"
        f"新增 {added} 个中本次按需使用 {new_used}，减少 {removed} 个中本次按需需要 {old_used}，"
        f"按需加载总数变化 {demand_delta:+d}。含前序缓存变化。"
    )


def early_submission(p):
    """Host entered load_submit before prefetch synchronization returned, with work on both sides."""
    if not p["prefetch_loaded"] or not p["demand_loaded"]:
        return False
    pf, demand = p["prefetch_cost"], p["demand_cost"]
    if "error" in pf or "error" in demand:
        return None
    return p["signed_gap_us"] + demand["before_submit"] + pf["after_sync"] < -DECOMPOSITION_TOLERANCE_US


def transfer_overlap(p):
    """Overlap of the two Host intervals from submission through sync return."""
    if not p["prefetch_loaded"] or not p["demand_loaded"]:
        return 0.0
    pf, demand = p["prefetch_cost"], p["demand_cost"]
    if "error" in pf or "error" in demand:
        return None
    demand_start = p["prefetch_host_us"] + p["signed_gap_us"]
    start = max(pf["before_submit"], demand_start + demand["before_submit"])
    end = min(p["prefetch_host_us"] - pf["after_sync"], demand_start + p["demand_host_us"] - demand["after_sync"])
    return max(0.0, end - start)


def row_counts(pairs, key):
    counts = Counter(p.get(key) for p in pairs)
    return ",".join(f"{n if n is not None else '?'}×{counts[n]}" for n in sorted(counts, key=lambda x: x or 0))


def group_row(name, case):
    pairs = case["pairs"]
    early = [early_submission(p) for p in pairs]
    ratio = "—" if None in early else f"{100 * early.count(True) / len(pairs):.2f}%"
    windows = [transfer_overlap(p) for p in pairs]
    window = "—" if None in windows else f"{fmean(windows):.3f}"
    overlap = 100 * sum(p["overlap_us"] > 0 for p in pairs) / len(pairs)
    totals = expert_metrics(pairs)
    hits = totals["hit_pct"]
    hit_rate = f"{hits:.2f}%" if hits is not None else "—"
    rows = f"{row_counts(pairs, 'prefetch_rows')} / {row_counts(pairs, 'demand_rows')}"
    return (
        f"| {name} | {case['timing']} | {len(pairs)} | {rows} | {overlap:.2f}% | {ratio} | {window} | "
        f"{sum(p['inflight_reused'] for p in pairs)} | {hit_rate} | {totals['loaded']:.3f} / {totals['demand']:.3f} | "
        f"{totals['mib']:.3f} | {totals['pf']:.3f} / {totals['reactive']:.3f} | {totals['span']:.3f} |"
    )


def contrasts(available):
    work = [("prefetch2_layered", "parallel2_layered"), *FENCE_COMPARISONS, *HIT_COMPARISONS]
    routes = [("parallel2_multi", "parallel2_layered"), ("prefetch2_multi", "prefetch2_layered")]
    routes.extend(MULTI_HIT_COMPARISONS)
    routes.append(("prefetch1_multi_combo_hits", "prefetch2_multi_combo_hits"))
    for cap in CAPS:
        serial, serial_multi, fast, lean, multi, both = (case_name(cap, m) for m in MODES)
        work.extend([(serial, fast), (serial_multi, multi), (fast, lean), (multi, both)])
        if fast not in available:
            work.append((serial, lean))
        routes.extend([(serial, fast), (fast, multi), (lean, both), (fast, both), (serial, both)])
        routes.extend([(serial, serial_multi), (serial_multi, multi)])
        router, staged, both_new = (case_name(cap, m) for m in ("router", "staged", "router_staged"))
        event = case_name(cap, "event")
        if cap == 2:
            work.append((fast, case_name(cap, "fast_event")))
            routes.append((fast, case_name(cap, "fast_event")))
        work.append((multi, event))
        routes.append((multi, event))
        if cap in (2, 3):
            routes.append((multi, "parallel3_vote"))
        work.extend([(multi, staged), (router, both_new), (serial_multi, staged)])
        routes.extend([(multi, router), (staged, both_new), (multi, staged), (router, both_new)])
    for mode in (*MODES, *MULTI_ABLATIONS):
        names = [name for cap in CAPS if (name := case_name(cap, mode)) in available]
        routes.extend(zip(names, names[1:]))
    return [[(a, b) for a, b in comparisons if a in available and b in available] for comparisons in (work, routes)]


def comparison_row(label, comparison, before, after):
    n, a, b, delta = comparison(before, after)
    coverage = f"{n} ({100 * n / len(before):.1f}%/{100 * n / len(after):.1f}%)"
    span = f"{a['span']:.3f}→{b['span']:.3f} ({delta['span']:+.3f})"
    if comparison is work_comparison:
        keys = (*PARTS, "start", "submission", "transfer")
    else:
        keys = (
            "hit_pct",
            "old",
            "supplied",
            "loaded",
            "unused",
            "reloaded",
            "demand",
            "mib",
            "pf",
            "reactive",
            "gap",
            "overlap",
        )
    cells = " | ".join(f"{delta[k]:+.3f}" if delta[k] is not None else "—" for k in keys)
    return f"| {label} | {coverage} | {cells} | {span} |"


def render_suite(root, *, tokens=128, baseline_source=None, cache_only=True):
    """Return a compact report. Embedded callers never scan a trace unless explicitly requested."""
    directory = Path(root) / f"token{tokens}"
    cases, notes = {}, []
    hit_modes = (*BASE_HIT_TRIALS, *LAYER_TRIALS, *MULTI_HIT_TRIALS)
    for cap in CAPS:
        for mode in (*MODES, *MULTI_ABLATIONS, "vote", "fast_event", *hit_modes):
            if mode in MULTI_HIT_TRIALS and case_name(cap, mode) not in PARALLEL_TRIALS:
                continue
            if mode in BASE_HIT_TRIALS and cap != 1:
                continue
            if mode in LAYER_TRIALS and cap != 2:
                continue
            if mode == "vote" and cap != 3:
                continue
            name = case_name(cap, mode)
            original = folder = directory / name
            if name == "baseline" and baseline_source:
                folder = Path(baseline_source)
                notes.append(f"baseline 补采 {folder}，正式计时仍用原目录。")
            elif not folder.is_dir():
                continue
            try:
                case = load_case(folder, original, tokens, mode, cache_only=cache_only)
                pairs = case["pairs"]
                extra = EXTRA_PREFETCH_LAYERS if mode in LAYER_TRIALS else ()
                if any(len(p["prefetch_loaded"]) > cap + int(p["layer"] in extra) for p in pairs):
                    raise ValueError("实测预取加载超过组名上限")
                limit = MULTI_ROWS if mode in MULTI_MODES else 1
                if any(
                    not p.get("demand_rows") or p.get("prefetch_rows") != min(limit, p["demand_rows"]) for p in pairs
                ):
                    notes.append(f"ROWS_CHECK {name} 预取行数与预期不符或缺失，请核对。")
                if mode in ("event", "fast_event"):
                    waits = sum(p["event_wait"] == "1" for p in pairs)
                    notes.append(f"DEVICE_ORDERED {name} 按需流等待预取事件 {waits}/{len(pairs)}")
                if mode == "vote":
                    notes.append(f"VOTE {name} {vote_report(pairs)}")
                if mode in MULTI_ABLATIONS and mode.endswith("staged"):
                    if any(early_submission(p) is not False for p in pairs):
                        raise ValueError("错开传输组提前提交或缺少提交时间")
                    gates = [p["demand_cost"]["copy_gate"] for p in pairs if "copy_gate" in p["demand_cost"]]
                    notes.append(
                        f"COPY_GATE {name} 等待预取 {len(gates)}/{len(pairs)}，"
                        f"全样本平均等待 {sum(gates) / len(pairs):.3f} μs，已计入按需提交前。"
                    )
                if case["excluded"].get("unpaired_prefetch"):
                    notes.append(f"PARTIAL {name} 剔除了数量不一致的层 {case['excluded']}")
                cases[name] = case
            except (OSError, ValueError, KeyError, ArithmeticError, TypeError) as exc:
                notes.append(f"UNAVAILABLE {name} {exc}")
    lines = [MARKER, f"token{tokens} 全部可配对 Host，含零加载。正式计时与 profile 分开统计。", *notes]
    if not cases:
        return "\n".join([*lines, "没有可用的逐对结果。"])
    lines.extend(
        [
            "提前提交指双方有加载且按需进入提交时预取同步尚未返回。占比以全部配对为分母，仅反映 Host 时序。",
            "搬运段重叠取两侧从提交开始到同步返回的交集，按全部配对取均值，未加载计 0。设备 DMA 并发需另看设备流。",
            "| 组 | 正式n / Decode ms / TPOT ms | 配对n | 预取 / 按需行数×次数 | Host重叠 | 提前提交 | 搬运段重叠μs | "
            "在途复用次数 | 命中 | 预取 / 按需加载数 | H2D MiB | 预取 / 按需 Host μs | 总过程μs |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            *(group_row(name, case) for name, case in cases.items()),
            "下表为后组减前组，时间单位 μs。覆盖率按前组/后组列出。总过程从较早 Host 开始至较晚 Host 结束。",
        ]
    )
    changes = []
    work, routes = contrasts(cases)
    for targets, comparison, headers in (
        (
            work,
            work_comparison,
            [
                "同层同工作量分层，按组内较小样本数加权。前八项相加为总变化，另列三项辅助观察。",
                "相对起点为按需开始减预取开始，起点修正处理按需先启动，尾部为按需结束后剩余的预取时间。",
                "| 对照 | 权重与覆盖 | 相对起点 | 起点修正 | 按需提交前 | 提交 | 同步前 | 同步 | 同步后 | 尾部 | "
                "按需开始 | 提交开始 | 提交至同步返回 | 总过程 |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            ],
        ),
        (
            routes,
            route_comparison,
            [
                "按同层同访问序号、按需行数和专家 ID 集合匹配，保留命中及加载差异。命中变化用百分点。",
                "未用仅指本次按需未用。重载为本次预取淘汰后被本次按需重新加载的专家。总变化=预取+按需+正间隔−重叠。",
                "| 对照 | 配对与覆盖 | 命中 | 旧命中 | 预取提供 | 预取加载 | 未用 | 重载 | 按需加载 | "
                "H2D MiB | 预取 | 按需 | 正间隔 | 重叠 | 总过程 |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            ],
        ),
    ):
        if not targets:
            continue
        lines.extend(headers)
        for first, second in targets:
            label = f"{first}→{second}"
            a, b = cases[first], cases[second]
            try:
                if a["output"] != b["output"]:
                    raise ValueError("输出内容或 token 数不一致")
                lines.append(comparison_row(label, comparison, a["pairs"], b["pairs"]))
                if comparison is route_comparison and second.endswith("_combo_hits"):
                    changes.append(changed_prefetch(label, a["pairs"], b["pairs"]))
                    if second == f"parallel2_{GUARD_TRIAL}":
                        changes.append(guard_comparison(a["pairs"], b["pairs"]))
            except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                lines.append(f"UNAVAILABLE {label} {exc}")
    return "\n".join([*lines, *changes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tokens", type=int, choices=(5, 128), default=128)
    parser.add_argument("--baseline-source", type=Path)
    args = parser.parse_args()
    print(render_suite(args.root, tokens=args.tokens, baseline_source=args.baseline_source, cache_only=False))


if __name__ == "__main__":
    main()
