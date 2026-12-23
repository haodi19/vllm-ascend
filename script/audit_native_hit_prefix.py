# SPDX-License-Identifier: Apache-2.0
"""Read calibrated Decode captures without accepting or reconstructing incomplete Host profiles."""

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import fmean, median, stdev

from analyze_callback_gaps import events, fields
from analyze_native_dma_overlap import calibration
from analyze_native_hit_overlap import ADAPTIVE_MAX, PREFIX_CAP, HitTimeline, prefix_size, stage_summary
from analyze_native_pair_process import ADAPTIVE_TRIAL, PREFIX_TRIAL, TAIL2_TRIAL
from check_moe_cover_window import TAIL_RESERVE, stage_costs, tail_index
from diagnose_native_long_bubbles import interval
from export_moe_aligned_profile import aligned_trace_path
from measure_native_h2d_overlap import EXPERT_BYTES, PARTS, one_trace
from verify_memcpy_gaps import select_loading_track

GROUPS = ("parallel2_multi_combo_hits", f"parallel2_{PREFIX_TRIAL}")
STAGES = ("host_callback", "load_submit", "synchronize", "expert_load_evidence", "parallel_execution")
COLUMNS = (
    "首拷贝前",
    "按需拷贝占用",
    "拷贝间隙",
    "末拷贝至最终等待返回",
    "第二轮含准备",
    "总过程",
    "首轮开始前",
    "第一轮GMM",
    "第二轮GMM",
    "最终等待",
    "末次按需拷贝结束减最终等待入口",
    "进入最终等待时按需拷贝未结束占比（%）",
    "末拷贝至第二轮结束（含同步）",
    "前移就绪等待",
)


def timing(folder):
    record = json.loads((folder / "native/timing_result.json").read_text(encoding="utf-8"))
    samples = record["stream_samples"]
    values = [s["decode_us"] / 1000 for s in samples]
    half = len(values) // 2
    signatures = [(s["digest"], s["usage"]) for s in samples]
    print(
        f"{folder.name} NPU={record.get('physical_npu')} n={len(values)} Decode ms "
        f"均值/标准差={fmean(values):.3f}/{stdev(values):.3f} "
        f"前后半={fmean(values[:half]):.3f}/{fmean(values[half:]):.3f}"
    )
    return signatures


TOP_GAPS = 5


@dataclass(frozen=True)
class Gap:
    call: int
    layer: int
    total: float
    boundary: float
    longest_after: int
    longest: float
    signal: tuple[float, float, float] | None


def copy_gaps(batch, meta, signals):
    """Use the same cut on the control, even though it has no notification."""
    cut = prefix_size(len(batch) // PARTS) * PARTS
    gaps = [float(b[0] - a[1]) for a, b in zip(batch, batch[1:])]
    longest = max(gaps)
    signal = None
    if cut:
        lo, hi = batch[cut - 1][1], batch[cut][0]
        i = bisect_left(signals, (lo,))
        if i < len(signals) and signals[i][1] <= hi and (i + 1 == len(signals) or signals[i + 1][0] >= hi):
            a, b = signals[i]
            signal = float(a - lo), float(b - a), float(hi - b)
    return Gap(
        int(meta["call"]),
        int(meta["layer"]),
        sum(gaps),
        gaps[cut - 1] if cut else 0.0,
        gaps.index(longest) + 1,
        longest,
        signal,
    )


def gap_summary(rows):
    ordered = sorted(rows, key=lambda item: item[1].total)
    weight = sum(w for w, _ in rows)
    total = sum(w * row.total for w, row in rows)
    boundary = sum(w * row.boundary for w, row in rows)

    def percentile(q):
        cumulative = 0
        for w, row in ordered:
            cumulative += w
            if cumulative >= weight * q:
                return row.total
        raise ValueError("empty gap distribution")

    biggest = ordered[-TOP_GAPS:]
    share = sum(w * row.total for w, row in biggest) / total if total else 0
    details = [(w, row.signal) for w, row in rows if row.signal is not None]
    split = "—"
    if details:
        denom = sum(w for w, _ in details)
        split = "/".join(f"{sum(w * s[i] for w, s in details) / denom:.3f}" for i in range(3))
    print(
        f"间隙均值={total / weight:.3f} 分界={boundary / weight:.3f} 其余={(total - boundary) / weight:.3f} "
        f"P50/P95/最大={percentile(0.5):.3f}/{percentile(0.95):.3f}/{ordered[-1][1].total:.3f} "
        f"最长{len(biggest)}对占比={share:.2%} 信号={len(details)}/{len(rows)} 前/核/后={split}"
    )
    return total / weight, boundary / weight


def compare_gaps(before, after):
    grouped = defaultdict(lambda: ([], []))
    for key in sorted(before.keys() & after.keys()):
        sides = before[key], after[key]
        weight = min(map(len, sides))
        k = prefix_size(len(key[-1].split(",")))
        for dest, rows in zip(grouped[k], sides):
            dest.extend((weight / len(rows), row) for row in rows)
    if not grouped:
        raise ValueError("no common demand strata")
    print("同原共同分层加权，单位 μs。分界为第 k 个专家末笔至下笔，基线取相同位置，k=0 无内部信号。")
    print("分位数和最长样本占比按每对间隙总和统计。信号为分界内唯一完整通知核的原始样本数。")
    print("前/核/后仅统计可识别信号，前后时间可能含其他任务。— 表示无法拆分。")
    for k, (left, right) in sorted(grouped.items()):
        print(f"前移{k} 基线 ", end="")
        a, x = gap_summary(left)
        print(f"前移{k} 新版 ", end="")
        b, y = gap_summary(right)
        print(f"  Δ间隙={b - a:+.3f} Δ分界={y - x:+.3f} Δ其余={b - a - y + x:+.3f}")
        for _, row in sorted(right, key=lambda item: -item[1].total)[:TOP_GAPS]:
            print(
                f"  call={row.call} 层={row.layer} 间隙总和={row.total:.3f} "
                f"最大在第{row.longest_after}笔后={row.longest:.3f} 分界={row.boundary:.3f} "
                f"前/核/后={row.signal}"
            )


def scan(items, pids, prefix, *, signals=None):
    by_lane = defaultdict(list)
    timeline = HitTimeline(prefix=prefix)
    names, markers, callbacks = {}, [], []
    copies, records = defaultdict(list), defaultdict(dict)
    for e in items:
        key = str(e.get("pid")), str(e.get("tid"))
        name = str(e.get("name", ""))
        if e.get("ph") == "M" and name == "thread_name":
            value = e["args"]["name"]
            if names.setdefault(key, value) != value:
                raise ValueError("conflicting stream names")
        if e.get("ph") != "X":
            continue
        if key[0] in pids:
            timeline.observe(key, name, e)
            if "MEMCPY_ASYNC" in name.upper():
                copies[key].append(interval(e))
            elif signals is not None and "host_sync_pipeline_complete" in name.lower():
                by_lane[key].append(interval(e))
        elif name.startswith("moe_offload/"):
            stage = name.split("|", 1)[0].split("/")[-1]
            if stage == "loading_stream":
                meta = fields(e)
                if meta.get("role") == "demand":
                    markers.append(dict(pid=key[0], **meta))
            elif stage in STAGES:
                meta = fields(e)
                identity = key[0], int(meta["call"])
                if stage in records[identity]:
                    raise ValueError(f"duplicate {stage} {identity}")
                records[identity][stage] = (meta, key[1], *interval(e))
                if stage == "host_callback":
                    callbacks.append(dict(pid=key[0]))
    print(stage_summary(timeline).strip(), flush=True)
    calls = sorted(call for (_, call), stages in records.items() if "host_callback" in stages)
    if calls:
        gaps = sorted(set(range(1, max(calls) + 1)) - set(calls))
        print(f"回调编号 {calls[0]}..{calls[-1]} 范围内及开头缺失 {len(gaps)}，前20个={gaps[:20]}，尾部另核对")

    absent = sorted(call for (_, call), stages in records.items() if "host_callback" not in stages)
    print(
        "HOST_AUDIT",
        dict(Counter(stage for stages in records.values() for stage in stages)),
        "有内部标记但缺外层回调的编号",
        absent[:20],
        flush=True,
    )
    counts = Counter({key: len(rows) for key, rows in copies.items()})
    selected = select_loading_track(counts, names, callbacks, markers, "auto")
    if signals is not None:
        signals.extend(sorted(by_lane[selected]))
    lane = sorted(copies[selected])
    if any(a >= b for a, b in lane) or any(x[1] > y[0] for x, y in zip(lane, lane[1:])):
        raise ValueError("invalid demand stream")
    return timeline, lane, records


def measure(window, cost, ready, batch):
    start, spans, wait, end, _ = window
    first, second, post = cost
    head = float(batch[0][0] - start)
    busy = float(sum(b - a for a, b in batch))
    gap = float(batch[-1][1] - batch[0][0]) - busy
    tail = float(end - batch[-1][1])
    total = float(end - start) + post
    return (
        head,
        busy,
        gap,
        tail,
        post,
        total,
        float(spans[0][0] - start),
        first,
        second,
        float(end - wait),
        float(batch[-1][1] - wait),
        100.0 if batch[-1][1] > wait else 0.0,
        tail + post,
        float(ready[1] - ready[0]) if ready else 0.0,
    )


# Marginal GMM time measured across the two prefix trials, not a hardware constant.
MARGINAL_GMM_US = 10.9
NOTIFY_DELAYS_US = (0, 2, 5, 10)
TAIL2_GROUP = f"parallel2_{TAIL2_TRIAL}"
ADAPTIVE_GROUP = f"parallel2_{ADAPTIVE_TRIAL}"


@dataclass(frozen=True)
class TailWindow:
    loads: int
    slack: float
    penultimate_after_ready: float
    last_span: float

    def estimate(self, delay):
        """Keep the DMA timeline fixed and charge only newly exposed work."""
        later = max(0.0, self.penultimate_after_ready + delay)
        remaining = self.slack - later - MARGINAL_GMM_US
        extra = max(0.0, -remaining) - max(0.0, -self.slack)
        return remaining, MARGINAL_GMM_US - extra


def tail_window(ready, wait, batch):
    """The movable expert is ready only after its final scale field."""
    if not ready or len(batch) < 2 * PARTS or len(batch) % PARTS:
        raise ValueError("need two complete experts and the original prefix wait")
    penultimate = batch[-PARTS - 1][1]
    last = batch[-1][1]
    return TailWindow(len(batch) // PARTS, float(last - wait), float(penultimate - ready[1]), float(last - penultimate))


def screen_tail1(windows):
    if not windows:
        raise ValueError("no eligible tail2 samples")
    print("TAIL1_SCREEN 仅估算多前移一个专家。M 为实际按需加载数，M<2 保持原样，不计入下表。单位 μs。")
    print("沿用 tail2 设备时间线，倒数第二个专家末段完成后加假设通知延迟，首轮不早于原就绪返回。")
    print(f"首轮增加、第二轮减少各 {MARGINAL_GMM_US}。净节省=第二轮缩短量−相对原样本新增的搬运后计算。")
    print("不模拟搬运变化、最终同步返回和跨层影响。正数表示预计缩短，不能折算为正式 Decode 收益。")
    print("范围 | n | 通知延迟 | 末个专家跨度均值 | 原余量均值 | 新余量中位数 | 完全掩盖 | 净节省为正 | 净节省均值")
    groups = {
        "全部": windows,
        "M=2": [w for w in windows if w.loads == 2],
        "M=3~6": [w for w in windows if 3 <= w.loads <= PREFIX_CAP + TAIL_RESERVE],
        "M>6": [w for w in windows if w.loads > PREFIX_CAP + TAIL_RESERVE],
    }
    for label, rows in groups.items():
        if not rows:
            continue
        n = len(rows)
        for delay in NOTIFY_DELAYS_US:
            remaining, gains = zip(*(w.estimate(delay) for w in rows))
            print(
                f"{label} | {n} | {delay} | {fmean(w.last_span for w in rows):.2f} | "
                f"{fmean(w.slack for w in rows):.2f} | {median(remaining):+.2f} | "
                f"{sum(r >= 0 for r in remaining) / n:.1%} | {sum(g > 0 for g in gains) / n:.1%} | {fmean(gains):+.2f}"
            )


def samples(timeline, lane, records, margin, *, gaps=None, signals=(), tail2=False, adaptive=False, screen=None):
    windows = sorted(timeline.hit_windows())
    tails = tail_index(timeline.tasks)
    starts = [a for a, _ in lane]
    ends = [b for _, b in lane]
    selected, skipped = defaultdict(list), Counter()
    candidates = defaultdict(list)
    for stages in records.values():
        if "parallel_execution" not in stages:
            continue
        if not all(s in stages for s in STAGES):
            skipped["incomplete_host"] += 1
            continue
        identities = {(m["kind"], m["layer"], m["rows"], tid) for m, tid, _, _ in stages.values()}
        if len(identities) != 1 or next(iter(identities))[0] != "reactive":
            raise ValueError("inconsistent demand identity")
        meta = stages["expert_load_evidence"][0]
        ids = tuple(sorted(int(x) for x in meta["loaded"].split(",") if x))
        n = len(ids)
        if len(set(ids)) != n or int(meta["bytes"]) != n * EXPERT_BYTES:
            raise ValueError("invalid expert bytes/IDs")
        if not n:
            skipped["zero"] += 1
            continue
        lo, hi = stages["load_submit"][2], stages["synchronize"][3]
        candidates[n].append((lo - margin, hi + margin, meta))
    used = set()
    shifted = 0
    for window in windows:
        start, spans, wait, end, _ = window
        ready = timeline.prefix_waits.get((start, wait))
        if bool(ready) != timeline.prefix:
            skipped["no_prefix_window"] += 1
            continue
        left, right = bisect_left(starts, start), bisect_left(starts, end)
        if left == right:
            skipped["empty_window"] += 1
            continue
        batch = lane[left:right]
        cost = stage_costs(window, tails)
        if cost is None or batch[-1][1] > end or (left and ends[left - 1] > start) or len(batch) % PARTS:
            skipped["incomplete_device"] += 1
            continue
        n = len(batch) // PARTS
        matches = [m for a, b, m in candidates[n] if a <= batch[0][0] and batch[-1][1] <= b]
        if len(matches) != 1:
            skipped["unmatched"] += 1
            continue
        meta = matches[0]
        if meta["call"] in used:
            raise ValueError("ambiguous device association")
        used.add(meta["call"])
        k = prefix_size(n, tail2=tail2, adaptive=adaptive) if ready else 0
        if int(meta.get("shifted", -1 if ready else 0)) != k:
            raise ValueError("prefix count disagrees with demand loads")
        if k and batch[k * PARTS - 1][1] > ready[1]:
            raise ValueError("prefix wait released before last required field")
        if screen is not None and n >= 2:
            if not tail2:
                raise ValueError("tail1 screening requires tail2")
            screen.append(tail_window(ready, wait, batch))
        shifted += k
        key = (int(meta["layer"]), int(meta["rows"]), meta["requested"], meta["loaded"])
        selected[key].append(measure(window, cost, ready, batch))
        if gaps is not None:
            gaps[key].append(copy_gaps(batch, meta, signals))
    print(f"非零按需唯一匹配={len(used)} 核对前移专家={shifted} Host与设备分别排除={dict(skipped)}")
    return selected


def compare(before, after, *, tail2=False, adaptive=False):
    groups = defaultdict(list)
    for key in before.keys() & after.keys():
        left, right = before[key], after[key]
        n = len(key[-1].split(","))
        entry = (min(len(left), len(right)), [fmean(x) for x in zip(*left)], [fmean(x) for x in zip(*right)])
        groups["全部"].append(entry)
        if adaptive:
            if 2 <= n <= ADAPTIVE_MAX:
                groups["改变策略（按需2至6个）"].append(entry)
                groups[f"按需{n}个"].append(entry)
            else:
                groups["策略相同（按需1个或超过6个）"].append(entry)
        elif tail2:
            label = "改变策略（按需超过6个）" if n > PREFIX_CAP + TAIL_RESERVE else "策略相同（按需1至6个）"
            groups[label].append(entry)
        else:
            groups[f"前移{prefix_size(n)}"].append(entry)
    if not groups:
        raise ValueError("no common demand strata")
    for label, rows in sorted(groups.items()):
        weight = sum(w for w, _, _ in rows)
        print(f"{label} 共同权重={weight}")
        for i, title in enumerate(COLUMNS):
            a = sum(w * x[i] for w, x, _ in rows) / weight
            b = sum(w * y[i] for w, _, y in rows) / weight
            print(f"  {title} {a:.3f} → {b:.3f} Δ{b - a:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("bench_results/native_hit_prefix_01"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--screen-tail1", action="store_true", help="只读 tail2 设备时间线，估算多前移一个专家")
    modes.add_argument("--adaptive", action="store_true", help="比较 tail2 和按需加载2至6个时多前移一个的策略")
    modes.add_argument("--tail2", action="store_true", help="比较前移上限4与动态保留2个专家，按策略是否变化分组")
    modes.add_argument("--gaps", action="store_true", help="只看按需拷贝间隙分布及前移就绪信号位置")
    args = parser.parse_args()
    groups = (GROUPS[1], f"parallel2_{TAIL2_TRIAL}") if args.tail2 else GROUPS
    if args.adaptive:
        groups = (TAIL2_GROUP, ADAPTIVE_GROUP)
    folders = [args.root / "token128" / name for name in groups]
    print("仅离线诊断，不修复或验收残缺采集。HIT_STAGES 为设备可识别窗口，含未配对。")
    if args.screen_tail1:
        folder = args.root / "token128" / TAIL2_GROUP
        timing(folder)
        trace = aligned_trace_path(one_trace(folder / "profile"))
        _, margin, pids = calibration(trace)
        print("READ", trace, flush=True)
        windows = []
        data = scan(events(trace, parse_float=Decimal), pids, True)
        samples(*data, margin, tail2=True, screen=windows)
        screen_tail1(windows)
        return
    signatures = [timing(folder) for folder in folders]
    if signatures[0] != signatures[1]:
        raise ValueError("timed request signatures differ")
    results = []
    for folder in folders:
        trace = aligned_trace_path(one_trace(folder / "profile"))
        _, margin, pids = calibration(trace)
        print("READ", trace, flush=True)
        signals = [] if args.gaps else None
        data = scan(events(trace, parse_float=Decimal), pids, folder.name != GROUPS[0], signals=signals)
        if args.gaps:
            gaps = defaultdict(list)
            samples(*data, margin, gaps=gaps, signals=signals)
            results.append(gaps)
        else:
            results.append(
                samples(*data, margin, tail2=folder.name == TAIL2_GROUP, adaptive=folder.name == ADAPTIVE_GROUP)
            )
        del data
    print("单位 μs。非零按需按层、行数、需求及按需加载 ID 分层，以较小样本数加权。未控制预取 ID 和机器状态。")
    if args.gaps:
        compare_gaps(*results)
        return
    print("前五项之和为发布结束到第二轮结束，其后为辅助指标，不能重复相加。")
    compare(*results, tail2=args.tail2, adaptive=args.adaptive)


if __name__ == "__main__":
    main()
