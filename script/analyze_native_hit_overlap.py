# SPDX-License-Identifier: Apache-2.0
"""Measure GMM/H2D overlap in actual Decode captures, on the device clock only."""

from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
from statistics import fmean

from analyze_native_pair_process import (
    ADAPTIVE_TRIAL,
    EVENT_ONLY_TRIAL,
    GUARD_TRIAL,
    MARGIN_TRIALS,
    NEXT_EVENT_TRIAL,
    PREFIX_TRIALS,
    PREP_TRIAL,
    TAIL2_EARLY_TRIAL,
    TAIL2_TRIALS,
    W13_TRIAL,
    WINDOW_TRIAL,
    WINDOW_TRIALS,
)
from analyze_native_parallel_gain import read_pairs
from check_moe_cover_window import TAIL_RESERVE, stage_costs, tail_index
from diagnose_mte_wait_timeline import HANDSHAKE
from diagnose_native_long_bubbles import interval
from diagnose_native_synchronize import Activity
from measure_native_h2d_overlap import PARTS, read_model_rows


class HitTimeline:
    def __init__(self, *, prefix=False):
        self.prefix = prefix
        self.prefix_waits = {}
        self.tasks = defaultdict(list)

    def observe(self, track, name, event):
        handshake = HANDSHAKE.fullmatch(name)
        if handshake:
            kind = handshake[1]
        else:
            normalized = name.lower().replace("_", "")
            if "groupedmatmul" not in normalized and "gmm" not in normalized:
                return
            kind = "gmm"
        self.tasks[track].append((*interval(event), kind))

    def hit_windows(self):
        # Only consecutive publish/wait markers on the same stream can
        # enclose a hit stage. A subsequent publish also ends the search
        # for the first post-wait GMM.
        for tasks in self.tasks.values():
            start = previous = prefix_wait = None
            pending = []
            for a, b, kind in sorted(tasks):
                if previous is not None:
                    yield (*previous, a if kind == "gmm" and a >= previous[3] else None)
                    previous = None
                if kind == "publish":
                    start, pending, prefix_wait = b, [], None
                elif kind == "wait":
                    # Only this trial has a second strict wait for paired demand.
                    # Keep the original publish so that early H2Ds still match.
                    if self.prefix and start is not None and not pending and prefix_wait is None:
                        prefix_wait = (a, b)
                        continue
                    if start is not None:
                        spans = [(x, y) for x, y in pending if start <= x < y <= a]
                        if spans:
                            previous = (start, spans, a, b)
                            if prefix_wait is not None:
                                if prefix_wait[1] > spans[0][0]:
                                    raise ValueError("first GMM precedes prefix readiness")
                                self.prefix_waits[(start, a)] = prefix_wait
                    start, pending = None, []
                elif start is not None:
                    pending.append((a, b))
            if previous is not None:
                yield (*previous, None)

    def inside_handshake(self):
        return Activity([span for _, spans, *_ in self.hit_windows() for span in spans])


def window_metrics(timeline, demand):
    windows = list(timeline.hit_windows())
    if not windows:
        raise ValueError("no identifiable GMM inside same-stream publish/wait")
    after = []
    before = tail = shared = wait = Decimal(0)
    for start, spans, wait_start, wait_end, next_gmm in windows:
        last = max(end for _, end in spans)
        before += wait_start - start
        tail += wait_start - last
        shared += demand.duration(last, wait_start)
        wait += wait_end - wait_start
        if next_gmm is not None:
            after.append((next_gmm - wait_end, next_gmm - start))
    n = len(windows)
    return dict(
        windows=n,
        before=before / n,
        tail=tail / n,
        shared=shared / n,
        wait=wait / n,
        following=len(after),
        after=sum(x for x, _ in after) / len(after) if after else None,
        total=sum(x for _, x in after) / len(after) if after else None,
    )


def demand_wait(timeline, pairs, batches):
    """Device-only accounting. Do not use ordinal pairing across captures or infer zero-load windows."""
    windows = sorted(timeline.hit_windows())
    matches = defaultdict(list)
    zero = unmatched = 0
    for pair in pairs:
        rows = batches.get(pair["demand_call"], [])
        if not rows:
            zero += 1
            continue
        first = min(a for a, _, _ in rows)
        last = max(b for _, b, _ in rows)
        candidates = [i for i, (start, _, _, end, _) in enumerate(windows) if start <= first and last <= end]
        if len(candidates) != 1:
            unmatched += 1
            continue
        matches[candidates[0]].append((rows, last))

    wait = busy = tail = Decimal(0)
    counted = 0
    for i, group in matches.items():
        if len(group) != 1:
            unmatched += len(group)
            continue
        _, _, start, end, _ = windows[i]
        rows, last = group[0]
        active = Activity([(a, b) for a, b, _ in rows])
        busy += active.duration(start, end)
        tail += end - max(last, start)
        wait += end - start
        counted += 1
    coverage = f"唯一匹配 {counted}/{len(pairs)}，零加载 {zero}，未唯一匹配 {unmatched}"
    if not counted:
        return coverage + "，无可用窗口"
    return (
        f"{coverage}。均值 μs，wait {wait / counted:.3f}，其中按需拷贝 {busy / counted:.3f}，"
        f"末笔按需拷贝后 {tail / counted:.3f}，其余 {(wait - busy - tail) / counted:.3f}。"
        "仅统计 wait 内部，尾段可能仍有预取或其他工作。"
    )


def stage_summary(timeline):
    """Account for both waits, including any change to the first stage's start."""
    tails = tail_index(timeline.tasks)
    windows = list(timeline.hit_windows())
    samples = []
    for window in windows:
        cost = stage_costs(window, tails)
        if cost is None:
            continue
        start, first, _, end, _ = window
        samples.append((*cost, float(first[0][0] - start), float(end - start) + cost[2]))
    if not samples:
        return f"HIT_STAGES 识别 0/{len(windows)}，无法核对两轮 GMM。\n"
    a, b, tail, head, span = map(fmean, zip(*samples))
    return (
        f"HIT_STAGES 识别 {len(samples)}/{len(windows)}，同流均值 μs。"
        f"发布结束至首轮开始 {head:.3f}，第一轮 GMM {a:.3f}，第二轮 GMM {b:.3f}，"
        f"最终等待返回至第二轮结束 {tail:.3f}，发布结束至第二轮结束 {span:.3f}。\n"
    )


PREFIX_CAP = 4


ADAPTIVE_MAX = 6


def prefix_size(n, *, tail2=False, adaptive=False):
    if adaptive:
        return n - 1 if 2 <= n <= ADAPTIVE_MAX else max(0, n - TAIL_RESERVE)
    available = max(0, n - TAIL_RESERVE)
    return available if tail2 else min(PREFIX_CAP, available)


# Independent check of the native 244 us copy / 120 us overhead / 11 us per expert model.
WINDOW_MAX_ROUTES = 12


def prefix_summary(pairs, timeline, batches, *, tail2=False, adaptive=False, window_policy=False):
    """Verify the actual demand plan and the device-side prefix barrier separately."""
    moved = []
    for pair in pairs:
        count = prefix_size(len(pair["demand_loaded"]), tail2=tail2, adaptive=adaptive)
        if window_policy:
            reserve = 1 if len(set(pair["requested"])) <= WINDOW_MAX_ROUTES else TAIL_RESERVE
            count = max(0, len(pair["demand_loaded"]) - reserve)
        if pair.get("shifted") != count:
            raise ValueError("missing or inconsistent native prefix plan")
        moved.append(count)
    windows = list(timeline.hit_windows())
    waits = list(timeline.prefix_waits.values())
    if not waits or len(waits) < len(pairs):
        raise ValueError(f"incomplete prefix wait evidence: {len(waits)}/{len(pairs)}")
    # Check actual visibility, including the last scale copy, on the device clock.
    verified = 0
    slack = []
    costs = defaultdict(list)
    tails = tail_index(timeline.tasks)
    for pair, count in zip(pairs, moved):
        loads = len(pair["demand_loaded"])
        # The tail2 control has no moved field for two misses. Include
        # its window in timing only, never as verified prefix work.
        if not count and not (tail2 and loads == 2):
            continue
        rows = sorted(batches.get(pair["demand_call"], []))
        if len(rows) != PARTS * len(pair["demand_loaded"]):
            raise ValueError("prefix demand copy count mismatch")
        match = [
            window
            for window in windows
            if window[0] <= rows[0][0] and rows[-1][1] <= window[3] and (window[0], window[2]) in timeline.prefix_waits
        ]
        if len(match) != 1:
            continue
        start, _, final_wait, end, _ = match[0]
        if count and rows[count * PARTS - 1][1] > timeline.prefix_waits[(start, final_wait)][1]:
            raise ValueError("prefix wait returned before the last prefix field completed")
        label = "超过6" if loads > ADAPTIVE_MAX else ("2" if loads == 2 else "3至6")
        margin = float(rows[-1][1] - final_wait)
        if loads > ADAPTIVE_MAX:
            slack.append(margin)
        cost = stage_costs(match[0], tails)
        if cost is not None:
            costs[label].append((*cost, float(end - start) + cost[2], margin))
        verified += int(count > 0)
    eligible = sum(n > 0 for n in moved)
    if verified != eligible:
        raise ValueError(f"unmatched prefix readiness: {verified}/{eligible}")
    duration = sum(b - a for a, b in waits) / len(waits)
    detail = ""
    if slack:
        detail = (
            f"HIT_TAIL 按需加载超过 {PREFIX_CAP + TAIL_RESERVE} 个的样本，"
            f"进入最终等待时按需搬运仍未结束 {sum(t > 0 for t in slack)}/{len(slack)}，"
            f"末笔拷贝结束减最终等待入口均值 {fmean(slack):.3f} μs。\n"
        )
    for label, group in sorted(costs.items()):
        first, second, post, span, mean_margin = map(fmean, zip(*group))
        covered = sum(row[-1] >= 0 for row in group)
        detail += (
            f"HIT_SPLIT 实际按需加载{label}个，完整双阶段 n={len(group)}，均值 μs，"
            f"首轮 GMM {first:.3f}，第二轮 GMM {second:.3f}，最终等待返回至第二轮结束 {post:.3f}，"
            f"发布结束至第二轮结束 {span:.3f}，进入最终等待时搬运尚未结束或同时结束 {covered}/{len(group)}，"
            f"余量均值 {mean_margin:.3f}。各组独立统计。\n"
        )
    return (
        f"HIT_PREFIX 前移 {sum(moved)} 个专家，涉及 {eligible}/{len(pairs)} 对，"
        f"前移权重就绪时序核对 {verified}/{eligible}，首轮前等待均值 {duration:.3f} μs。"
        f"前移专家仍计入按需加载，缓存命中口径不变。\n{detail}"
    )


def w13_windows(track):
    """Index only paired demand. Unpaired first layers have no prefix wait."""
    expected = ("publish", "wait", "gmm", "gmm", "wait", "gmm", "wait", "gmm")
    tasks = sorted(track)
    windows = []
    barriers = {}
    for i, (_, start, kind) in enumerate(tasks):
        if kind != "publish" or i + 1 == len(tasks) or tasks[i + 1][2] != "wait":
            continue
        block = tasks[i : i + len(expected)]
        if tuple(t[2] for t in block) != expected:
            raise ValueError("invalid W13 demand sequence")
        if any(a >= b for a, b, _ in block) or any(a[1] > b[0] for a, b in zip(block, block[1:])):
            raise ValueError("invalid W13 device order")
        _, prefix, up, down, gate_wait, gate, final, tail = block
        windows.append((start, [up[:2], down[:2]], *final[:2], gate[0]))
        barriers[start] = (prefix[1], gate_wait[1], gate[1], tail[1])
    return windows, barriers


def adjacent_costs(
    timeline, pairs, batches, *, w13=False, observe_transition=None, no_prefix=False, early_window=False
):
    """Use only consecutive, unambiguous windows on a single demand stream."""
    tracks = [
        track
        for track in timeline.tasks.values()
        if any(kind == "gmm" for _, _, kind in track) and any(kind == "publish" for _, _, kind in track)
    ]
    if len(tracks) != 1:
        raise ValueError("expected one demand compute stream")
    if w13:
        windows, barriers = w13_windows(tracks[0])
        if len(windows) < len(pairs):
            raise ValueError("incomplete W13 device windows")
    else:
        windows = sorted(timeline.hit_windows())
    starts = [w[0] for w in windows]
    tails = tail_index(timeline.tasks)
    if any(a[3] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("overlapping demand windows")
    mapped = {}
    for pair in pairs:
        rows = batches.get(pair["demand_call"], [])
        if w13:
            loads = len(pair["demand_loaded"])
            shifted = prefix_size(loads, tail2=True)
            if pair.get("shifted") != shifted or len(rows) != loads * PARTS:
                raise ValueError("inconsistent W13 demand plan or copy count")
        if not rows:
            continue
        index = bisect_right(starts, rows[0][0]) - 1
        if index < 0:
            if w13:
                raise ValueError("missing W13 publication")
            continue
        win = windows[index]
        if w13:
            prefix_end, gate_ready, gate_end, second_end = barriers[win[0]]
            if shifted and rows[shifted * PARTS - 1][1] > prefix_end:
                raise ValueError("prefix wait returned before prefix completion")
            # Last expert is submitted in W13, W13 scale, W2, W2 scale order.
            if rows[-3][1] > gate_ready or rows[-1][1] > win[3]:
                raise ValueError("projection wait returned before weight or scale completion")
        elif rows[-1][1] > win[3] or (not no_prefix and (win[0], win[2]) not in timeline.prefix_waits):
            continue
        if index in mapped:
            raise ValueError("ambiguous cross-layer demand correspondence")
        if w13:
            mapped[index] = pair, rows, second_end
        elif stage_costs(win, tails) is not None:
            mapped[index] = pair, rows, tails[win[2], win[3]][0][-1][1]

    def signature(pair):
        return (
            pair["layer"],
            pair["demand_rows"],
            pair["prefetch_rows"],
            tuple(pair["requested"]),
            tuple(pair["prefetch_loaded"]),
            tuple(pair["demand_loaded"]),
        )

    groups = defaultdict(list)
    for index, (current, copies, first_end) in mapped.items():
        if index + 1 not in mapped:
            continue
        following, next_copies, second_end = mapped[index + 1]
        if following["pid"] != current["pid"] or following["layer"] != current["layer"] + 1:
            continue
        pf = batches.get(following["prefetch_call"], [])
        if len(pf) != PARTS * len(following["prefetch_loaded"]):
            raise ValueError("next prefetch copy count mismatch")
        if not pf:
            continue
        start, first, wait_start, wait_end, second_start = windows[index]
        next_start, next_first, *_ = windows[index + 1]
        # Window mode publishes before the prefix wait. Its next H2D may
        # legitimately start during this layer's first GMM. The current last
        # H2D is still checked by check_next_event for every matched window.
        earliest = start if early_window else first[-1][1]
        if not (earliest <= pf[0][0] and pf[-1][1] <= next_first[0][0] and first_end <= next_start):
            raise ValueError("invalid next-layer prefetch or computation order")
        demand = Activity([(a, b) for a, b, _ in copies])
        overlap = sum((demand.duration(a, b) for a, b, _ in pf), Decimal(0))
        busy = sum(b - a for a, b, _ in copies)
        next_busy = sum(b - a for a, b, _ in pf)
        gap = pf[0][0] - copies[-1][1]
        gate_end = barriers[start][2] if w13 else tails[wait_start, wait_end][0][0][1]
        gate_overlap = demand.duration(second_start, gate_end)
        values = (
            first_end - start,
            next_start - first_end,
            second_end - next_start,
            second_end - start,
            pf[0][0] - wait_end,
            gap,
            overlap,
            max(0, pf[-1][1] - next_start),
            100 * (gap < 0),
            busy,
            next_busy,
            busy + next_busy - overlap,
            max(0, gap),
            wait_start - first[-1][1],
            wait_end - wait_start,
            second_start - wait_end,
            first_end - wait_end,
            first_end - first[-1][1],
            gate_overlap,
            100 * (gate_overlap > 0),
            first_end - copies[-1][1],
            second_start - copies[-1][1],
        )
        key = signature(current), signature(following)
        groups[key].append(tuple(map(float, values)))
        if observe_transition is not None:
            observe_transition(
                key,
                (start, first_end),
                (next_start, second_end),
                batches.get(current["prefetch_call"], []),
                copies,
                pf,
                next_copies,
            )
    return groups


def check_next_event(groups):
    """Verify device order using complete adjacent nonempty pairs, independent of Host clock."""
    gaps = [row[5] for visits in groups.values() for row in visits]
    if not gaps:
        raise ValueError("no adjacent device windows to verify next-layer event")
    early = sum(gap < 0 for gap in gaps)
    if early:
        raise ValueError(f"next-layer H2D started before demand completion in {early}/{len(gaps)} windows")
    return f"HIT_NEXT_EVENT 下层预取早于本层末笔按需完成 {early}/{len(gaps)}，最小间隔 {min(gaps):.3f} μs。\n"


def compare_adjacent(control, trial, *, ordered=False, prepared=False, w13=False, guard=False):
    """Compare repeat visits with identical two-layer demand, prefetch and actual load sets."""
    shared = control.keys() & trial.keys()
    weights = {k: min(len(control[k]), len(trial[k])) for k in shared}
    n = sum(weights.values())
    if not n:
        raise ValueError("no common adjacent demand and prefetch workloads")
    counts = [sum(map(len, side.values())) for side in (control, trial)]
    source = "tail2_next_event" if prepared else "tail2"
    target = "tail2_next_event_prep" if prepared else "tail2_next_event" if ordered else "tail2_next"
    if guard:
        source, target = "tail2_next_event", "tail2_next_event_guard"
    if w13:
        source, target = "tail2_next_event", "tail2_next_event_w13"
    lines = [
        f"HIT_NEXT {source} → {target} 同工作量权重={n}，两组可用相邻层={counts[0]}/{counts[1]}。单位 μs。",
        "仅相邻层均有按需搬运且下一层有预取搬运的完整窗口，按两层层号、行数、需求和实搬 ID 集合分层。",
        "前三项相加为两层总时长。相邻窗口会重复覆盖中间层，不能累加为 Decode。交集按设备拷贝逐笔计算。",
    ]
    labels = (
        "本层发布结束至第二轮结束",
        "本层第二轮结束至下层按需发布结束",
        "下层发布结束至第二轮结束",
        "两层总时长",
        "下层预取首拷贝起点减本层最终等待返回",
        "下层预取首拷贝起点减本层末拷贝结束",
        "本层按需与下层预取拷贝交集",
        "下层按需发布后预取剩余跨度（含零）",
        "下层预取在本层按需搬完前启动（%）",
        "本层按需拷贝占用",
        "下层预取拷贝占用",
        "上述两批拷贝占用并集",
        "上述两批之间的正间隔（含零）",
    )
    if prepared or w13:
        labels += (
            "本层首轮末笔 GMM 结束至最终等待入口",
            "本层最终等待",
            "第二轮首笔 GMM 起点减最终等待返回（负值为提前）" if w13 else "本层最终等待返回至第二轮首笔 GMM 开始",
            "本层最终等待返回至第二轮结束",
            "本层首轮末笔 GMM 结束至第二轮结束",
        )
    if w13:
        labels += (
            "第二轮首笔 GMM 与按需拷贝交集（含零）",
            "第二轮首笔 GMM 与按需拷贝重叠比例（%）",
            "按需末笔结束至第二轮结束",
            "第二轮首笔 GMM 起点减按需末笔结束（负值为提前）",
        )
    for i, name in enumerate(labels):
        a, b = (sum(w * fmean(r[i] for r in side[k]) for k, w in weights.items()) / n for side in (control, trial))
        lines.append(f"{name} {a:.3f} → {b:.3f} Δ{b - a:+.3f}")
    return "\n".join(lines)


def report(folder, *, adjacent=None):
    pairs = read_pairs(folder, cache_only=True)["pairs"]
    if not pairs:
        raise ValueError("no paired Decode calls")
    trial = folder.name.removeprefix("parallel2_")
    timeline = HitTimeline(prefix=trial in PREFIX_TRIALS)
    batches = {}
    read_model_rows(
        folder, serial=not folder.name.startswith("parallel"), by_call=batches, observe_device=timeline.observe
    )
    if trial == W13_TRIAL:
        groups = adjacent_costs(timeline, pairs, batches, w13=True)
        checked = check_next_event(groups)
        if adjacent is not None:
            adjacent[trial] = groups
        visits = [row for rows in groups.values() for row in rows]
        return (
            f"{checked}HIT_W13 {folder.name} 相邻非空窗口 {len(visits)}，"
            f"第二轮首笔 GMM 与按需拷贝重叠 {fmean(r[19] for r in visits):.2f}%，"
            f"交集均值（含零）{fmean(r[18] for r in visits):.3f} μs。"
        )
    active = timeline.inside_handshake()
    if not active.spans:
        raise ValueError("no identifiable GMM inside same-stream publish/wait")
    demand = Activity([(a, b) for p in pairs for a, b, _ in batches.get(p["demand_call"], [])])
    metrics = window_metrics(timeline, demand)
    count = 0
    shared = total = Decimal(0)
    for pair in pairs:
        rows = batches.get(pair["demand_call"], [])
        if len(rows) != PARTS * len(pair["demand_loaded"]):
            raise ValueError("demand copy count mismatch")
        common = sum((active.duration(a, b) for a, b, _ in rows), Decimal(0))
        count += int(common > 0)
        shared += common
        total += sum((b - a for a, b, _ in rows), Decimal(0))
    prefix = ""
    if timeline.prefix:
        prefix = prefix_summary(
            pairs,
            timeline,
            batches,
            tail2=trial in TAIL2_TRIALS,
            adaptive=trial == ADAPTIVE_TRIAL,
            window_policy=trial in WINDOW_TRIALS,
        )
    if trial in (*WINDOW_TRIALS, TAIL2_EARLY_TRIAL, EVENT_ONLY_TRIAL, *MARGIN_TRIALS):
        prefix += check_next_event(
            adjacent_costs(
                timeline,
                pairs,
                batches,
                no_prefix=trial == EVENT_ONLY_TRIAL,
                early_window=trial in (WINDOW_TRIAL, TAIL2_EARLY_TRIAL),
            )
        )
    elif adjacent is not None:
        groups = adjacent_costs(timeline, pairs, batches)
        if trial in (NEXT_EVENT_TRIAL, PREP_TRIAL, GUARD_TRIAL):
            # Check every identifiable adjacent window, including unmatched workloads.
            prefix += check_next_event(groups)
        adjacent[trial] = groups
    fraction = f"{shared / total:.2%}" if total else "无按需搬运"
    following = (
        f"wait 结束至下一笔 GMM 开始 {metrics['after']:.3f}，publish 结束至该 GMM 开始 {metrics['total']:.3f}"
        if metrics["following"]
        else "未识别后续 GMM"
    )
    return (
        f"{prefix}{stage_summary(timeline)}HIT_DEVICE {folder.name} 同流 publish 至 wait 之间的 GMM 与按需 H2D "
        f"有交集 {count}/{len(pairs)}，平均交集 {shared / len(pairs):.3f} μs/对（含零加载），"
        f"占按需 H2D {fraction}。只计可识别的设备 GMM，交集不等于净收益。\n"
        f"HIT_WINDOW {folder.name} 全部含 GMM 的同流窗口 n={metrics['windows']}，均值 μs。"
        f"publish 结束至 wait 开始 {metrics['before']:.3f}，其中最后一个 GMM 后 {metrics['tail']:.3f}"
        f"（与已配对按需 H2D 交集 {metrics['shared']:.3f}），wait 算子 {metrics['wait']:.3f}。"
        f"后续同流可识别 n={metrics['following']}，{following}。窗口含其他算子与空闲。\n"
        f"HIT_WAIT {folder.name} {demand_wait(timeline, pairs, batches)}"
    )
