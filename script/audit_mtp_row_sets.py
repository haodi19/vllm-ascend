# SPDX-License-Identifier: Apache-2.0
"""Read-only counts of row dependencies in a saved three-row MTP audit.

No model execution, clocks, hypothetical cache evolution or acceptance labels.
Keep the reported baseline prefetch cardinality, original victims and starting
cache fixed. Rows are assumed to follow the verifier's causal input order.
"""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from audit_native_mtp_rows import TOP_K
from audit_native_window import TOKENS
from run_native_mtp_rows import GROUP
from tail_capture_reader import CAP, ROWS, read_frames

TAIL_COUNTS = (2, 3, 4)
ID_ORDER = "ID 原序"
FIRST = "固定前一行"
BOTH = "固定前两行"
LONGEST = "最长可完成前缀"
MODES = (ID_ORDER, FIRST, BOTH, LONGEST)
MARGIN = "分差"
ROW = "首用行优先"


def prefix_length(route_ids, missing, tail, mode):
    """Use only current-layer routes and misses. Never peek at next-layer demand."""
    if tail <= 0 or mode not in MODES:
        raise ValueError("invalid tail count or mode")
    if len(missing) < tail:
        return 0
    eligible = set(missing[-tail:] if mode == ID_ORDER else missing)
    for size in range(ROWS - 1, 0, -1):
        if (mode == FIRST and size != 1) or (mode == BOTH and size != ROWS - 1):
            continue
        # Any expert shared with an earlier row must remain in the first wave.
        if len(eligible.difference(route_ids[:size].flat)) >= tail:
            return size
    return 0


def screen(frame, tail, mode):
    """Only count full replacements. A conflict or insufficient confirmed work keeps the baseline."""
    size = prefix_length(frame.route_ids, frame.missing, tail, mode)
    counts = Counter()
    if size == 0:
        return counts
    counts["eligible"] = 1
    counts["size"] = size
    counts["two_rows"] = int(size == ROWS - 1)
    # Only these rows could be known before the remaining rows complete.
    if frame.next_route_ids is None:
        raise ValueError("missing next-layer row evidence")
    prefix = set(map(int, frame.next_route_ids[:size].flat))
    if not frame.evicted.isdisjoint(prefix):
        counts["conflict"] = 1
        return counts
    if len(prefix - frame.before) < CAP:
        counts["short"] = 1
        return counts
    # Any two of these cold experts are needed. No information from the
    # remaining rows is used to choose the prefix or qualify a replacement.
    counts["enough"] = 1
    saved = len(frame.prefetched - frame.requested)
    counts["improved"] = int(saved > 0)
    counts["saved"] = saved
    return counts


def confirmed_priority(frame, size, order):
    """Break ties using the existing input-only scores, never observed later rows."""
    first = {}
    for row, ids in enumerate(frame.next_route_ids[:size]):
        for expert in ids:
            if expert not in frame.before:
                first.setdefault(int(expert), row)
    margin = Counter()
    peak = Counter()
    # Predicted scores for all rows already exist before the next layer runs.
    for ids, scores in zip(frame.predicted_ids, frame.probabilities, strict=True):
        cutoff = float(scores[TOP_K])
        for expert, score in zip(ids[:TOP_K], scores[:TOP_K], strict=True):
            peak[expert] = max(peak[expert], float(score))
            if score > cutoff:
                margin[expert] += 1 - cutoff / float(score)
    ranked = sorted(first, key=lambda e: (first[e] if order == ROW else 0, -margin[e], -peak[e], e))
    return tuple(ranked[:CAP])


def confirmed(frame, size, order):
    return frozenset(confirmed_priority(frame, size, order))


def remaining(frame, chosen):
    return tuple(sorted(frame.requested - ((frame.before - frame.evicted) | chosen)))


def replay(frames, tail, mode, order):
    """Propagate each intervention's misses to the next layer, resetting at each step."""
    counts = Counter()
    previous = None
    next_missing = ()
    for f in frames:
        current = f
        if previous is not None and previous.step == f.step:
            if previous.layer + 1 != f.layer or remaining(previous, previous.prefetched) != f.missing:
                raise ValueError(f"step {f.step} layer {f.layer}: nonconsecutive demand evidence")
            current = replace(f, missing=next_missing)
        selected = f.prefetched
        if len(selected) == CAP:
            stats = screen(current, tail, mode)
            counts.update(stats)
            if stats["enough"]:
                selected = confirmed(f, stats["size"], order)
                if len(selected) != CAP or not selected.issubset(f.requested):
                    raise ValueError("invalid prefix selection")
        next_missing = remaining(f, selected)
        counts["net"] += len(remaining(f, f.prefetched)) - len(next_missing)
        previous = f
    if counts["saved"] != counts["net"]:
        raise ValueError("inconsistent traffic accounting")
    return counts


def replay_lines(frames):
    lines = [
        "步内逐层重算下一层按需集合，换步重置。每层仍固定原始起始缓存和驱逐集合，未模拟后续步。",
        "均从已确认的冷专家中取两名。分差按原预测打分，首用行优先按最早使用行再按分差。",
        "末轮数 | 分组 | 取两名 | 首轮可凑齐前缀 | 足两名 | 连续少搬 | 比同取法 ID 多省 | 比同分组分差多省",
    ]
    for tail in TAIL_COUNTS:
        controls = {}
        for mode in (ID_ORDER, LONGEST):
            for order in (MARGIN, ROW):
                stats = replay(frames, tail, mode, order)
                saved = stats["saved"]
                controls[mode, order] = saved
                lines.append(
                    f"{tail} | {mode} | {order} | {stats['eligible']} | {stats['enough']} | {saved} | "
                    f"{saved - controls[ID_ORDER, order]:+d} | {saved - controls[mode, MARGIN]:+d}"
                )
    return lines


def summarize(frames, name):
    total = unused = 0
    for f in frames:
        if f.next_route_ids is None or frozenset(map(int, f.next_route_ids.flat)) != f.requested:
            raise ValueError(f"step {f.step} layer {f.layer}: next-layer route evidence mismatch")
        total += len(f.prefetched) + len(f.requested - ((f.before - f.evicted) | f.prefetched))
        unused += len(f.prefetched - f.requested)
    if total == 0:
        raise ValueError("no transfers in segment")
    # Single-slot and zero-prefetch windows stay in the overall denominator.
    pairs = [f for f in frames if len(f.prefetched) == CAP]
    lines = [
        f"{name} {len({f.step for f in frames})} 步，{len(frames)} 对，原预取两名 {len(pairs)} 对，"
        f"原无效预取 {unused}，两批总搬运 {total}。",
        "末轮数 | 逐对独立口径 | 首轮可凑齐前缀 | 其中两行 | 原驱逐冲突 | 冷专家不足 | 足两名 | 能少搬的对数 | "
        "可少搬次数 | 占原总搬运 | 比同末轮数 ID 多省 | 每个可凑齐前缀的样本可省专家数",
    ]
    for tail in TAIL_COUNTS:
        for mode in MODES:
            counts = Counter()
            for f in pairs:
                counts.update(screen(f, tail, mode))
            if mode == ID_ORDER:
                control = counts["saved"]
            eligible = counts["eligible"]
            saved = counts["saved"]
            delta = f"{saved - control:+d}" if mode in (ID_ORDER, LONGEST) else "—"
            per_split = f"{saved / eligible:.4f}" if eligible else "—"
            lines.append(
                f"{tail} | {mode} | {eligible} | {counts['two_rows']} | {counts['conflict']} | {counts['short']} | "
                f"{counts['enough']} | {counts['improved']} | {saved} | {saved / total:.2%} | "
                f"{delta} | {per_split}"
            )
    lines.extend(replay_lines(frames))
    return lines


def report(frames):
    steps = sorted({f.step for f in frames})
    if len(steps) < 2:
        raise ValueError("need at least two complete MTP steps")
    split = steps[len(steps) // 2]
    lines = [
        "只读已有三行 MTP 诊断。按原始行序假设因果前缀，固定各层起始缓存、驱逐集合和预取数。",
        "本层按需数不够指定末轮数时不计前缀。ID 取末尾指定数量，其余口径只统计依赖允许的组合。",
        "只在原预取两名时检查下层前缀。先排除原驱逐命中该前缀，再要求至少两名原缓存外的真实需求。",
        "可少搬次数只计满足条件的原无效预取。假设前缀路由及时到达且保持不变，未扣分批、等待及跨层开销。",
        "冷专家不足、冲突和未触发均沿用原方案。分母含零搬运。各行有重叠，勿相加或换算为时延。",
    ]
    for name, segment in (
        ("后半", [f for f in frames if f.step >= split]),
        ("前半", [f for f in frames if f.step < split]),
    ):
        lines.extend(summarize(segment, name))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read", type=Path, required=True, help="existing native_tail_screen run root")
    args = parser.parse_args()
    directory = args.read.resolve() / f"token{TOKENS}" / GROUP / "native"
    try:
        print(f"READ {directory}")
        print(report(read_frames(directory)))
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
