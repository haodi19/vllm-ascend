# SPDX-License-Identifier: Apache-2.0
"""One-step screening of early expert retirement on an existing MoE trace."""

from collections import Counter, defaultdict, deque
from math import isfinite

BRIDGE = 2
HISTORY = 4
GMM_US = 11
RELEASE_US = 20
CACHE_SLOTS = 24


def _pick(current, past, limit, future=None, bridge=BRIDGE):
    """Pair vulnerable residents with early misses, using only strictly better scores."""
    misses = current["dm"]
    available = current["dm_ev"] - current["need"] - current["pf"]
    count = min(limit, (len(misses) - bridge) // 2)
    if count <= 0:
        return set(), set()
    score = Counter(future) if future is not None else Counter(e for row in past for e in row)
    old = sorted(available, key=lambda e: (-score[e], e))
    new = sorted(misses, key=lambda e: (score[e], e))
    pairs = [(a, b) for a, b in zip(old[:count], new[:count]) if score[a] > score[b]]
    return {a for a, _ in pairs}, {b for _, b in pairs}


def _measure(stats, keep, retire, following):
    """Score membership immediately before the next prefetch, without replaying it."""
    need, pf, dm = (following[key] for key in ("need", "pf", "dm"))
    saved = keep & need
    lost = retire & need
    stats["actions"] += int(bool(keep))
    stats["extra"] += len(keep)
    stats["prefetch"] += len(saved & pf)
    stats["demand"] += len(saved & dm)
    stats["lost"] += len(lost)
    stats["reloaded"] += len(lost & dm)
    stats["unused"] += len((keep & pf) - need)


def _compare_victims(stats, known, past, current, following, slack):
    """Offer exactly one extra victim choice, scoring both paths from identical history."""
    stats["n"] += 1
    ordinary = known - current["need"] - current["pf"]
    victims = current["dm_ev"] - current["pf"]
    if not ordinary or not victims:
        return
    stats["candidates"] += 1
    score = Counter(e for row in past for e in row)
    saved = min(victims, key=lambda e: (-score[e], e))
    old = min(ordinary, key=lambda e: (score[e], e))
    early = min(current["dm"], key=lambda e: (score[e], e))
    # Baseline can change its victim to a spare resident, never an in-flight prefetch.
    baseline = old if score[old] < score[saved] else saved
    need = following["need"]
    stats["base"] += int(saved in need) - int(baseline in need)
    if score[early] >= score[baseline]:
        return
    stats["switch"] += 1
    gain = int(baseline in need) - int(early in need)
    stats["win"] += int(gain > 0)
    stats["loss"] += int(gain < 0)
    stats["stall"] += max(0, RELEASE_US - slack)
    if slack >= RELEASE_US:
        stats["feasible"] += 1
        stats["feasible_net"] += gain
        if current.get("whole_us", float("inf")) < RELEASE_US:
            stats["split_only"] += 1
            stats["split_net"] += gain


def _controls(by_layer):
    groups = defaultdict(Counter)
    for rows in by_layer.values():
        past = deque(maxlen=HISTORY)
        known = set()
        for current, following in zip(rows, rows[1:]):
            # The captured initial mapping is unknown. Never use a future eviction
            # to infer an ID for an online decision. Report partial states separately.
            known.difference_update(current["pf_ev"])
            known.update(current["pf"])
            known.difference_update(current["dm_ev"])
            known.update(current["need"])
            if len(known) > CACHE_SLOTS:
                return ["VICTIM_CONTROL 重建超过24槽，无法做相同缓存的替换对照。"]
            slack = current.get("slack_us")
            if len(current["dm"]) >= 3 and slack is not None and isfinite(slack):
                _compare_victims(groups[len(known) == CACHE_SLOTS], known, past, current, following, slack)
            past.append(current["need"])
    lines = [
        "VICTIM_CONTROL 同一历史打分。先用已知、本轮不用的旧驻留改选牺牲者，再允许首轮临时专家参与选择。"
        "同分优先普通替换。对照不碰在途预取。仅对能重建全部24槽的行作完整对照。",
        "缓存证据 可测 可比较 普通替换净命中 切换次数 增胜/增负 额外净命中 估计等待μs合计 "
        "余量满足次数/额外净命中 其中仅分开覆盖次数/额外净命中",
    ]
    for full, s in sorted(groups.items(), reverse=True):
        lines.append(
            f"{'完整' if full else '部分'} {s['n']} {s['candidates']} {s['base']:+d} {s['switch']} "
            f"{s['win']}/{s['loss']} {s['win'] - s['loss']:+d} {s['stall']:.2f} "
            f"{s['feasible']}/{s['feasible_net']:+d} {s['split_only']}/{s['split_net']:+d}"
        )
    return lines


def _summarize(visits):
    by_layer = defaultdict(list)
    for visit in visits:
        by_layer[visit["layer"]].append(visit)
    coverage = Counter()
    totals = defaultdict(Counter)
    tail = defaultdict(Counter)
    for rows in by_layer.values():
        past = deque(maxlen=HISTORY)
        for current, following in zip(rows, rows[1:]):
            m = len(current["dm"])
            if len(current["dm_ev"]) != m or not current["dm"] <= current["need"]:
                raise ValueError("missing demand eviction evidence or unexpected demand IDs")
            if (current["dm_ev"] & current["need"]) or (current["dm"] & current["pf"]):
                raise ValueError("ambiguous eviction or duplicate transfer")
            saved = current["dm_ev"] & following["need"]
            if not saved <= (following["pf"] | following["dm"]):
                raise ValueError("nonconsecutive visits or incomplete load evidence")
            if following["pf"] & following["dm"]:
                raise ValueError("ambiguous next-load evidence")
            coverage["pairs"] += 1
            coverage["tail"] += int(m >= 3)
            coverage["one"] += int(m >= BRIDGE + 2)
            coverage["two"] += int(m >= BRIDGE + 4)
            for limit in (1, 2):
                for oracle in (False, True):
                    keep, retire = _pick(current, past, limit, following["need"] if oracle else None)
                    _measure(totals[limit, oracle], keep, retire, following)
            slack = current.get("slack_us")
            if m >= 3 and slack is not None and isfinite(slack):
                coverage["timed"] += 1
                coverage["safe"] += int(slack >= RELEASE_US)
                for oracle in (False, True):
                    keep, retire = _pick(current, past, 1, following["need"] if oracle else None, bridge=1)
                    _measure(tail[oracle, False], keep, retire, following)
                    if keep:
                        stats = tail[oracle, False]
                        stats["stall"] += max(0.0, RELEASE_US - slack)
                        whole = current.get("whole_us")
                        if whole is not None:
                            stats["compared"] += 1
                            stats["whole_stall"] += max(0.0, RELEASE_US - whole)
                            if whole < RELEASE_US <= slack:
                                stats["only_split"] += 1
                                stats["split_net"] += len(keep & following["need"]) - len(retire & following["need"])
                    if slack >= RELEASE_US:
                        _measure(tail[oracle, True], keep, retire, following)
                        if not (current["pf"] - current["need"] - current["dm_ev"]):
                            _measure(tail[oracle, "strict"], keep, retire, following)
            past.append(current["need"])
    return coverage, totals, tail


def _tail_lines(coverage, tail):
    lines = [
        f"TAIL2 原分组数量回收 1 槽，M≥3 有 {coverage['tail']} 对，余量可测 {coverage['timed']} 对，"
        f"其中余量≥{RELEASE_US}μs 有 {coverage['safe']} 对。第二轮仍留两名，倒数第二名搬运作间隔。",
        "假定允许按需专家重排，首轮将临时专家算完后分张量复用。沿用原时长，未重新模拟排序对时序的影响。",
        f"额外空泡按触发时 max(0, {RELEASE_US}μs−余量) 估算。余量筛选只作离线敏感性分析。",
        "策略 余量筛选 触发对 下次用到(预取/按需) 损失(其中原重载) 预取前净命中 额外空泡合计μs",
    ]
    for (oracle, safe), s in tail.items():
        net = s["prefetch"] + s["demand"] - s["lost"]
        label = "无闲置预取可替代" if safe == "strict" else ("满足" if safe else "全部可测")
        lines.append(
            f"{'理论' if oracle else '历史'} {label} {s['actions']} "
            f"{s['prefetch']}/{s['demand']} {s['lost']}({s['reloaded']}) {net:+d} {s['stall']:.2f}"
        )
        if not safe and s["compared"]:
            lines.append(
                f"其中整槽可比较 {s['compared']} 对，整槽等待合计 {s['whole_stall']:.2f}μs，"
                f"仅分开覆盖可避开等待 {s['only_split']} 对，涉及下次净命中 {s['split_net']:+d}。"
            )
    lines.append("无闲置预取可替代仅保留满足余量且无本次未用、未被按需替换的预取槽的样本。")
    return lines


def screen(visits):
    """Input must be consecutive visits per layer in one request, including zero loads."""
    coverage, totals, tail = _summarize(visits)
    n = coverage["pairs"]
    if not n:
        return ["SLOT_REUSE 无可比较的同层相邻访问。"]
    lines = [
        f"SLOT_REUSE 同层相邻访问 {n} 对，含零加载，剔除每层末次。"
        f"可留两笔桥接且回收 1/2 槽的数量条件 M≥4/6 命中 {coverage['one']}/{coverage['two']} 对。",
        f"历史策略按此前最多 {HISTORY} 次同层需求计数，同分按 ID。仅当被淘汰旧专家分数更高时换槽。"
        "理论上限使用下一次真实需求，只最大化预取前净命中，不能在线执行。",
        "保留者仅选本次按需淘汰的旧驻留。下一次用到时按原路径分成预取提供和按需加载。"
        "损失含原路径下被下一次预取驱逐后重载的项。未用预取单列，不计命中。",
    ]
    lines.extend(_tail_lines(coverage, tail))
    by_layer = defaultdict(list)
    for visit in visits:
        by_layer[visit["layer"]].append(visit)
    lines.extend(_controls(by_layer))
    lines.append(
        "另留两名桥接，末轮多算。策略 上限 触发对 回收槽 下次用到(预取/按需) 损失(其中原重载) "
        "预取前净命中 原未用预取 第二轮增量估计μs/全部对"
    )
    for (limit, oracle), s in sorted(totals.items()):
        net = s["prefetch"] + s["demand"] - s["lost"]
        lines.append(
            f"{'理论' if oracle else '历史'} {limit} {s['actions']} {s['extra']} "
            f"{s['prefetch']}/{s['demand']} {s['lost']}({s['reloaded']}) {net:+d} {s['unused']} "
            f"{GMM_US * s['extra'] / n:.3f}"
        )
    lines.append(
        f"每对从原缓存独立出发。按第二轮每增加一名专家约 {GMM_US}μs 估算，不含跨流等待、"
        "首轮缩短、预取补位和后续缓存演变。命中差不能直接换算减少的传输或 Decode 收益。"
    )
    return lines
