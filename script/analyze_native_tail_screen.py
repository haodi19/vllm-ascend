# SPDX-License-Identifier: Apache-2.0
"""Offline comparison of two-stage schedules on a fixed set of Guard admissions.

Only the first wave's observed expert projections are visible to the ranker.
The scheduler sees no projections, sampled tokens or next-layer demand. All
alternative schedules assume unchanged per-expert arithmetic and initial cache.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from tail_capture_reader import read_frames

TAIL = 2
CAP = 2
PRIMARY = 6
RIDGE = 0.05
# Signed calibrations in units of the median nonzero per-row projection RMS.
SCALES = (0.05, -0.05, 0.2, -0.2, 0.8, -0.8)
MIN_STEPS = 4
FIT_MODES = ("additive", "blind", "joint")


@dataclass
class Choices:
    tails: list
    by_id: int
    light: int
    complete: int
    features: dict
    cold: np.ndarray
    row_ids: np.ndarray
    probabilities: np.ndarray


def choices(route_ids, weights, missing, predicted_ids, probabilities, before):
    """Build only pre-decision features. Gx and a cache snapshot must be ready early in a live scheduler."""
    missing = tuple(sorted(missing))
    tails = list(combinations(missing, min(TAIL, len(missing))))
    by_id = len(tails) - 1
    row_ids = predicted_ids[:, :PRIMARY]
    cold = np.asarray(list(dict.fromkeys(int(e) for e in row_ids.flat if e not in before)), dtype=int)
    presence = route_ids[:, :, None] == np.asarray(missing, dtype=int)
    priority = (np.abs(weights[:, :, None]) * presence).sum(axis=1)
    contains = presence.any(axis=1)
    tail_index = np.array([[missing.index(e) for e in t] for t in tails], dtype=int)
    impact = priority[:, tail_index].transpose(1, 0, 2)
    count = contains[:, tail_index].sum(axis=2).T
    mass = impact.sum(axis=2)
    total = mass.sum(axis=1)
    # Keep the most complete rows, then prefer earlier rows and smaller weight.
    complete = min(range(len(tails)), key=lambda i: (np.count_nonzero(count[i]), tuple(count[i] > 0), total[i]))
    present = np.isin(row_ids, cold)
    prob = np.asarray(probabilities, dtype=float)
    if (prob[:, PRIMARY] <= 0).any():
        raise ValueError("a zero seventh score cannot define the log-margin proxy")
    gap = 1 - prob[:, PRIMARY, None] / prob[:, :PRIMARY]
    # Scores are computed from the unmodified input-only prediction. In the blind
    # ablation every primary is treated as cold for choosing the tail, not for loading.
    features = {}
    for label in FIT_MODES:
        mask = np.ones_like(present) if label == "blind" else present
        context = np.stack([np.ones(len(mask)), mask.mean(1), (mask * gap).mean(1), (mask * gap).max(1)], axis=1)
        # First three terms are sums of independent expert costs. Only the
        # remaining terms can change an expert's cost given its companion.
        terms = [mass, count, (impact**2).sum(axis=2)]
        if label != "additive":
            terms += [mass**2, count**2, mass * count, (count > 0).astype(float), mass * total[:, None]]
        matrix = np.column_stack([v @ context for v in terms])
        features[label] = matrix - matrix.mean(axis=0)
    return Choices(tails, by_id, int(total.argmin()), complete, features, cold, row_ids, prob)


def plan(frame):
    return choices(
        frame.route_ids, frame.weights, frame.missing, frame.predicted_ids, frame.probabilities, frame.before
    )


def contrasts(frame):
    """Difference against the original seventh candidate. A proxy for routing, not actual mHC or attention."""
    raw = frame.projection.astype(float)
    return (raw[:, :, :PRIMARY] - raw[:, :, PRIMARY, None]) * frame.weights[:, :, None]


def evidence(frame, decision):
    # The last row is a diagnostic that waits for all outputs. Sum only visible
    # terms for each mask, never use the two unknown outputs in the early scores.
    masks = np.ones((len(decision.tails) + 1, *frame.route_ids.shape), dtype=bool)
    for i, tail in enumerate(decision.tails):
        for expert in tail:
            masks[i] &= frame.route_ids != expert
    return np.einsum("trk,rkq->trq", masks, contrasts(frame))


def rankings(decision, projected, scale):
    """Native tie order, primary pool and evictions stay fixed for every alternative."""
    prob = decision.probabilities
    delta = np.log(prob[:, :PRIMARY] / prob[:, PRIMARY, None]) + scale * projected
    margin = -np.expm1(-np.maximum(delta, 0))
    if scale == 0:
        # Match native float scores promoted to double, including exact ties.
        margin[:] = np.maximum(0, 1 - prob[:, PRIMARY, None] / prob[:, :PRIMARY])
    belongs = decision.row_ids[:, :, None] == decision.cold
    scores = (margin[:, :, :, None] * belongs).sum(axis=(1, 2))
    peak = np.where(belongs, prob[:, :PRIMARY, None], 0).max(axis=(0, 1))
    # Original encounter order breaks peak ties. If only two are eligible,
    # native takes both. Order below matters only for the delayed comparison.
    order = np.lexsort((-np.broadcast_to(peak, scores.shape), -scores), axis=1)
    return decision.cold[order]


def hits(frame, ranks):
    return np.isin(ranks[:, :CAP], list(frame.requested)).sum(axis=1)


def delayed_hits(frame, first, complete):
    """Optimistic late binding of the second slot at zero time cost."""
    chosen = set(first[:1])
    for e in complete:
        if len(chosen) >= CAP:
            break
        chosen.add(e)
    return len(chosen & frame.requested)


def train(frames):
    # All transforms and labels below are from the chronological training prefix.
    data = [(f, plan(f)) for f in frames]
    informative = [(f, d) for f, d in data if len(d.cold) > CAP]
    if not informative:
        raise ValueError("no competing cold candidates in training prefix")
    norms = [float(np.sqrt(np.mean(contrasts(f) ** 2))) for f, _ in informative]
    positive = [x for x in norms if x > 0]
    if not positive:
        raise ValueError("all expert projections zero in training prefix")
    unit = float(np.median(positive))
    trials = np.asarray(SCALES) / unit
    score = np.zeros(len(trials))
    training = []
    for f, d in informative:
        values = evidence(f, d)
        gains = np.stack([hits(f, rankings(d, values, s))[:-1] for s in trials])
        score += gains[:, d.by_id]
        if len(d.tails) > 1:
            training.append((d, gains))
    if not training:
        raise ValueError("no alternative tail pairs in training prefix")
    # Calibrate on ID order, before comparing schedules. Keep the unmodified
    # predictor as a separate baseline even if every nonzero scale loses.
    best = int(score.argmax())
    policies = [{} for _ in trials]
    for label in FIT_MODES:
        x = np.concatenate([d.features[label] / np.sqrt(len(d.tails)) for d, _ in training])
        rms = np.sqrt(np.sum(x**2, axis=0) / len(training))
        rms[rms == 0] = 1
        x /= rms
        penalty = RIDGE * len(training) * np.eye(x.shape[1])
        # The sensitivity check needs only the joint policy at other scales.
        indices = range(len(trials)) if label == "joint" else (best,)
        for index in indices:
            y = np.concatenate([(g[index] - g[index].mean()) / np.sqrt(len(d.tails)) for d, g in training])
            policies[index][label] = np.linalg.solve(x.T @ x + penalty, x.T @ y) / rms
    return best, list(zip(trials, policies, strict=True))


def pick(d, label, policies):
    value = d.features[label] @ policies[label]
    # A tie gives no evidence to depart from the existing ID order.
    return d.by_id if value[d.by_id] >= value.max() else int(value.argmax())


def unequal_pair_sums(route_ids, d, outcomes):
    """Unchanged row coverage, changed pair interaction. Report at most once per frame."""
    lookup = dict(zip(d.tails, outcomes, strict=True))
    groups = [set(row) for row in route_ids]
    comparable = False
    for row, group in enumerate(groups):
        exclusive = group - set().union(*(g for i, g in enumerate(groups) if i != row))
        for a, b, c, e in combinations(sorted(exclusive.intersection(t for pair in d.tails for t in pair)), 4):
            comparable = True
            sums = (lookup[a, b] + lookup[c, e], lookup[a, c] + lookup[b, e], lookup[a, e] + lookup[b, c])
            if len(set(sums)) > 1:
                return True, True
    return comparable, False


def evaluate(frame, scale, policies, previous=None):
    d = plan(frame)
    # Decide the schedule before observing the per-expert outputs.
    selected = {label: pick(d, label, policies) for label in FIT_MODES}
    # Break just the cache-to-order link. Use the same coefficients, current
    # routes and input-only prediction, but the preceding visit's cache.
    old = (
        d
        if previous is None
        else choices(frame.route_ids, frame.weights, frame.missing, frame.predicted_ids, frame.probabilities, previous)
    )
    selected["stale"] = pick(old, "joint", policies)
    observed = evidence(frame, d)
    native = rankings(d, observed[:1], 0)[0, :CAP]
    if frozenset(native) != frame.prefetched:
        raise ValueError(f"step={frame.step} layer={frame.layer}: failed zero-correction replay")
    ranks = rankings(d, observed, scale)
    outcome = hits(frame, ranks)
    early = outcome[:-1]
    limit = min(CAP, len(set(d.cold) & frame.requested))
    gains = {
        "original": len(frame.prefetched & frame.requested),
        "id": early[d.by_id],
        "light": early[d.light],
        "complete": early[d.complete],
        "late_second": delayed_hits(frame, ranks[d.by_id], ranks[-1]),
        **{label: early[idx] for label, idx in selected.items()},
        "full": outcome[-1],
        "oracle": early.max(),
        "pool": limit,
    }
    # Demand misses computed from the unchanged original post-eviction map.
    demand = len(frame.requested - (frame.before - frame.evicted))
    comparable, unequal = unequal_pair_sums(frame.route_ids, d, early)
    stats = dict(
        windows=1,
        eligible=len(d.tails) > 1,
        competing=len(d.tails) > 1 and len(d.cold) > CAP,
        # NumPy boolean addition in Counter.update would collapse multiple matches into True.
        variable=int(early.min() != early.max()),
        comparable=comparable,
        unequal=unequal,
        changed=selected["joint"] != d.by_id,
        switched=selected["joint"] != selected["stale"],
        prefetch=len(frame.prefetched),
        demand=demand,
    )
    return stats, gains


def opportunity_summary(changed, rows):
    """Count windows separately from the number of experts saved."""
    possible = rows["oracle"] > rows["id"]
    better = rows["joint"] > rows["id"]
    worse = rows["joint"] < rows["id"]
    tied = changed - int(better.sum() + worse.sum())
    return (
        f"固定首轮投影，枚举尾对后可优于 ID 的有 {possible.sum()} 对，联合策略改善 {better.sum()} 对，"
        f"错过 {(possible & ~better).sum()} 对。换尾后命中数持平 {tied} 对，退步 {worse.sum()} 对"
        f"（其中原本有改善空间 {(possible & worse).sum()} 对）。"
    )


def sensitivity_report(held_out, best, trials):
    """Freeze the training prefix's scale selection and compare against ID at each scale."""
    totals = np.zeros((len(trials), 4), dtype=int)
    for frame in held_out:
        d = plan(frame)
        original = len(frame.prefetched & frame.requested)
        selected = [pick(d, "joint", policies) for _, policies in trials]
        observed = evidence(frame, d)[:-1]
        for index, (scale, _) in enumerate(trials):
            early = hits(frame, rankings(d, observed, scale))
            control = early[d.by_id]
            joint = early[selected[index]]
            totals[index] += (control - original, joint - original, joint - control, early.max() - control)
    lines = [
        "投影系数敏感性。每个系数单独用训练段拟合联合策略，* 为原训练段选定系数，评估段不参与选取。",
        "系数 | ID 较原预取少搬 | 联合较原预取少搬 | 联合较同系数 ID 少搬 | 最优尾对较同系数 ID 少搬（上界）",
    ]
    for index, (scale, _) in enumerate(trials):
        marker = "*" if index == best else ""
        lines.append(f"{marker}{scale:.6g} | " + " | ".join(f"{value:+d}" for value in totals[index]))
    return lines


def report(frames):
    steps = sorted({f.step for f in frames})
    if len(steps) < MIN_STEPS:
        raise ValueError("need at least four complete two-draft steps for holdout")
    split = steps[len(steps) // 2]
    train_set = [f for f in frames if f.step < split]
    held_out = [f for f in frames if f.step >= split]
    best, trials = train(train_set)
    scale, policies = trials[best]
    previous = {f.layer: f.before for f in train_set}
    stats = Counter()
    results = []
    for f in held_out:
        row, gains = evaluate(f, scale, policies, previous[f.layer])
        previous[f.layer] = f.before
        stats.update(row)
        results.append((f.step, gains))
    labels = {
        "original": "原预取",
        "id": "原 ID 顺序 + 首轮投影",
        "light": "门权和最小的两名留后",
        "complete": "优先保全整行",
        "late_second": "ID 首选 + 次名等完整输出",
        "additive": "含缓存特征，逐专家打分",
        "blind": "联合打分，去掉缓存特征",
        "stale": "同一联合策略，按上次缓存分组",
        "joint": "联合打分，含缓存特征",
        "full": "等完整输出再选两名",
        "oracle": "事后最优尾对（上界）",
        "pool": "事后最优选集（池内上界）",
    }
    rows = {key: np.array([r[key] for _, r in results], dtype=int) for key in labels}
    lines = [
        f"TAIL_SCREEN 已核对输出和用量、层序及预取集合。完整双草稿步 {len(steps)}，相邻层 {len(frames)}。",
        f"按时间前 {len(steps) // 2} 步校准，后 {len(steps) - len(steps) // 2} 步评估。"
        f"同一请求，非跨请求验证。校准系数 {scale:.6g}，仅用训练段 ID 顺序选取。",
        "本层 3..41 → 下层 4..42。每对固定原起始缓存、前六候选、保护、受害者和实际预取数。"
        "仅调整候选排名，不推演后续缓存。",
        "投影近似不含完整残差或 Attention。分组假设原输入预测能提前计算，延迟选择忽略等待开销。均非实测时延。",
        f"评估 {stats['windows']} 对，能换尾对 {stats['eligible']}，其中冷候选多于两名 {stats['competing']}，"
        f"改变尾对后命中数有差异 {stats['variable']} 对。",
        f"同一行至少四名独占缺失 {stats['comparable']} 对，其中尾对损失不能按单专家相加 {stats['unequal']} 对。"
        f"联合策略相对 ID 换尾 {stats['changed']} 对。",
        opportunity_summary(stats["changed"], rows),
        f"只把分组依据改成同层上次缓存，尾对变化 {stats['switched']} 对。预取仍用本次缓存。",
        f"固定预取 {stats['prefetch']} 次。正值为减少搬运的专家次数，胜负以相同投影的 ID 顺序为参照。",
        "方案 | 预取有效 | 按需加载 | 两批合计 | 较原预取少搬 | 较 ID 少搬 | 胜/负",
    ]
    for key, values in rows.items():
        total = int(values.sum())
        misses = stats["demand"] - total
        diff = values - rows["id"]
        lines.append(
            f"{labels[key]} | {total} | {misses} | {stats['prefetch'] + misses} | "
            f"{total - rows['original'].sum():+d} | {diff.sum():+d} | {(diff > 0).sum()}/{(diff < 0).sum()}"
        )
    lines.append("联合策略独立贡献（正值为少搬）。按完整步比较，列出胜/平/负和评估段前后半差值。")
    held_steps = steps[len(steps) // 2 :]
    for key in ("original", "id", "light", "complete", "late_second", "additive", "blind", "stale", "full"):
        by_step = Counter()
        for step, result in results:
            by_step[step] += int(result["joint"] - result[key])
        net = np.array([by_step[step] for step in held_steps])
        mid = len(net) // 2
        lines.append(
            f"对比{labels[key]} {net.sum():+d}，胜/平/负 {(net > 0).sum()}/{(net == 0).sum()}/{(net < 0).sum()}，"
            f"前后半 {net[:mid].sum():+d}/{net[mid:].sum():+d}"
        )
    lines.extend(sensitivity_report(held_out, best, trials))
    return "\n".join(lines)


def analyze(directory):
    return report(read_frames(directory))
