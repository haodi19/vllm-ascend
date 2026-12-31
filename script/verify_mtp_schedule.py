# SPDX-License-Identifier: Apache-2.0
"""Test a causal prefix cut on one instrumented verifier request.

Only the fixed policy executes on hardware. Cut selection uses training steps
and current-layer dependencies. Playback charges all attempts, including rows
that reveal no useful prefetch, and never feeds a future gate into the chooser.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import fmean, median

from analyze_native_dma_overlap import calibration
from audit_moe_decode_windows import PARTS, TAIL, Device, decode_visits, map_stages
from audit_mtp_prefix_window import CAP, LAYERS, ROWS, first_use
from measure_native_h2d_overlap import aligned_trace_path, one_trace, read_model_rows
from mtp_schedule_capture import read_routes

# Not fitted on the evaluated steps. 11 us is the observed second GMM pair
# increment in the older Tail2 experiment. Recheck against same-run copies.
TAIL_COST_US = 11.0
MIN_STEPS = 4
MAX_RESERVE = TAIL + 2
SCENARIOS = ((1.0, 1.0), (0.75, 0.75), (0.5, 0.75))
STATIC = ("就绪即算", "固定留二", "固定留三", "固定留四", "能留三就留三")
DUAL = "双限时"
EAGER = "同前缀即算"
COMPUTE = "仅计算限时"
SUBMIT = "仅提交限时"
POLICIES = (*STATIC, COMPUTE, SUBMIT, DUAL, EAGER)


@dataclass(frozen=True)
class Features:
    layer: int
    misses: int
    # Number of misses NOT required for one or two complete causal rows.
    suffix: tuple[int, int]


@dataclass(frozen=True)
class Sample:
    step: int
    features: Features
    # These fields are only used to calibrate or score, never to choose on holdout.
    advance: tuple[float, ...]
    compute: float
    first: float
    path: float
    callback: float
    submit: float
    reactive_lead: float
    transfer: float
    savings: tuple[int | None, int | None]


@dataclass(frozen=True)
class Calibration:
    path: dict[int, float]
    compute: dict[int, float]
    latest: dict[int, float]
    lead: float
    unit: float
    # How much earlier the first wave may start, by number left in wave two
    # and whether the cut must wait for at least one demand copy.
    advance: dict[tuple[int, bool], float]


@dataclass(frozen=True)
class Cut:
    rows: int
    reserve: int


@dataclass(frozen=True)
class Result:
    decision: Cut | None
    saved: int = 0
    eligible: bool = False
    compute_late: float = 0
    submit_late: float = 0
    extra: int = 0

    @property
    def wait(self):
        return max(self.compute_late, self.submit_late)

    def budget(self, per_saved):
        return self.saved * per_saved - self.wait - self.extra * TAIL_COST_US


def possible_savings(nxt, routes):
    """Fix the original victim slots and allow replacement by two confirmed cold experts."""
    # Demand after prefetch may include an evicted resident. It was not cold.
    cold = (nxt["dm"] - nxt["pf_ev"]) | (nxt["pf"] & nxt["need"])
    unused = len(nxt["pf"] - nxt["need"])
    result = []
    for q in range(1, ROWS):
        prefix = set(routes[:q].flat)
        can_replace = not prefix & nxt["pf_ev"] and len(prefix & cold) >= CAP
        result.append(unused if can_replace else None)
    return tuple(result)


def release_advances(current, ready):
    """Shift only the original DMA dependency, keeping handshake/GMM costs unchanged."""
    dma = current["copies"]
    floor = max(ready[0], dma[0][0])
    if current["prefetch"]:
        floor = max(floor, current["prefetch"][-1][1])
    m = len(current["dm"])
    if len(dma) != m * PARTS or m < TAIL:
        raise ValueError("invalid demand count")

    def release(t):
        return max(floor, dma[(m - t) * PARTS - 1][1]) if m > t else floor

    return tuple(float(release(TAIL) - release(t)) for t in range(TAIL, m + 1))


def extract(visits, stages, rows, planning):
    map_stages(visits, stages)
    excluded = Counter()
    samples = []
    for (step, pos, routes), (step2, idx, following) in zip(rows, rows[1:]):
        current = visits[pos]
        layer = current["layer"]
        if layer not in LAYERS:
            continue
        nxt = visits[idx]
        if step != step2 or idx != pos + 1 or nxt["layer"] != layer + 1:
            raise ValueError("nonconsecutive true routing rows")
        m = len(current["dm"])
        if m < TAIL or len(nxt["pf"]) != CAP or not nxt["dm"]:
            excluded["原搬运数不满足"] += 1
            continue
        k = current.get("stage_index")
        if k is None or nxt.get("stage_index") != k + 1:
            excluded["无唯一相邻计算窗口"] += 1
            continue
        publish, ready, _, _, wait, _, last = stages[k]
        prefetch = nxt["prefetch"]
        dma = current["copies"]
        if len(prefetch) != CAP * PARTS or prefetch[0][0] < dma[-1][1]:
            raise ValueError("invalid cross-layer fence")
        start, submit = planning[idx]
        if start > submit:
            raise ValueError("invalid Host order")
        base = wait[0]
        path = stages[k + 1][0][1] - last[1]
        if path <= 0 or dma[0][0] < publish[1]:
            raise ValueError("invalid physical publication order")
        suffix = tuple(len(current["dm"] - set(routes[:q].flat)) for q in (1, 2))
        expected = sum(n >= TAIL for n in suffix)
        if first_use(routes, current["dm"], TAIL)[0] != expected:
            raise ValueError("prefix dependency mismatch")
        # Median time for a whole expert on this stream (including internal gaps).
        unit = median(float(dma[i + PARTS - 1][1] - dma[i][0]) for i in range(0, len(dma), PARTS))
        samples.append(
            Sample(
                step,
                Features(layer, m, suffix),
                release_advances(current, ready),
                float(wait[1] - base),
                float(prefetch[0][0] - base),
                float(path),
                float(start - base),
                float(submit - base),
                float(dma[0][0] - publish[1]),
                unit,
                possible_savings(nxt, following),
            )
        )
    if not samples:
        raise ValueError("no jointly identified windows")
    return samples, excluded


def calibrate(samples):
    by_layer = defaultdict(list)
    advance = defaultdict(list)
    for s in samples:
        by_layer[s.features.layer].append(s)
        for i, gain in enumerate(s.advance[: MAX_RESERVE - TAIL + 1]):
            t = i + TAIL
            advance[t, s.features.misses > t].append(gain)

    # Calibrate the two windows separately on each layer. One global pair
    # of constants would make one deadline redundant by construction.
    def layer_medians(value):
        overall = median(value(s) for s in samples)
        return {layer: median(map(value, by_layer[layer])) if by_layer[layer] else overall for layer in LAYERS}

    # Reactive publication to first DMA is an observed proxy for the cost of
    # waking a worker, planning, and submitting. It is not an Event wait.
    return Calibration(
        layer_medians(lambda s: s.path),
        layer_medians(lambda s: s.compute),
        layer_medians(lambda s: s.first - s.reactive_lead),
        median(s.reactive_lead for s in samples),
        median(s.transfer for s in samples),
        {key: median(values) for key, values in advance.items()},
    )


def choose(features, policy, model, fractions):
    """All decisions precede access to the following layer and actual clocks."""
    limits = features.suffix
    if limits[0] < TAIL:
        return None
    if policy in STATIC:
        t = {"固定留三": TAIL + 1, "固定留四": MAX_RESERVE}.get(policy, TAIL)
        q = sum(size >= t for size in limits)
        if not q:
            return None
        if policy == STATIC[0]:
            t = limits[q - 1]
        elif policy == STATIC[-1]:
            t = min(TAIL + 1, limits[q - 1])
        return Cut(q, t)
    if policy not in (DUAL, EAGER, COMPUTE, SUBMIT):
        raise ValueError("unknown policy")
    for q in range(ROWS - 1, 0, -1):
        work = model.path[features.layer] * fractions[q - 1]
        for t in range(TAIL, min(MAX_RESERVE, limits[q - 1]) + 1):
            gain = model.advance.get((t, features.misses > t))
            if gain is None:
                continue
            if policy != SUBMIT and work > model.compute[features.layer] + gain:
                continue
            if policy != COMPUTE and work > model.latest[features.layer] + gain:
                continue
            return Cut(q, limits[q - 1] if policy == EAGER else t)
    return None


def evaluate(sample, cut, fractions, lead_extra=0.0):
    if cut is None:
        return Result(None)
    if not 1 <= cut.rows < ROWS or not TAIL <= cut.reserve <= sample.features.suffix[cut.rows - 1]:
        raise ValueError("unsafe cut: prefix still depends on a missing expert")
    work = sample.path * fractions[cut.rows - 1] - sample.advance[cut.reserve - TAIL]
    compute_late = max(0.0, work - sample.compute)
    submit_late = max(0.0, work + sample.reactive_lead + lead_extra - sample.first)
    net = sample.savings[cut.rows - 1]
    # No credit for a missed deadline. Charge the maximum overrun once.
    return Result(
        cut,
        (net or 0) if not (compute_late or submit_late) else 0,
        net is not None,
        compute_late,
        submit_late,
        cut.reserve - TAIL,
    )


def projected(samples, policy, model, fractions, lead_extra=0.0):
    return [evaluate(s, choose(s.features, policy, model, fractions), fractions, lead_extra) for s in samples]


def compare(results, other, samples, per_saved):
    """Paired difference over verifier steps. Never pool the predictions across methods."""
    by_step = Counter()
    different = 0
    for s, a, b in zip(samples, results, other, strict=True):
        by_step[s.step] += a.budget(per_saved) - b.budget(per_saved)
        different += int(a.decision != b.decision)
    positive = sum(x > 0 for x in by_step.values())
    negative = sum(x < 0 for x in by_step.values())
    return different, sum(by_step.values()) / len(samples), (positive, len(by_step) - positive - negative, negative)


def scenario(train, test, model, fractions):
    """Choose the strongest simple control on calibration steps only."""

    def train_score(policy):
        return fmean(r.budget(model.unit) for r in projected(train, policy, model, fractions))

    best = max(STATIC, key=train_score)
    projected_rows = {policy: projected(test, policy, model, fractions) for policy in POLICIES}
    lines = [
        f"前缀一/二行耗时假设为各自原整批路径的 {fractions[0]:.0%}/{fractions[1]:.0%}。校准段选出的简单对照为{best}。",
        "策略 | 尝试 | 其中两行 | 尾二/三/四及以上 | 可改选 | 双达标 | 达标可少搬 | "
        "计算超时/提交超时 | 超时均值 | 末轮增量 | 余量",
    ]
    for label, results in projected_rows.items():
        cuts = [r.decision for r in results if r.decision is not None]
        counts = Counter(min(c.reserve, MAX_RESERVE) for c in cuts)
        lines.append(
            f"{label} | {len(cuts)} | {sum(c.rows == ROWS - 1 for c in cuts)} | "
            f"{counts[TAIL]}/{counts[TAIL + 1]}/{counts[MAX_RESERVE]} | {sum(r.eligible for r in results)} | "
            f"{sum(r.decision is not None and r.wait == 0 for r in results)} | {sum(r.saved for r in results)} | "
            f"{sum(r.compute_late > 0 for r in results)}/{sum(r.submit_late > 0 for r in results)} | "
            f"{fmean(r.wait for r in results):.2f} | {fmean(r.extra * TAIL_COST_US for r in results):.2f} | "
            f"{fmean(r.budget(model.unit) for r in results):+.2f}"
        )
    current = projected_rows[DUAL]
    if any(a.eligible != b.eligible for a, b in zip(current, projected_rows[EAGER], strict=True)):
        raise ValueError("matched eager control changed route eligibility")
    lines.append("双限时相对对照 | 决策不同 | 余量差(兑现0%/50%/100%) | 100%时按完整步胜/平/负")
    for label in (best, EAGER, COMPUTE, SUBMIT):
        control = projected_rows[label]
        scores = [compare(current, control, test, ratio * model.unit) for ratio in (0, 0.5, 1)]
        different, _, (wins, ties, losses) = scores[-1]
        lines.append(
            f"{label} | {different} | "
            + "/".join(f"{score[1]:+.2f}" for score in scores)
            + f" | {wins}/{ties}/{losses}"
        )
    tight = projected(test, DUAL, model, fractions, lead_extra=30.0)
    lines.append(
        f"固定双限时决策，若临时重排额外占用 30 μs，达标可少搬 {sum(r.saved for r in tight)}，"
        f"余量 {fmean(r.budget(model.unit) for r in tight):+.2f} μs/对。"
    )
    return lines


def summary(samples, margin):
    steps = sorted({s.step for s in samples})
    if len(steps) < MIN_STEPS:
        raise ValueError("too few complete verifier steps for an independent time split")
    split = steps[len(steps) // 2]
    train = [s for s in samples if s.step < split]
    test = [s for s in samples if s.step >= split]
    model = calibrate(train)
    if min(model.unit, model.lead) <= 0:
        raise ValueError("invalid transfer/notification calibration")
    # Callback entry precedes plan and commit. load_submit follows both and
    # may include a wait for event issuance. Neither is a precise commit stamp.
    passed = sum(s.submit + margin < 0 for s in test)
    open_ = sum(s.callback - margin > 0 for s in test)
    # If first DMA already precedes compute-stream release, any nonnegative
    # notification latency makes the transfer constraint at least as tight.
    dma_first = sum(s.first <= s.compute for s in test)
    train_layers = {s.features.layer for s in train}
    binding = sum(model.latest[layer] <= model.compute[layer] for layer in train_layers)
    lines = [
        f"按完整步先后切分，校准 {len(steps) // 2} 步 {len(train)} 对，"
        f"评估 {len(steps) - len(steps) // 2} 步 {len(test)} 对。"
        "同一请求内留出，未做跨请求泛化验证。",
        "实测，起点为本层最终等待入口，单位 μs。预取选集在回调开始与提交开始之间锁定，Event 只控制实际传输。",
        f"评估段下层预取回调开始/提交开始/首搬相对起点中位数 "
        f"{median(s.callback for s in test):+.2f}/{median(s.submit for s in test):+.2f}/"
        f"{median(s.first for s in test):+.2f}，"
        f"校准余量 ±{margin:.2f}。起点处已锁定/尚未开始/不确定 {passed}/{open_}/{len(test) - passed - open_}。",
        f"原三行路径（本层末轮结束至下层按需发布结束）中位数 {median(s.path for s in test):.2f}。"
        f"原等待窗口中位数 {median(s.compute for s in test):.2f}。",
        f"即使通知零开销，首搬也不晚于计算流恢复 {dma_first}/{len(test)} 对。"
        "若全部满足，当前时序下计算约束不会改变只按首搬限时的选择。",
        f"校准段中位数，每专家跨度 {model.unit:.2f}，本层发布结束至按需首搬 {model.lead:.2f}。"
        "后者用作推迟预取规划后从发布到首搬的代理成本。",
        f"按层校准后提交限制更紧或相同 {binding}/{len(train_layers)} 层。"
        "若两种规则的决策完全相同，不计双限时的独立贡献。",
        "以下假设允许推迟预取规划，沿用每对原缓存和驱逐，按首次使用行排搬运。"
        "同一个专家跨行只分组一次。逐对独立，不递推，未修改模型执行。",
        "先用本层缺失与前半段耗时挑选最长前缀，再选可合算最多专家的分界。"
        "同前缀即算只取消等候凑批，固定留三若无法保留三名则回退原方案，能留三就留三优先保持留二时的最长前缀。",
        "评估时按本对拷贝进度估算提前量，首轮计算时长不变。原计算流恢复前算完且计入通知后赶上下层首搬才计少搬。"
        "只有前缀足两名原缓存外专家且无驱逐冲突才可改选。",
        "平均值分母含未触发的全部评估对。超时取两项正超时较大值，末轮每多一名按 11 μs 计。"
        "余量假设达标少搬全部兑现，扣超时和末轮增量。正值是可容纳的额外开销，"
        "未扣后缀拆分、KV 及跨层影响，不能换算 TPOT。",
    ]
    for fractions in SCENARIOS:
        lines.extend(scenario(train, test, model, fractions))
    return lines


def report(group):
    """Parse one model capture, retaining no data outside the result directory."""
    trace = aligned_trace_path(one_trace(group / "profile"))
    _, margin, _ = calibration(trace)
    device = Device()
    batches, records, marks = {}, {}, {}
    _, details = read_model_rows(
        group, by_call=batches, observe_device=device.observe, evidence=records, host_marks=marks
    )
    visits = decode_visits(records, batches)
    rows, messages = read_routes(group, visits)
    # decode_visits proved step/layer order. A final prefetch may lack a consumer.
    targets = [i for i, v in enumerate(visits) if v["layer"]]
    prefetch = [call for call in sorted(records) if records[call]["kind"] == "prefetch"]
    planning = {}
    for idx, call in zip(targets, prefetch[: len(targets)], strict=True):
        if int(records[call]["layer"]) != visits[idx]["layer"]:
            raise ValueError("prefetch call mismatch")
        planning[idx] = marks[call]
    samples, excluded = extract(visits, device.stages(), rows, planning)
    if len(samples) + sum(excluded.values()) != len({s for s, _, _ in rows}) * len(LAYERS):
        raise ValueError("adjacent-layer accounting mismatch")
    return "\n".join(
        [
            *details,
            *messages,
            f"同次路由与设备窗口匹配 {len(samples)}，排除 {dict(excluded)}。",
            *summary(samples, float(margin)),
        ]
    )
