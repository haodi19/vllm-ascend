# SPDX-License-Identifier: Apache-2.0
"""Compare eager and deferred causal-prefix computation using two independent, read-only audits."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean, median

from analyze_native_pair_process import GUARD_TRIAL, MARGIN_TRIAL
from audit_moe_decode_windows import ERRORS, PARTS, TAIL, Device, decode_visits, map_stages
from audit_mtp_row_sets import GROUP, LONGEST, ROW, TOKENS, confirmed_priority, remaining, screen
from measure_native_h2d_overlap import read_model_rows
from tail_capture_reader import CAP, LAYERS, ROWS, prefetch_priority, read_frames

RESERVES = (TAIL, TAIL + 1, TAIL + 2)
TIME_FRACTIONS = (0.5, 0.75, 1.0)
EXTRA_US = (0, 30, 60)


def first_use(routes, missing, reserve):
    """Place each missing expert once. Shared experts run on all rows in the first wave."""
    ordered = tuple(dict.fromkeys(int(e) for e in routes.flat if e in missing))
    if set(ordered) != set(missing) or len(ordered) != len(missing) or reserve < 1:
        raise ValueError("invalid missing experts or reserve")
    if len(ordered) < reserve:
        return 0, 0, 0
    late = set(ordered[-reserve:])
    for q in range(ROWS - 1, 0, -1):
        earlier = set(routes[:q].flat)
        if late.isdisjoint(earlier):
            # Strong control: consume all resident experts, including later rows,
            # as soon as prefix misses arrive. Only suffix-only misses remain.
            eager_tail = len(set(missing) - earlier)
            shared = len(earlier.intersection(routes[q:].flat))
            return q, eager_tail, shared
    return 0, 0, 0


def lock_first(frame, q):
    """Commit the top prediction, use a distinct confirmed miss for slot two if possible."""
    ranked = prefetch_priority(frame.predicted_ids, frame.probabilities, frame.before)
    if len(ranked) != CAP or frozenset(ranked) != frame.prefetched:
        raise ValueError("inconsistent fixed-cap prediction")
    first = ranked[0]
    for expert in confirmed_priority(frame, q, ROW):
        if expert != first:
            return frozenset((first, expert))
    return frame.prefetched


def compare_splits(frames, reserve, *, second_only=False):
    """Use identical confirmed choices for both schedules. Never use a future route to choose a cut."""
    counts = Counter()
    last = None
    pending = ()
    for frame in frames:
        missing = frame.missing
        if last is not None and last.step == frame.step:
            if last.layer + 1 != frame.layer or remaining(last, last.prefetched) != missing:
                raise ValueError("inconsistent consecutive MTP frames")
            missing = pending
        last = frame
        chosen = frame.prefetched
        original = remaining(frame, chosen)
        counts["baseline"] += len(original) + len(chosen)
        if len(chosen) == CAP:
            q, eager, shared = first_use(frame.route_ids, missing, reserve)
            stats = screen(replace(frame, missing=missing), reserve, LONGEST)
            if q != stats["size"]:
                raise ValueError("first-use order failed to reproduce the longest prefix")
            if q:
                counts["attempts"] += 1
                counts["two_rows"] += int(q == ROWS - 1)
                counts["shared"] += shared
                counts["eager_tail"] += eager
                counts["can_defer"] += int(eager > reserve)
                counts["moved"] += eager - reserve
                counts["plus_one"] += max(0, eager - reserve - 1)
                if second_only and not stats["conflict"]:
                    chosen = lock_first(frame, q)
                    counts["changed"] += int(chosen != frame.prefetched)
                    counts["saved"] += len(chosen & frame.requested) - len(frame.prefetched & frame.requested)
                elif not second_only and stats["enough"]:
                    chosen = frozenset(confirmed_priority(frame, q, ROW))
                    if len(chosen) != CAP or not chosen <= frame.requested:
                        raise ValueError("invalid prefix replacement")
                    counts["confirmed"] += 1
                    counts["saved"] += stats["saved"]
        pending = remaining(frame, chosen)
        counts["net"] += len(original) - len(pending)
    if counts["net"] != counts["saved"] or not counts["baseline"]:
        raise ValueError("inconsistent replay traffic")
    return counts


def route_report(frames):
    steps = sorted({f.step for f in frames})
    if len(steps) < 2:
        raise ValueError("need at least two steps")
    split = steps[len(steps) // 2]
    print("A 路由诊断。步内递推，沿用原缓存、驱逐和预取数。两种次序都按首次使用行排列缺失专家。")
    print("逐对核验能否复现最长前缀。两种调度使用同一前缀、同一预取，假设都能按时拿到真实路由。")
    print("立即算=前缀所需搬完就算全部命中及前缀缺失。延后算=等到仅剩 t 名待搬，额外合算后续行的专家。")
    print("两种调度的少搬相同。多纳入首轮才是独立差异。跨行共有是直接拆批可能重复分组的专家数，不是重复搬运。")
    print(
        "范围 | t | 总对数 | 尝试/其中两行 | 足两名 | 少搬/原总量 | 跨行共有 | 立即算末轮总数 | "
        "可多算对数 | 多纳入首轮总数 | 每次尝试多纳入 | 保持前缀多留一名后仍可多纳入总数"
    )
    parts = (
        ("前半", [f for f in frames if f.step < split]),
        ("后半", [f for f in frames if f.step >= split]),
        ("全部", frames),
    )
    for label, part in parts:
        for reserve in RESERVES:
            c = compare_splits(part, reserve)
            mean = f"{c['moved'] / c['attempts']:.3f}" if c["attempts"] else "—"
            print(
                f"{label} | {reserve} | {len(part)} | {c['attempts']}/{c['two_rows']} | {c['confirmed']} | "
                f"{c['saved']}/{c['baseline']} | {c['shared']} | {c['eager_tail']} | "
                f"{c['can_defer']} | {c['moved']} | {mean} | {c['plus_one']}"
            )
    print("另算先锁定原预测第一名，前缀若有其他真实冷专家则用于次搬。允许只确认一名，仍排除驱逐冲突。")
    print("原生按 ID 搬运，这里假设改用预测优先级先发第一名。与上表各自独立递推。")
    print("范围 | t | 尝试 | 改选次名 | 少搬/原总量")
    for label, part in parts:
        for reserve in RESERVES:
            c = compare_splits(part, reserve, second_only=True)
            print(f"{label} | {reserve} | {c['attempts']} | {c['changed']} | {c['saved']}/{c['baseline']}")


def deadlines(visits, stages):
    """Use physically adjacent device windows and original, complete four-copy expert batches only."""
    map_stages(visits, stages)
    counts = Counter()
    samples = []
    for current, nxt in zip(visits, visits[1:]):
        if current["layer"] not in LAYERS:
            continue
        if nxt["layer"] != current["layer"] + 1:
            raise ValueError("missing layer in device visits")
        if current["rows"] != ROWS or nxt["rows"] != ROWS:
            counts["非三行"] += 1
            continue
        if len(current["dm"]) < TAIL or len(nxt["pf"]) != CAP or not nxt["dm"]:
            counts["搬运数不符"] += 1
            continue
        index = current.get("stage_index")
        if index is None or nxt.get("stage_index") != index + 1:
            counts["无唯一相邻计算窗口"] += 1
            continue
        _, ready, _, down, wait, _, last = stages[index]
        publish = stages[index + 1][0]
        pf = nxt["prefetch"]
        if len(pf) != CAP * PARTS or pf[0][0] < current["copies"][-1][1] or publish[1] <= last[1]:
            raise ValueError("inconsistent cross-layer Event or copy sequence")
        # Use final wait entry as a conservative release, retaining the first
        # merge and original prediction. Wait return bounds compute stream reuse.
        advance = None
        if len(current["dm"]) > TAIL:
            # Keep the observed readiness overhead after the later of the
            # handshake and the last required transfer. No assumed GMM speedup.
            dma = current["copies"]
            floor = max(ready[0], dma[0][0])
            if current["prefetch"]:
                floor = max(floor, current["prefetch"][-1][1])
            original = max(floor, dma[-TAIL * PARTS - 1][1])
            earlier = floor
            if len(current["dm"]) > TAIL + 1:
                earlier = max(floor, dma[-(TAIL + 1) * PARTS - 1][1])
            advance = float(original - earlier)
        samples.append(
            dict(
                demand=len(current["dm"]),
                advance=advance,
                prep=float(wait[0] - down[1]),
                compute=float(wait[1] - wait[0]),
                first=float(pf[0][0] - wait[0]),
                second=float(pf[PARTS][0] - wait[0]),
                full=float(publish[1] - last[1]),
            )
        )
    if not samples:
        raise ValueError("no eligible adjacent Tail2 windows")
    return samples, counts


def fit(rows, fraction, overhead, *, extra_tail=False):
    """Time to reach the next publication and its H2D deadlines. Do not add concurrent overruns."""
    work = [r["full"] * fraction - (r["advance"] if extra_tail else 0) for r in rows]
    compute = [t - r["compute"] for r, t in zip(rows, work, strict=True)]
    first = [max(a, t + overhead - r["first"]) for r, t, a in zip(rows, work, compute, strict=True)]
    second = [max(a, t + overhead - r["second"]) for r, t, a in zip(rows, work, compute, strict=True)]
    return (
        fmean(x <= 0 for x in compute),
        fmean(x <= 0 for x in first),
        fmean(x <= 0 for x in second),
        fmean(max(0, x) for x in first),
        fmean(max(0, x) for x in second),
    )


def device_report(folder):
    print("B 独立读取已有 Tail2+Event 设备流，不与 A 拼接，不推算 Decode。", folder, flush=True)
    info = json.loads((folder / "native/timing_result.json").read_text(encoding="utf-8"))
    trial = info.get("parallel_trial")
    if trial not in (MARGIN_TRIAL, GUARD_TRIAL) or folder.name != "parallel2_" + trial:
        raise ValueError("expected fixed Guard or Guard+margin Tail2 Event profile")
    device = Device()
    evidence, batches = {}, {}
    _, details = read_model_rows(folder, by_call=batches, observe_device=device.observe, evidence=evidence)
    samples, excluded = deadlines(decode_visits(evidence, batches), device.stages())
    print(*details, sep="\n")
    print(f"设备同钟，三行，完整相邻窗口 {len(samples)}，排除 {dict(excluded)}，单位 μs。")
    print("保留原首轮整理及预测，以最终等待入口为起点。计算限时到原等待返回，搬运限时到下层第1/2名首拷贝开始。")
    print("完整路径为本层第二轮 W2 结束至下层按需发布结束，包含归约及 Attention 等，未实测拆行成本。")
    print("各列中位数 | 样本 | 首轮 W2 结束至起点 | 计算限时 | 首搬限时 | 次搬限时 | 完整路径")
    for name, rows in (
        ("全部", samples),
        ("按需两名", [r for r in samples if r["demand"] == TAIL]),
        ("按需更多", [r for r in samples if r["demand"] > TAIL]),
    ):
        if rows:
            values = (median(r[k] for r in rows) for k in ("prep", "compute", "first", "second", "full"))
            print(name, len(rows), *(f"{x:.2f}" for x in values), sep=" | ")
    print("假设前缀耗时为逐对完整路径的一定比例，额外提交开销仅计入搬运限时。首搬前确认两名，次搬前仅可改第二名。")
    print("双限时同时满足才计达标。超时取两项正超时的较大值，含零，不是端到端损失。")
    print("耗时假设 | 提交开销 | 计算达标 | 首搬双达标 | 次搬双达标 | 首搬超时均值 | 次搬超时均值")
    for fraction in TIME_FRACTIONS:
        for overhead in EXTRA_US:
            compute, first, second, a, b = fit(samples, fraction, overhead)
            print(f"{fraction:.0%} | {overhead} | {compute:.1%} | {first:.1%} | {second:.1%} | {a:.2f} | {b:.2f}")
    extra = [r for r in samples if r["advance"] is not None]
    if extra:
        print(
            f"本层按需至少三名 n={len(extra)}。假设多留一名，按原拷贝进度估算可提前量中位数 "
            f"{median(r['advance'] for r in extra):.2f} μs。"
        )
        print("保留原通知和首轮耗时，不含末轮增长。设备流缺少逐行依赖，下表不保证实际可多留一名。")
        print("同一子集按完整路径耗时 | 提交开销 | 原首搬双达标 | 多留一名首搬双达标 | 原超时 | 多留一名超时")
        for overhead in EXTRA_US:
            base = fit(extra, 1, overhead)
            earlier = fit(extra, 1, overhead, extra_tail=True)
            print(f"100% | {overhead} | {base[1]:.1%} | {earlier[1]:.1%} | {base[3]:.2f} | {earlier[3]:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read", type=Path, required=True, help="native_tail_screen run root")
    parser.add_argument("--profile", type=Path, help="existing Guard or margin group folder, including variant name")
    args = parser.parse_args()
    directory = args.read.resolve() / f"token{TOKENS}" / GROUP / "native"
    print("优化四 · 同请求因果前缀。仅读取已有路由和可选的设备采集，不启动模型或 NPU，不写文件。")
    print("READ", directory)
    try:
        route_report(read_frames(directory))
    except ERRORS as error:
        parser.error(str(error))
    if args.profile:
        try:
            device_report(args.profile.resolve())
        except ERRORS as error:
            print("DEVICE_UNAVAILABLE", error)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
