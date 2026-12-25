# SPDX-License-Identifier: Apache-2.0
"""Compare W13 timing in both run orders and consecutive layer completions on the profiled run."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from analyze_native_parallel_gain import read
from audit_native_tail_w13 import PARTS, REQUESTS, TOKENS, TRIALS, matched
from diagnose_native_synchronize import Activity


def timing_report(root):
    records = [read(root / f"token{TOKENS}" / f"parallel2_{mode}" / "native/timing_result.json") for mode in TRIALS]
    outputs = set()
    samples = []
    for mode, record in zip(TRIALS, records):
        rows = record["stream_samples"]
        if record.get("parallel_trial") != mode or record.get("output_match") is False or len(rows) != REQUESTS:
            raise ValueError(f"{root.name} {mode}: invalid trial or incomplete timing")
        for row in rows:
            if row["usage"]["completion_tokens"] != TOKENS or not row["digest"]:
                raise ValueError("invalid token count or missing digest")
            outputs.add((row["digest"], tuple(sorted(row["usage"].items()))))
        samples.append([row["decode_us"] / 1000 for row in rows])
    if len(outputs) != 1:
        raise ValueError("timed outputs or usage disagree")
    print(f"{root.name} NPU={[r.get('physical_npu') for r in records]} 对照 → W13，Decode ms")
    for label, metric in (
        ("均值", fmean),
        ("中位数", median),
        ("前半均值", lambda x: fmean(x[: len(x) // 2])),
        ("后半均值", lambda x: fmean(x[len(x) // 2 :])),
    ):
        a, b = map(metric, samples)
        print(f"{label} {a:.3f} → {b:.3f} Δ{b - a:+.3f} 降低 {(a - b) / a:.2%}")
    return outputs


def transition(key, current, following, prior_pf, prior_demand, pf, demand):
    """Use the later of the two H2D completions at both ends, including late prefetch."""
    start, end = current
    next_start, next_end = following
    for signature, prefetched, demanded in ((key[0], prior_pf, prior_demand), (key[1], pf, demand)):
        if (len(prefetched), len(demanded)) != (len(signature[4]) * PARTS, len(signature[5]) * PARTS):
            raise ValueError("inconsistent expert copy counts")
    ready = max(prior_demand[-1][1], prior_pf[-1][1] if prior_pf else start)
    first = min(pf[0][0], demand[0][0])
    finish = max(pf[-1][1], demand[-1][1])
    if not (start <= ready <= end <= next_start <= finish <= next_end and ready <= first):
        raise ValueError("unexpected inter-layer copy order")
    prefetch = Activity([(a, b) for a, b, _ in pf])
    overlap = sum(prefetch.duration(a, b) for a, b, _ in demand)
    pf_busy = sum(b - a for a, b, _ in pf)
    demand_busy = sum(b - a for a, b, _ in demand)
    union = pf_busy + demand_busy - overlap
    idle = finish - first - union
    between = max(0, demand[0][0] - pf[-1][1], pf[0][0] - demand[-1][1])
    # The marker between fields 2 and 3 exists only on W13. Subtract time
    # when the prefetch stream is active and never add this subset twice.
    a, b = demand[-3][1], demand[-2][0]
    field_idle = b - a - prefetch.duration(a, b)
    if idle < between or field_idle < 0 or field_idle > idle - between:
        raise ValueError("copy intervals do not partition the transition")
    return dict(
        cycle=finish - ready,
        head=first - ready,
        pf=pf_busy,
        demand=demand_busy,
        overlap=overlap,
        union=union,
        between=between,
        within=idle - between,
        field_idle=field_idle,
        tail=end - ready,
        routing=next_start - end,
        lead=next_start - ready,
        pending=finish - next_start,
        next_tail=next_end - finish,
        end_step=next_end - end,
        publish_step=next_start - start,
        after_publish=max(0, pf[-1][1] - next_start),
        demand_start=demand[0][0] - ready,
        concurrent=100 * int(overlap > 0),
    )


def collect(root, trial):
    data = defaultdict(list)

    def observe(key, *args):
        data[key].append(transition(key, *args))

    groups = matched(root / f"token{TOKENS}" / f"parallel2_{trial}", trial, observe_transition=observe)
    if {key: len(v) for key, v in groups.items()} != {key: len(v) for key, v in data.items()}:
        raise ValueError("transition coverage mismatch")
    return data


def compare(control, trial):
    shared = control.keys() & trial.keys()
    weights = {k: min(len(control[k]), len(trial[k])) for k in shared}
    if not weights:
        raise ValueError("no common two-layer workload")
    print("同相邻层、行数、需求和实际加载 ID 分层，取较小样本数加权。仅含两层均有按需搬运、下层有预取的窗口。")
    print("单位 μs。搬完指本层两条权重流中最后一笔拷贝结束。仅第一轮有设备数据，不能直接归因第二轮时延。")
    for count in [None, *sorted({len(k[1][4]) for k in weights})]:
        block = {k: w for k, w in weights.items() if count is None or len(k[1][4]) == count}
        n = sum(block.values())
        print(f"下层实搬预取专家={count if count is not None else '全部'} 权重={n}")

        def metric(name, group=block, total=n):
            return tuple(
                sum(w * fmean(v[name] for v in side[k]) for k, w in group.items()) / total for side in (control, trial)
            )

        if count is not None:
            print(
                "Δ "
                + "  ".join(
                    f"{label} {b - a:+.3f}"
                    for key, label in (
                        ("lead", "搬完到下层发布"),
                        ("pending", "下层发布到搬完"),
                        ("cycle", "搬完到搬完"),
                        ("union", "搬运并集"),
                        ("between", "两批间隙"),
                        ("within", "批内空闲"),
                        ("end_step", "计算结束到结束"),
                    )
                    for a, b in [metric(key)]
                )
            )
            continue
        print("搬完到搬完 = 搬完到下一批首拷贝 + 下层搬运并集 + 两批间隙 + 批内空闲。其余为辅助项。")
        for key, label in (
            ("cycle", "搬完到搬完"),
            ("head", "搬完到下一批首拷贝"),
            ("union", "下层搬运并集"),
            ("between", "两批间隙"),
            ("within", "批内空闲"),
            ("field_idle", "其中末专家第2至3笔间双流空闲"),
            ("pf", "下层预取拷贝占用"),
            ("demand", "下层按需拷贝占用"),
            ("overlap", "下层预取与按需交集"),
            ("concurrent", "下层预取与按需有交集的窗口占比（%）"),
            ("after_publish", "下层发布时剩余预取跨度"),
            ("demand_start", "搬完到下层按需首拷贝"),
            ("tail", "搬完到本层第二轮结束"),
            ("routing", "本层第二轮结束到下层发布"),
            ("lead", "搬完到下层发布"),
            ("pending", "下层发布到下层搬完"),
            ("next_tail", "下层搬完到第二轮结束"),
            ("publish_step", "本层发布到下层发布"),
            ("end_step", "本层第二轮结束到下层第二轮结束"),
        ):
            a, b = metric(key)
            print(f"{label} {a:.3f} → {b:.3f} Δ{b - a:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiled", type=Path)
    parser.add_argument("retest", type=Path)
    args = parser.parse_args()
    if args.profiled.resolve() == args.retest.resolve():
        parser.error("select separate profiled and retest roots")
    print("只读已有结果，不启动服务或 NPU，不写文件。")
    original, repeat = map(timing_report, (args.profiled, args.retest))
    print(f"两轮输出与用量一致={original == repeat}。各轮分别比较。")
    compare(*(collect(args.profiled, trial) for trial in TRIALS))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, ArithmeticError, OSError) as exc:
        raise SystemExit(f"CYCLE_UNAVAILABLE {exc}") from exc
