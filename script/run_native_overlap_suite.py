# SPDX-License-Identifier: Apache-2.0
"""Serial 2x2 native experiment; retain existing timing/profile collection."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import fmean, median, stdev

from analyze_native_hit_overlap import compare_adjacent
from analyze_native_hit_overlap import report as hit_report
from analyze_native_pair_process import (
    DYNAMIC_GUARD_TRIAL,
    EVENT_ONLY_TRIAL,
    GUARD_TRIAL,
    MARGIN_TRIAL,
    MARGIN_TRIALS,
    NEXT_EVENT_TRIAL,
    NEXT_TRIAL,
    NEXT_TRIALS,
    PARALLEL_TRIALS,
    PREFIX_TRIALS,
    PREP_TRIAL,
    SERIAL_PARALLEL_COMPARISONS,
    TAIL2_EARLY_TRIAL,
    TAIL2_TRIAL,
    TAIL2_TRIALS,
    TRIAL_COMPARISONS,
    W13_TRIAL,
    WIDE_GUARD_TRIAL,
    WINDOW_LATE_TRIAL,
    WINDOW_TRIAL,
    analyze_group,
    render_suite,
)
from analyze_native_pair_process import VARIANTS as PAIR_VARIANTS
from analyze_native_parallel_gain import render_suite as render_gain
from guard_ranking import budget_summary, second_slot_estimate
from guard_ranking import summary as guard_summary
from native_group_recovery import MAX_GROUP_ATTEMPTS, UnsafeRecovery, run_group
from summarize_native_moe_results import rebuild

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"baseline": (1, False), "prefetch2": (2, False), "input_overlap": (1, True), "combined": (2, True)}
DEFAULT_VARIANTS = tuple(VARIANTS)
# Keep the two current-best configurations adjacent; no comparison relies
# on results reused from a different machine or another benchmark directory.
GUARD_STUDY = (f"parallel2_{GUARD_TRIAL}", f"parallel2_{MARGIN_TRIAL}")
GUARD_WIDTH_STUDY = (f"parallel2_{MARGIN_TRIAL}", f"parallel2_{WIDE_GUARD_TRIAL}")
GUARD_DYNAMIC_STUDY = (f"parallel2_{MARGIN_TRIAL}", f"parallel2_{DYNAMIC_GUARD_TRIAL}")
WINDOW_STUDY = (
    "parallel2_multi_combo_hits",
    f"parallel2_{TAIL2_TRIAL}",
    f"parallel2_{NEXT_TRIAL}",
    f"parallel2_{NEXT_EVENT_TRIAL}",
    f"parallel2_{EVENT_ONLY_TRIAL}",
    f"parallel2_{GUARD_TRIAL}",
    f"parallel2_{WINDOW_TRIAL}",
)
# Reverse the previous study's Guard/Window order. Both policies occur
# at the same mean position in this run, although services are independent.
WINDOW_SPLIT_STUDY = tuple(
    f"parallel2_{trial}" for trial in (WINDOW_TRIAL, GUARD_TRIAL, TAIL2_EARLY_TRIAL, WINDOW_LATE_TRIAL)
)
VARIANTS.update({f"prefetch{cap}": (cap, False) for cap in (3, 4, 6, 8)})
VARIANTS.update({f"parallel{cap}": (cap, False) for cap in (1, 2, 3, 4, 6, 8)})
VARIANTS.update({name: (cap, False) for cap in (1, 2) for name in (f"query{cap}", f"parallel_query{cap}")})
VARIANTS.update({f"parallel{cap}_fast": (cap, False) for cap in (1, 2, 3)})
VARIANTS.update({name: (cap, False) for name, (cap, _) in PARALLEL_TRIALS.items()})


def command(args, tokens, variant, output):
    prefetch, overlap = VARIANTS[variant]
    cmd = [
        sys.executable,
        "-u",
        "-B",
        str(ROOT / "script/run_native_moe_compare.py"),
        "--case",
        "native",
        "--npu",
        str(args.npu),
        "--port",
        str(args.port),
        "--timing-port",
        str(args.timing_port),
        "--host-cpus",
        args.host_cpus,
        "--test-script",
        str(args.test_script),
        "--max-tokens",
        str(tokens),
        "--prefetch-experts",
        str(prefetch),
        "--warmup-requests",
        "5",
        "--requests",
        "2" if getattr(args, "guard_budget_study", False) else "20",
        "--profile-timeout",
        "600",
        "--bubble-stream-name",
        "auto",
        "--output-dir",
        str(output),
    ]
    if getattr(args, "retest", False):
        cmd.append("--skip-profile")
    studies = ("guard_study", "guard_width_study", "guard_budget_study", "guard_dynamic_study")
    if any(getattr(args, key, False) for key in studies):
        cmd.append("--guard-audit")
    if overlap:
        cmd.append("--overlap-input-quant")
    cmd.extend(("--expert-host-allocator", getattr(args, "expert_host_allocator", "torch")))
    if variant.startswith("parallel"):
        cmd.append("--parallel-demand")
    if variant.startswith("parallel") and (variant.endswith("_fast") or variant in PARALLEL_TRIALS):
        cmd.append("--parallel-completed-fastpath")
    if variant in PARALLEL_TRIALS:
        cmd.extend(("--parallel-trial", PARALLEL_TRIALS[variant][1]))
    if "query" in variant:
        cmd.extend(("--completion-mode", "stream_query"))
    return cmd


def render_parallel_timing(results, signatures):
    lines = [
        "SAME_CAP_SERIAL_PARALLEL: positive reduction means faster; raw means, 20 timed requests per group.",
        "| Serial | Parallel | Output match | Decode serial/parallel ms | Decode reduction | "
        "TPOT serial/parallel ms/token | TPOT reduction |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    if PARALLEL_TRIALS.keys() & results.keys():
        lines[0] = "SAME_CAP_TRIALS: positive reduction means faster; raw means, 20 timed requests per group."
        lines[1] = "| Control | Trial | Output match | Decode ms | Decode reduction | TPOT ms/token | TPOT reduction |"
    for serial, parallel in (*SERIAL_PARALLEL_COMPARISONS, *TRIAL_COMPARISONS):
        if serial not in results or parallel not in results:
            continue
        match = signatures[serial] == signatures[parallel]
        values = []
        for key in ("decode_ms", "tpot_ms"):
            before, after = (results[name][key]["raw"]["mean"] for name in (serial, parallel))
            reduction = f"{100 * (1 - after / before):+.2f}%" if match and before > 0 else "NOT_COMPARABLE"
            values.extend((f"{before:.3f}/{after:.3f}", reduction))
        lines.append(f"| {serial} | {parallel} | {match} | " + " | ".join(values) + " |")
    factorial = (
        "parallel2_multi_combo_hits",
        f"parallel2_{TAIL2_TRIAL}",
        f"parallel2_{EVENT_ONLY_TRIAL}",
        f"parallel2_{NEXT_EVENT_TRIAL}",
    )
    if all(k in results for k in factorial) and len({signatures[k] for k in factorial}) == 1:
        for metric in ("decode_ms", "tpot_ms"):
            base, split, ordered, both = [results[k][metric]["raw"]["mean"] for k in factorial]
            lines.append(
                f"分组净节省 {metric}，常规发布 {base - split:+.4f}，提前发布及 Event {ordered - both:+.4f}，"
                f"交互增益 {(ordered - both) - (base - split):+.4f}（正值表示分组在跨层调度下收益更大）"
            )
    if all(k in results for k in WINDOW_SPLIT_STUDY) and len({signatures[k] for k in WINDOW_SPLIT_STUDY}) == 1:
        for metric in ("decode_ms", "tpot_ms"):
            early_window, tail, early_tail, window = [results[k][metric]["raw"]["mean"] for k in WINDOW_SPLIT_STUDY]
            lines.append(
                f"分组与发布时间 {metric}，正值表示节省。提前发布在固定留二时 {tail - early_tail:+.4f}，"
                f"在按需求分组时 {window - early_window:+.4f}。按需求分组在首轮后发布时 {tail - window:+.4f}，"
                f"在首轮等待前发布时 {early_tail - early_window:+.4f}。"
                f"交互增益 {(early_tail - early_window) - (tail - window):+.4f}"
            )
    return "\n".join(lines) + "\n"


def summarize(root, *, retest=False):
    sections = [
        "NATIVE_OVERLAP_2X2\nAll groups use native, not native_pipeline.\n"
        "baseline=cap1; prefetch2=cap2; input_overlap=cap1+input quantization overlap; "
        "combined=cap2+input quantization overlap.\n"
        "Each group: 5 warmups, 20 timed requests, separate profile phase in the same service.\n"
        "input_overlap/combined: only quantization moves before the wait.\n"
        "prefetch3/4/6/8 change only the prefetch cap; no input quantization overlap.\n"
        "parallel1/2/3/4/6/8: same cap, demand publication before prefetch join; "
        "independent native worker/load stream.\n"
        "query1/2 and parallel_query1/2: replace only graph weight stream completion with aclrtStreamQuery; "
        "same streams/copies/cache and strict completion; original variants retain stream synchronization.\n"
        "parallel1_fast/parallel2_fast/parallel3_fast: same-cap parallel plus completed-prefetch planning fast path.\n"
    ]
    if retest:
        sections = ["NATIVE_RETEST 仅复测正式时延和输出一致性。每组预热 5 次，计时 20 次，不采集 profile。\n"]

    def included(trial):
        return any((root / f"token{n}" / f"parallel2_{trial}").is_dir() for n in (5, 128))

    split_study = included(TAIL2_EARLY_TRIAL) or included(WINDOW_LATE_TRIAL)
    marker = root / "guard_study.txt"
    audit_enabled = marker.is_file()
    study = marker.read_text(encoding="utf-8").strip() if audit_enabled else ""
    width_study = study == "guard-width-v1" if audit_enabled else included(WIDE_GUARD_TRIAL)
    budget_study = study == "guard-budget-v1"
    dynamic_study = study == "guard-dynamic-v1" if audit_enabled else included(DYNAMIC_GUARD_TRIAL)
    audit_groups = GUARD_DYNAMIC_STUDY if dynamic_study else GUARD_WIDTH_STUDY if width_study else GUARD_STUDY
    guard_study = dynamic_study or width_study or included(MARGIN_TRIAL) or audit_enabled
    if budget_study:
        sections = ["优化二 · 固定分差排序与两名保护，预热 5 次，校验输出 2 次，独立诊断 1 次。不采集 profile。\n"]
    elif dynamic_study:
        sections.insert(
            0,
            "优化二 · 固定 tail2、跨层 Event、两名保护和分差排序。第二候选累计分差低于 0.40 时只预取一名。"
            + ("每组计时后另跑一次诊断请求。\n" if audit_enabled else "\n"),
        )
    elif width_study:
        sections.insert(
            0,
            "优化二 · 固定跨行分差排序和两个预取名额，每行缓存保护范围从 Top-K 后两名扩大到四名。"
            + ("每组计时后另跑一次诊断请求。\n" if audit_enabled else "\n"),
        )
    elif guard_study:
        sections.insert(
            0,
            "优化二 · 保留 tail2、Next、Event 和 Guard，比较原最高分与跨行相对分差排序。"
            "正式计时后每组额外一次诊断请求，不采集 profile。\n"
            if audit_enabled
            else "优化二 · 跨行相对分差排序。\n",
        )
    elif split_study:
        sections.insert(
            0,
            "优化一 · 固定跨层 Event 和 Guard，分别考察第二轮专家数量和下一层预取发布时间。"
            "tail2 固定最多留二，window 按需求量留一或二。early 和原 window 在首轮等待前发布，"
            "late 和原 tail2 在首轮计算后发布。\n",
        )
    elif included(WINDOW_TRIAL) or included(EVENT_ONLY_TRIAL):
        sections.insert(
            0,
            "优化一 · 分离计算分组与跨层调度收益。multi_next_event 保持命中优先，"
            "window 在首轮等待前发布下层预取，按去重需求量最多留两个专家，保留 Event 和 Guard。\n",
        )
    elif included(GUARD_TRIAL):
        sections.insert(0, "优化二 · 保留 tail2 和跨层 Event，预取时优先保留每行 Top-K 之后两个已驻留的候选专家。\n")
    elif any((root / f"token{n}" / f"parallel2_{W13_TRIAL}").is_dir() for n in (5, 128)):
        sections.insert(0, "优化一 · 动态划分两轮专家计算。保留 tail2 和跨层 Event，第二轮 W13 计算与 W2 搬运并行。\n")
    elif any((root / f"token{n}" / f"parallel2_{PREP_TRIAL}").is_dir() for n in (5, 128)):
        sections.insert(0, "优化一 · 动态划分两轮专家计算。保留 tail2 和跨层 Event，提前整理第二轮输入。\n")
    elif any((root / f"token{n}" / f"parallel2_{NEXT_EVENT_TRIAL}").is_dir() for n in (5, 128)):
        sections.insert(
            0, "优化一 · 动态划分两轮专家计算。固定 tail2，提前规划下一层预取，使用 Event 等本层按需搬完再搬下一层。\n"
        )
    elif any((root / f"token{n}" / f"parallel2_{NEXT_TRIAL}").is_dir() for n in (5, 128)):
        sections.insert(
            0, "优化一 · 动态划分两轮专家计算。固定 tail2 分组，验证提前发布下一层预取能否缩短连续两层耗时。\n"
        )
    attempt_log = root / "status.txt"
    if attempt_log.exists():
        sections.append(
            "GROUP_ATTEMPTS (failed startup attempts: saved in retry_history, excluded from performance tables):\n"
            + attempt_log.read_text(encoding="utf-8")
        )
    comparable = True
    for tokens in (5, 128):
        token_root = root / f"token{tokens}"
        if not token_root.exists():
            continue
        signatures = {}
        timings = {}
        rows = []
        details = []
        audits = {}
        for variant in VARIANTS:
            path = token_root / variant
            if not path.exists():
                continue
            try:
                if not retest:
                    details.append(f"\n===== token{tokens}/{variant} =====\n" + rebuild(path))
                result = json.loads((path / "native/timing_result.json").read_text(encoding="utf-8"))
                if retest and result.get("instrumentation", {}).get("mode") != "disabled_at_launch":
                    raise ValueError("retest requires a separate timing-only output root")
                samples = result["stream_samples"]
                if result.get("output_match") is not True or len(samples) != (2 if budget_study else 20):
                    raise ValueError("incomplete or inconsistent timed outputs")
                signature = {(s["digest"], json.dumps(s["usage"], sort_keys=True)) for s in samples}
                if len(signature) != 1:
                    raise ValueError("timed outputs differ")
                if (split_study and variant in WINDOW_SPLIT_STUDY) or (guard_study and variant in audit_groups):
                    if result.get("parallel_trial") != variant.removeprefix("parallel2_") or any(
                        s["usage"]["completion_tokens"] != tokens for s in samples
                    ):
                        raise ValueError("unexpected trial or completion length")
                    if not budget_study:
                        times = [s["decode_us"] / 1000 for s in samples]
                        mid = len(times) // 2
                        details.append(
                            f"{variant} Decode ms 中位数 {median(times):.3f}，标准差 {stdev(times):.3f}，"
                            f"前后半均值 {fmean(times[:mid]):.3f}/{fmean(times[mid:]):.3f}\n"
                        )
                if variant in audit_groups and audit_enabled:
                    try:
                        counts = json.loads((path / "native/guard_audit.json").read_text(encoding="utf-8"))
                        if ("eligible" in counts) != (variant == GUARD_DYNAMIC_STUDY[1]):
                            raise ValueError("wrong dynamic prefetch audit layout")
                        details.append(guard_summary(variant, counts, margin=variant != GUARD_STUDY[0]))
                        if budget_study:
                            details.append(budget_summary(counts))
                        elif dynamic_study and variant == GUARD_DYNAMIC_STUDY[0]:
                            details.append(second_slot_estimate(counts))
                        audits[variant] = counts
                    except (OSError, KeyError, ValueError, TypeError) as exc:
                        comparable = False
                        details.append(f"GUARD_AUDIT_UNAVAILABLE {variant} {exc}\n")
                signatures[variant] = signature.pop()
                timing = result["timing"]
                timings[variant] = timing
                rows.append(
                    f"| {variant} | {timing['decode_ms']['raw']['mean']:.3f} | {timing['tpot_ms']['raw']['mean']:.3f} |"
                )
            except (ValueError, KeyError, OSError) as exc:
                comparable = False
                details.append(f"UNAVAILABLE {variant}: {exc}\n")
        match = len(set(signatures.values())) == 1 if len(signatures) > 1 else None
        if match is False:
            comparable = False
        if budget_study:
            comparable &= set(audits) == {f"parallel2_{MARGIN_TRIAL}"}
            sections.extend(details)
            continue
        if (width_study or dynamic_study) and audit_enabled and match and all(name in audits for name in audit_groups):
            before, after = (audits[name] for name in audit_groups)
            label = "动态减固定" if dynamic_study else "保护四名减保护两名"
            if dynamic_study:
                for key, title in (("prefetched", "预取"), ("loaded", "按需"), ("reloaded", "其中立即重载")):
                    delta = after[key] / after["pairs"] - before[key] / before["pairs"]
                    details.append(f"{label}，{title} {delta:+.4f} 个专家/对。\n")
            if (before["pairs"], before["requested"]) == (after["pairs"], after["requested"]):
                reloads = after["reloaded"] - before["reloaded"]
                demand = after["loaded"] - before["loaded"]
                total = demand + after["prefetched"] - before["prefetched"]
                details.append(
                    f"{label}，立即重载 {reloads:+d}，其他按需加载 {demand - reloads:+d}，"
                    f"按需合计 {demand:+d}，预取与按需总搬运 {total:+d} 个专家。"
                    "两次独立诊断的总量差，未按专家 ID 配对。\n"
                )
            else:
                details.append("诊断配对数或需求数不同，跳过搬运总量比较。\n")
        match_status = "NOT_CHECKED" if match is None else str(match)
        match_note = (
            "Fewer than two completed groups; cross-group output comparison is unavailable.\n"
            if match is None
            else "Output comparison covers only the completed groups listed above.\n"
        )
        if match is False:
            match_note += "Different outputs must not be treated as an equivalent-workload speedup.\n"
        sections.append(
            f"\ntoken{tokens}: OUTPUT_USAGE_MATCH={match_status}; completed={list(signatures)}\n"
            + match_note
            + "| Group | Decode mean ms | TPOT mean ms/token |\n| --- | --- | --- |\n"
            + "\n".join(rows)
            + "\n"
            + render_parallel_timing(timings, signatures)
            + "".join(details)
        )
    if retest:
        (root / "summary.txt").write_text("\n".join(sections), encoding="utf-8")
        return comparable
    sections.append(render_suite(root))
    for tokens in (5, 128):
        if any((root / f"token{tokens}" / name).is_dir() for name in PARALLEL_TRIALS):
            if (root / f"token{tokens}" / "baseline_hits").is_dir():
                sections.append(
                    "\nbaseline 与 baseline_hits 均为单行预测、预取上限 1、串行加载。后者在按需搬运时计算命中专家。\n"
                )
            if any(
                name.endswith(("_merge_hits", "_early_hits", "_combo_hits"))
                and (root / f"token{tokens}" / name).is_dir()
                for name in PARALLEL_TRIALS
            ):
                sections.append(
                    "_merge_hits 提前整理命中结果，_early_hits 提前计算并暂存下一层预测，"
                    "_combo_hits 两项同时开启。各 tail2_next 组在最终等待前发布下一层预取。\n"
                )
            if any((root / f"token{tokens}" / f"parallel2_{mode}").is_dir() for mode in PREFIX_TRIALS):
                sections.append(
                    "按需加载 M 个专家时，prefix4 前移 min(4, max(M-2, 0)) 个，tail2 前移 max(M-2, 0) 个。"
                    "adaptive 在 M 为 2 至 6 时比 tail2 多前移一个，其余与 tail2 一致。预取上限均为 2。\n"
                )
            if any("_sum_combo_hits" in name and (root / f"token{tokens}" / name).is_dir() for name in PARALLEL_TRIALS):
                sections.append(
                    "_sum_combo_hits 与 _multi_combo_hits 同样最多预测三行。前者按各行概率之和排序，"
                    "后者按最高分排序。哈希层仍按原表预测。\n"
                )
            sections.append("\n_lean 复用规划，_multi 最多用三行预测，_both 同时开启。prefetch 开头为串行。\n")
            if any(
                name.endswith(("_router", "_staged")) and (root / f"token{tokens}" / name).is_dir()
                for name in PARALLEL_TRIALS
            ):
                sections.append("_router 使用目标门控打分，_staged 保留提前规划并错开传输，两者均沿用三行预测。\n")
            if any(
                name.endswith(("_vote", "_event")) and (root / f"token{tokens}" / name).is_dir()
                for name in PARALLEL_TRIALS
            ):
                sections.append("_event 提前提交，设备按序搬运。_vote 只在至少两行选中第三个缺失专家时预取它。\n")
            sections.append(render_gain(root, tokens=tokens) + "\n")
    (root / "summary.txt").write_text("\n".join(sections), encoding="utf-8")
    return comparable


def append_event_diagnosis(root, variants):
    """Run the device comparison only for requested event/early-submission controls."""
    caps = [str(cap) for cap in (2, 3) if f"parallel{cap}_event" in variants and f"parallel{cap}_multi" in variants]
    standard = {"parallel2_fast", "parallel2_fast_event"}.issubset(variants)
    ok = True
    if standard:
        ok = append_dma_report(root, ["--fast-event"])
    if caps:
        ok = append_dma_report(root, ["--event", "--caps", *caps]) and ok
    return ok


def append_dma_report(root, options):
    print("DEVICE_ORDERED_DMA START", flush=True)
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                "-B",
                str(ROOT / "script/analyze_native_dma_overlap.py"),
                "--run-dir",
                str(root),
                *options,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=1800,
        )
        text = result.stdout + result.stderr
        ok = result.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        text, ok = f"DEVICE_ORDERED_DMA_UNAVAILABLE {exc}", False
    with (root / "summary.txt").open("a", encoding="utf-8") as report:
        report.write("\nDEVICE_ORDERED_DMA\n" + text + "\n")
    print(text, flush=True)
    return ok


def append_completion_diagnosis(root):
    """Keep the completion comparison and its tail decomposition in one report."""
    result = subprocess.run(
        [sys.executable, "-u", "-B", str(ROOT / "script/diagnose_native_synchronize.py"), "--root", str(root)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
    )
    with (root / "summary.txt").open("a", encoding="utf-8") as report:
        report.write("\nCOMPLETION_WAIT_DIAGNOSIS\n" + result.stdout + result.stderr)
    print(f"COMPLETION_WAIT_DIAGNOSIS exit={result.returncode}; included in {root / 'summary.txt'}", flush=True)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, required=True)
    parser.add_argument("--tokens", type=int, choices=(5, 128), nargs="+", default=[5, 128])
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--variant", choices=tuple(VARIANTS), nargs="+", default=list(DEFAULT_VARIANTS))
    experiments.add_argument(
        "--window-study", action="store_true", help="Seven timing-only token128 controls for grouping and ordered H2D"
    )
    experiments.add_argument(
        "--window-split-study", action="store_true", help="Four timing-only token128 controls for split vs publication"
    )
    experiments.add_argument("--guard-study", action="store_true", help="Guard vs row margins, timing and one audit")
    experiments.add_argument("--guard-width-study", action="store_true", help="Two vs four soft guards with margins")
    experiments.add_argument("--guard-budget-study", action="store_true", help="Audit the second prefetch slot")
    experiments.add_argument("--guard-dynamic-study", action="store_true", help="Fixed vs margin-gated second slot")
    parser.add_argument("--guard-reverse", action="store_true", help="Run the dynamic Guard study in reverse order")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--retest", action="store_true", help="Timing and output checks only, without profile")
    parser.add_argument("--port", type=int, default=8156)
    parser.add_argument("--timing-port", type=int, default=18156)
    parser.add_argument("--host-cpus", default="none")
    parser.add_argument("--expert-host-allocator", choices=("torch", "acl_legacy"), default="torch")
    parser.add_argument("--test-script", type=Path, default=ROOT / "script/test_graph2.sh")
    args = parser.parse_args()
    if args.guard_reverse and not args.guard_dynamic_study:
        parser.error("--guard-reverse requires --guard-dynamic-study")
    guard_mode = None
    if args.guard_budget_study:
        guard_mode, args.variant = "guard-budget-v1", [f"parallel2_{MARGIN_TRIAL}"]
    elif args.guard_dynamic_study:
        guard_mode, args.variant = "guard-dynamic-v1", list(GUARD_DYNAMIC_STUDY)
        if args.guard_reverse:
            args.variant.reverse()
    elif args.guard_width_study:
        guard_mode, args.variant = "guard-width-v1", list(GUARD_WIDTH_STUDY)
    elif args.guard_study:
        guard_mode, args.variant = "guard-ranking-v1", list(GUARD_STUDY)
    if guard_mode:
        args.tokens = [128]
        args.retest = True
    if args.window_study or args.window_split_study:
        args.tokens = [128]
        args.variant = list(WINDOW_SPLIT_STUDY if args.window_split_study else WINDOW_STUDY)
        args.retest = True
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(t, v, root / f"token{t}" / v) for t in args.tokens for v in args.variant]
    if len({p for _, _, p in jobs}) != len(jobs):
        parser.error("selected groups are duplicated")
    lock = root / ".suite.lock"
    try:
        lock.mkdir()  # Atomic exclusion; never overwrite another run.
    except FileExistsError:
        parser.error(f"suite lock exists: {lock}; wait for the current batch to exit before resuming")
    failed = False
    try:
        print(
            f"RECOVERY: startup timeout only; max_attempts={MAX_GROUP_ATTEMPTS}; "
            "completed groups reused; failed attempts kept in retry_history; cleanup required",
            flush=True,
        )
        if guard_mode:
            marker = root / "guard_study.txt"
            study = guard_mode + "\n"
            if marker.exists() and marker.read_text(encoding="utf-8") != study:
                parser.error("use a separate output root for each Guard study")
            if not marker.exists():
                if any(output.exists() for _, _, output in jobs):
                    parser.error("use a fresh output root for the Guard study")
                marker.write_text(study, encoding="utf-8")
        for tokens, variant, output in jobs:
            saved_timing = output / "native/timing_result.json"
            if saved_timing.exists():
                saved = json.loads(saved_timing.read_text(encoding="utf-8"))
                if saved.get("expert_host_allocator", "torch") != args.expert_host_allocator:
                    raise ValueError(f"allocator differs from saved group {output}; use a new output root")
            try:
                code = run_group(
                    args,
                    tokens,
                    variant,
                    output,
                    command(args, tokens, variant, output),
                    ROOT,
                    report=lambda message: print(message, flush=True),
                )
            except UnsafeRecovery as exc:
                print(f"RECOVERY_STOP: {exc}; no further service started", flush=True)
                failed = True
                break
            failed |= code != 0
            if not args.retest and code == 0 and variant in PAIR_VARIANTS:
                print(f"PAIR_PROCESS token{tokens}/{variant} START", flush=True)
                try:
                    analyze_group(output)
                    print(f"PAIR_PROCESS token{tokens}/{variant} DONE", flush=True)
                except (OSError, ValueError, KeyError) as exc:
                    failed = True
                    print(f"PAIR_PROCESS_UNAVAILABLE token{tokens}/{variant}: {exc}", flush=True)
            summarize(root, retest=args.retest)
        comparable = summarize(root, retest=args.retest)
        failed |= not comparable
        if args.retest:
            print((root / "summary.txt").read_text(encoding="utf-8"), flush=True)
            print(f"BATCH_EXIT={int(failed)} SUMMARY_FILE={root / 'summary.txt'}", flush=True)
            return int(failed)
        targets = [
            trial
            for trial in NEXT_TRIALS
            if trial in TAIL2_TRIALS
            and trial not in (TAIL2_EARLY_TRIAL, *MARGIN_TRIALS)
            and f"parallel2_{trial}" in args.variant
        ]
        cross = {n: {} for n in args.tokens if targets}
        for tokens, variant, output in jobs:
            if not variant.endswith("_hits"):
                continue
            try:
                if tokens in cross and variant.removeprefix("parallel2_") in TAIL2_TRIALS:
                    line = hit_report(output, adjacent=cross[tokens])
                else:
                    line = hit_report(output)
            except (OSError, ValueError, KeyError) as exc:
                if variant.removeprefix("parallel2_") in (*PREFIX_TRIALS, EVENT_ONLY_TRIAL):
                    failed = True
                line = f"HIT_DEVICE_UNAVAILABLE {variant}: {exc}"
            print(line, flush=True)
            with (root / "summary.txt").open("a", encoding="utf-8") as report:
                report.write(f"\ntoken{tokens} {line}\n")
        for tokens, sides in cross.items():
            for target in targets:
                control = NEXT_EVENT_TRIAL if target in (PREP_TRIAL, W13_TRIAL, GUARD_TRIAL) else TAIL2_TRIAL
                if f"parallel2_{control}" not in args.variant:
                    continue
                try:
                    if not comparable or control not in sides or target not in sides:
                        raise ValueError("missing profile or inconsistent timed results")
                    line = compare_adjacent(
                        sides[control],
                        sides[target],
                        ordered=target == NEXT_EVENT_TRIAL,
                        prepared=target == PREP_TRIAL,
                        w13=target == W13_TRIAL,
                        guard=target == GUARD_TRIAL,
                    )
                except ValueError as exc:
                    failed = True
                    line = f"HIT_NEXT_UNAVAILABLE {target} {exc}"
                print(line, flush=True)
                with (root / "summary.txt").open("a", encoding="utf-8") as report:
                    report.write(f"\ntoken{tokens} {line}\n")
        if 128 in args.tokens:
            failed |= not append_event_diagnosis(root, args.variant)
        if 128 in args.tokens and any("query" in name for name in args.variant):
            print("COMPLETION_WAIT_DIAGNOSIS START (existing profiles only)", flush=True)
            try:
                failed |= not append_completion_diagnosis(root)
            except (OSError, subprocess.TimeoutExpired) as exc:
                failed = True
                with (root / "summary.txt").open("a", encoding="utf-8") as report:
                    report.write(f"\nCOMPLETION_WAIT_DIAGNOSIS_UNAVAILABLE: {exc}\n")
    finally:
        lock.rmdir()
    if any(name in PARALLEL_TRIALS for name in args.variant):
        # Print just the resulting comparison so interrupted jobs and
        # verbose per-service logs do not have to be pasted back.
        for tokens in args.tokens:
            print(render_gain(root, tokens=tokens), flush=True)
    print(f"BATCH_EXIT={int(failed)} SUMMARY_FILE={root / 'summary.txt'}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
