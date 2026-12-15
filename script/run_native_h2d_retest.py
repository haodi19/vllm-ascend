# SPDX-License-Identifier: Apache-2.0
"""Bracket a token128 native parallel/Event comparison with independent H2D probes."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from probe_native_h2d import MIB, measurements
from run_native_serial_baseline import next_output

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("parallel2_fast", "parallel2_fast_event")
MULTI_GROUPS = ("parallel3_multi", "parallel3_event")
BULK = ("bulk", "bulk_burst", "bulk_dual")
REQUESTS = 20
TOKENS = 128
# Descriptive threshold for proximity to the measured reference, not a hardware specification.
TOLERANCE = 0.05


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def probe_rates(folder, cap):
    return {name: size / mean for name, _, size, mean, _, _ in measurements(read(folder / "samples.json"), cap)}


def bandwidth(side, references):
    """Divide weighted byte totals by weighted times, including both concurrent lanes once."""
    main = side["0"]
    size = main["h2d_bytes"]
    times = [side[k]["h2d_busy_us"] for k in ("-1", "0", "1")]
    if any(not math.isfinite(v) or v <= 0 for v in [size, *references, *times, main["transfer_wall_us"], main["span"]]):
        raise ValueError("missing or invalid H2D data")
    if main["missing_copy"]:
        raise ValueError("nonempty transfer without visible MEMCPY")
    # bytes / microsecond / 1000 = decimal GB/s
    busy = size / main["h2d_busy_us"] / 1000
    wall = size / main["transfer_wall_us"] / 1000
    host = size / main["span"] / 1000
    low = size / max(times) / 1000 / max(references)
    high = size / min(times) / 1000 / min(references)
    if any(v["missing_copy"] for v in side.values()):
        verdict = "平移后部分拷贝不可见，无法判定"
    elif max(references) / min(references) > 1 + TOLERANCE:
        verdict = "前后参考波动较大，无法判定"
    elif high < 1 - TOLERANCE:
        verdict = "搬运期间低于实测参考，仍有差距"
    elif low >= 1 - TOLERANCE and high <= 1 + TOLERANCE:
        verdict = "搬运期间接近实测参考"
    else:
        verdict = "敏感性范围跨界或高于参考，无法判定"
    return busy, wall, host, low, high, verdict


def comparison(report, references, groups=GROUPS):
    if "error" in report:
        raise ValueError(report["error"])
    match = report["matched"]
    lines = [
        f"同工作量匹配权重 {match['weight']}，原配对 {match['before_n']} / {match['after_n']}，字节与时间同权。",
        "| 模型 | MiB/对 | 双流重叠 | 并集 μs | 搬运 GB/s | 提交至完成 GB/s | Host GB/s | 搬运/参考 | 判断 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    means = []
    for group, key in zip(groups, ("serial", "parallel")):
        case = report[group]
        timing = case["timing"]
        if not timing or timing["n"] != REQUESTS:
            raise ValueError(f"{group} incomplete timing")
        means.append(timing["mean"])
        for label, side in (("全部配对", case["all_pairs"]), ("同工作量", match[key])):
            main = side["0"]
            busy, wall, host, low, high, verdict = bandwidth(side, references)
            lines.append(
                f"| {group} {label} | {main['h2d_bytes'] / MIB:.3f} | {main['has_overlap_pct']:.2f}% | "
                f"{main['h2d_busy_us']:.3f} | {busy:.3f} | {wall:.3f} | {host:.3f} | "
                f"{low:.1%}～{high:.1%} | {verdict} |"
            )
    delta = match["delta"]["h2d_busy_us"]
    lines.extend(
        [
            f"Event 相对双流直接提交，匹配后拷贝并集变化 {delta[0]:+.3f} μs/对，"
            f"平移敏感性 {delta[1]:+.3f}～{delta[2]:+.3f}。"
            f"Host 总过程变化 {match['delta']['span'][0]:+.3f} μs/对。",
            f"正式请求输出及用量一致。Decode 均值 {means[0]:.3f} → {means[1]:.3f} ms，"
            f"TPOT {means[0] / (TOKENS - 1):.3f} → {means[1] / (TOKENS - 1):.3f} ms/token，"
            f"时延降低 {1 - means[1] / means[0]:.2%}。",
            "搬运期间按专家字节数除以两个加载流的 MEMCPY 时间并集估算。"
            "提交到完成按非空搬运首个提交至最后一次同步返回计算。",
            "整对 Host 包括规划、空泡和零加载。参考为每次连续块最快组的均值，包含提交与同步。时间口径有差异。",
            f"范围考虑前后参考与时间轴平移 ±{report[groups[0]]['margin_us']:.2f} / "
            f"±{report[groups[1]]['margin_us']:.2f} μs，非置信区间。",
            f"前后参考差异不超过 {TOLERANCE:.0%} 且范围落在参考 ±{TOLERANCE:.0%} 内才标为接近。"
            "不能据此认定物理链路饱和或唯一瓶颈。",
        ]
    )
    return "\n".join(lines)


def run(root, npu, cpus, *, multi3=False):
    groups, cap, mode = (MULTI_GROUPS, 3, "event") if multi3 else (GROUPS, 2, "fast_event")
    summary = root / "summary.txt"
    lines = [
        f"RUN={root} physical_npu={npu} host_cpus={cpus} allocator=acl_legacy token128 cap{cap}",
        f"模型 {groups[0]} → {groups[1]}。独立测试模拟预取 {cap} 个、按需 {8 - cap} 个，模型使用实际搬运量。",
    ]
    references = []

    def execute(script, *args):
        subprocess.run(
            [sys.executable, "-u", "-B", str(ROOT / "script" / script), "--npu", str(npu), *args], cwd=ROOT, check=True
        )

    def probe(stage):
        folder = root / stage
        execute("probe_native_h2d.py", "--output-dir", str(folder), "--prefetch", str(cap))
        rates = probe_rates(folder, cap)
        best = max(BULK, key=rates.get)
        references.append(rates[best])
        lines.append(f"{stage} GB/s  " + "  ".join(f"{k}={v:.3f}" for k, v in rates.items()))
        lines.append(
            f"连续块最高组均值 {best} {rates[best]:.3f} GB/s。"
            f"相同分段搬运量下 Event 相对双流耗时降低 {1 - rates['native_dual'] / rates['native_event']:.2%}。"
        )
        summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stage = "h2d_before"
    print(f"SUMMARY_FILE={summary}", flush=True)
    try:
        probe(stage)
        stage = "model"
        execute(
            "run_native_overlap_suite.py",
            "--tokens",
            str(TOKENS),
            "--host-cpus",
            cpus,
            "--expert-host-allocator",
            "acl_legacy",
            "--variant",
            *groups,
            "--output-root",
            str(root / stage),
        )
        stage = "h2d_after"
        probe(stage)
        stage = "analysis"
        lines.append(comparison(read(root / f"model/dma_{mode}.json")[str(cap)], references, groups))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, subprocess.CalledProcessError) as exc:
        lines.append(f"FAILED stage={stage} {exc}，本次未完成带宽判断。")
        detail = root / stage / "summary.txt"
        if detail.exists():
            tail = detail.read_text(encoding="utf-8", errors="replace").splitlines()
            errors = [
                line for line in tail if any(k in line for k in ("FAILED", "UNAVAILABLE", "Error", "MATCH=False"))
            ]
            lines.extend(line[:500] for line in (errors or tail)[-12:])
        code = 1
    else:
        code = 0
    text = "\n".join(lines) + "\n"
    summary.write_text(text, encoding="utf-8")
    print(text + f"SUMMARY_FILE={summary}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multi3", action="store_true", help="original three-row cap3 Event comparison")
    parser.add_argument("--npu", type=int, default=3)
    parser.add_argument("--host-cpus", default="63,62")
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("requires Linux and a nonnegative physical NPU")
    if args.host_cpus not in ("auto", "none"):
        cpus = {int(v) for v in args.host_cpus.split(",")}
        if len(cpus) != 2 or not cpus <= os.sched_getaffinity(0):
            parser.error("two allowed host CPUs required, or use --host-cpus auto")
    return run(next_output(ROOT, "native_h2d_retest"), args.npu, args.host_cpus, multi3=args.multi3)


if __name__ == "__main__":
    sys.exit(main())
