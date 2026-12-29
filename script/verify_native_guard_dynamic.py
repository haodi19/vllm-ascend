# SPDX-License-Identifier: Apache-2.0
"""Compare fixed vs dynamic second-slot prefetch in both orders, without profiling."""

import argparse
import io
import json
import math
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median

from audit_native_window import TIMING, TOKENS, requests, service_log, settings, snapshot
from guard_ranking import budget_summary, summary
from moe_decode_links import DecodeLinks
from moe_host_affinity import resolve_host_cpus
from moe_numa_exec import launch_prefix
from native_group_recovery import read_status
from run_native_overlap_suite import GUARD_DYNAMIC_STUDY, ROOT

FIXED, DYNAMIC = GUARD_DYNAMIC_STUDY
ORDERS = (("fixed_first", (FIXED, DYNAMIC)), ("dynamic_first", (DYNAMIC, FIXED)))
INVALID = (OSError, ValueError, TypeError, KeyError, IndexError)


@dataclass(frozen=True)
class Result:
    config: dict
    signature: tuple
    begin: float
    end: float
    decode: float
    middle: float
    counts: dict | None

    @property
    def tpot(self):
        return self.decode / (TOKENS - 1)


def load_group(root, name, *, require_audit=False):
    folder = root / f"token{TOKENS}" / name
    if read_status(folder)["exit_code"] != 0:
        raise ValueError(f"failed group: {folder}")
    path = folder / TIMING
    data = requests(path)
    rows = data["stream_samples"]
    config = settings(path, data)
    if (
        data.get("case") != "native"
        or config["instrumentation"] != "disabled_at_launch"
        or config.get("argv") == "missing"
    ):
        raise ValueError(f"missing command or unexpected profiling: {path}")
    offload = config["--additional-config"]["expert_offload_config"]
    enabled = offload.pop("native_guard_dynamic", False)
    audited = bool(offload.pop("native_guard_audit_dir", None))
    offload.pop("host_sync_library", None)
    if (
        enabled is not (name == DYNAMIC)
        or offload["native_guard_columns"] != 2
        or offload["expert_prefetch_num"] != 2
        or not all(
            offload[k] is True
            for k in (
                "native_guard_margin",
                "native_prefetch_guard",
                "native_hit_tail2",
                "native_hit_next_prefetch",
                "native_hit_next_event",
            )
        )
        or type(config["npu"]) is not int
        or not all(type(cpu) is int for cpu in config["cpus"])
        or not config["allocator"]
        or (require_audit and not audited)
    ):
        raise ValueError(f"unexpected Guard configuration: {path}")
    counts = None
    if audited:
        counts = json.loads(path.with_name("guard_audit.json").read_text(encoding="utf-8"))
        if ("eligible" in counts) != enabled:
            raise ValueError(f"audit does not match trial: {path}")
        summary(name, counts, margin=True)
        if not enabled:
            budget_summary(counts)
    times = [r["decode_us"] / 1000 for r in rows]
    begin = rows[0]["request_start_epoch_us"]
    end = 0
    for row in rows:
        start, stop = row["request_start_epoch_us"], row["request_end_epoch_us"]
        if not (end <= start < stop and start > 0 and math.isfinite(stop) and math.isfinite(row["decode_us"])):
            raise ValueError(f"invalid request times: {path}")
        end = stop
    return Result(config, (rows[0]["digest"], rows[0]["usage"]), begin, end, fmean(times), median(times), counts)


def history(parent):
    print("既有固定/动态组，仅供排查。历史 PCIe 状态未知，不合并计时。")
    for name in GUARD_DYNAMIC_STUDY:
        paths = parent.glob(f"*/token{TOKENS}/{name}/{TIMING}")
        for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:6]:
            try:
                row = load_group(path.parents[3], name)
                print(
                    path.parents[3].name,
                    "dynamic" if name == DYNAMIC else "fixed",
                    f"NPU={row.config['npu']} CPU={row.config['cpus']} TPOT={row.tpot:.3f}",
                    service_log(path),
                )
            except INVALID as exc:
                print("HISTORY_SKIP", path, exc)


def reduction(a, b):
    return 100 * (a - b) / a


def compare(results, *, max_tpot=None):
    """Check actual request chronology, not the variant order in summary.txt."""
    if len(results) != 4:
        raise ValueError("need two complete rounds")
    if any(x.config != results[0].config or x.signature != results[0].signature for x in results):
        raise ValueError("output, usage, NPU, CPU, allocator or model configuration changed")
    if any(a.end > b.begin for a, b in zip(results, results[1:])):
        raise ValueError("unexpected order or overlapping rounds, expected fixed/dynamic then dynamic/fixed")
    if max_tpot is not None and any(x.tpot > max_tpot for x in results):
        raise ValueError(f"outside requested TPOT range (>{max_tpot:g} ms/token), no pooled result")
    a, b, c, d = results
    if any(bool(x.counts) != bool(y.counts) for x, y in ((a, b), (d, c))):
        raise ValueError("inconsistent audit settings within a round")
    lines = ["优化二 · 第二候选分差阈值 0.40，固定 → 动态，输出与用量一致。每组正式 20 次，无 profile。"]
    for label, fixed, dynamic in (("正序", a, b), ("反序", d, c)):
        lines.append(
            f"{label} Decode {fixed.decode:.3f} → {dynamic.decode:.3f} ms，"
            f"TPOT {fixed.tpot:.3f} → {dynamic.tpot:.3f} ms/token，"
            f"均值降低 {reduction(fixed.decode, dynamic.decode):+.3f}%，"
            f"中位数降低 {reduction(fixed.middle, dynamic.middle):+.3f}%"
        )
        u, v = fixed.counts, dynamic.counts
        if u and v:
            lines.append(
                f"{label} 独立诊断 每对搬运 "
                f"{(u['prefetched'] + u['loaded']) / u['pairs']:.4f} → "
                f"{(v['prefetched'] + v['loaded']) / v['pairs']:.4f}，"
                f"命中率 {1 - u['loaded'] / u['requested']:.2%} → {1 - v['loaded'] / v['requested']:.2%}，"
                f"按需 {u['loaded'] / u['pairs']:.4f} → {v['loaded'] / v['pairs']:.4f}，"
                f"其中立即重载 {u['reloaded'] / u['pairs']:.4f} → {v['reloaded'] / v['pairs']:.4f}。"
                f"少预取 {v['reduced']} 次，其中仍需加载 {v['skipped_needed']} 次。"
                f"配对 {u['pairs']}/{v['pairs']}，未按 ID 匹配。"
            )
    before, after = fmean((a.decode, d.decode)), fmean((b.decode, c.decode))
    consistent = all(x.decode > y.decode and x.middle > y.middle for x, y in ((a, b), (d, c)))
    lines.append(
        f"两轮等权 Decode {before:.3f} → {after:.3f} ms，"
        f"TPOT {before / (TOKENS - 1):.3f} → {after / (TOKENS - 1):.3f} ms/token，"
        f"降低 {reduction(before, after):+.3f}%。两轮均值和中位数均改善={consistent}。"
    )
    return "\n".join(lines)


def run(args):
    if args.read:
        results = [load_group(root, name) for root, (_, order) in zip(args.read, ORDERS, strict=True) for name in order]
        print(compare(results, max_tpot=args.max_tpot))
        return
    root = args.output_root.resolve()
    print("优化二 · 常规链路下复核动态第二名，固定和动态正反顺序各一次，不采 profile。", flush=True)
    cpus = resolve_host_cpus(args.host_cpus)
    if cpus is None:
        raise ValueError("two worker cores required")
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "experiment.json"
    plan = dict(npu=args.npu, numa=args.numa, cpus=list(cpus), allocator="acl_legacy", threshold=0.40)
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError("different saved configuration, use a new output root")
    else:
        if any(root.iterdir()):
            raise ValueError("use a new output root")
        with manifest.open("x", encoding="utf-8") as f:
            json.dump(plan, f)
    with redirect_stdout(io.StringIO()) as env:
        history(root.parent)
    print(env.getvalue(), end="")
    (root / "history.txt").write_text(env.getvalue(), encoding="utf-8")
    results = []
    for label, order in ORDERS:
        directory = root / label
        print("START", label, plan, flush=True)
        with redirect_stdout(io.StringIO()) as info:
            snapshot(args.npu, cpus)
        print(info.getvalue(), end="", flush=True)
        with (root / f"{label}_hardware.txt").open("a", encoding="utf-8") as f:
            f.write(info.getvalue())
        cmd = [
            *launch_prefix(args.numa),
            sys.executable,
            "-u",
            "-B",
            str(ROOT / "script/run_native_overlap_suite.py"),
            "--guard-dynamic-study",
            "--npu",
            str(args.npu),
            "--host-cpus",
            ",".join(map(str, cpus)),
            "--expert-host-allocator",
            plan["allocator"],
            "--port",
            str(args.port),
            "--timing-port",
            str(args.timing_port),
            "--output-root",
            str(directory),
        ]
        if order[0] == DYNAMIC:
            cmd.append("--guard-reverse")
        with DecodeLinks(info.getvalue() if args.track_link else "") as links:
            subprocess.run(cmd, cwd=ROOT, check=True)
        if args.track_link:
            for name in order:
                timing = directory / f"token{TOKENS}" / name / TIMING
                measured = links.report(timing)
                print(measured, flush=True)
                with (root / f"{label}_hardware.txt").open("a", encoding="utf-8") as f:
                    print(measured, file=f)
        for name in order:
            r = load_group(directory, name, require_audit=True)
            if (r.config["npu"], r.config["cpus"], r.config["allocator"]) != (args.npu, cpus, plan["allocator"]):
                raise ValueError("saved results differ from requested hardware")
            print(label, name, service_log(directory / f"token{TOKENS}" / name / TIMING))
            if args.max_tpot is not None and r.tpot > args.max_tpot:
                raise ValueError(f"{name} TPOT={r.tpot:.3f} exceeds {args.max_tpot:g}, retained {directory}, stop")
            results.append(r)
    report = compare(results, max_tpot=args.max_tpot)
    (root / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print(report, f"\nSUMMARY_FILE={root / 'summary.txt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--read", type=Path, nargs=2, metavar=("FORWARD", "REVERSE"), help="only check saved results")
    mode.add_argument("--output-root", type=Path)
    parser.add_argument("--npu", type=int)
    parser.add_argument("--numa", type=int)
    parser.add_argument("--host-cpus", default="auto")
    parser.add_argument("--port", type=int, default=8176)
    parser.add_argument("--timing-port", type=int, default=18176)
    parser.add_argument(
        "--track-link", action="store_true", help="sample PCIe sysfs once per second and report timed Decode windows"
    )
    parser.add_argument("--max-tpot", type=float, help="optional ms/token limit, stop after an out-of-range round")
    args = parser.parse_args()
    if not args.read and (args.npu is None or args.numa is None or min(args.npu, args.numa) < 0):
        parser.error("specify --npu and --numa")
    if args.max_tpot is not None and not 0 < args.max_tpot < math.inf:
        parser.error("expected finite positive --max-tpot")
    try:
        run(args)
    except INVALID + (subprocess.CalledProcessError,) as exc:
        raise SystemExit(f"INCOMPLETE {exc}") from exc


if __name__ == "__main__":
    main()
