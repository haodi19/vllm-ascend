# SPDX-License-Identifier: Apache-2.0
"""Screen a routing change with one real-model Guard audit, or reanalyse a saved run."""

import argparse
import itertools
import os
import subprocess
from pathlib import Path

from audit_native_window import TOKENS
from moe_host_affinity import resolve_host_cpus
from moe_numa_exec import launch_prefix
from run_native_overlap_suite import GUARD_DYNAMIC_STUDY, ROOT, command

GROUP = GUARD_DYNAMIC_STUDY[0]
SCOPE = "真实模型路由筛选。5 次预热、2 次输出校验、1 次独立诊断，不采集 profile。诊断结果不代表正式性能收益。"


def worker_cpus(value, node, sysfs=Path("/sys/devices/system/cpu")):
    allowed = None
    if value == "auto":
        if not hasattr(os, "sched_getaffinity"):
            raise ValueError("automatic CPU selection requires Linux")
        allowed = {cpu for cpu in os.sched_getaffinity(0) if (sysfs / f"cpu{cpu}/node{node}").is_dir()}
    cpus = resolve_host_cpus(value, allowed=allowed, sysfs=sysfs)
    if cpus is None:
        raise ValueError("two worker cores required")
    return ",".join(map(str, cpus))


def new_root(output_root):
    if output_root is not None:
        root = output_root.resolve()
        root.mkdir(parents=True, exist_ok=False)
        return root
    for number in itertools.count(1):
        root = ROOT / "bench_results" / f"native_mtp_rows_{number:02d}"
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return root


def build_command(args, group):
    # The fixed Guard budget study runs two output checks followed by a separate audit.
    options = argparse.Namespace(
        npu=args.npu,
        port=args.port,
        timing_port=args.timing_port,
        host_cpus=args.host_cpus,
        test_script=ROOT / "script/test_graph2.sh",
        expert_host_allocator="acl_legacy",
        retest=True,
        guard_budget_study=True,
    )
    return [*launch_prefix(args.numa), *command(options, TOKENS, GROUP, group), "--mtp-row-audit"]


def analyze_group(group):
    from audit_native_mtp_rows import analyze

    return analyze(group / "native")


def run(args):
    if args.read is not None:
        group = args.read.resolve() / f"token{TOKENS}" / GROUP
        print(f"{SCOPE}\nREAD {group}")
        print(analyze_group(group))
        return 0

    args.host_cpus = worker_cpus(args.host_cpus, args.numa)
    root = new_root(args.output_root)
    group = root / f"token{TOKENS}" / GROUP
    log = root / "run.log"
    path = root / "summary.txt"
    with path.open("x", encoding="utf-8") as summary:

        def report(text):
            print(text, flush=True)
            print(text, file=summary, flush=True)

        report(SCOPE)
        report(f"SUMMARY_FILE={path}")
        report(f"NPU={args.npu} NUMA={args.numa} CPU={args.host_cpus} PORT={args.port} TIMING_PORT={args.timing_port}")
        report(f"GROUP={group}\nLOG={log}")
        try:
            with log.open("x", encoding="utf-8") as stream:
                subprocess.run(
                    build_command(args, group), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True
                )
            report(analyze_group(group))
        except Exception as exc:
            report(f"INCOMPLETE {exc}\nLOG={log}\nGROUP={group}")
            return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--read", type=Path, metavar="ROOT", help="only print analysis of a saved audit")
    mode.add_argument("--output-root", type=Path, help="new directory, defaults to bench_results/native_mtp_rows_NN")
    parser.add_argument("--npu", type=int)
    parser.add_argument("--numa", type=int)
    parser.add_argument("--host-cpus", default="auto", help="auto selects cores on --numa, or specify PLANNER,DEMAND")
    parser.add_argument("--port", type=int, default=8178)
    parser.add_argument("--timing-port", type=int, default=18178)
    args = parser.parse_args(argv)
    if args.read is None:
        if args.npu is None or args.numa is None or min(args.npu, args.numa) < 0:
            parser.error("provide non-negative --npu and --numa for a new run")
        if args.port == args.timing_port or not all(1 <= p <= 65535 for p in (args.port, args.timing_port)):
            parser.error("provide two distinct valid ports")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(f"INCOMPLETE {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
