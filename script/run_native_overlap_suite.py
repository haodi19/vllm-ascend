# SPDX-License-Identifier: Apache-2.0
"""Serial 2x2 native experiment; retain existing timing/profile collection."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from summarize_native_moe_results import rebuild

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"baseline": (1, False), "prefetch2": (2, False), "input_overlap": (1, True), "combined": (2, True)}
DEFAULT_VARIANTS = tuple(VARIANTS)
VARIANTS.update({f"prefetch{cap}": (cap, False) for cap in (3, 4, 6, 8)})
VARIANTS.update({f"parallel{cap}": (cap, False) for cap in (1, 2, 3, 4, 6, 8)})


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
        "20",
        "--profile-timeout",
        "600",
        "--bubble-stream-name",
        "auto",
        "--output-dir",
        str(output),
    ]
    if overlap:
        cmd.append("--overlap-input-quant")
    if variant.startswith("parallel"):
        cmd.append("--parallel-demand")
    return cmd


def summarize(root):
    sections = [
        "NATIVE_OVERLAP_2X2\nAll groups use native, not native_pipeline.\n"
        "baseline=cap1; prefetch2=cap2; input_overlap=cap1+input quantization overlap; "
        "combined=cap2+input quantization overlap.\n"
        "Each group: 5 warmups, 20 timed requests, separate profile phase in the same service.\n"
        "Input grouping remains after weight readiness; only quantization moves before the wait.\n"
        "prefetch3/4/6/8 change only the prefetch cap; no input quantization overlap.\n"
        "parallel1/2/3/4/6/8: same cap, demand publication before prefetch join; "
        "independent native worker/load stream.\n"
    ]
    comparable = True
    for tokens in (5, 128):
        token_root = root / f"token{tokens}"
        if not token_root.exists():
            continue
        signatures = {}
        rows = []
        details = []
        for variant in VARIANTS:
            path = token_root / variant
            if not path.exists():
                continue
            try:
                details.append(f"\n===== token{tokens}/{variant} =====\n" + rebuild(path))
                result = json.loads((path / "native/timing_result.json").read_text(encoding="utf-8"))
                samples = result["stream_samples"]
                if result.get("output_match") is not True or len(samples) != 20:
                    raise ValueError("incomplete or inconsistent timed outputs")
                signature = {(s["digest"], json.dumps(s["usage"], sort_keys=True)) for s in samples}
                if len(signature) != 1:
                    raise ValueError("timed outputs differ")
                signatures[variant] = signature.pop()
                timing = result["timing"]
                rows.append(
                    f"| {variant} | {timing['decode_ms']['raw']['mean']:.3f} | {timing['tpot_ms']['raw']['mean']:.3f} |"
                )
            except (ValueError, KeyError, OSError) as exc:
                comparable = False
                details.append(f"UNAVAILABLE {variant}: {exc}\n")
        match = len(set(signatures.values())) == 1 if len(signatures) > 1 else None
        if match is False:
            comparable = False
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
            + "".join(details)
        )
    (root / "summary.txt").write_text("\n".join(sections), encoding="utf-8")
    return comparable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, required=True)
    parser.add_argument("--tokens", type=int, choices=(5, 128), nargs="+", default=[5, 128])
    parser.add_argument("--variant", choices=tuple(VARIANTS), nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8156)
    parser.add_argument("--timing-port", type=int, default=18156)
    parser.add_argument("--host-cpus", default="none")
    parser.add_argument("--test-script", type=Path, default=ROOT / "script/test_graph2.sh")
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(t, v, root / f"token{t}" / v) for t in args.tokens for v in args.variant]
    if len({p for _, _, p in jobs}) != len(jobs) or any(p.exists() for _, _, p in jobs):
        parser.error("selected results already exist or are duplicated; use a fresh _02 directory")
    lock = root / ".suite.lock"
    lock.mkdir()  # Atomic exclusion; never overwrite another run.
    failed = False
    try:
        for tokens, variant, output in jobs:
            print(f"START token{tokens}/{variant}", flush=True)
            code = subprocess.call(command(args, tokens, variant, output), cwd=ROOT)
            failed |= code != 0
            with (root / "status.txt").open("a", encoding="utf-8") as log:
                log.write(f"token={tokens} variant={variant} exit={code}\n")
            failed |= not summarize(root)
    finally:
        lock.rmdir()
    print(f"BATCH_EXIT={int(failed)} SUMMARY_FILE={root / 'summary.txt'}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
