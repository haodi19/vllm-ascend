# SPDX-License-Identifier: Apache-2.0
"""Current-source Python MTE combined vs original serial native, token5 only."""

import argparse
import subprocess
import sys
from pathlib import Path

from run_native_serial_baseline import next_output

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=6)
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("Run in the Linux container after sourcing env.sh; NPU must be non-negative")
    output = next_output(ROOT, "native_reference", reserve=False)
    print("CURRENT SOURCES: Python MTE combined vs original shared-scale native serial body.", flush=True)
    print(
        "token5; cap1; no CPU binding/input overlap/parallel demand/pipeline; profile only, no timed requests.",
        flush=True,
    )
    print(
        "Each case: one service, 5 warmups then 1 profile request; no native per-expert evidence markers.", flush=True
    )
    print(f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            "-B",
            str(ROOT / "script/run_native_moe_compare.py"),
            "--reference-serial-pair",
            "--profile-only",
            "--npu",
            str(args.npu),
            "--max-tokens",
            "5",
            "--warmup-requests",
            "5",
            "--profile-timeout",
            "600",
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
    )
    print(f"EXIT={result.returncode}; SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
