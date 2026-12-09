# SPDX-License-Identifier: Apache-2.0
"""Run the retained serial native configuration using the current checkout."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def next_output(root, prefix="native_serial", *, reserve=True):
    for number in range(1, 10000):
        output = root / "bench_results" / f"{prefix}_{number:02d}"
        if not reserve:
            # The comparison runner creates its output exclusively. It remains
            # the final guard against concurrent launches choosing the same path.
            if not output.exists() and not output.is_symlink():
                return output
            continue
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return output
    raise RuntimeError("No unused sequential result directory")


def command(root, npu, output):
    # Existing baseline sets native/cap1/input-overlap=false/parallel=false.
    # Explicit none overrides worker affinity in the source launch config;
    # inherited process/container affinity and NUMA policy are unchanged.
    return [
        sys.executable,
        "-u",
        "-B",
        str(root / "script/run_native_overlap_suite.py"),
        "--npu",
        str(npu),
        "--tokens",
        "5",
        "--variant",
        "baseline",
        "--host-cpus",
        "none",
        "--output-root",
        str(output),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=6)
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("Run in the Linux container after sourcing env.sh; NPU must be non-negative")
    output = next_output(ROOT)
    print(f"SOURCE=current checkout; ROOT={ROOT}; physical_npu={args.npu}", flush=True)
    print(
        "native shared-scale; prefetch cap=1; parallel demand=OFF; input quantization overlap=OFF; "
        "pipeline/full-submit=OFF; explicit worker CPU binding=OFF",
        flush=True,
    )
    print(
        "Existing same-service timing/profile flow and expert evidence retained; not a historical checkout.", flush=True
    )
    print(f"SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    result = subprocess.run(command(ROOT, args.npu, output), cwd=ROOT)
    print(f"EXIT={result.returncode}; SUMMARY_FILE={output / 'summary.txt'}", flush=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
