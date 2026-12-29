# SPDX-License-Identifier: Apache-2.0
"""Launch an MoE check with process-local affinity, including minimal CANN images."""

import argparse
import ctypes as ct
import os
import shutil
import sys
from pathlib import Path

MPOL_BIND = 2
BITS_PER_WORD = ct.sizeof(ct.c_ulong) * 8


def launch_prefix(node, cpus=None, *, functional=False):
    """Keep the original numactl model path when installed. Only functional checks may relax memory placement."""
    bind = [f"--membind={node}"]
    if cpus is not None:
        bind.append("--physcpubind=" + ",".join(map(str, cpus)))
    if not functional and shutil.which("numactl"):
        return ["numactl", *bind]
    return [
        sys.executable,
        "-u",
        "-B",
        str(Path(__file__).resolve()),
        *bind,
        *(["--functional"] if functional else []),
        "--",
    ]


def bind_memory(node, nodes=Path("/sys/devices/system/node")):
    if node < 0 or not (nodes / f"node{node}").is_dir():
        raise ValueError(f"missing NUMA node {node}")
    numa = ct.CDLL("libnuma.so.1", use_errno=True)
    setter = numa.set_mempolicy
    setter.argtypes = (ct.c_int, ct.POINTER(ct.c_ulong), ct.c_ulong)
    setter.restype = ct.c_int
    mask = (ct.c_ulong * (node // BITS_PER_WORD + 1))()
    mask[node // BITS_PER_WORD] = 1 << (node % BITS_PER_WORD)
    if setter(MPOL_BIND, mask, len(mask) * BITS_PER_WORD) != 0:
        code = ct.get_errno()
        raise OSError(code, os.strerror(code))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--membind", type=int, required=True)
    parser.add_argument("--physcpubind")
    parser.add_argument("--functional", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.membind < 0 or len(args.command) < 2 or args.command[0] != "--":
        parser.error("expected a nonnegative node and -- followed by a command")
    if args.physcpubind:
        cpus = {int(cpu) for cpu in args.physcpubind.split(",")}
        if not cpus or not cpus <= os.sched_getaffinity(0):
            parser.error("CPU IDs must be in the allowed CPU set")
        os.sched_setaffinity(0, cpus)
    try:
        bind_memory(args.membind)
        print(f"MEMBIND node={args.membind} via libnuma", flush=True)
    except (AttributeError, OSError, ValueError) as exc:
        if not args.functional:
            parser.error(f"NUMA memory binding failed ({exc}). Stopped before model launch.")
        print(
            f"MEMBIND UNAVAILABLE node={args.membind} {exc}. Functional probe only, using inherited memory policy.",
            flush=True,
        )
    os.execvp(args.command[1], args.command[1:])


if __name__ == "__main__":
    main()
