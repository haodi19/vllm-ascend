# SPDX-License-Identifier: Apache-2.0
"""Check legacy ACL pinned allocation without loading a model or changing it."""

import argparse
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

MIB = 1 << 20
GIB = 1 << 30
EXPERTS = 256
LAYERS = 43
COMPONENT_BYTES = (8 * MIB, 4 * MIB, MIB // 2, MIB // 4)
HOST_RESERVE = 32 * GIB
NODE_RESERVE = 16 * GIB
GUARD_BATCH_EXPERTS = 32


class ProtectedStop(RuntimeError):
    def __init__(self, available, node_free, pending):
        self.details = {
            "host_available_gib": available / GIB,
            "node_free_gib": node_free / GIB,
            "next_batch_gib": pending / GIB,
            "host_required_gib": (pending + HOST_RESERVE) / GIB,
            "node_required_gib": (pending + NODE_RESERVE) / GIB,
        }
        super().__init__("PROTECTED_STOP: " + json.dumps(self.details))


def allocation_plan(layers=LAYERS):
    for layer in range(layers):
        for component, size in enumerate(COMPONENT_BYTES):
            for expert in range(EXPERTS):
                yield layer, component, expert, size


def read_kib(path, name):
    match = re.search(rf"\b{re.escape(name)}:\s+(\d+)\s+kB", path.read_text())
    if not match:
        raise RuntimeError(f"missing {name}: {path}")
    return int(match.group(1)) * 1024


def check_memory(available, node_free, pending):
    if available < pending + HOST_RESERVE or node_free < pending + NODE_RESERVE:
        raise ProtectedStop(available, node_free, pending)


def memory_guard(node, pending, report=False):
    available = read_kib(Path("/proc/meminfo"), "MemAvailable")
    node_free = read_kib(Path(f"/sys/devices/system/node/node{node}/meminfo"), "MemFree")
    if report:
        emit("MEMORY_CHECK", node=node, **ProtectedStop(available, node_free, pending).details)
    check_memory(available, node_free, pending)


def check(code, api):
    if code:
        raise RuntimeError(f"{api}: code={code}")


class LegacyPool:
    def __init__(self, library):
        self.library = library
        self.alloc = library.aclrtMallocHost
        self.alloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.alloc.restype = ctypes.c_int
        self.free = library.aclrtFreeHost
        self.free.argtypes = [ctypes.c_void_p]
        self.free.restype = ctypes.c_int
        self.blocks = []
        self.total = 0

    def allocate(self, size):
        pointer = ctypes.c_void_p()
        check(self.alloc(ctypes.byref(pointer), size), "aclrtMallocHost")
        if not pointer.value:
            raise RuntimeError("aclrtMallocHost returned a null pointer")
        self.blocks.append(pointer.value)
        self.total += size
        return pointer.value

    def close(self):
        errors = []
        while self.blocks:
            code = self.free(ctypes.c_void_p(self.blocks.pop()))
            if code:
                errors.append(code)
        if errors:
            raise RuntimeError(f"aclrtFreeHost failed: {errors[:5]}")


def emit(event, **data):
    print(event + " " + json.dumps(data, ensure_ascii=False), flush=True)


def worker(node):
    # Keep imports isolated: parent/help/tests never initialize Torch or NPU.
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    lib = ctypes.CDLL("libascendcl.so")
    copy = lib.aclrtMemcpyAsync
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    copy.restype = ctypes.c_int
    stream = torch.npu.Stream()
    destination = torch.empty(COMPONENT_BYTES[0], dtype=torch.uint8, device="npu")
    pool = LegacyPool(lib)
    target = sum(COMPONENT_BYTES) * EXPERTS * LAYERS
    representatives = []
    outcome = 0
    try:
        emit(
            "BEGIN",
            allocator="aclrtMallocHost",
            target_gib=target / GIB,
            physical_npu=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            node=node,
            guard="incremental_v2",
            host_reserve_gib=HOST_RESERVE / GIB,
            node_reserve_gib=NODE_RESERVE / GIB,
        )
        for layer, component, expert, size in allocation_plan():
            # Check the next bounded batch rather than demanding all 137 GiB
            # upfront. Keep both reserves; partial completion is never PASS.
            if expert % GUARD_BATCH_EXPERTS == 0:
                memory_guard(
                    node, size * min(GUARD_BATCH_EXPERTS, EXPERTS - expert), report=component == 0 and expert == 0
                )
            pointer = pool.allocate(size)
            value = (layer + component) % 251 + 1
            ctypes.memset(pointer, value, size)
            if expert == 0:
                representatives.append((pointer, size, value))
            if component == len(COMPONENT_BYTES) - 1 and expert == EXPERTS - 1:
                emit("ALLOCATED", layers=layer + 1, gib=pool.total / GIB)
        # Sample every layer/component after the entire pool is live. Direct ACL
        # H2D is the native transfer path. This does not certify model execution.
        for pointer, size, value in representatives:
            check(
                copy(destination.data_ptr(), destination.numel(), pointer, size, 1, int(stream.npu_stream)),
                "aclrtMemcpyAsync(H2D)",
            )
            stream.synchronize()
            result = destination[:size].cpu()
            if not bool(torch.all(result == value)):
                raise RuntimeError("H2D byte equality failed")
        emit(
            "POOL_AND_H2D_PASS", gib=pool.total / GIB, allocations=len(pool.blocks), checked_copies=len(representatives)
        )
    except ProtectedStop as exc:
        emit("PROTECTED_STOP", allocated_gib=pool.total / GIB, **exc.details)
        outcome = 2
    except Exception as exc:
        emit("PROBE_FAILED", allocated_gib=pool.total / GIB, error=str(exc))
        raise
    finally:
        # Never release source buffers while device work may still reference them.
        stream.synchronize()
        pool.close()
    emit("RELEASE_PASS")
    return outcome


def summary_lines(lines, code):
    prefixes = (
        "BEGIN ",
        "MEMORY_CHECK ",
        "ALLOCATED ",
        "POOL_AND_H2D_PASS ",
        "RELEASE_PASS",
        "PROBE_FAILED ",
        "PROTECTED_STOP ",
    )
    selected = [line for line in lines if line.startswith(prefixes)]
    if code not in (0, 2):
        selected += [line for line in lines[-15:] if not line.startswith(prefixes)]
    if code == 0 and not (
        any(line.startswith("POOL_AND_H2D_PASS ") for line in selected)
        and any(line.startswith("RELEASE_PASS") for line in selected)
    ):
        code = 1
        selected.append("INCOMPLETE: missing pool/H2D/release acceptance markers")
    selected += [f"EXIT={code}", "仅验证标准ACL锁页池和原生异步H2D；保护停止/部分分配不算通过；未修改模型分配器。"]
    return selected, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=1)
    parser.add_argument("--numa", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.numa)
    if os.name != "posix" or args.npu < 0 or args.numa < 0:
        parser.error("requires Linux and nonnegative NPU/NUMA IDs")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary = args.output_dir / "summary.txt"
    log = args.output_dir / "run.log"
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(args.npu)
    command = [
        "numactl",
        f"--membind={args.numa}",
        sys.executable,
        "-u",
        "-B",
        str(Path(__file__).resolve()),
        "--worker",
        "--npu",
        str(args.npu),
        "--numa",
        str(args.numa),
        "--output-dir",
        str(args.output_dir),
    ]
    print(f"SUMMARY_FILE={summary.resolve()}", flush=True)
    print("无模型；仅一次完整锁页池分配及H2D校验；不清缓存、不改系统配置。", flush=True)
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as output:
        child = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    code = child.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    print(f"WAIT {time.monotonic() - start:.0f}s; log={log}", flush=True)
                    if time.monotonic() - start > 240:
                        print("TIMEOUT: stopping this probe only", flush=True)
                        code = 124
                        break
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    selected, code = summary_lines(lines, code)
    summary.write_text("\n".join(selected) + "\n", encoding="utf-8")
    print(summary.read_text(encoding="utf-8"), end="")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
