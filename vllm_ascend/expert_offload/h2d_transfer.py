"""Host-to-device transfer abstractions for expert offload."""

import atexit
import json
import math
import os
import re
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from .legacy_host_allocator import LegacyHostAllocator

ONE_GIB = 1 << 30
UINT32_MAX = (1 << 32) - 1
HOST_ALLOC_FAILURE_MARKER = "[MOE_HOST_ALLOC_FAILURE] "


def _host_allocation_snapshot(proc_root=Path("/proc"),
                              node_root=Path("/sys/devices/system/node")):
    """Best-effort read-only snapshot; no Torch, driver calls or memory reclaim."""
    errors = {}

    def read(path):
        try:
            return path.read_text()
        except OSError as exc:
            errors[str(path)] = str(exc)
            return ""

    def memory(text):
        return {key: int(value) for key, value in re.findall(
            r"(?:^|\s)(\w+):\s+(\d+)\s+kB", text)}

    result = {"wall_time_ns": time.time_ns(),
              "monotonic_ns": time.monotonic_ns(),
              "host_kib": memory(read(proc_root / "meminfo")),
              "nodes_kib": {}}
    for path in sorted(node_root.glob("node[0-9]*/meminfo")):
        result["nodes_kib"][path.parent.name] = memory(read(path))
    status = read(proc_root / "self/status")
    result["process_status"] = {
        key: value.strip() for key, value in re.findall(
            r"^(Name|Pid|NSpid|VmRSS|VmSize|VmLck|VmPin|VmSwap|"
            r"Cpus_allowed_list|Mems_allowed_list):\s*(.*)$", status, re.M)}
    result["memlock_limit"] = [line for line in read(
        proc_root / "self/limits").splitlines()
        if line.startswith("Max locked memory")]
    result["buddyinfo"] = read(proc_root / "buddyinfo").splitlines()
    result["vmstat"] = {
        key: int(value) for key, value in re.findall(
            r"^(\w+)\s+(\d+)$", read(proc_root / "vmstat"), re.M)
        if key.startswith(("compact_", "allocstall", "thp_fault_"))
        or key == "oom_kill"}

    policies, pages_kib = Counter(), Counter()
    try:
        base_page_kib = os.sysconf("SC_PAGE_SIZE") // 1024
        # Stream mappings rather than retaining potentially large numa_maps.
        with (proc_root / "self/numa_maps").open() as mappings:
            for line in mappings:
                fields = line.split()
                if len(fields) < 2:
                    continue
                policies[fields[1]] += 1
                match = re.search(r"\bkernelpagesize_kB=(\d+)", line)
                page_kib = int(match.group(1)) if match else base_page_kib
                for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
                    pages_kib[node] += int(pages) * page_kib
    except (OSError, ValueError, AttributeError) as exc:
        errors["numa_maps"] = str(exc)
    result["visible_mapping_policies"] = dict(policies)
    result["visible_mapping_node_kib"] = dict(pages_kib)

    # Resolve the current memory cgroup using its actual mount root, including
    # visible ancestors. Do not assume the container uses /sys/fs/cgroup.
    cgroups = [line.split(":", 2) for line in
               read(proc_root / "self/cgroup").splitlines()]
    result["cgroup_memory"] = {}
    for line in read(proc_root / "self/mountinfo").splitlines():
        parts = line.split()
        if "-" not in parts:
            continue
        sep = parts.index("-")
        fs = parts[sep + 1]
        if fs not in ("cgroup", "cgroup2"):
            continue
        if fs == "cgroup" and "memory" not in parts[sep + 3].split(","):
            continue
        def unescape(value):
            return re.sub(r"\\([0-7]{3})",
                          lambda m: chr(int(m.group(1), 8)), value)
        mount_root = Path(unescape(parts[3]))
        mount_point = Path(unescape(parts[4]))
        targets = {mount_point}
        for entry in cgroups:
            if len(entry) != 3:
                continue
            _, controllers, path = entry
            if ((fs == "cgroup2" and controllers)
                    or (fs == "cgroup" and "memory" not in controllers.split(","))):
                continue
            try:
                relative = Path(path).relative_to(mount_root)
            except ValueError:
                continue
            if ".." in relative.parts:
                continue
            current = mount_point / relative
            while current != mount_point:
                targets.add(current)
                current = current.parent
        for target in sorted(targets):
            values = {}
            for name in ("memory.current", "memory.max", "memory.high",
                         "memory.events", "memory.events.local",
                         "memory.usage_in_bytes", "memory.limit_in_bytes",
                         "memory.failcnt", "memory.oom_control"):
                if (target / name).is_file():
                    values[name] = read(target / name).strip()
            if values:
                result["cgroup_memory"][str(target)] = values
    result["read_errors"] = errors
    return result


def _safe_host_allocation_snapshot():
    # Diagnostics must never replace the allocation result or its exception.
    try:
        return _host_allocation_snapshot()
    except Exception as exc:
        return {"snapshot_error": f"{type(exc).__name__}: {exc}"}


@dataclass(frozen=True)
class H2DCopyTask:
    """One byte-preserving host-to-device copy.

    ``source`` and ``destination`` intentionally accept both tensors and
    untyped-storage slices. Expert weights use storage slices to preserve their
    packed/NZ byte layout, while quantization attributes use shaped tensors.
    ``nbytes`` is carried explicitly so pointer-based backends can consume the
    same task without inferring sizes from tensor metadata.
    """

    source: Any
    destination: Any
    nbytes: int
    name: str = ""
    non_blocking: bool = True

    def __post_init__(self) -> None:
        if self.nbytes <= 0:
            raise ValueError(f"H2D copy size must be positive; got {self.nbytes}")


@dataclass(frozen=True)
class HostPointerSource:
    """Pointer-only view of a peer rank's MemFabric SHARED allocation."""

    pointer: int

    def data_ptr(self) -> int:
        return self.pointer


class ExpertH2DTransport(Protocol):
    """Backend contract for a batch of expert H2D copies."""

    def allocate_host_tensor(self, shape, dtype) -> torch.Tensor:
        """Allocate a CPU tensor suitable as this backend's H2D source."""
        ...

    def copy_batch(self, tasks: list[H2DCopyTask]) -> None:
        """Enqueue all tasks on the caller-selected device stream."""
        ...

    def synchronize(self, stream) -> None:
        """Wait for submitted copies and release descriptor resources."""
        ...

    def close(self) -> None:
        """Release backend resources."""
        ...


class TorchCopyH2DTransport:
    """Existing expert-offload H2D behavior implemented with ``copy_``."""

    supports_remote_sources = False

    def __init__(self, host_allocator="torch"):
        if host_allocator not in ("torch", "acl_legacy"):
            raise ValueError(f"unsupported expert Host allocator: {host_allocator}")
        self._legacy_allocator = LegacyHostAllocator(torch) if host_allocator == "acl_legacy" else None
        if self._legacy_allocator is not None:
            print("[MOE_HOST_ALLOCATOR] acl_legacy: expert weights/scales only; standard ACL pinned memory", flush=True)
        self._allocation_count = 0
        self._allocation_bytes = 0
        self._unknown_size_count = 0
        self._allocation_start_snapshot = None

    def allocate_host_tensor(self, shape, dtype) -> torch.Tensor:
        if self._allocation_start_snapshot is None:
            self._allocation_start_snapshot = _safe_host_allocation_snapshot()
        itemsize = getattr(dtype, "itemsize", None)
        dimensions = (shape,) if isinstance(shape, int) else shape
        try:
            requested_bytes = (math.prod(dimensions) * itemsize
                               if isinstance(itemsize, int) else None)
        except (TypeError, ValueError):
            requested_bytes = None
        try:
            if self._legacy_allocator is not None:
                tensor = self._legacy_allocator.allocate(shape, dtype)
            else:
                tensor = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        except Exception as exc:
            if isinstance(exc, MemoryError) or any(
                    marker in str(exc) for marker in (
                        "aclrtMallocHost", "allocate_host_memory", "out of memory")):
                try:
                    # Sample before unwinding startup and releasing buffers.
                    failure_snapshot = _safe_host_allocation_snapshot()
                    payload = {
                        "pid": os.getpid(), "tid": threading.get_native_id(),
                        "shape": list(dimensions), "dtype": str(dtype),
                        "requested_bytes": requested_bytes,
                        "successful_allocation_calls": self._allocation_count,
                        "cumulative_requested_bytes": self._allocation_bytes,
                        "unknown_size_calls": self._unknown_size_count,
                        "before_first_allocation": self._allocation_start_snapshot,
                        "at_failure": failure_snapshot,
                        "callers": [{"file": f.filename, "line": f.lineno,
                                     "function": f.name}
                                    for f in traceback.extract_stack(limit=10)],
                        "scope": "This transport only; cumulative requested bytes, "
                                 "not live/driver-reserved bytes. Snapshots are sequential "
                                 "reads after allocator failure, before caller unwind. "
                                 "numa_maps may omit driver allocations; buddy order "
                                 "does not establish the driver page requirement.",
                    }
                    print(HOST_ALLOC_FAILURE_MARKER + json.dumps(payload), flush=True)
                except Exception:
                    pass
            raise
        self._allocation_count += 1
        if requested_bytes is None:
            self._unknown_size_count += 1
        else:
            self._allocation_bytes += requested_bytes
        return tensor

    def copy_batch(self, tasks: list[H2DCopyTask]) -> None:
        for task in tasks:
            task.destination.copy_(task.source,
                                   non_blocking=task.non_blocking)

    @staticmethod
    def synchronize(stream) -> None:
        stream.synchronize()

    def owns_pinned_source(self, tensor):
        return self._legacy_allocator is not None and self._legacy_allocator.owns(tensor)

    def close(self) -> None:
        if self._legacy_allocator is not None:
            # Include parallel demand's stream before releasing retained sources.
            torch.npu.synchronize()
            self._legacy_allocator.close()


class MemFabricLocalH2DTransport:
    """MemFabric LOCAL DRAM allocator and sparse-copy H2D backend.

    MemFabric launches ``sparse_copy`` on torch-npu's current stream. The
    manager selects its load stream before calling ``copy_batch`` and later
    calls ``synchronize`` on that same stream, preserving graph host-callback
    ordering without a device-wide synchronization.
    """

    supports_remote_sources = False

    def __init__(
        self,
        device_id: int,
        pool_size_gib: int,
        log_level: int = 3,
        *,
        mf_module=None,
        offload_module=None,
    ) -> None:
        if pool_size_gib <= 0:
            raise ValueError(
                "MemFabric pool size must be positive; "
                f"got {pool_size_gib} GiB")
        if mf_module is None or offload_module is None:
            try:
                import memfabric_hybrid as mf
                from memfabric_hybrid import offload
            except ImportError as exc:
                raise RuntimeError(
                    "h2d_backend='memfabric' requires memfabric_hybrid; "
                    "install it and source the MemFabric environment first"
                ) from exc
            mf_module = mf
            offload_module = offload

        self.device_id = device_id
        self.device = torch.device(f"npu:{device_id}")
        self._offload = offload_module
        self._closed = False
        self._inflight_descriptors = []
        self._descriptor_lock = threading.Lock()

        mf_module.set_log_level(log_level)
        config = offload_module.OffloadConfig()
        config.device_id = device_id
        config.reserve_size = pool_size_gib * ONE_GIB
        config.alloc_size = config.reserve_size
        ret = offload_module.initialize(config)
        if ret != 0:
            raise RuntimeError(
                "MemFabric LOCAL initialization failed: "
                f"device={device_id}, pool_size_gib={pool_size_gib}, ret={ret}")
        atexit.register(self.close)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MemFabric H2D transport is already closed")

    def allocate_host_tensor(self, shape, dtype) -> torch.Tensor:
        self._ensure_open()
        return self._offload.empty(shape, dtype=dtype)

    @staticmethod
    def _int32_bits(value: int) -> int:
        if not 0 <= value <= UINT32_MAX:
            raise ValueError(
                "MemFabric sparse-copy length exceeds uint32: "
                f"{value} bytes")
        return value if value < (1 << 31) else value - (1 << 32)

    def copy_batch(self, tasks: list[H2DCopyTask]) -> None:
        self._ensure_open()
        if not tasks:
            return

        src_values = [task.source.data_ptr() for task in tasks]
        dst_values = [task.destination.data_ptr() for task in tasks]
        length_values = [self._int32_bits(task.nbytes) for task in tasks]

        # Release 1.2's sparse-copy kernel splits the descriptor list into two
        # equal halves. Pad odd batches with a zero-byte no-op descriptor so no
        # real task is dropped.
        if len(tasks) % 2:
            src_values.append(src_values[-1])
            dst_values.append(dst_values[-1])
            length_values.append(0)

        src_ptrs = torch.tensor(src_values,
                                dtype=torch.int64,
                                device=self.device)
        dst_ptrs = torch.tensor(dst_values,
                                dtype=torch.int64,
                                device=self.device)
        lengths = torch.tensor(length_values,
                               dtype=torch.int32,
                               device=self.device)
        count = torch.tensor(len(src_values),
                             dtype=torch.int32,
                             device=self.device)
        with self._descriptor_lock:
            self._ensure_open()
            ret = self._offload.sparse_copy(src_ptrs, dst_ptrs, lengths,
                                            count, self.device)
            if ret != 0:
                raise RuntimeError(
                    "MemFabric sparse_copy failed: "
                    f"device={self.device_id}, tasks={len(tasks)}, ret={ret}")
            self._inflight_descriptors.append(
                (src_ptrs, dst_ptrs, lengths, count))

    def synchronize(self, stream) -> None:
        with self._descriptor_lock:
            stream.synchronize()
            self._inflight_descriptors.clear()

    def close(self) -> None:
        with self._descriptor_lock:
            if self._closed:
                return
            self._offload.uninitialize()
            self._inflight_descriptors.clear()
            self._closed = True
        atexit.unregister(self.close)


class MemFabricSharedH2DTransport(MemFabricLocalH2DTransport):
    """Multi-card SHARED DRAM backend with one contribution per EP rank."""

    supports_remote_sources = True

    def __init__(
        self,
        device_id: int,
        pool_size_gib: int,
        world_size: int,
        rank_id: int,
        log_level: int = 3,
        *,
        mf_module=None,
        offload_module=None,
    ) -> None:
        if world_size <= 1:
            raise ValueError(
                "MemFabric SHARED world_size must be greater than one")
        if not 0 <= rank_id < world_size:
            raise ValueError(
                f"Invalid MemFabric SHARED rank: {rank_id}/{world_size}")
        if pool_size_gib <= 0:
            raise ValueError(
                "MemFabric pool size must be positive; "
                f"got {pool_size_gib} GiB")
        if mf_module is None or offload_module is None:
            try:
                import memfabric_hybrid as mf
                from memfabric_hybrid import offload
            except ImportError as exc:
                raise RuntimeError(
                    "h2d_backend='memfabric' requires memfabric_hybrid; "
                    "install it and source the MemFabric environment first"
                ) from exc
            mf_module = mf
            offload_module = offload

        self.device_id = device_id
        self.device = torch.device(f"npu:{device_id}")
        self._offload = offload_module
        self._closed = False
        self._inflight_descriptors = []
        self._descriptor_lock = threading.Lock()
        self.world_size = world_size
        self.rank_id = rank_id

        mf_module.set_log_level(log_level)
        config = offload_module.OffloadConfig()
        config.device_id = device_id
        config.reserve_size = pool_size_gib * ONE_GIB
        config.alloc_size = config.reserve_size
        config.world_size = world_size
        config.rank_id = rank_id
        config.scene = offload_module.Scene.SHARED
        ret = offload_module.initialize(config)
        if ret != 0:
            raise RuntimeError(
                "MemFabric SHARED initialization failed: "
                f"device={device_id}, rank={rank_id}/{world_size}, "
                f"pool_size_gib={pool_size_gib}, ret={ret}")
        atexit.register(self.close)


def create_h2d_transport(
    backend: str,
    *,
    device_id: int,
    memfabric_pool_size_gib: int,
    memfabric_log_level: int,
    enable_multi_card: bool = False,
    world_size: int = 1,
    rank_id: int = 0,
    host_allocator: str = "torch",
) -> ExpertH2DTransport:
    if host_allocator != "torch" and backend != "torch":
        raise ValueError("legacy expert allocation requires torch H2D backend")
    if backend == "torch":
        return TorchCopyH2DTransport(host_allocator=host_allocator)
    if backend == "memfabric":
        if enable_multi_card:
            return MemFabricSharedH2DTransport(
                device_id=device_id,
                pool_size_gib=memfabric_pool_size_gib,
                world_size=world_size,
                rank_id=rank_id,
                log_level=memfabric_log_level,
            )
        return MemFabricLocalH2DTransport(
            device_id=device_id,
            pool_size_gib=memfabric_pool_size_gib,
            log_level=memfabric_log_level,
        )
    raise ValueError(f"Unsupported expert-offload H2D backend: {backend}")
