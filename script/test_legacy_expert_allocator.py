# SPDX-License-Identifier: Apache-2.0
"""Small real-NPU acceptance before enabling legacy expert storage in a model."""

import ctypes
import gc
import importlib.util
from pathlib import Path


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    import torch
    import torch_npu  # noqa: F401

    root = Path(__file__).resolve().parents[1] / "vllm_ascend/expert_offload"
    allocator_module = load("legacy_allocator", root / "legacy_host_allocator.py")
    native = load("native_scale", root / "native_update.py")
    torch.npu.set_device(0)
    allocator = allocator_module.LegacyHostAllocator(torch)
    stream = torch.npu.Stream()
    source = allocator.allocate((8 * 1024 * 1024,), torch.uint8)
    source.fill_(37)
    destination = torch.empty_like(source, device="npu")
    with torch.npu.stream(stream):
        destination.untyped_storage().copy_(source.untyped_storage(), non_blocking=True)
    stream.synchronize()
    assert bool(torch.all(destination.cpu() == 37)), "Torch storage H2D failed"
    source.fill_(83)
    copy = allocator.library.aclrtMemcpyAsync
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    copy.restype = ctypes.c_int
    code = copy(
        destination.data_ptr(), destination.numel(), source.data_ptr(), source.numel(), 1, int(stream.npu_stream)
    )
    assert code == 0, f"native H2D code={code}"
    stream.synchronize()
    assert bool(torch.all(destination.cpu() == 83)), "native H2D failed"
    # Final-layout scale is a strided view of the allocated slab.
    scale = allocator.allocate((6,), torch.uint8).as_strided((2, 3), (1, 2))
    scale.copy_(torch.arange(6, dtype=torch.uint8).reshape(2, 3))
    target = torch.empty_strided((2, 3), (1, 2), dtype=torch.uint8, device="npu")
    packed, reused = native.prepare_scale(torch, scale, target, require_reuse=True, pinned_source_check=allocator.owns)
    assert reused and packed is scale, "scale must reuse original storage"
    with torch.npu.stream(stream):
        target.copy_(packed, non_blocking=True)
    stream.synchronize()
    assert torch.equal(target.cpu(), scale), "strided scale H2D failed"
    print(
        f"LEGACY_TENSOR_PARITY_PASS; torch_is_pinned={source.is_pinned()}; "
        "ACL allocation verified; native bytes/Torch storage/scale reuse",
        flush=True,
    )
    view = source[1:9]
    del source
    torch.npu.synchronize()
    allocator.close()
    gc.collect()
    assert view.tolist() == [83] * 8, "storage lifetime after allocator close"
    del view, packed, scale
    gc.collect()
    print("LEGACY_TENSOR_LIFETIME_PASS", flush=True)


if __name__ == "__main__":
    main()
