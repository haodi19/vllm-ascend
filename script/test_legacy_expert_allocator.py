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


def check_block_buffers(torch, root):
    module = load("legacy_block_buffer", root.parent / "worker/legacy_cpu_gpu_buffer.py")
    buffer_type = module.LegacyCpuGpuBuffer
    from vllm.v1.utils import CpuGpuBuffer

    assert buffer_type.copy_to_gpu is CpuGpuBuffer.copy_to_gpu
    assert buffer_type.copy_to_cpu is CpuGpuBuffer.copy_to_cpu
    stream = torch.npu.Stream()
    for shape in ((1, 1172), (8194,)):
        with torch.inference_mode():
            buffer = buffer_type(*shape, dtype=torch.int32, device=torch.device("npu:0"))
        assert not torch.is_inference(buffer.cpu) and not torch.is_inference(buffer.gpu)
        assert bool(torch.all(buffer.cpu == 0)), "block table not zero initialized"
        for value in (11, 23, 37):
            buffer.np.fill(value)
            with torch.npu.stream(stream):
                buffer.copy_to_gpu()
            stream.synchronize()
            assert bool(torch.all(buffer.gpu.cpu() == value)), "block table H2D failed"
        buffer.np.fill(71)
        with torch.npu.stream(stream):
            buffer.copy_to_gpu(1)
        stream.synchronize()
        assert bool(torch.all(buffer.gpu[:1].cpu() == 71)), "partial block H2D failed"
        if shape[0] > 1:
            assert bool(torch.all(buffer.gpu[1:].cpu() == 37)), "partial copy overwrote tail"
        with torch.npu.stream(stream):
            buffer.gpu.fill_(83)
            buffer.copy_to_cpu(1)
        stream.synchronize()
        assert bool(torch.all(buffer.cpu[:1] == 83)), "partial block D2H failed"
        if shape[0] > 1:
            assert bool(torch.all(buffer.cpu[1:] == 71)), "partial D2H overwrote tail"
        with torch.npu.stream(stream):
            buffer.copy_to_cpu()
        stream.synchronize()
        assert bool(torch.all(buffer.cpu == 83)), "block D2H failed"
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            buffer.copy_to_gpu()
        torch.npu.synchronize()
        for value in (97, 101):
            buffer.np.fill(value)
            graph.replay()
            torch.npu.synchronize()
            assert bool(torch.all(buffer.gpu.cpu() == value)), "block graph replay stale/incorrect"
        del graph, buffer
    print("LEGACY_BLOCK_BUFFER_PASS: mutable zeros/NumPy/full+partial H2D+D2H/graph replay", flush=True)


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
    check_block_buffers(torch, root)


if __name__ == "__main__":
    main()
