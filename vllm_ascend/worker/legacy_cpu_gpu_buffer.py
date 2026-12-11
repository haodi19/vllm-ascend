# SPDX-License-Identifier: Apache-2.0
"""Explicit ACL-backed block-table storage with upstream copy methods."""

import torch
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend.expert_offload.legacy_host_allocator import LegacyHostAllocator


class LegacyCpuGpuBuffer(CpuGpuBuffer):
    """Change allocation only; callers retain buffers until async copies finish.

    Storage owns the ACL allocation, including when retained through a Tensor
    slice or NumPy view. This is not a global Torch allocator replacement.
    """

    def __init__(self, *size, dtype, device, pin_memory=True, with_numpy=True):
        if not pin_memory:
            super().__init__(*size, dtype=dtype, device=device, pin_memory=False, with_numpy=with_numpy)
            return
        if with_numpy and dtype == torch.bfloat16:
            raise ValueError("Bfloat16 torch tensors require with_numpy=False")
        allocator = LegacyHostAllocator(torch)
        try:
            with torch.inference_mode(False):
                self.cpu = allocator.allocate(tuple(int(n) for n in size), dtype)
                self.cpu.zero_()
                self.gpu = torch.zeros_like(self.cpu, device=device)
            if with_numpy:
                self.np = self.cpu.numpy()
            print(f"LEGACY_BLOCK_BUFFER_ALLOC shape={tuple(size)} bytes={allocator.allocated_bytes}", flush=True)
        finally:
            # No transfer has been submitted here. Tensor storage now owns the
            # allocation; discard allocator retention without freeing live views.
            allocator.close()
