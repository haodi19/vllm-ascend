# SPDX-License-Identifier: Apache-2.0
"""Opt-in legacy ACL pinned storage; ownership follows CPU tensor storage."""

import ctypes
import math
import sys


class _Allocation:
    def __init__(self, library, pointer):
        self.library = library
        self.pointer = pointer

    def __del__(self):
        pointer, self.pointer = self.pointer, None
        if pointer:
            try:
                code = self.library.aclrtFreeHost(ctypes.c_void_p(pointer))
                if code:
                    print(f"LEGACY_HOST_FREE_FAILED code={code}", file=sys.stderr)
            except Exception:
                # Process teardown may have dismantled Python/runtime services.
                # Never raise from a storage destructor.
                pass


class LegacyHostAllocator:
    """Keep sources alive until close AND their final tensor/storage reference.

    close must follow completion of all consumers; it drops the allocator's
    retention, not tensors' ownership. No pageable or allocation-error fallback.
    """

    def __init__(self, torch, library=None):
        self.torch = torch
        self.library = library if library is not None else ctypes.CDLL("libascendcl.so")
        self.library.aclrtMallocHost.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.library.aclrtMallocHost.restype = ctypes.c_int
        self.library.aclrtFreeHost.argtypes = [ctypes.c_void_p]
        self.library.aclrtFreeHost.restype = ctypes.c_int
        self.blocks = {}
        self.closed = False
        self.allocated_bytes = 0

    def allocate(self, shape, dtype):
        if self.closed:
            raise RuntimeError("legacy expert allocator is closed")
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if any(not isinstance(d, int) or d <= 0 for d in shape):
            raise ValueError("legacy expert allocation requires positive integer dimensions")
        count = math.prod(shape)
        size = count * dtype.itemsize
        pointer = ctypes.c_void_p()
        code = self.library.aclrtMallocHost(ctypes.byref(pointer), size)
        if code or not pointer.value:
            raise RuntimeError(f"aclrtMallocHost expert allocation failed: code={code}; bytes={size}")
        owner = _Allocation(self.library, pointer.value)
        buffer = (ctypes.c_ubyte * size).from_address(pointer.value)
        buffer._allocation = owner  # frombuffer retains this object with the storage.
        tensor = self.torch.frombuffer(buffer, dtype=dtype, count=count).reshape(shape)
        self.blocks[pointer.value] = (size, buffer)
        self.allocated_bytes += size
        return tensor

    def owns(self, tensor):
        if tensor.device.type != "cpu":
            return False
        storage = tensor.untyped_storage()
        block = self.blocks.get(storage.data_ptr())
        if block is None:
            return False
        size, _ = block
        return storage.nbytes() <= size and storage.data_ptr() <= tensor.data_ptr() < storage.data_ptr() + size

    def close(self):
        self.closed = True
        self.blocks.clear()
