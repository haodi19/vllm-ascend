# SPDX-License-Identifier: Apache-2.0
import ctypes
import gc
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load("legacy", "vllm_ascend/expert_offload/legacy_host_allocator.py")
native = load("native_scale", "vllm_ascend/expert_offload/native_update.py")


class Function:
    def __init__(self, call):
        self.call = call

    def __call__(self, *args):
        return self.call(*args)


class Library:
    def __init__(self):
        self.live = {}
        self.freed = []
        self.fail = False
        self.aclrtMallocHost = Function(self.allocate)
        self.aclrtFreeHost = Function(self.release)

    def allocate(self, output, size):
        if self.fail:
            return 207001
        buffer = ctypes.create_string_buffer(size)
        pointer = ctypes.addressof(buffer)
        self.live[pointer] = buffer
        output._obj.value = pointer
        return 0

    def release(self, pointer):
        self.freed.append(pointer.value)
        del self.live[pointer.value]
        return 0


class AllocatorTests(unittest.TestCase):
    def test_transport_default_unchanged_and_legacy_allocator_is_explicit(self):
        package = ModuleType("legacy_transport_test")
        package.__path__ = [str(ROOT / "vllm_ascend/expert_offload")]
        with patch.dict(sys.modules, {"legacy_transport_test": package}):
            name = "legacy_transport_test.h2d_transfer"
            spec = importlib.util.spec_from_file_location(name, ROOT / "vllm_ascend/expert_offload/h2d_transfer.py")
            transport = importlib.util.module_from_spec(spec)
            sys.modules[name] = transport
            spec.loader.exec_module(transport)
            with patch.object(transport, "LegacyHostAllocator") as constructor:
                default = transport.TorchCopyH2DTransport()
                with patch.object(transport.torch, "empty") as empty:
                    default.allocate_host_tensor((16,), torch.uint8)
                empty.assert_called_once_with((16,), dtype=torch.uint8, device="cpu", pin_memory=True)
                constructor.assert_not_called()
                alternative = transport.TorchCopyH2DTransport("acl_legacy")
                alternative.allocate_host_tensor((16,), torch.uint8)
                constructor.return_value.allocate.assert_called_once_with((16,), torch.uint8)
            with self.assertRaisesRegex(ValueError, "requires torch"):
                transport.create_h2d_transport(
                    "memfabric",
                    device_id=0,
                    memfabric_pool_size_gib=1,
                    memfabric_log_level=3,
                    host_allocator="acl_legacy",
                )

    def test_view_keeps_allocation_until_final_storage_reference(self):
        lib = Library()
        allocator = legacy.LegacyHostAllocator(torch, lib)
        tensor = allocator.allocate((16,), torch.uint8)
        tensor.fill_(23)
        view = tensor[2:8]
        self.assertTrue(allocator.owns(view))
        del tensor
        allocator.close()
        gc.collect()
        self.assertEqual(lib.freed, [])
        self.assertEqual(view.tolist(), [23] * 6)
        del view
        gc.collect()
        self.assertEqual(len(lib.freed), 1)
        allocator.close()
        self.assertEqual(len(lib.freed), 1)

    def test_unowned_tensor_rejected_and_scale_reused(self):
        allocator = legacy.LegacyHostAllocator(torch, Library())
        source = allocator.allocate((6,), torch.uint8).as_strided((2, 3), (1, 2))
        target = torch.empty_strided((2, 3), (1, 2), dtype=torch.uint8)
        packed, reused = native.prepare_scale(
            torch, source, target, require_reuse=True, pinned_source_check=allocator.owns
        )
        self.assertTrue(reused)
        self.assertIs(packed, source)
        other = torch.empty_strided((2, 3), (1, 2), dtype=torch.uint8)
        self.assertFalse(allocator.owns(other))
        with self.assertRaisesRegex(ValueError, "refusing a duplicate"):
            native.prepare_scale(torch, other, target, require_reuse=True, pinned_source_check=allocator.owns)
        allocator.close()

    def test_failure_never_falls_back_and_close_blocks_allocations(self):
        lib = Library()
        allocator = legacy.LegacyHostAllocator(torch, lib)
        lib.fail = True
        with self.assertRaisesRegex(RuntimeError, "207001"):
            allocator.allocate((16,), torch.uint8)
        self.assertEqual(allocator.allocated_bytes, 0)
        self.assertEqual(lib.live, {})
        allocator.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            allocator.allocate((16,), torch.uint8)


if __name__ == "__main__":
    unittest.main()
