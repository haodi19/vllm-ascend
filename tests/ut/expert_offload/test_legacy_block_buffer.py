# SPDX-License-Identifier: Apache-2.0
"""CPU ownership and selection checks; real NPU copies are a runner preflight."""

import ast
import gc
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_legacy_expert_allocator import ROOT, Library, legacy, load


class OriginalBuffer:
    """The installed CpuGpuBuffer contract, with a CPU destination for UT."""

    def __init__(self, *size, dtype, device, pin_memory=False, with_numpy=True):
        with torch.inference_mode(False):
            self.cpu = torch.zeros(*size, dtype=dtype, pin_memory=pin_memory)
            self.gpu = torch.zeros_like(self.cpu, device=device)
        if with_numpy:
            self.np = self.cpu.numpy()

    def copy_to_gpu(self, n=None):
        if n is None:
            return self.gpu.copy_(self.cpu, non_blocking=True)
        return self.gpu[:n].copy_(self.cpu[:n], non_blocking=True)

    def copy_to_cpu(self, n=None):
        if n is None:
            return self.cpu.copy_(self.gpu, non_blocking=True)
        return self.cpu[:n].copy_(self.gpu[:n], non_blocking=True)


class BlockBufferTests(unittest.TestCase):
    def setUp(self):
        utils = ModuleType("vllm.v1.utils")
        utils.CpuGpuBuffer = OriginalBuffer
        with patch.dict(
            sys.modules,
            {
                "vllm.v1.utils": utils,
                "vllm_ascend.expert_offload.legacy_host_allocator": legacy,
            },
        ):
            self.module = load("test_block_buffer", "vllm_ascend/worker/legacy_cpu_gpu_buffer.py")
        self.library = Library()
        self.allocator = legacy.LegacyHostAllocator(torch, self.library)
        patcher = patch.object(self.module, "LegacyHostAllocator", return_value=self.allocator)
        self.factory = patcher.start()
        self.addCleanup(patcher.stop)

    def test_zero_initialization_mutable_inference_and_numpy_alias(self):
        with torch.inference_mode():
            buffer = self.module.LegacyCpuGpuBuffer(2, 3, dtype=torch.int32, device="cpu")
        self.assertFalse(torch.is_inference(buffer.cpu))
        self.assertFalse(torch.is_inference(buffer.gpu))
        self.assertEqual(buffer.cpu.tolist(), [[0, 0, 0], [0, 0, 0]])
        buffer.np[0, 1] = 19
        self.assertEqual(buffer.cpu[0, 1].item(), 19)
        self.assertIs(self.module.LegacyCpuGpuBuffer.copy_to_gpu, OriginalBuffer.copy_to_gpu)
        self.assertIs(self.module.LegacyCpuGpuBuffer.copy_to_cpu, OriginalBuffer.copy_to_cpu)
        buffer.copy_to_gpu(1)
        self.assertEqual(buffer.gpu[0, 1].item(), 19)
        buffer.gpu.fill_(29)
        buffer.copy_to_cpu(1)
        self.assertEqual(buffer.cpu.tolist(), [[29, 29, 29], [0, 0, 0]])
        view = buffer.np
        pointer = buffer.cpu.data_ptr()
        del buffer
        gc.collect()
        self.assertIn(pointer, self.library.live)
        self.assertEqual(view[0, 1], 29)
        del view
        gc.collect()
        self.assertEqual(self.library.freed, [pointer])

    def test_bfloat16_requires_no_numpy(self):
        with self.assertRaisesRegex(ValueError, "with_numpy=False"):
            self.module.LegacyCpuGpuBuffer(2, dtype=torch.bfloat16, device="cpu")
        self.factory.assert_not_called()
        buffer = self.module.LegacyCpuGpuBuffer(2, dtype=torch.bfloat16, device="cpu", with_numpy=False)
        self.assertFalse(hasattr(buffer, "np"))
        self.assertEqual(buffer.cpu.tolist(), [0, 0])

    def test_failure_propagates_without_pageable_fallback(self):
        self.library.fail = True
        with self.assertRaisesRegex(RuntimeError, "207001"):
            self.module.LegacyCpuGpuBuffer(2, dtype=torch.int32, device="cpu")
        self.assertTrue(self.allocator.closed)
        self.assertEqual(self.library.live, {})

    def test_disabled_pinning_preserves_original_constructor(self):
        buffer = self.module.LegacyCpuGpuBuffer(2, dtype=torch.int32, device="cpu", pin_memory=False)
        self.factory.assert_not_called()
        self.assertEqual(buffer.cpu.tolist(), [0, 0])

    def test_device_allocation_failure_releases_host_storage(self):
        with (
            patch.object(torch, "zeros_like", side_effect=RuntimeError("device allocation failed")),
            self.assertRaisesRegex(RuntimeError, "device allocation failed"),
        ):
            self.module.LegacyCpuGpuBuffer(2, dtype=torch.int32, device="cpu")
        gc.collect()
        self.assertTrue(self.allocator.closed)
        self.assertEqual(len(self.library.freed), 1)
        self.assertEqual(self.library.live, {})

    def test_block_table_selection_is_limited_to_explicit_legacy_offload(self):
        source = (ROOT / "vllm_ascend/worker/block_table.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BlockTable")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_make_buffer")
        standard, alternative, get_config = Mock(), Mock(), Mock()
        scope = dict(torch=torch, CpuGpuBuffer=standard, LegacyCpuGpuBuffer=alternative, get_ascend_config=get_config)
        exec(compile(ast.Module(body=[method], type_ignores=[]), "_make_buffer", "exec"), scope)
        for pin, device, enabled, allocator, expected in (
            (True, "npu", True, "acl_legacy", alternative),
            (True, "npu", True, "torch", standard),
            (True, "npu", False, "acl_legacy", standard),
            (False, "npu", True, "acl_legacy", standard),
            (True, "cpu", True, "acl_legacy", standard),
        ):
            standard.reset_mock()
            alternative.reset_mock()
            get_config.return_value = SimpleNamespace(
                expert_offload_config=SimpleNamespace(expert_offload=enabled, expert_host_allocator=allocator)
            )
            owner = SimpleNamespace(pin_memory=pin, device=SimpleNamespace(type=device))
            scope["_make_buffer"](owner, 2, 3, dtype=torch.int32)
            expected.assert_called_once_with(2, 3, dtype=torch.int32, device=owner.device, pin_memory=pin)
            (standard if expected is alternative else alternative).assert_not_called()
