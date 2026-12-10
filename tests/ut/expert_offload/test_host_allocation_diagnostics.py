# SPDX-License-Identifier: Apache-2.0
"""Run directly on CPU; never import Torch/NPU or allocate pinned memory."""

import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]


class HostAllocationDiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(empty=Mock(), Tensor=object)
        with patch.dict(sys.modules, {"torch": self.torch}):
            self.module = runpy.run_path(str(ROOT / "vllm_ascend/expert_offload/h2d_transfer.py"))
        self.cls = self.module["TorchCopyH2DTransport"]
        self.namespace = self.cls.allocate_host_tensor.__globals__
        self.dtype = SimpleNamespace(itemsize=4)

    def test_failure_keeps_original_exception_and_samples_before_unwind(self):
        transport = self.cls()
        first, second = object(), object()
        original = RuntimeError("aclrtMallocHostWithCfg error code 207001")
        self.torch.empty.side_effect = [first, second, original]
        snapshots = Mock(side_effect=[{"stage": "before"}, {"stage": "failure"}])
        output = io.StringIO()
        with (
            patch.dict(self.namespace, {"_safe_host_allocation_snapshot": snapshots}),
            contextlib.redirect_stdout(output),
        ):
            self.assertIs(transport.allocate_host_tensor((2, 3), self.dtype), first)
            self.assertIs(transport.allocate_host_tensor(5, self.dtype), second)
            with self.assertRaises(RuntimeError) as caught:
                transport.allocate_host_tensor((8,), self.dtype)
        self.assertIs(caught.exception, original)
        self.assertEqual(snapshots.call_count, 2)
        data = json.loads(output.getvalue().split(self.module["HOST_ALLOC_FAILURE_MARKER"])[1])
        self.assertEqual(data["successful_allocation_calls"], 2)
        self.assertEqual(data["cumulative_requested_bytes"], 44)
        self.assertEqual(data["requested_bytes"], 32)
        self.assertEqual(data["at_failure"], {"stage": "failure"})
        self.assertEqual(data["before_first_allocation"], {"stage": "before"})
        self.assertTrue(data["callers"])
        self.torch.empty.assert_called_with((8,), dtype=self.dtype, device="cpu", pin_memory=True)

    def test_success_and_non_memory_errors_do_not_emit_failure_records(self):
        transport = self.cls()
        expected = object()
        error = ValueError("invalid shape")
        self.torch.empty.side_effect = [expected, error]
        output = io.StringIO()
        with (
            patch.dict(self.namespace, {"_safe_host_allocation_snapshot": lambda: {}}),
            contextlib.redirect_stdout(output),
        ):
            self.assertIs(transport.allocate_host_tensor((2, 3), "mock dtype"), expected)
            with self.assertRaises(ValueError) as caught:
                transport.allocate_host_tensor(None, self.dtype)
        self.assertIs(caught.exception, error)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(transport._unknown_size_count, 1)

    def test_diagnostic_failure_does_not_mask_oom(self):
        original = RuntimeError("allocate_host_memory_slowpath")
        self.torch.empty.side_effect = original
        bad_snapshot = Mock(side_effect=OSError("proc unavailable"))
        with (
            patch.dict(self.namespace, {"_host_allocation_snapshot": bad_snapshot}),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(RuntimeError) as caught,
        ):
            self.cls().allocate_host_tensor((1,), self.dtype)
        self.assertIs(caught.exception, original)

    def test_snapshot_reads_node_pages_limits_and_current_cgroup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc, node, cg = root / "proc", root / "node", root / "cg"
            (proc / "self").mkdir(parents=True)
            (node / "node1").mkdir(parents=True)
            (cg / "job").mkdir(parents=True)
            files = {
                proc / "meminfo": "MemFree: 100 kB\nMemAvailable: 200 kB\n",
                node / "node1/meminfo": "Node 1 MemFree: 90 kB\nNode 1 FilePages: 70 kB\n",
                proc / "self/status": "Name:\tEngineCore\nNSpid:\t123 7\nMems_allowed_list:\t0-1\n",
                proc / "self/limits": "Max locked memory         8388608 8388608 bytes\n",
                proc / "buddyinfo": "Node 1, zone Normal 1 2 3\n",
                proc / "vmstat": "compact_fail 7\noom_kill 0\n",
                proc / "self/numa_maps": (
                    "100 bind:1 anon=3 N1=3 kernelpagesize_kB=4\n"
                    "200 bind:1 N1=2 kernelpagesize_kB=2048\n"
                ),
                proc / "self/cgroup": "0::/job\n",
                proc / "self/mountinfo": f"10 1 0:1 / {cg.as_posix()} rw - cgroup2 cgroup rw\n",
                cg / "memory.max": "max\n",
                cg / "job/memory.max": "4096\n",
                cg / "job/memory.events": "oom 1\noom_kill 0\n",
            }
            for path, value in files.items():
                path.write_text(value)
            with patch.object(self.namespace["os"], "sysconf", return_value=4096, create=True):
                result = self.module["_host_allocation_snapshot"](proc, node)
            self.assertEqual(result["nodes_kib"]["node1"]["MemFree"], 90)
            self.assertEqual(result["visible_mapping_node_kib"]["1"], 4108)
            self.assertEqual(result["visible_mapping_policies"], {"bind:1": 2})
            self.assertEqual(result["cgroup_memory"][str(cg / "job")]["memory.max"], "4096")
            self.assertEqual(result["cgroup_memory"][str(cg)]["memory.max"], "max")
            self.assertEqual(result["read_errors"], {})


if __name__ == "__main__":
    unittest.main()
