# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import unittest
from pathlib import Path

script = Path(__file__).resolve().parents[3] / "script/probe_legacy_host_pool.py"
if not script.exists():
    script = Path(__file__).with_name("probe_legacy_host_pool.py")
spec = importlib.util.spec_from_file_location("legacy_probe", script)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class FakeFunction:
    def __init__(self, function):
        self.function = function

    def __call__(self, *args):
        return self.function(*args)


class PoolTests(unittest.TestCase):
    def test_geometry_and_order(self):
        plan = list(probe.allocation_plan())
        self.assertEqual(len(plan), 43 * 256 * 4)
        self.assertEqual(sum(row[3] for row in plan) / probe.GIB, 137.0625)
        self.assertEqual(plan[256][:3], (0, 1, 0))

    def test_guard_both_dimensions(self):
        probe.check_memory(200 * probe.GIB, 200 * probe.GIB, 137 * probe.GIB)
        for available, node in ((150, 200), (200, 140)):
            with self.assertRaisesRegex(RuntimeError, "PROTECTED_STOP"):
                probe.check_memory(available * probe.GIB, node * probe.GIB, 137 * probe.GIB)

    def test_allocation_failure_releases_successful_blocks(self):
        released = []
        calls = []

        def allocate(pointer, size):
            calls.append(size)
            if len(calls) == 2:
                return 207001
            pointer._obj.value = 1234
            return 0

        class Library:
            aclrtMallocHost = FakeFunction(allocate)
            aclrtFreeHost = FakeFunction(lambda p: released.append(p.value) or 0)

        pool = probe.LegacyPool(Library())
        self.assertEqual(pool.allocate(8), 1234)
        with self.assertRaisesRegex(RuntimeError, "207001"):
            pool.allocate(4)
        self.assertEqual(pool.total, 8)
        pool.close()
        pool.close()
        self.assertEqual(released, [1234])

    def test_incremental_guard_keeps_reserves_and_reports_values(self):
        probe.check_memory(40 * probe.GIB, 20 * probe.GIB, probe.GUARD_BATCH_EXPERTS * 8 * probe.MIB)
        with self.assertRaises(probe.ProtectedStop) as caught:
            probe.check_memory(32 * probe.GIB, 20 * probe.GIB, 256 * probe.MIB)
        self.assertEqual(caught.exception.details["host_required_gib"], 32.25)
        self.assertEqual(caught.exception.details["host_available_gib"], 32)
        self.assertEqual(caught.exception.details["node_required_gib"], 16.25)

    def test_summary_never_accepts_partial_and_does_not_duplicate_error(self):
        lines, code = probe.summary_lines(["PROTECTED_STOP {}", "RELEASE_PASS {}"], 2)
        self.assertEqual(code, 2)
        self.assertEqual(lines.count("PROTECTED_STOP {}"), 1)
        _, code = probe.summary_lines(["RELEASE_PASS {}"], 0)
        self.assertEqual(code, 1)
        lines, code = probe.summary_lines(["PROBE_FAILED {}", "traceback"], 1)
        self.assertEqual(lines.count("PROBE_FAILED {}"), 1)
        self.assertIn("traceback", lines)
        _, code = probe.summary_lines(["POOL_AND_H2D_PASS {}", "RELEASE_PASS {}"], 0)
        self.assertEqual(code, 0)

    def test_import_does_not_load_npu(self):
        self.assertNotIn("torch_npu", sys.modules)


if __name__ == "__main__":
    unittest.main()
