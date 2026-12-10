# SPDX-License-Identifier: Apache-2.0
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("probe_completion", ROOT / "script/probe_native_completion.py")
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class CompletionProbeTest(unittest.TestCase):
    def test_byte_sizes_and_partial_results(self):
        self.assertEqual(PROBE.EXPERT_BYTES, (8 << 20) + (4 << 20) + (512 << 10) + (256 << 10))
        text = PROBE.render([])
        self.assertNotIn("| single_sync |", text)
        self.assertNotIn("PROBE_PASS", text)

    def test_cpu_elapsed_and_two_thread_overlap_use_host_clock(self):
        values = (PROBE.Sample * 2)()
        values[0] = PROBE.Sample(1000, 2000, 12000, 3000, 0)
        values[1] = PROBE.Sample(6000, 7000, 22000, 4000, 0)
        rows = PROBE.sample_rows(values, 2, 1)
        self.assertEqual(rows[0]["sync_us"], 10)
        self.assertEqual(rows[0]["cpu_us"], 3)
        text = PROBE.render([dict(case="dual_sync", round=1, rows=rows, workers=2)])
        self.assertIn("B相对A提交起点均值=5.000us", text)
        self.assertIn("B提交时A仍在同步=1/1", text)
        self.assertNotIn("| single_query |", text)

    def test_invalid_sample_order_rejected(self):
        values = (PROBE.Sample * 1)(PROBE.Sample(3000, 2000, 12000, 3000, 0))
        with self.assertRaises(ValueError):
            PROBE.sample_rows(values, 1, 1)


if __name__ == "__main__":
    unittest.main()
