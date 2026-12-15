# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[3] / "script"), *sys.path]):
    probe = importlib.import_module("probe_native_h2d")


class H2DProbeTests(unittest.TestCase):
    def test_buffers_cover_disjoint_experts_and_components(self):
        native = Mock()
        native.NativeTransfers.side_effect = lambda *args: args
        source = [[i * 4 + j for j in range(4)] for i in range(8)]
        for _, counts, _, bulk, _ in probe.CASES:
            lanes = probe.build_lanes(native, [11, 22], 10 if bulk else source, 100, counts, bulk)
            offset = 0
            for src, dst, sizes, _, _, _ in lanes:
                for row, dest in zip(src, dst):
                    if bulk:
                        self.assertEqual(row, [10 + offset])
                    else:
                        self.assertEqual(row, source[offset // probe.EXPERT_BYTES])
                    for address, size in zip(dest, sizes):
                        self.assertEqual(address, 100 + offset)
                        offset += size
            self.assertEqual(offset, sum(counts) * probe.EXPERT_BYTES)

    def test_event_order_and_both_streams_drained(self):
        calls = Mock()
        for name in (
            "aclrtRecordEvent",
            "aclrtStreamWaitEvent",
            "aclrtResetEvent",
            "aclrtSynchronizeStreamWithTimeout",
        ):
            getattr(calls, name).return_value = 0
        with patch.object(probe.time, "perf_counter_ns", side_effect=[100, 2100]):
            elapsed = probe.run_once(calls, [11, 22], [calls.a, calls.b], 1, 42)
        self.assertEqual(elapsed, 2000)
        self.assertEqual(
            [c[0] for c in calls.mock_calls],
            [
                "a.enqueue_all",
                "aclrtRecordEvent",
                "aclrtStreamWaitEvent",
                "aclrtResetEvent",
                "b.enqueue_all",
                "aclrtSynchronizeStreamWithTimeout",
                "aclrtSynchronizeStreamWithTimeout",
            ],
        )
        calls.aclrtStreamWaitEvent.assert_called_once_with(22, 42)
        calls.aclrtResetEvent.assert_called_once_with(42, 22)
        calls.aclrtRecordEvent.return_value = 1
        with self.assertRaises(RuntimeError):
            probe.run_once(calls, [11, 22], [calls.a, calls.b], 1, 42)

    def test_rate_counts_total_bytes_once(self):
        rows = [
            dict(case=name, ns=[sum(counts) * probe.EXPERT_BYTES * repeat // 48] * probe.SAMPLES)
            for name, counts, repeat, _, _ in probe.CASES
            for _ in range(2)
        ]
        self.assertEqual(probe.summarize(rows).count("| 48.000 |"), len(probe.CASES))
        with self.assertRaises(ValueError):
            probe.summarize(rows[:-1])
        rows[0]["ns"][0] = 0
        with self.assertRaises(ValueError):
            probe.summarize(rows)
