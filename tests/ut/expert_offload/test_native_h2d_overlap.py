# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[3] / "script"), *sys.path]):
    h2d = importlib.import_module("measure_native_h2d_overlap")


def lanes():
    result = [[], []]
    n = h2d.TASKS
    for i in range(h2d.ROUNDS):
        start = i * n * 5
        for lane in (0, 1):
            base = start + (i % 2 != lane) * n
            for j in range(n):
                result[lane].append((base + j, base + j + 1, None))
            base = start + 2 * n
            for j in range(n):
                result[lane].append((base + 2 * j, base + 2 * j + 2, None))
    return result


class TestNativeOverlapBandwidth(unittest.TestCase):
    def test_balanced_common_window_and_unpaired(self):
        rows = lanes()
        stats = h2d.sustained(rows)
        self.assertEqual(stats["coverage"], 1.0)
        self.assertEqual(stats["low"], stats["high"])
        self.assertEqual(stats["low"][0] * 2, stats["solo"][0])
        rows[0].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            h2d.sustained(rows)

    def test_no_concurrency(self):
        rows = lanes()
        n = h2d.TASKS
        rows[1][n : 2 * n] = [(a + 2 * n, b + 2 * n, s) for a, b, s in rows[1][n : 2 * n]]
        with self.assertRaisesRegex(ValueError, "no common"):
            h2d.sustained(rows)

    def test_partial_copy_is_never_proportioned(self):
        rows = [(i, i + 1, n) for i, n in enumerate(h2d.COMPONENT_BYTES)]
        start, end = Decimal("0.9"), Decimal("2.1")
        expected = (h2d.COMPONENT_BYTES[1], sum(h2d.COMPONENT_BYTES[:3]))
        self.assertEqual(h2d.window_bytes(rows, start, end), expected)
        peer = h2d.Activity([(start, end)])
        self.assertEqual(h2d.bounds(rows, peer)[-2:], expected)
        unknown = [(a, b, None) for a, b, _ in rows]
        self.assertEqual(h2d.bounds(unknown, peer)[-2:], (0, h2d.EXPERT_BYTES))
        self.assertEqual(h2d.bounds(rows, h2d.Activity([(4, 5)]))[2:4], (h2d.EXPERT_BYTES, 4))
        with self.assertRaises(ValueError):
            h2d.bounds(unknown[:-1], peer)

    def test_prior_model_trace(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "parallel2_fast"
            trace = folder / "profile" / "trace_view.json"
            trace.parent.mkdir(parents=True)
            records = [dict(ph="M", pid=9, tid=0, name="process_name", args={"name": "Ascend Hardware"})]
            for role, kind, tid, start in [("prefetch", "prefetch", 31, 1), ("demand", "reactive", 32, 3)]:
                records.append(dict(ph="M", pid=9, tid=tid, name="thread_name", args={"name": f"Stream {tid}"}))
                for name in (
                    f"host_callback|kind={kind}|call={tid}|layer=1",
                    f"loading_stream|schema=1|device=0|stream_id={tid}|role={role}",
                    f"expert_load_evidence|kind={kind}|loaded=1|bytes={h2d.EXPERT_BYTES}",
                ):
                    records.append(dict(ph="X", pid=7, tid=1, ts=0, dur=1, name="moe_offload/" + name))
                for i in range(h2d.PARTS):
                    records.append(dict(ph="X", pid=9, tid=tid, ts=start + i, dur=1, name="MEMCPY_ASYNC"))
            trace.write_text(json.dumps(records))
            trace.with_name("clock_alignment.json").write_text(
                json.dumps(
                    dict(
                        status="calibration_validated",
                        held_out_after={"outside_bracket_1us_tolerance": 0},
                        aligned_trace=str(trace),
                    )
                )
            )
            self.assertIn("33.33%", h2d.model_lines(folder)[0])
            trace.write_text(json.dumps(records[:-1]))
            with self.assertRaisesRegex(ValueError, "disagree"):
                h2d.model_lines(folder)
