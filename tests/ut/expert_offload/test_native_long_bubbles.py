# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
from diagnose_native_long_bubbles import coverage, diagnose, interval, measure_gap, merge, read_exact  # noqa: E402


class LongBubbleTest(unittest.TestCase):
    def test_decimal_epoch_precision(self):
        start, end = interval(dict(ts="1795507048074376.043", dur="523.856"))
        self.assertEqual(end - start, Decimal("523.856"))
        self.assertEqual(str(end), "1795507048074899.899")

    def test_union_does_not_count_nested_tasks_as_gaps(self):
        self.assertEqual(merge([(0, 10), (5, 8), (10, 12), (15, 17)]), [(0, 12), (15, 17)])
        self.assertEqual(coverage([(0, 10), (5, 12)], 6, 15), 6)

    def test_sync_coverage_is_clipped_and_missing_is_not_fabricated(self):
        records = [dict(stage="host_callback", start=0, end=20), dict(stage="synchronize", start=5, end=15)]
        result = measure_gap(10, 30, records)
        self.assertEqual(result["sync_overlap_us"], 5)
        self.assertEqual(result["outside_host_us"], 10)
        self.assertEqual(result["submit_overlap_us"], 0)

    def test_end_to_end_runtime_stream_with_transpose(self):
        def task(name, pid, tid, ts, dur):
            return dict(name=name, ph="X", pid=pid, tid=tid, ts=ts, dur=dur)

        identity = "|call=1|layer=0|kind=reactive"
        trace_events = [
            dict(ph="M", name="process_name", pid=2, args={"name": "Ascend Hardware"}),
            dict(ph="M", name="thread_name", pid=2, tid=54, args={"name": "Stream 54"}),
            dict(ph="M", name="thread_name", pid=2, tid=56, args={"name": "Stream 56"}),
            task("moe_offload/loading_stream|schema=1|device=0|stream_id=54", 1, 7, 0, 1),
            task("moe_offload/host_callback" + identity, 1, 7, 0, 5000),
            task("moe_offload/load_submit" + identity, 1, 7, 10, 90),
            task("moe_offload/synchronize" + identity, 1, 7, 100, 3900),
            task("moe_offload/expert_load_evidence" + identity + "|loaded=2,3", 1, 7, 4100, 1),
            task("MEMCPY_ASYNC", 2, 54, 100, 400),
            task("Transpose", 2, 54, 400, 600),
            task("MEMCPY_ASYNC", 2, 54, 3500, 100),
            task("MEMCPY_ASYNC", 2, 56, 0, 5000),
        ]
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace_view.json"
            trace.write_text(json.dumps({"traceEvents": trace_events}))
            trace.with_name("clock_alignment.json").write_text(json.dumps({"status": "calibration_validated"}))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                diagnose(trace)
            rows = output.getvalue().splitlines()
            gap = json.loads(next(r.removeprefix("GAP ") for r in rows if r.startswith("GAP ")))
            self.assertEqual(gap["gap_us"], "2500")
            self.assertEqual(gap["sync_overlap_us"], "2500")
            host = json.loads(next(r.removeprefix("HOST_NEAR_GAP ") for r in rows if r.startswith("HOST_NEAR_GAP ")))
            self.assertEqual(host["loaded_experts"], 2)
            trace_events.append(task("moe_offload/synchronize|call=999|layer=0", 1, 7, 100, 200))
            trace.write_text(json.dumps(trace_events))
            with self.assertRaisesRegex(ValueError, "identity/nesting"):
                read_exact(trace, ("2", "54"), "1")


if __name__ == "__main__":
    unittest.main()
