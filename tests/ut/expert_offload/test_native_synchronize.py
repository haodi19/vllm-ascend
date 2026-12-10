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
from diagnose_native_synchronize import (  # noqa: E402
    Activity,
    analyze,
    completion_evidence,
    measure,
    pair_submission_order,
    render,
    validate_host,
)


class SynchronizeTest(unittest.TestCase):
    def test_scheduler_disabled_is_not_zero_and_overhead_is_separate(self):
        meta = dict(
            mode="stream_sync",
            wall_ns="900000",
            cpu_ns="100000",
            queries="0",
            voluntary_switches="1",
            involuntary_switches="2",
            runqueue_ns="-1",
            schedule_probe_ns="15000",
        )
        result = completion_evidence({"completion_evidence": {"meta": meta}})
        self.assertEqual(result["wall_us"], 900)
        self.assertEqual(
            result["schedule"], dict(voluntary_switches=1, involuntary_switches=2, runqueue_us=None, probe_us=15)
        )
        meta["runqueue_ns"] = "75000"
        self.assertEqual(completion_evidence({"completion_evidence": {"meta": meta}})["schedule"]["runqueue_us"], 75)
        meta["runqueue_ns"] = "-2"
        with self.assertRaises(ValueError):
            completion_evidence({"completion_evidence": {"meta": meta}})

    def test_completion_cpu_missing_is_not_zero(self):
        self.assertIsNone(completion_evidence({}))
        row = {"meta": dict(mode="stream_query", wall_ns="100000", cpu_ns="25000", queries="12")}
        self.assertEqual(
            completion_evidence({"completion_evidence": row}),
            dict(mode="stream_query", wall_us=100, cpu_us=25, queries=12),
        )
        row["meta"]["cpu_ns"] = "-1"
        self.assertIsNone(completion_evidence({"completion_evidence": row})["cpu_us"])
        row["meta"]["mode"] = "skip_wait"
        with self.assertRaises(ValueError):
            completion_evidence({"completion_evidence": row})

    def test_partition_and_union(self):
        own = Activity([(0, 20), (10, 30), (50, 60)])
        result = measure(
            (Decimal(0), Decimal(100)),
            own,
            Activity([(0, 20)]),
            Activity([(70, 110)]),
            Activity([(0, 100)]),
            Decimal(1),
        )
        self.assertEqual(result["sync_us"], 100)
        self.assertEqual(result["copy_busy_us"], 20)
        self.assertEqual(result["noncopy_busy_us"], 20)
        self.assertEqual(result["stream_idle_us"], 60)
        self.assertEqual(result["trailing_idle_us"], 40)
        self.assertEqual(result["other_loading_busy_us"], 30)
        self.assertEqual(result["device_wait_busy_us"], 100)

    def test_task_crossing_sync_end_has_no_idle_tail(self):
        result = measure(
            (Decimal(20), Decimal(40)),
            Activity([(10, 50)]),
            Activity([(10, 50)]),
            Activity([]),
            Activity([]),
            Decimal(1),
        )
        self.assertEqual(result["stream_idle_us"], 0)
        self.assertEqual(result["trailing_idle_us"], 0)

    def test_empty_stream_not_fabricated_dma_completion(self):
        result = measure((Decimal(10), Decimal(40)), Activity([]), Activity([]), Activity([]), Activity([]), Decimal(2))
        self.assertEqual(result["stream_idle_us"], 30)
        self.assertEqual(result["trailing_idle_us"], 30)
        self.assertNotIn("dma_completion", result)

    def test_epoch_precision(self):
        origin = Decimal("1795507048074376.043")
        own = Activity([(origin, origin + Decimal("0.1"))])
        self.assertEqual(own.duration(origin, origin + 1), Decimal("0.1"))

    def make_trace(self, root):
        trace = root / "trace_view.json"
        origin = Decimal("1795507048074376.043")

        def event(name, pid, tid, start, duration):
            return dict(ph="X", name=name, pid=pid, tid=tid, ts=str(origin + start), dur=str(duration))

        identity = "|call=1|kind=prefetch|layer=1"
        items = [
            dict(ph="M", name="process_name", pid=2, args={"name": "Ascend Hardware"}),
            dict(ph="M", name="thread_name", pid=2, tid=56, args={"name": "Stream 56"}),
            event("moe_offload/loading_stream|schema=1|stream_id=56|device=0", 1, 7, 0, 0),
            event("moe_offload/host_callback" + identity, 1, 7, 0, 100),
            event("moe_offload/load_submit" + identity, 1, 7, 0, 10),
            event("moe_offload/synchronize" + identity, 1, 7, 10, 80),
            event("moe_offload/expert_load_evidence" + identity + "|loaded=7|bytes=1024", 1, 7, 90, 0),
            event("aclrtSynchronizeStreamWithTimeout", 1, 7, 11, 78),
            event("MEMCPY_ASYNC", 2, 56, 12, 18),
            event("Transpose", 2, 56, 31, 9),
            event("host_sync_wait", 2, 27, 20, 80),
        ]
        trace.write_text(json.dumps(items), encoding="utf-8")
        trace.with_name("clock_alignment.json").write_text(
            json.dumps(
                dict(
                    status="calibration_validated",
                    aligned_trace=str(trace),
                    held_out_after={"outside_bracket_1us_tolerance": 0},
                    endpoint_mapping_envelope_width_us=["1", "2"],
                    outside_calibration_span=0,
                )
            ),
            encoding="utf-8",
        )
        return trace, items

    def test_end_to_end_and_missing_api(self):
        with tempfile.TemporaryDirectory() as directory:
            trace, items = self.make_trace(Path(directory))
            with contextlib.redirect_stdout(io.StringIO()):
                data = analyze(trace)
            row = data["rows"][0]
            self.assertEqual(row["sync_us"], 80)
            self.assertEqual(row["copy_busy_us"], 18)
            self.assertEqual(row["noncopy_busy_us"], 9)
            self.assertEqual(row["stream_idle_us"], 53)
            self.assertEqual(row["trailing_idle_us"], 50)
            self.assertEqual(row["api_coverage_us"], 78)
            self.assertEqual(row["loaded"], 1)
            self.assertIn("prefetch/1", "\n".join(render("test", data)))
            items = [e for e in items if e["name"] != "aclrtSynchronizeStreamWithTimeout"]
            trace.write_text(json.dumps(items), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(analyze(trace)["rows"][0]["api_coverage_us"])

    def test_exact_nesting_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            trace, items = self.make_trace(Path(directory))
            next(e for e in items if e["name"].startswith("moe_offload/synchronize"))["dur"] = "100"
            trace.write_text(json.dumps(items), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "nesting"):
                analyze(trace)

    def test_missing_evidence_is_not_zero_load(self):
        with self.assertRaisesRegex(ValueError, "no complete"):
            validate_host({("1", 1): {"host_callback": {}}})

    def test_pair_order_splits_sync_without_device_clock(self):
        def record(call, kind, host, submit, sync):
            return dict(
                pid="1",
                call=call,
                stages={
                    "host_callback": dict(span=host, meta=dict(kind=kind, layer="1")),
                    "load_submit": dict(span=submit),
                    "synchronize": dict(span=sync),
                    "expert_load_evidence": dict(meta=dict(loaded="7")),
                },
            )

        pf = record(1, "prefetch", (0, 110), (0, 10), (10, 100))
        demand = record(2, "reactive", (40, 140), (50, 70), (70, 130))
        pair = pair_submission_order([pf, demand])["rows"][0]
        self.assertEqual(pair["pf_sync_before_demand_submit_us"], 40)
        self.assertEqual(pair["pf_sync_after_demand_submit_us"], 50)
        self.assertTrue(pair["demand_submit_before_pf_sync_end"])
        self.assertFalse(pair["demand_submit_before_pf_submit_end"])
        demand["stages"]["load_submit"]["span"] = (120, 125)
        pair = pair_submission_order([pf, demand])["rows"][0]
        self.assertEqual(pair["pf_sync_before_demand_submit_us"], 90)
        self.assertEqual(pair["pf_sync_after_demand_submit_us"], 0)

    def test_parallel_stream_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            trace, items = self.make_trace(Path(directory))
            marker = next(e for e in items if e["name"].startswith("moe_offload/loading_stream"))
            marker["name"] += "|role=prefetch"
            items.append(dict(marker, name="moe_offload/loading_stream|schema=1|device=0|stream_id=53|role=demand"))
            items.append(dict(ph="M", name="thread_name", pid=2, tid=53, args={"name": "Stream 53"}))
            copy = next(e for e in items if e["name"] == "MEMCPY_ASYNC")
            items.append(dict(copy, tid=53))
            trace.write_text(json.dumps(items), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                data = analyze(trace)
            self.assertEqual(data["streams"], dict(prefetch="Stream 56", demand="Stream 53"))
            self.assertEqual(data["rows"][0]["other_loading_busy_us"], 18)


if __name__ == "__main__":
    unittest.main()
