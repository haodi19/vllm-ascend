# SPDX-License-Identifier: Apache-2.0
import copy
import importlib.util
import sys
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
SPEC = importlib.util.spec_from_file_location(
    "graph_completion_analysis", ROOT / "script/analyze_native_graph_completion.py"
)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


class GraphCompletionAnalysisTest(unittest.TestCase):
    def fixture(self):
        origin = Decimal("1795507048074000.043")

        def event(name, start, duration, pid="host", tid="worker"):
            return dict(
                ph="X", name=name, ts=origin + Decimal(str(start)), dur=Decimal(str(duration)), pid=pid, tid=tid
            )

        records = [
            dict(
                case="serial",
                steps=0,
                round=1,
                sample=0,
                elapsed_us=500,
                no_profile_elapsed_us=400,
                streams=dict(prefetch=56, reactive=56, compute=27),
                bytes_verified=True,
            )
        ]
        mapping = dict(
            device_pids=["device"], endpoint_mapping_envelope_width_us=["2", "3"], aligned_trace="aligned.json"
        )
        events = [
            dict(ph="M", name="thread_name", pid="device", tid="different-from-id", args={"name": "Stream 56"}),
            dict(ph="M", name="thread_name", pid="device", tid="compute", args={"name": "Stream 27"}),
            event("completion_probe/replay|case=serial|steps=0|round=1|sample=0", 0, 500),
        ]
        for kind, call, start, count in (("prefetch", 1, 10, 1), ("reactive", 2, 200, 6)):
            context = f"|kind={kind}|call={call}"
            for stage, relative, duration in (
                ("host_callback", 0, 150),
                ("load_submit", 1, 9),
                ("synchronize", 10, 120),
                ("completion_evidence", 131, 1),
                ("expert_load_evidence", 133, 1),
            ):
                extra = ""
                if stage == "completion_evidence":
                    extra = "|wall_ns=119000|cpu_ns=50000"
                if stage == "expert_load_evidence":
                    extra = f"|loaded={','.join(str(i) for i in range(count))}|bytes={count * ANALYSIS.EXPERT_BYTES}"
                events.append(event("moe_offload/" + stage + context + extra, start + relative, duration))
            for index in range(count * 4):
                events.append(event("MEMCPY_ASYNC", start + 12 + index * 3, 2, "device", "different-from-id"))
        return events, records, mapping

    def test_exact_epoch_pairing_runtime_stream_and_fixed_loads(self):
        trace, records, mapping = self.fixture()
        result = ANALYSIS.analyze_events(trace, records, mapping)
        self.assertEqual(len(result["rows"]), 2)
        pf, demand = result["rows"]
        self.assertEqual(pf["tail_us"], 107)
        self.assertEqual(pf["dma_batch_us"], 8)
        self.assertEqual(demand["dma_batch_us"], 48)
        self.assertEqual(pf["cpu_us"], 50)
        self.assertEqual(pf["sync_overlap_us"], 0)
        self.assertFalse(pf["demand_starts_during_pf_sync"])

    def test_missing_extra_or_wrong_load_evidence_rejected(self):
        trace, records, mapping = self.fixture()
        with self.assertRaisesRegex(ValueError, "Missing copies"):
            ANALYSIS.analyze_events(trace[:-1], records, mapping)
        with self.assertRaisesRegex(ValueError, "Unassigned"):
            ANALYSIS.analyze_events(trace + [copy.deepcopy(trace[-1])], records, mapping)
        bad = copy.deepcopy(trace)
        next(e for e in bad if e.get("name", "").startswith("moe_offload/expert_load_evidence"))["name"] += "|bytes=1"
        with self.assertRaisesRegex(ValueError, "Fixed load evidence"):
            ANALYSIS.analyze_events(bad, records, mapping)

    def test_ambiguous_track_is_not_guessed(self):
        trace, records, mapping = self.fixture()
        trace.append(dict(ph="M", name="thread_name", pid="device", tid="other", args={"name": "Stream 56"}))
        with self.assertRaisesRegex(ValueError, "expected one, got 2"):
            ANALYSIS.analyze_events(trace, records, mapping)

    def test_graph_internal_compute_stream_and_calibration_are_distinguished(self):
        trace, records, mapping = self.fixture()
        records[0]["steps"] = 2
        for event in trace:
            event["name"] = event["name"].replace("steps=0", "steps=2")
        origin = Decimal("1795507048074000.043")
        mapping["calibration_stream"] = ["device", "calibration", "aclnnAdds_Add"]
        for tid, start in (("graph-internal", 100), ("graph-internal", 104), ("calibration", 600)):
            trace.append(dict(ph="X", pid="device", tid=tid, name="aclnnAdds_Add", ts=origin + start, dur=Decimal(2)))
        result = ANALYSIS.analyze_events(trace, records, mapping)
        self.assertEqual(result["rows"][0]["compute_span_us"], 6)
        with self.assertRaisesRegex(ValueError, "Add count mismatch"):
            ANALYSIS.analyze_events(trace + [copy.deepcopy(trace[-2])], records, mapping)

    def test_negative_tail_preserved_and_flagged(self):
        sync = dict(ts=Decimal("1795507048074000.043"), dur=Decimal(10))
        submit = dict(ts=sync["ts"] - 5, dur=Decimal(5))
        evidence = dict(name="evidence|cpu_ns=1000|wall_ns=9000")
        row = ANALYSIS.completion_row(sync, submit, evidence, [dict(ts=sync["ts"], dur=Decimal(20))], Decimal(2))
        self.assertEqual(row["tail_us"], -10)
        self.assertTrue(row["device_after_sync"])

    def test_parallel_tracks_and_actual_sync_overlap(self):
        trace, records, mapping = self.fixture()
        records[0]["case"] = "parallel"
        records[0]["streams"]["reactive"] = 57
        trace.append(dict(ph="M", name="thread_name", pid="device", tid="demand", args={"name": "Stream 57"}))
        origin = Decimal("1795507048074000.043")
        for event in trace:
            if event.get("ph") != "X":
                continue
            event["name"] = event["name"].replace("case=serial", "case=parallel")
            if "kind=reactive" in event["name"]:
                event["ts"] -= 170
                event["tid"] = "demand-worker"
            if event["name"] == "MEMCPY_ASYNC" and event["ts"] > origin + 200:
                event["tid"] = "demand"
                event["ts"] -= 170
        result = ANALYSIS.analyze_events(trace, records, mapping)
        pf = result["rows"][0]
        self.assertTrue(pf["demand_starts_during_pf_sync"])
        self.assertEqual(pf["sync_overlap_us"], 100)
        self.assertEqual(pf["demand_submit_relative_us"], 20)

    def test_render_keeps_measurement_separate_from_cause(self):
        trace, records, mapping = self.fixture()
        result = ANALYSIS.analyze_events(trace, records, mapping)
        result["rows"].extend([dict(row, round=2) for row in result["rows"]])
        text = ANALYSIS.render(result)
        self.assertIn("MEASUREMENT_COMPLETE", text)
        self.assertIn("| serial | 0 | prefetch | 2 |", text)
        result["order_violations"] = 1
        text = ANALYSIS.render(result)
        self.assertIn("CROSS_CLOCK_UNRESOLVED", text)
        self.assertNotIn("MEASUREMENT_COMPLETE", text)

    def test_overlap_coverage_merges_intervals(self):
        self.assertEqual(
            ANALYSIS.interval_coverage([(Decimal(0), Decimal(8)), (Decimal(4), Decimal(15))], Decimal(2), Decimal(10)),
            8,
        )


if __name__ == "__main__":
    unittest.main()
