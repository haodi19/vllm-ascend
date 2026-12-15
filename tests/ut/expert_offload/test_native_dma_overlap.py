# SPDX-License-Identifier: Apache-2.0
import importlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
dma = importlib.import_module("analyze_native_dma_overlap")
suite = importlib.import_module("run_native_overlap_suite")


def capture(folder, parallel, *, broken_clock=False, demand_copy=True, digest="abc", ordered=False, single=False):
    native = folder / "native"
    native.mkdir(parents=True)
    trace = folder / "profile/native/trace_view.json"
    trace.parent.mkdir(parents=True)
    records = []
    origin = Decimal("1795507048074376.043")

    def event(name, ts, end, *, pid=5, tid=1):
        records.append(dict(name=name, ph="X", ts=str(origin + ts), dur=end - ts, pid=pid, tid=tid))

    def metadata(name, value, tid=0):
        records.append(dict(name=name, ph="M", pid=9, tid=tid, args=dict(name=value)))

    metadata("process_name", "Ascend Hardware")
    metadata("thread_name", "Stream 34", 17)
    if parallel:
        metadata("thread_name", "Stream 42", 19)
    marker = "moe_offload/loading_stream|schema=1|device=0|stream_id="
    event(marker + "34" + ("|role=prefetch" if parallel else ""), 0, 1)
    if parallel:
        event(marker + "42|role=demand", 0, 1)
    shift = 10 if parallel else 28
    for call, kind, start, requested in [(1, "prefetch", 1, "1,3"), (2, "reactive", shift, "1,2,3")]:
        rows = 1 if single and kind == "prefetch" else 3
        label = f"|layer=1|kind={kind}|call={call}|parallel={int(parallel)}|rows={rows}"
        event("moe_offload/host_callback" + label, start, start + 25, tid=call)
        event("moe_offload/load_submit" + label, start + 1, start + 4, tid=call)
        event("moe_offload/synchronize" + label, start + 5, start + 23, tid=call)
        load = label + f"|requested={requested}|loaded={call}|bytes=100"
        event("moe_offload/expert_load_evidence" + load, start + 24, start + 25, tid=call)
        if parallel and call == 2:
            label += "|event_wait=1" if ordered else ""
            event("moe_offload/parallel_execution" + label + "|completed_fastpath=0", start + 24, start + 25, tid=call)
    event("MEMCPY_ASYNC", 3, 19, pid=9, tid=17)
    event("TRANSPOSE", 19, 21, pid=9, tid=17)
    if demand_copy:
        event("MEMCPY_ASYNC", (21 if ordered else shift + 3), shift + 22, pid=9, tid=19 if parallel else 17)
    trace.write_text(json.dumps(records), encoding="utf-8")
    align = dict(
        aligned_trace=str(trace.resolve()),
        status="calibration_validated",
        calibration_layout="model_request_brackets",
        held_out_after=dict(outside_bracket_1us_tolerance=int(broken_clock)),
        trace_origin_us=str(origin),
        host_span_us=["0", "60"],
        endpoint_mapping_envelope_width_us=["1", "2"],
        device_pids=["9"],
    )
    trace.with_name("clock_alignment.json").write_text(json.dumps(align), encoding="utf-8")
    for name, obj in (
        ("profile_counters.json", dict(count=2, errors=0, dropped=0, mstx_errors=0)),
        ("profile_samples.json", [dict(digest=digest, usage=dict(completion_tokens=128))]),
    ):
        (native / name).write_text(json.dumps(obj), encoding="utf-8")


class TestNativeDmaOverlap(unittest.TestCase):
    def test_fast_event_single_row(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            names = ["parallel2_fast", "parallel2_fast_event"]
            capture(run / "token128" / names[0], True, single=True)
            capture(run / "token128" / names[1], True, single=True, ordered=True)
            self.assertTrue(suite.append_event_diagnosis(run, names))
            result = json.loads((run / "dma_fast_event.json").read_text(encoding="utf-8"))
            self.assertEqual(result["2"][names[0]]["all_pairs"]["0"]["h2d_busy_us"], 29)
            self.assertEqual(result["2"]["matched"]["serial"]["0"]["copy_overlap"], 6)
            self.assertEqual(result["2"]["matched"]["parallel"]["0"]["copy_overlap"], 0)
            with self.assertRaisesRegex(ValueError, "prediction row"):
                dma.analyze_case(run / "token128" / names[0], True, 2, "multi")
            with self.assertRaisesRegex(ValueError, "unexpected device"):
                dma.analyze_case(run / "token128" / names[1], True, 2, "fast")

    def test_event_comparison_requires_wait_marker(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            capture(run / "token128/parallel3_multi", True)
            capture(run / "token128/parallel3_event", True, ordered=True)
            self.assertTrue(suite.append_event_diagnosis(run, ["parallel3_multi"]))
            self.assertFalse((run / "summary.txt").exists())
            self.assertTrue(suite.append_event_diagnosis(run, ["parallel3_multi", "parallel3_event"]))
            self.assertIn("parallel3_multi → parallel3_event", (run / "summary.txt").read_text(encoding="utf-8"))
            result = json.loads((run / "dma_event.json").read_text(encoding="utf-8"))
            self.assertEqual(result["3"]["matched"]["parallel"]["0"]["copy_overlap"], 0)
            with self.assertRaisesRegex(ValueError, "设备等待"):
                dma.analyze_case(run / "token128/parallel3_multi", True, 3, "event")

    def test_cli_and_invalid_alignment(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            for cap in (2, 3):
                capture(run / f"token128/prefetch{cap}_multi", False, broken_clock=cap == 2)
                capture(run / f"token128/parallel{cap}_multi", True)
            self.assertEqual(dma.main(["--run-dir", tmp]), 1)
            result = json.loads((run / "dma_overlap.json").read_text(encoding="utf-8"))
            self.assertIn("validated", result["2"]["error"])
            self.assertNotIn("matched", result["2"])
            self.assertEqual(result["3"]["parallel3_multi"]["prediction"]["correct"], 2)
            matched = result["3"]["matched"]
            self.assertEqual(matched["serial"]["0"]["copy_overlap"], 0)
            p = matched["parallel"]["0"]
            self.assertEqual(p["copy_overlap"], 6)
            self.assertEqual(p["h2d_bytes"], 200)
            self.assertEqual(p["h2d_busy_us"], 29)
            self.assertEqual(p["transfer_wall_us"], 31)
            self.assertEqual(p["missing_copy"], 0)
            self.assertEqual(p["copy_union"], 16 + 19 - 6)
            self.assertEqual(p["noncopy_span"], 34 - (16 + 19 - 6))
            self.assertEqual(p["demand_idle_during_prefetch_copy"], 0)
            self.assertEqual(p["prefetch_sync_copy"], 13)
            self.assertEqual(p["prefetch_sync_other"], 2)
            self.assertEqual(p["prefetch_sync_idle"], 3)
            self.assertEqual(p["prefetch_sync_tail"], 3)
            self.assertEqual(p["prefetch_transfer_copy"], 16)
            self.assertEqual(matched["delta"]["span"][0], -18)
            self.assertEqual(matched["delta"]["prefetch_sync_tail"], [0, -6, 6])

    def test_mismatched_output_and_missing_copy_rejected(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            capture(run / "token128/prefetch2_multi", False, demand_copy=False)
            capture(run / "token128/prefetch3_multi", False)
            capture(run / "token128/parallel3_multi", True, digest="xyz")
            self.assertEqual(dma.main(["--run-dir", tmp]), 1)
            result = json.loads((run / "dma_overlap.json").read_text(encoding="utf-8"))
            self.assertIn("missing device MEMCPY", result["2"]["error"])
            self.assertIn("output or usage mismatch", result["3"]["error"])

    def test_no_event_is_not_an_observed_tail(self):
        blank = dma.Activity([])
        self.assertEqual(
            dma.partition(blank, blank, 1, 13),
            dict(total=12, copy=0, other=0, idle=12, tail=0, empty=12),
        )
        copy = dma.Activity([(1, 4), (2, 5), (7, 9)])
        other = dma.Activity([(1, 5), (7, 9), (7, 10)])
        self.assertEqual(
            dma.partition(other, copy, 1, 13),
            dict(total=12, copy=6, other=1, idle=5, tail=3, empty=0),
        )

    def test_candidate_consistency(self):
        pair = dict(layer=2, requested=[2, 3], prefetch_call=5, prefetch_loaded=[3], supplied=1)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            dma.prediction_stats([pair], {5: (2, {2, 4})})

    def test_idle_during_peer_copy_excludes_demand_activity(self):
        tracks = {
            "prefetch": (dma.Activity([(1, 19)]), dma.Activity([(1, 19)])),
            "demand": (dma.Activity([(11, 12), (15, 24)]), dma.Activity([(15, 24)])),
        }
        pair = dict(prefetch_loaded=[1], demand_loaded=[2], span_us=26)
        spans = dict(prefetch=(0, 2, 20), demand=(6, 10, 25))
        result = dma.occupancy(pair, spans, tracks, dma.ZERO, True)
        self.assertEqual(result["demand_idle_during_prefetch_copy"], 4)
        self.assertEqual(result["copy_overlap"], 4)
        self.assertEqual(result["copy_union"], 23)

    def test_staged_rejects_early_copy(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            run = Path(tmp)
            for mode in ("multi", "staged"):
                capture(run / f"token128/parallel3_{mode}", True)
            self.assertEqual(dma.main(["--run-dir", tmp, "--staged", "--caps", "3"]), 1)
            result = json.loads((run / "dma_staged.json").read_text(encoding="utf-8"))
            self.assertIn("early", result["3"]["error"])


if __name__ == "__main__":
    unittest.main()
