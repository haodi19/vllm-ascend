# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
analysis = importlib.import_module("analyze_native_pair_process")


def call(kind, call_id, start, duration, loaded, requested="1,2", extra="", layer=1):
    context = f"|kind={kind}|call={call_id}|layer={layer}"
    base = dict(ph="X", pid=1, tid=2 if kind == "prefetch" else 3)
    end = start + duration
    return [
        dict(base, name="moe_offload/host_callback" + context, ts=start, dur=duration),
        dict(base, name="moe_offload/synchronize" + context, ts=start + 1, dur=duration - 2),
        dict(
            base,
            name="moe_offload/expert_load_evidence"
            + context
            + f"|requested={requested}|loaded={loaded}|bytes={16 * len(loaded.split(',')) if loaded else 0}",
            ts=end - 1,
            dur=1,
        ),
    ] + ([dict(base, name="moe_offload/parallel_execution" + context + extra, ts=end - 1, dur=1)] if extra else [])


class PairProcessTests(unittest.TestCase):
    def test_replacement_uses_new_pairs_without_overwriting_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "token128/prefetch2"
            parallel = root / "token128/parallel2"
            replacement = root / "supplement/token128/prefetch2"
            for folder, duration in ((original, 1000), (parallel, 40), (replacement, 80)):
                trace = folder / "profile/native/ASCEND_PROFILER_OUTPUT/trace_view.json"
                trace.parent.mkdir(parents=True)
                trace.write_text(json.dumps(call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, duration, "2")))
                analysis.analyze_group(folder)
            saved = original / "native" / analysis.FILENAME
            previous = saved.read_bytes()
            report = analysis.render_suite(root, sources={(128, "prefetch2"): replacement})
            self.assertIn("PROFILE_REPLACEMENT token128/prefetch2", report)
            self.assertIn(str(replacement.resolve()), report)
            self.assertIn("-40.00%", report)
            self.assertEqual(saved.read_bytes(), previous)
            (replacement / "native" / analysis.FILENAME).unlink()
            report = analysis.render_suite(root, sources={(128, "prefetch2"): replacement})
            self.assertIn("PAIR_PROCESS_UNAVAILABLE token128/prefetch2", report)
            self.assertNotIn("prefetch2→parallel2", report)

    def test_parallel_span_is_union_not_sum_and_inflight_is_not_old_hit(self):
        data = call("prefetch", 1, 0, 100, "1") + call("reactive", 2, 40, 80, "2", extra="|reused_inflight=1")
        pair = analysis.analyze(data)["pairs"][0]
        self.assertEqual(pair["span_us"], 120)
        self.assertEqual(pair["overlap_us"], 60)
        self.assertEqual(pair["signed_gap_us"], -60)
        self.assertEqual((pair["old_hits"], pair["supplied"], pair["inflight_reused"]), (0, 1, 1))

    def test_serial_span_includes_gap_and_zero_load_pairs_are_kept(self):
        data = call("prefetch", 1, 0, 10, "") + call("reactive", 2, 50, 10, "")
        pair = analysis.analyze(data)["pairs"][0]
        self.assertEqual((pair["span_us"], pair["overlap_us"], pair["old_hits"]), (60, 0, 2))

    def test_decimal_precision_and_unpaired_first_layer(self):
        origin = Decimal("1795507048074376.043")
        data = call("reactive", 1, origin, Decimal(10), "2", layer=0)
        data += call("prefetch", 2, origin, Decimal("10.1"), "1")
        data += call("reactive", 3, origin + Decimal("10.2"), Decimal("20.1"), "2")
        result = analysis.analyze(data)
        self.assertAlmostEqual(result["pairs"][0]["span_us"], 30.3)
        self.assertEqual(result["excluded"], {"unpaired_demand": 1})

    def test_ambiguous_order_and_duplicate_loads_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            analysis.analyze(
                call("prefetch", 1, 0, 100, "1")
                + call("prefetch", 2, 20, 10, "1")
                + call("reactive", 3, 25, 10, "2")
                + call("reactive", 4, 40, 10, "2")
            )
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            analysis.analyze(call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, 10, "1"))

    def test_demand_worker_can_start_before_prefetch_worker(self):
        data = call("reactive", 1, 0, 100, "2", extra="|reused_inflight=1")
        data += call("prefetch", 2, 20, 50, "1")
        pair = analysis.analyze(data)["pairs"][0]
        self.assertEqual((pair["span_us"], pair["overlap_us"]), (100, 50))

    def test_strata_weight_excludes_unmatched_work_and_controls_distribution(self):
        pair = analysis.analyze(call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, 10, "2"))["pairs"][0]
        before = [dict(pair, span_us=100)] * 9 + [dict(pair, layer=2, span_us=1000)]
        after = [dict(pair, span_us=50)] + [dict(pair, layer=3, span_us=1)] * 9
        row = analysis.matched(before, after)
        self.assertEqual(row, dict(weight=1, before=100, after=50))

    def test_trace_analysis_is_cached_and_suite_report_contains_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, duration in (("prefetch2", 80), ("parallel2", 40)):
                folder = root / "token128" / name
                trace = folder / "profile/native/ASCEND_PROFILER_OUTPUT/trace_view.json"
                trace.parent.mkdir(parents=True)
                trace.write_text(
                    json.dumps(
                        dict(traceEvents=call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, duration, "2"))
                    ),
                    encoding="utf-8",
                )
                first = analysis.analyze_group(folder)
                self.assertEqual(first, analysis.analyze_group(folder))
            report = analysis.render_suite(root)
            self.assertIn("prefetch2→parallel2", report)
            self.assertIn("-40.00%", report)
            self.assertIn("SAME_DEMAND_SEQUENCE prefetch2/parallel2: True", report)


if __name__ == "__main__":
    unittest.main()
