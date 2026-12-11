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


def detailed_call(kind, call_id, start, duration, loaded, parallel=False):
    data = call(kind, call_id, start, duration, loaded)
    data[1].update(ts=start + 20, dur=duration - 30)
    suffix = data[0]["name"].split("|", 1)[1]
    for stage, offset, length, extra in (
        ("load_submit", 5, 10, ""),
        ("completion_evidence", duration - 8, 1, "|schedule_probe_ns=2000"),
    ):
        data.append(dict(data[0], name=f"moe_offload/{stage}|{suffix}{extra}", ts=start + offset, dur=length))
    if parallel:
        for event in data:
            event["name"] += "|parallel=1"
        if kind == "reactive":
            for stage, offset in (("prefetch_plan_wait", 1), ("prefetch_dependency_wait", duration - 5)):
                data.append(dict(data[0], name=f"moe_offload/{stage}|{suffix}|parallel=1", ts=start + offset, dur=2))
    return data


class PairProcessTests(unittest.TestCase):
    def test_activity_categories_use_relative_host_ranges(self):
        def pair(start):
            return analysis.analyze(
                detailed_call("prefetch", 1, 0, 100, "1", parallel=True)
                + detailed_call("reactive", 2, start, 200, "2", parallel=True)
            )["pairs"][0]

        for start, label in ((150, 0), (5, 1), (30, 2), (95, 4)):
            self.assertEqual(analysis.pair_activity(pair(start)), analysis.ACTIVITY_LABELS[label])
        p = pair(5)
        p["prefetch_cost"].update(before_sync=15)
        p["prefetch_sync_us"] = 60
        p["demand_cost"].update(before_submit=15, submit=5, before_sync=10)
        p["demand_sync_us"] = 160
        self.assertEqual(analysis.pair_activity(p), analysis.ACTIVITY_LABELS[3])

    def test_activity_keeps_original_weights_and_reconciles_total(self):
        serial = analysis.analyze(
            detailed_call("prefetch", 1, 0, 100, "1") + detailed_call("reactive", 2, 150, 200, "2")
        )["pairs"][0]
        overlap = analysis.analyze(
            detailed_call("prefetch", 1, 0, 100, "1", parallel=True)
            + detailed_call("reactive", 2, 30, 200, "2", parallel=True)
        )["pairs"][0]
        before = [serial] * 2 + [dict(serial, layer=9)]
        after = [serial] * 3 + [overlap, dict(overlap, layer=8)]
        rows = analysis.activity_costs(before, after)
        total = analysis.matched(before, after)
        self.assertEqual(sum(r["weight"] for r in rows.values()), total["weight"])
        self.assertEqual(rows[analysis.ACTIVITY_LABELS[0]]["weight"], 1.5)
        self.assertEqual(rows[analysis.ACTIVITY_LABELS[2]]["weight"], 0.5)
        delta = sum(r["after"]["span"] - r["before"]["span"] for r in rows.values()) / total["weight"]
        self.assertAlmostEqual(delta, total["after"] - total["before"])
        for row in rows.values():
            for side in ("before", "after"):
                self.assertAlmostEqual(
                    sum(row[side][k] for k in ("transfer", "outside", "gap", "overlap")), row[side]["span"]
                )

    def test_inconsistent_cached_costs_fail_activity_classification(self):
        p = analysis.analyze(detailed_call("prefetch", 1, 0, 100, "1") + detailed_call("reactive", 2, 150, 200, "2"))[
            "pairs"
        ][0]
        p["demand_cost"]["submit"] += 10
        with self.assertRaisesRegex(ValueError, "do not sum"):
            analysis.pair_activity(p)

    def test_host_cost_partition_is_exact_and_nested_hints_are_not_added(self):
        origin = Decimal("1795507048074376.043")
        pair = analysis.analyze(
            detailed_call("prefetch", 1, origin, 100, "1", parallel=True)
            + detailed_call("reactive", 2, origin + 50, 200, "2", parallel=True)
        )["pairs"][0]
        for kind in ("prefetch", "demand"):
            parts = pair[kind + "_cost"]
            self.assertEqual([parts[k] for k, _ in analysis.HOST_COST_PARTS], [5, 10, 5, 10])
            self.assertEqual(
                sum(parts[k] for k, _ in analysis.HOST_COST_PARTS), pair[kind + "_host_us"] - pair[kind + "_sync_us"]
            )
            self.assertEqual(parts["schedule_probe"], 2)
        self.assertEqual(pair["demand_cost"]["plan_range"], 2)
        self.assertEqual(pair["demand_cost"]["dependency_range"], 2)

    def test_host_cost_incomplete_or_wrong_order_does_not_drop_pair(self):
        data = detailed_call("prefetch", 1, 0, 100, "1") + detailed_call("reactive", 2, 150, 200, "2")
        for change in ("missing", "order", "thread"):
            edited = [dict(e) for e in data]
            submit = next(e for e in edited if e["name"].startswith("moe_offload/load_submit"))
            if change == "missing":
                edited.remove(submit)
            elif change == "order":
                submit["dur"] = 500
            else:
                submit["tid"] = 999
            result = analysis.analyze(edited)
            self.assertEqual(len(result["pairs"]), 1)
            self.assertIn("error", result["pairs"][0]["prefetch_cost"])
            report = "\n".join(analysis.render_host_cost(result["pairs"], result["pairs"], "test"))
            self.assertIn("HOST_COST_UNAVAILABLE prefetch", report)

    def test_host_cost_matching_and_missing_parallel_marker(self):
        a = analysis.analyze(detailed_call("prefetch", 1, 0, 100, "1") + detailed_call("reactive", 2, 150, 200, "2"))[
            "pairs"
        ][0]
        data = detailed_call("prefetch", 1, 0, 100, "1", parallel=True) + detailed_call(
            "reactive", 2, 50, 200, "2", parallel=True
        )
        data = [e for e in data if not e["name"].startswith("moe_offload/prefetch_plan_wait")]
        b = analysis.analyze(data)["pairs"][0]
        self.assertIsNone(b["demand_cost"]["plan_range"])
        report = "\n".join(analysis.render_host_cost([a] * 9, [b] + [dict(b, layer=5)] * 7, "test"))
        self.assertIn("权重n=1", report)
        self.assertIn("| 按需 | 非同步合计 | 30.000 | 30.000 | +0.000 |", report)
        self.assertIn("标记不完整", report)

    def test_span_components_handle_serial_overlap_and_containment(self):
        cases = (
            (call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 30, 20, "2"), 20, 0),
            (call("prefetch", 1, 0, 100, "1") + call("reactive", 2, 40, 80, "2"), 0, -60),
            (call("prefetch", 1, 20, 50, "1") + call("reactive", 2, 0, 100, "2"), 0, -50),
        )
        for events, gap, overlap in cases:
            pair = analysis.analyze(events)["pairs"][0]
            parts = analysis.span_components(pair)
            self.assertAlmostEqual(sum(parts.values()), pair["span_us"])
            self.assertEqual((parts["gap"], parts["overlap"]), (gap, overlap))

    def test_components_use_same_strata_and_weights_as_total(self):
        pair = analysis.analyze(call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, 10, "2"))["pairs"][0]
        a = dict(pair, span_us=100, prefetch_host_us=20, demand_host_us=50, prefetch_sync_us=10, demand_sync_us=40)
        b = dict(
            pair,
            span_us=60,
            prefetch_host_us=30,
            demand_host_us=40,
            overlap_us=10,
            prefetch_sync_us=20,
            demand_sync_us=20,
        )
        before = [a] * 9 + [dict(a, layer=2)]
        after = [b] + [dict(b, layer=3)] * 9
        report = "\n".join(analysis.render_decomposition(before, after, "prefetch2→parallel2"))
        self.assertIn("权重n=1", report)
        self.assertIn("| 总过程 | 100.000 | 60.000 | -40.000 |", report)
        self.assertIn("| 两段 Host 之间的正间隔 | 30.000 | 0.000 | -30.000 |", report)
        self.assertIn("| Host 重叠（负值计入） | 0.000 | -10.000 | -10.000 |", report)
        self.assertIn("| 按需 Host 非 synchronize | 10.000 | 20.000 | +10.000 |", report)

    def test_invalid_saved_decomposition_is_not_accepted(self):
        pair = analysis.analyze(call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, 10, "2"))["pairs"][0]
        for edits in ({"span_us": 0}, {"prefetch_sync_us": 100}, {"overlap_us": 20}, {"span_us": float("nan")}):
            with self.assertRaisesRegex(ValueError, "invalid saved"):
                analysis.span_components(dict(pair, **edits))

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

    def test_six_way_report_covers_each_cap_with_overlap_and_hit_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for serial, parallel in analysis.SERIAL_PARALLEL_COMPARISONS:
                for name, demand_start in ((serial, 120), (parallel, 80)):
                    folder = root / "token128" / name
                    trace = folder / "profile/native/ASCEND_PROFILER_OUTPUT/trace_view.json"
                    trace.parent.mkdir(parents=True)
                    records = detailed_call("prefetch", 1, 0, 100, "1", parallel=name == parallel)
                    records += detailed_call("reactive", 2, demand_start, 180, "2", parallel=name == parallel)
                    trace.write_text(json.dumps(dict(traceEvents=records)), encoding="utf-8")
                    analysis.analyze_group(folder)
            report = analysis.render_suite(root)
            for serial, parallel in analysis.SERIAL_PARALLEL_COMPARISONS:
                label = f"{serial}→{parallel}"
                self.assertIn(f"MATCHED_HOST_DECOMPOSITION {label}", report)
                self.assertIn(f"MATCHED_HOST_NON_SYNC {label}", report)
                self.assertIn(f"MATCHED_SUBMISSION_ACTIVITY {label}", report)
                self.assertIn(f"PARALLEL_EFFECT {serial}: host_overlap_pairs=0/1 (0.000%)", report)
                self.assertIn(f"PARALLEL_EFFECT {parallel}: host_overlap_pairs=1/1 (100.000%)", report)
            self.assertNotIn("UNAVAILABLE", report)
            self.assertEqual(report.count("demand_hits=1/2 (50.000%)"), 6)

    def test_cap3_fast_suite_contains_pair_and_host_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, duration in (("parallel3", 180), ("parallel3_fast", 140)):
                folder = root / "token128" / name
                trace = folder / "profile/native/ASCEND_PROFILER_OUTPUT/trace_view.json"
                trace.parent.mkdir(parents=True)
                records = detailed_call("prefetch", 1, 0, 100, "1", parallel=True)
                records += detailed_call("reactive", 2, 120, duration, "2", parallel=True)
                trace.write_text(json.dumps(dict(traceEvents=records)), encoding="utf-8")
                analysis.analyze_group(folder)
            report = analysis.render_suite(root)
            self.assertIn("-13.33%", report)
            self.assertIn("SAME_DEMAND_SEQUENCE parallel3/parallel3_fast: True", report)
            self.assertIn("MATCHED_HOST_DECOMPOSITION parallel3→parallel3_fast", report)
            self.assertIn("MATCHED_HOST_NON_SYNC parallel3→parallel3_fast", report)
            self.assertNotIn("HOST_DECOMPOSITION_UNAVAILABLE", report)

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
