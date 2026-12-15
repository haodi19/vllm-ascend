# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
gain = importlib.import_module("analyze_native_parallel_gain")


def pair(start=12, *, demand=15, layer=1, **changes):
    result = dict(
        pid="10",
        layer=layer,
        requested=[1, 2],
        prefetch_evicted=[2],
        prefetch_loaded=[1],
        demand_loaded=[2],
        old_hits=0,
        supplied=1,
        inflight_reused=0,
        prefetch_bytes=gain.MIB,
        demand_bytes=gain.MIB,
        prefetch_rows=1,
        demand_rows=3,
        signed_gap_us=start - 10,
        span_us=max(10, start + demand) - min(0, start),
        overlap_us=max(0, min(10, start + demand) - max(start, 0)),
        prefetch_host_us=10,
        demand_host_us=demand,
        prefetch_cost={"before_submit": 1, "after_sync": 1},
        demand_cost={"before_submit": 2, "submit": 2, "before_sync": 1, "after_sync": 1},
        demand_sync_us=demand - 6,
        completed_fastpath=None,
    )
    return dict(result, **changes)


def save_case(folder, p, *, count=2, digest="abc"):
    native = folder / "native"
    native.mkdir(parents=True)
    trace = folder / "profile/native/trace_view.json"
    trace.parent.mkdir(parents=True)
    trace.write_text("[]", encoding="utf-8")
    stamp = dict(path=str(trace.resolve()), size=trace.stat().st_size, mtime_ns=trace.stat().st_mtime_ns)
    for name, obj in (
        (gain.FILENAME, dict(source=stamp, schema=gain.SCHEMA, pairs=[p], excluded={})),
        ("profile_counters.json", dict(count=count, errors=0, dropped=0, mstx_errors=0)),
        ("profile_samples.json", [dict(digest=digest, usage=dict(completion_tokens=128))]),
    ):
        (native / name).write_text(json.dumps(obj), encoding="utf-8")
    return trace


class TestParallelGain(unittest.TestCase):
    def test_vote_check(self):
        keep = pair(prefetch_rows=3, third=2, votes=2, prefetch_loaded=[1, 2, 3])
        skip = pair(prefetch_rows=3, third=5, votes=1, prefetch_loaded=[1, 3])
        self.assertIn("未使用 1 次", gain.vote_report([keep, skip]))
        with self.assertRaises(ValueError):
            gain.vote_report([dict(skip, votes=3)])

    def test_new_multi_modes_compare_one_change_and_validate_submission(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ("multi", "staged", "router", "router_staged"):
                start = 5 if mode in ("multi", "router_staged") else 9
                p = pair(start, prefetch_rows=3, completed_fastpath="0")
                if mode == "staged":
                    p["demand_cost"]["copy_gate"] = 1.25
                save_case(root / f"token128/parallel2_{mode}", p)
            report = gain.render_suite(root)
            self.assertIn("COPY_GATE parallel2_staged 等待预取 1/1", report)
            self.assertIn("UNAVAILABLE parallel2_router_staged", report)
            self.assertIn("parallel2_multi→parallel2_router", report)
            self.assertIn("parallel2_multi→parallel2_staged", report)
            self.assertNotIn("ROWS_CHECK", report)

    def test_transfer_overlap_excludes_planning_commit_and_unloaded(self):
        self.assertEqual(gain.transfer_overlap(pair(5)), 2)
        self.assertEqual(gain.transfer_overlap(pair(8)), 0)
        self.assertEqual(gain.transfer_overlap(pair(3, demand=6)), 3)
        self.assertEqual(gain.transfer_overlap(pair(0, prefetch_loaded=[])), 0)
        self.assertIsNone(gain.transfer_overlap(pair(4, demand_cost={"error": "missing"})))

    def test_relative_origin_and_tail(self):
        for start in (-7, -2, 0, 1, 5, 12):
            p = pair(start, demand=8)
            metrics = gain.timeline(p)
            self.assertEqual(sum(metrics[k] for k in gain.PARTS), p["span_us"])
            self.assertEqual(metrics["start"], max(start, 0))
            self.assertEqual(metrics["submission"], max(start, 0) + 2)
        with self.assertRaisesRegex(ValueError, "分项"):
            gain.timeline(pair(span_us=1))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            gain.timeline(pair(demand_cost={"error": "unavailable"}))

    def test_host_overlap_does_not_imply_submission(self):
        self.assertTrue(gain.early_submission(pair(6)))
        self.assertFalse(gain.early_submission(pair(7)))
        self.assertFalse(gain.early_submission(pair(6, demand_loaded=[])))
        self.assertFalse(gain.early_submission(pair(6, prefetch_loaded=[])))
        self.assertIsNone(gain.early_submission(pair(6, prefetch_cost={"error": "lost"})))

    def test_matched_weight_and_timing_decomposition(self):
        a = [pair(12), pair(14), pair(layer=2), pair(layer=3)]
        b = [pair(8, demand=16), pair(layer=2), pair(layer=2)]
        n, old, new, d = gain.work_comparison(a, b)
        self.assertEqual(n, 2)
        self.assertEqual(old["span"], 27.5)
        self.assertEqual(new["span"], 25.5)
        self.assertEqual(d["start"], -2.5)
        self.assertEqual(d["sync"], 0.5)
        self.assertEqual(d["span"], sum(d[k] for k in gain.PARTS))
        with self.assertRaisesRegex(ValueError, "工作量"):
            gain.work_comparison(a, [pair(layer=4)])

    def test_route_matching_keeps_cache_changes_and_does_not_shift(self):
        a = [pair(), pair(), pair(layer=2)]
        b = [
            pair(requested=[2, 3]),
            pair(
                prefetch_loaded=[1, 2, 4],
                supplied=2,
                prefetch_evicted=[],
                demand_loaded=[],
                prefetch_bytes=3 * gain.MIB,
                demand_bytes=0,
                prefetch_rows=3,
            ),
            pair(layer=2, demand_rows=1),
        ]
        n, _, _, d = gain.route_comparison(a, b)
        self.assertEqual(n, 1)
        self.assertEqual(d["hit_pct"], 50)
        self.assertEqual(d["demand"], -1)
        self.assertEqual(d["reloaded"], -1)
        self.assertEqual(d["unused"], 1)
        self.assertEqual(d["mib"], 1)
        self.assertIsNone(gain.expert_metrics([pair(prefetch_evicted=None)])["reloaded"])
        with self.assertRaisesRegex(ValueError, "无同层"):
            gain.route_comparison([pair(requested=[3]), pair()], [pair(), pair(requested=[3])])

    def test_subset_contrasts(self):
        names = {f"parallel2_{m}" for m in ("fast", "lean", "both", "multi")}
        work, routes = gain.contrasts(names)
        self.assertCountEqual(work, [("parallel2_fast", "parallel2_lean"), ("parallel2_multi", "parallel2_both")])
        self.assertCountEqual(
            routes,
            [
                ("parallel2_fast", "parallel2_multi"),
                ("parallel2_lean", "parallel2_both"),
                ("parallel2_fast", "parallel2_both"),
            ],
        )
        self.assertEqual(gain.contrasts({"baseline", "prefetch3"}), [[], [("baseline", "prefetch3")]])

    def test_serial_multi_is_compared_at_fixed_cap_and_prediction_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_case(root / "token128/prefetch2", pair())
            save_case(root / "token128/prefetch2_multi", pair(prefetch_rows=3))
            save_case(root / "token128/parallel2_multi", pair(8, prefetch_rows=3, completed_fastpath="0"))
            report = gain.render_suite(root)
            self.assertNotIn("UNAVAILABLE", report)
            self.assertNotIn("ROWS_CHECK", report)
            self.assertEqual(report.count("prefetch2_multi→parallel2_multi"), 2)
            self.assertEqual(report.count("prefetch2→prefetch2_multi"), 1)

    def test_replacement_timing_and_read_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "token128/baseline"
            replacement = root / "replacement"
            save_case(replacement, pair())
            save_case(root / "token128/parallel1_fast", pair(8, completed_fastpath="0"))
            native = original / "native"
            native.mkdir(parents=True)
            stats = {"raw": {"mean": 123.0}}
            timing = dict(
                timing=dict(decode_ms=stats, tpot_ms=stats),
                stream_samples=[dict(digest="abc", usage=dict(completion_tokens=128))],
            )
            (native / "timing_result.json").write_text(json.dumps(timing), encoding="utf-8")
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            report = gain.render_suite(root, baseline_source=replacement)
            self.assertIn("1 / 123.000 / 123.000", report)
            self.assertIn("baseline→parallel1_fast", report)
            self.assertIn("27.000→23.000", report)
            self.assertNotIn("UNAVAILABLE", report)
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})

    def test_missing_incomplete_stale_and_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_case(root / "token128/baseline", pair(), count=100)
            save_case(root / "token128/prefetch2", pair())
            save_case(root / "token128/parallel2_fast", pair(completed_fastpath="1"), digest="other")
            save_case(root / "token128/parallel2_multi", pair(completed_fastpath="1"))
            trace = save_case(root / "token128/prefetch3", pair())
            trace.write_text("[ ]", encoding="utf-8")
            text = gain.render_suite(root)
            self.assertIn("UNAVAILABLE baseline", text)
            self.assertIn("UNAVAILABLE prefetch2→parallel2_fast", text)
            self.assertIn("UNAVAILABLE prefetch3", text)
            self.assertIn("ROWS_CHECK parallel2_multi", text)

    def test_parse_existing_trace_without_writing_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "token128/baseline"
            trace = save_case(folder, pair())
            cache = folder / "native" / gain.FILENAME
            previous = cache.read_bytes()
            events = []
            for kind, offset, call in (("prefetch", 0, 1), ("reactive", 12, 2)):
                for stage, start, duration in (
                    ("host_callback", 0, 10),
                    ("load_submit", 1, 2),
                    ("synchronize", 4, 5),
                    ("expert_load_evidence", 9, 1),
                ):
                    name = f"moe_offload/{stage}|kind={kind}|layer=1|call={call}|rows=1"
                    if stage == "expert_load_evidence":
                        name += f"|requested=1,2|loaded={call}|evicted=|bytes=1"
                    events.append(dict(name=name, ts=str(offset + start), dur=duration, tid=2, pid=1, ph="X"))
            trace.write_text(json.dumps(events), encoding="utf-8")
            report = gain.render_suite(root, cache_only=False)
            self.assertIn("22.000", report)
            self.assertNotIn("UNAVAILABLE", report)
            self.assertEqual(cache.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
