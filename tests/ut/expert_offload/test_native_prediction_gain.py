# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
gain = importlib.import_module("analyze_native_prediction_gain")


def pair(call, layer=1, span=10, **fields):
    row = dict(
        prefetch_call=call,
        layer=layer,
        requested=[1, 2, 3],
        demand_rows=3,
        prefetch_rows=3,
        prefetch_loaded=[1],
        prefetch_evicted=[5],
        demand_loaded=[2],
        prefetch_bytes=gain.MIB,
        demand_bytes=gain.MIB,
        span_us=span,
    )
    return dict(row, **fields)


def case(*rows):
    return dict(pairs=list(rows), output="same", excluded={})


class TestPredictionGain(unittest.TestCase):
    def test_increased_hits_do_not_guarantee_fewer_demand_copies(self):
        a = pair(1)
        b = pair(1, prefetch_loaded=[1, 2], demand_loaded=[3], prefetch_evicted=[5, 3])
        c = gain.effect([(a, b, "train")])
        self.assertEqual(c["nested"], 1)
        self.assertEqual(c["nested_replaced"], 1)
        self.assertEqual(c["reloaded_after"], 1)
        self.assertEqual(c["saved"] - c["extra"], 0)

    def test_changed_set_is_not_one_extra_and_cached_is_not_replaced(self):
        a = pair(1)
        b = pair(1, prefetch_loaded=[3, 4], demand_loaded=[1, 2], prefetch_evicted=[5, 6])
        c = gain.effect([(a, b, "test")])
        self.assertEqual((c["added"], c["used"], c["replaced"]), (2, 1, 0))
        self.assertEqual((c["removed"], c["lost"], c["extra"]), (1, 1, 1))
        self.assertEqual(c["nested"], 0)

    def test_match_before_removing_mismatches_and_preserve_original_time_split(self):
        before = case(pair(2), pair(1))
        after = case(pair(1, requested=[1]), pair(2), pair(3), pair(4))
        matches = gain.matched_visits(before, after)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0]["prefetch_call"], 2)
        self.assertEqual(matches[0][2], "mixed")
        self.assertIsNone(gain.holdout(matches))
        with self.assertRaisesRegex(ValueError, "usage"):
            gain.matched_visits(before, dict(after, output="different"))

    def test_layer_selection_cannot_see_held_out_rows(self):
        before = case(pair(1), pair(2, 2), pair(3), pair(4, 2))
        after = case(pair(1, span=9), pair(2, 2), pair(3, span=12), pair(4, 2, span=4))
        result = gain.holdout(gain.matched_visits(before, after))
        self.assertEqual(result["selected"], [1])
        self.assertEqual(result["confirmed"], 0)
        self.assertEqual(result["spans"], [10, 8, 11])

    def test_script_loads_only_cache_and_validates_evidence(self):
        def fake(folder, timing, tokens, mode, *, cache_only):
            self.assertEqual(folder, timing)
            self.assertEqual(tokens, 128)
            self.assertTrue(cache_only)
            rows = 1 if mode in ("fast", "serial") else 3
            return case(pair(1, prefetch_rows=rows), pair(2, prefetch_rows=rows))

        with patch.object(gain, "load_case", side_effect=fake):
            report = gain.report(Path("."), 128)
            self.assertEqual(report.count("匹配 2"), 4)
            self.assertEqual(report.count("固定2/固定3"), 2)
            self.assertNotIn("UNAVAILABLE", report)
        for invalid in (pair(1, prefetch_evicted=None), pair(1, prefetch_rows=1), pair(1, demand_loaded=[1])):
            with patch.object(gain, "load_case", return_value=case(invalid)), self.assertRaises(ValueError):
                gain.checked_pairs(Path("."), 128, "multi", 2)


if __name__ == "__main__":
    unittest.main()
