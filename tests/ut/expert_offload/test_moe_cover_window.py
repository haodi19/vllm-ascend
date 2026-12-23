# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO

from script.check_moe_cover_window import (
    cache_counts,
    matched_costs,
    report_stages,
    stage_costs,
    tail_index,
    window_stats,
)


class CoverWindowTest(unittest.TestCase):
    def setUp(self):
        self.pair = dict(
            requested=[1, 2, 3, 4, 5],
            prefetch_loaded=[2, 9],
            prefetch_evicted=[3, 8],
            demand_loaded=[3, 4, 5],
            supplied=1,
            old_hits=1,
            prefetch_call=1,
            demand_call=2,
        )
        self.batches = {
            1: [(i, i + 1, None) for i in range(4, 12)],
            2: [(i, i + 1, None) for i in range(10, 22)],
        }
        self.windows = [(1, [(Decimal(15), Decimal(16))], Decimal(18), 23, None)]

    def test_same_visit_and_missing_evidence(self):
        counts = cache_counts([self.pair, dict(self.pair, prefetch_evicted=None)])
        self.assertEqual((counts["reloads"], counts["unused_and_reload"], counts["unknown"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            cache_counts([dict(self.pair, prefetch_evicted=[1, 8])])

    def test_prefix_ready_before_and_after_first_gmm(self):
        counts, room = window_stats([self.pair], self.batches, self.windows, 4)
        self.assertEqual(counts["old_hit_window"], 1)
        self.assertEqual(room, {1: [4.0], 2: [1.0]})

    def test_zero_ambiguous_and_short(self):
        empty = dict(self.pair, demand_loaded=[], demand_call=3)
        counts, room = window_stats([empty, self.pair], self.batches, self.windows * 2, 4)
        self.assertEqual((counts["zero"], counts["unmatched"], len(room)), (1, 1, 0))
        counts, _ = window_stats([self.pair] * 2, self.batches, self.windows, 4)
        self.assertEqual(counts["unmatched"], 2)
        self.batches[2].pop()
        with self.assertRaises(ValueError):
            window_stats([self.pair], self.batches, self.windows, 4)

    def test_second_stage_respects_track_and_next_publication(self):
        window = (1, [(3, 6), (7, 9)], 10, 20, 22)
        main = [(10, 20, "wait"), (22, 25, "gmm"), (27, 31, "gmm"), (34, 36, "publish"), (37, 38, "gmm")]
        tasks = {1: main, 2: [(23, 24, "gmm")]}
        self.assertEqual(stage_costs(window, tail_index(tasks)), (5.0, 7.0, 11.0))
        self.assertIsNone(stage_costs(window, tail_index({1: main[:2]})))
        self.assertIsNone(stage_costs(window, tail_index({1: main + [(32, 33, "gmm")]})))
        self.assertIsNone(stage_costs(window, tail_index({1: main, 2: main})))
        self.assertIsNone(stage_costs((*window[:-1], 23), tail_index(tasks)))

    def test_same_layer_weighting(self):
        groups = {
            (1, 3, 10, 5): [(10, 12, 15)] * 3,
            (1, 3, 10, 3): [(11, 10, 12)] * 2,
            (2, 3, 10, 5): [(10, 14, 14)],
            (2, 3, 10, 3): [(14, 12, 14)],
            (1, 2, 10, 3): [(77, 88, 99)],
            (2, 3, 11, 3): [(77, 88, 99)],
        }
        self.assertEqual(matched_costs(groups, 2), (3, [2.0, -2.0, -2.0]))
        self.assertEqual(matched_costs(groups, 1), (0, None))

    def test_adaptive_reserve_and_coverage_denominator(self):
        pair = dict(self.pair, layer=1, demand_rows=3)
        matched = [
            (pair, self.windows[0], {1: 100, 2: -20}),
            (dict(pair, demand_loaded=[3, 4]), self.windows[0], {1: 20}),
        ]
        with redirect_stdout(StringIO()) as output:
            report_stages(matched, {})
        self.assertIn("2 | 1 | 100.00% | 100.00% | 100.00% | 0.00%", output.getvalue())
