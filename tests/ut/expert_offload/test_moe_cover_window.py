# SPDX-License-Identifier: Apache-2.0
import unittest
from decimal import Decimal

from script.check_moe_cover_window import cache_counts, window_stats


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
