# SPDX-License-Identifier: Apache-2.0
"""Offline expert retention accounting on a single observed request."""

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_moe_slot_reuse as audit  # noqa: E402


def visit(need, dm=(), ev=(), pf=(), layer=1, slack=None):
    return dict(
        need=frozenset(need),
        dm=frozenset(dm),
        dm_ev=frozenset(ev),
        pf=frozenset(pf),
        pf_ev=frozenset(),
        layer=layer,
        slack_us=slack,
    )


class TestReuse(unittest.TestCase):
    def test_no_evidence(self):
        self.assertIn("无可比较", audit.screen([visit([])])[0])
        coverage, _, tail = audit._summarize([visit([]), visit([])])
        self.assertEqual(coverage["pairs"], 1)
        self.assertFalse(tail)

    def test_one_bridge(self):
        for slack, cost in ((-2, 22), (20, 0), (31, 0)):
            trace = [
                visit([1]),
                visit([4, 5, 6], [4, 5, 6], [1, 2, 3], slack=slack),
                visit([1], pf=[1]),
            ]
            coverage, totals, tail = audit._summarize(trace)
            self.assertEqual(coverage["pairs"], 2)
            self.assertEqual(totals[1, True]["actions"], 0)
            self.assertEqual(tail[False, False]["stall"], cost)
            self.assertEqual(tail[False, False]["prefetch"], 1)
            self.assertEqual(tail[False, True]["actions"], int(cost == 0))
            self.assertIn("TAIL2", "\n".join(audit.screen(trace)))

    def test_no_future_leakage(self):
        trace = [
            visit([1], layer=0),
            visit([5, 6, 7, 8], [5, 6, 7, 8], [1, 2, 3, 4]),
            visit([1], [1], [8]),
        ]
        _, totals, tail = audit._summarize(trace)
        self.assertEqual(totals[1, False]["actions"], 0)
        self.assertEqual(totals[1, True]["demand"], 1)
        self.assertFalse(tail)

    def test_history_can_lose(self):
        trace = [
            visit([7, 8]),
            visit(range(6), range(6), range(6, 12)),
            visit([0, 1, 7], [7], [3]),
        ]
        _, totals, _ = audit._summarize(trace)
        self.assertEqual(totals[2, False]["lost"], 2)
        self.assertEqual(totals[2, False]["demand"], 1)
        self.assertEqual(totals[2, True]["lost"], 0)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            audit.screen([visit([2], [2], [1]), visit([1])])

    def test_whole_vs_split_has_a_cheaper_alternative(self):
        current = visit([4, 5, 6], [4, 5, 6], [1, 2, 3], pf=[7], slack=25)
        current["whole_us"] = 15
        following = visit([1], pf=[1])
        trace = [visit([1, 8]), current, following]
        _, _, tail = audit._summarize(trace)
        self.assertEqual(tail[False, False]["split_net"], 1)
        self.assertEqual(tail[False, "strict"]["actions"], 0)
        for known, expected in [({4, 5, 6, 7, 8}, 1), ({4, 5, 6, 7, 8, 9}, 0)]:
            stats = Counter()
            audit._compare_victims(stats, known, [{1, 8}], current, following, 25)
            self.assertEqual(stats["split_net"], expected)
            self.assertEqual(stats["base"] + stats["split_net"], 1)
