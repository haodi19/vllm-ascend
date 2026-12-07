# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
from verify_prefetch_headroom import bounds_summary, match_hosts


def host(index, start, end):
    return dict(index=index, start=start, end=end + 1, sync=dict(end=end))


class HeadroomTests(unittest.TestCase):
    def test_partial_capture_does_not_shift_ordinal(self):
        pairs = [(dict(start=s), dict(end=s + 50)) for s in (0, 100, 200, 300)]
        mapping, _ = match_hosts([host(7, 110, 140), host(9, 310, 340)], pairs, 2)
        self.assertEqual(mapping, {7: 1, 9: 3})

    def test_ambiguous_or_duplicate_claim_not_forced(self):
        pairs = [(dict(start=0), dict(end=99)), (dict(start=100), dict(end=150))]
        mapping, _ = match_hosts([host(1, 100, 101)], pairs, 3)
        self.assertEqual(mapping, {})
        mapping, _ = match_hosts([host(1, 110, 140), host(2, 115, 145)], pairs, 2)
        self.assertEqual(mapping, {})

    def test_overrun_sign_and_unknown_denominator(self):
        rows = [dict(prefetch_end=120, readiness_bounds=[100, 102]),
                dict(prefetch_end=80, readiness_bounds=[100, 102]), dict(reason="unknown")]
        result = bounds_summary(rows, 5)
        self.assertEqual(result["counts"], dict(prefetch_late=1, prefetch_not_late=1, unmapped=1))
        self.assertAlmostEqual(result["percentages"]["prefetch_late"], 100 / 3)
        self.assertEqual(result["overrun_lower_us"]["mean_us"], 6.5)
        self.assertEqual(result["overrun_upper_us"]["mean_us"], 12.5)
        self.assertEqual(bounds_summary(rows, 30)["counts"]["uncertain"], 2)


if __name__ == "__main__":
    unittest.main()
