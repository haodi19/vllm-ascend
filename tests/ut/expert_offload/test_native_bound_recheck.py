# SPDX-License-Identifier: Apache-2.0
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import recheck_native_bound_results as check  # noqa: E402
from test_native_pair_process import call  # noqa: E402


class BoundRecheckTests(unittest.TestCase):
    def fixture(self):
        samples = [dict(sample=0, phase="before"), dict(sample=1, phase="after")]
        items = [dict(ph="M", name="process_name", pid=2, args=dict(name="Ascend Hardware"))]
        items += [dict(ph="X", name=check.MARKER_PREFIX + str(i), pid=1) for i in range(2)]
        items += [dict(ph="X", name="aclnnAdds", pid=2, tid=59) for _ in range(2)]
        return items, samples

    def test_host_adds_not_device_candidates_and_missing_marker(self):
        items, samples = self.fixture()
        items += [dict(ph="X", name="hostAdd", pid=1, tid=1) for _ in range(2)]
        result = check.calibration_inventory(items, samples)
        self.assertEqual(result["exact_count_candidate_count"], 1)
        self.assertEqual(result["missing_count"], 0)
        result = check.calibration_inventory(items[0:1] + items[2:], samples)
        self.assertEqual(result["missing_count"], 1)

    def test_duplicate_markers_and_ambiguous_or_incomplete_adds(self):
        items, samples = self.fixture()
        result = check.calibration_inventory(items + [items[1]], samples)
        self.assertEqual(result["duplicate_count"], 1)
        result = check.calibration_inventory(items + [dict(ph="X", name="modelAdd", pid=2, tid=60)] * 2, samples)
        self.assertEqual(result["exact_count_candidate_count"], 2)
        result = check.calibration_inventory(items[:-1], samples)
        self.assertEqual(result["exact_count_candidate_count"], 0)
        self.assertEqual(result["add_lanes"][0]["count"], 1)

    def test_host_recovery_without_alignment_preserves_timing_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "token128/prefetch2"
            output = folder / "native"
            output.mkdir(parents=True)
            trace = folder / "profile/trace_view.json"
            trace.parent.mkdir()
            items = call("prefetch", 1, 0, 10, "1") + call("reactive", 2, 20, 10, "2")
            trace.write_text(json.dumps(items), encoding="utf-8")
            original = trace.read_bytes()
            (output / "clock_samples.json").write_text(json.dumps(dict(samples=[dict(sample=0, phase="before")])))
            (output / "timing_result.json").write_text("unchanged timing")
            (root / "summary.txt").write_text("original timing section\n" + check.MARKER + "old pairs")
            with patch("builtins.print"):
                self.assertEqual(check.recheck(root), 0)
                self.assertEqual(check.recheck(root), 0)
            summary = (root / "summary.txt").read_text(encoding="utf-8")
            self.assertTrue(summary.startswith("original timing section\n"))
            self.assertEqual(summary.count("OFFLINE_HOST_RECOVERY_AND_CLOCK_INVENTORY"), 1)
            self.assertIn("pairs=1", summary)
            self.assertIn('"missing_count": 1', summary)
            self.assertEqual(trace.read_bytes(), original)
            self.assertEqual((output / "timing_result.json").read_text(), "unchanged timing")
            self.assertFalse((output / "profile_report.json").exists())


if __name__ == "__main__":
    unittest.main()
