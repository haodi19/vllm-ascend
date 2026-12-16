# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[3] / "script"), *sys.path]):
    bw = importlib.import_module("measure_native_decode_bandwidth")


def expert(edges):
    return [(Decimal(a), Decimal(b), n) for a, b, n in zip(edges, edges[1:], bw.COMPONENT_BYTES)]


class TestDecodeMeasurement(unittest.TestCase):
    def test_simultaneous_whole_tasks(self):
        p = expert([0, 160, 240, 250, 255])
        d = [(a, b, None) for a, b, _ in p]
        summary = "\n".join(bw.report([p, d]))
        self.assertIn("100% | 4 | 100.000% | 100.00% | 52.429 | 52.429 | 104.858", summary)
        self.assertIn("4 笔缺少显式字节", summary)
        self.assertIn("预取整笔处于重叠区的拷贝 4 笔", summary)
        self.assertIn("合计 104.858", summary)

    def test_no_intersection_at_touching_endpoints(self):
        lines = bw.report([expert(range(5)), expert(range(4, 9))])
        self.assertIn("无定义", lines[-1])

    def test_independent_full_samples_do_not_give_simultaneous_total(self):
        p = expert([0, 10, 20, 30, 40])
        d = expert([5, 15, 25, 35, 45])
        summary = "\n".join(bw.report([p, d]))
        self.assertEqual(summary.count("整笔处于重叠区的拷贝 3 笔"), 2)
        self.assertIn("100% | 0 | —", summary)
        self.assertIn("90% | 0 | —", summary)
        self.assertIn("单笔内匀速估算", summary)
        self.assertIn("预取 —  按需 —  合计 —", summary)

    def test_gaps_and_shifted_endpoints(self):
        p = [(Decimal(0), Decimal(100), 10)]
        d = [(Decimal(1), Decimal(50), 3), (Decimal(51), Decimal(101), 5)]
        cp = bw.Copy(*p[0], Decimal(98))
        cd = [bw.Copy(*d[0], Decimal(49)), bw.Copy(*d[1], Decimal(49))]
        groups = list(bw.common_windows([[cp], cd]))
        self.assertEqual(groups, [(101, 98, [10, 8])])
        lines = bw.window_report([[cp], cd], Decimal(98))
        self.assertIn("95% | 1 | 97.030%", "\n".join(lines))
        self.assertIn("99% | 0", "\n".join(lines))

    def test_no_expert_level_spill_and_size_matched_subtraction(self):
        lane = [
            bw.Copy(Decimal(0), Decimal(10), 1000, Decimal(0)),
            bw.Copy(Decimal(20), Decimal(40), 1000, Decimal(15)),
            bw.Copy(Decimal(41), Decimal(42), 100, Decimal(1)),
        ]
        _, (uniform, residual) = bw.lane_report("p", lane, Decimal(16))
        self.assertEqual(uniform, 850)
        self.assertEqual(residual, 600)
        lane[1] = bw.Copy(Decimal(20), Decimal(40), 1000, Decimal(5))
        self.assertIsNone(bw.lane_report("p", lane, Decimal(6))[1][1])

    def test_corrupt_source(self):
        rows = expert(range(5))
        for bad in (rows[:-1], [(0, 1, 999), *rows[1:]], [rows[0], rows[0], *rows[2:]]):
            with self.assertRaises(ValueError):
                bw.report([rows, bad])

    def test_model_only_entry(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)
            rows = [expert(range(5)), expert(range(1, 6))]
            with (
                patch.object(sys, "argv", ["measure", "--run", folder]),
                patch.object(bw, "next_output", return_value=source),
                patch.object(bw, "read_model_rows", return_value=(rows, ["matched"])) as saved,
            ):
                self.assertEqual(bw.main(), 0)
            saved.assert_called_once_with(source / "model/token128/parallel2_fast")
            self.assertIn("matched", (source / "summary.txt").read_text(encoding="utf-8"))
