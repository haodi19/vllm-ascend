# SPDX-License-Identifier: Apache-2.0
import importlib
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[3] / "script"), *sys.path]):
    retest = importlib.import_module("run_native_h2d_retest")
    probe = importlib.import_module("probe_native_h2d")


def sample_side():
    return {
        key: dict(h2d_bytes=5000000, h2d_busy_us=100, transfer_wall_us=125, span=200, missing_copy=0, has_overlap_pct=0)
        for key in ("-1", "0", "1")
    }


class TestH2DRetest(unittest.TestCase):
    def test_rates_and_ambiguity(self):
        side = sample_side()
        rates = retest.bandwidth(side, [50, 51])
        self.assertEqual(rates[:3], (50, 40, 25))
        self.assertIn("接近", rates[-1])
        self.assertIn("低于", retest.bandwidth(side, [60, 61])[-1])
        self.assertIn("波动", retest.bandwidth(side, [50, 60])[-1])
        side["-1"]["h2d_busy_us"] = 110
        self.assertIn("无法判定", retest.bandwidth(side, [50, 51])[-1])
        side["0"]["missing_copy"] = 1
        with self.assertRaisesRegex(ValueError, "MEMCPY"):
            retest.bandwidth(side, [50, 51])

    def test_bracketing_and_failure(self):
        def simulate(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index("--npu") + 1], "3")
            if "--output-dir" in cmd:
                folder = Path(cmd[cmd.index("--output-dir") + 1])
                folder.mkdir()
                self.assertEqual(cmd[cmd.index("--prefetch") + 1], str(cap))
                self.assertEqual(probe.probe_cases(cap)[-1][1], (cap, 8 - cap))
                samples = [
                    dict(case=name, ns=[sum(counts) * probe.EXPERT_BYTES * repeat // 50] * probe.SAMPLES)
                    for name, counts, repeat, _, _ in probe.probe_cases(cap)
                    for _ in range(2)
                ]
                (folder / "samples.json").write_text(json.dumps(samples))
                return
            self.assertTrue((root / "h2d_before/samples.json").exists())
            self.assertFalse((root / "h2d_after").exists())
            self.assertEqual(cmd[cmd.index("--variant") + 1 : cmd.index("--output-root")], list(groups))
            self.assertEqual(cmd[cmd.index("--tokens") + 1], "128")
            self.assertIn("acl_legacy", cmd)
            self.assertIn("63,62", cmd)
            folder = Path(cmd[-1])
            folder.mkdir()
            if fail:
                (folder / "summary.txt").write_text("OUTPUT_USAGE_MATCH=False")
                raise subprocess.CalledProcessError(1, cmd)
            report = {g: dict(timing=dict(n=20, mean=5080), margin_us=10, all_pairs=sample_side()) for g in groups}
            report["matched"] = dict(
                weight=5,
                before_n=6,
                after_n=7,
                serial=sample_side(),
                parallel=sample_side(),
                delta=dict(h2d_busy_us=[0, -2, 2], span=[0]),
            )
            (folder / filename).write_text(json.dumps({str(cap): report}))

        for fail, cap in ((True, 2), (False, 2), (False, 3)):
            groups = ("parallel2_fast", "parallel2_fast_event") if cap == 2 else ("parallel3_multi", "parallel3_event")
            filename = "dma_fast_event.json" if cap == 2 else "dma_event.json"
            with (
                TemporaryDirectory() as folder,
                patch.object(retest.subprocess, "run", side_effect=simulate),
                redirect_stdout(io.StringIO()),
            ):
                root = Path(folder)
                self.assertEqual(retest.run(root, 3, "63,62", multi3=cap == 3), int(fail))
                text = (root / "summary.txt").read_text(encoding="utf-8")
                self.assertIn("h2d_before", text)
                if fail:
                    self.assertIn("OUTPUT_USAGE_MATCH=False", text)
                    self.assertNotIn("接近", text)
                else:
                    self.assertIn("h2d_after", text)
                    self.assertIn("40.000 → 40.000", text)
                    self.assertIn("接近", text)
                    self.assertIn(groups[0] + " 全部配对", text)
