# SPDX-License-Identifier: Apache-2.0
"""Guard history checks use only the files produced by the timing suite."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_guard_history as history  # noqa: E402
from test_verify_native_guard_dynamic import DYNAMIC, FIXED, save, write_group  # noqa: E402


class GuardHistoryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def report(self, npu=1):
        with redirect_stdout(io.StringIO()) as text:
            history.report(self.root, npu)
        return text.getvalue()

    def test_empty_and_incomplete(self):
        self.assertEqual(self.report().count("有效=0"), 2)
        folder = write_group(self.root / "partial", DYNAMIC)
        save(folder / "run_status.json", {"exit_code": 1})
        write_group(self.root / "ignored" / "retry_history", FIXED)
        self.assertIn("dynamic 有效=0 跳过=1", self.report())
        self.assertIn("fixed 有效=0 跳过=0", self.report())

    def test_old_timing_only_and_log(self):
        folder = write_group(self.root / "older", FIXED, 0, audit=False)
        write_group(self.root / "newer", FIXED, 1, audit=False)
        (folder / "inference.log").write_text("Mean acceptance length: 2.45", encoding="utf-8")
        output = self.report()
        self.assertIn("fixed FAST newer", output)
        self.assertIn("fixed SLOW older", output)
        self.assertIn("accept_len median=2.45", output)
        self.assertIn("TTFT中位=1.0ms", output)
        self.assertIn("TPOT=39.000ms/token", output)
        self.assertNotIn("FAST", self.report(npu=0))

    def test_nested_runs_include_snapshot_only_once(self):
        experiment = self.root / "verification"
        for name in (FIXED, DYNAMIC):
            write_group(experiment / "fixed_first", name, 0)
            write_group(experiment / "dynamic_first", name, 2)
        save(experiment / "experiment.json", {"numa": 1})
        (experiment / "fixed_first_hardware.txt").write_text("PCIe saved", encoding="utf-8")
        output = self.report()
        self.assertEqual(output.count("PCIe saved"), 1)
        self.assertEqual(output.count("缺少启动前快照"), 1)
        self.assertEqual(output.count("最近可比组数=2"), 2)
        self.assertIn("NUMA=1", output)

    def test_mismatched_seed_output_and_variant_do_not_pair(self):
        write_group(self.root / "base", FIXED)
        write_group(self.root / "different_variant", DYNAMIC)
        command = write_group(self.root / "other_config", FIXED) / "command.json"
        argv = json.loads(command.read_text(encoding="utf-8"))
        argv[argv.index("--seed") + 1] = "123"
        save(command, argv)
        timing = write_group(self.root / "different_text", FIXED) / "timing_result.json"
        data = json.loads(timing.read_text(encoding="utf-8"))
        for row in data["stream_samples"]:
            row["digest"] = "different"
        save(timing, data)
        self.assertNotIn("FAST", self.report())


if __name__ == "__main__":
    unittest.main()
