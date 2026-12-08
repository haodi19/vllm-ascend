# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("baseline", ROOT / "script/run_native_serial_baseline.py")
BASELINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASELINE)


class SerialBaselineTest(unittest.TestCase):
    def test_run_only_current_serial_case(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.object(BASELINE, "ROOT", root),
                patch.object(sys, "platform", "linux"),
                patch.object(sys, "argv", ["baseline", "--npu", "6"]),
                patch.object(BASELINE.subprocess, "run", return_value=Mock(returncode=7)) as run,
            ):
                self.assertEqual(BASELINE.main(), 7)
            run.assert_called_once()
            argv = run.call_args.args[0]
            self.assertEqual(argv[0], sys.executable)
            self.assertEqual(argv[3], str(root / "script/run_native_overlap_suite.py"))
            for flag, expected in (
                ("--npu", "6"),
                ("--tokens", "5"),
                ("--variant", "baseline"),
                ("--host-cpus", "none"),
            ):
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            self.assertEqual(run.call_args.kwargs, {"cwd": root})

    def test_reserve_new_directory_without_overwriting(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = BASELINE.next_output(root)
            (first / "summary.txt").write_text("existing result")
            second = BASELINE.next_output(root)
            self.assertEqual(first.name, "native_serial_01")
            self.assertEqual(second.name, "native_serial_02")
            self.assertEqual((first / "summary.txt").read_text(), "existing result")


if __name__ == "__main__":
    unittest.main()
