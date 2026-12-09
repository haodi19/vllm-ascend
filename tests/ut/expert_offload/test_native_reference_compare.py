# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
runner = importlib.import_module("run_native_moe_compare")
entry = importlib.import_module("run_native_reference_compare")


class ReferenceDirectoryTest(unittest.TestCase):
    def test_entry_hands_unused_path_to_actual_runner_preparation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            previous = root / "bench_results/native_reference_01"
            previous.mkdir(parents=True)
            (previous / "summary.txt").write_text("retain existing data")
            outputs = []

            def child(command, **kwargs):
                output = Path(command[command.index("--output-dir") + 1])
                self.assertFalse(output.exists())
                runner.prepare_output(output, ("python", "native"))
                self.assertTrue(output.is_dir())
                outputs.append(output.name)
                self.assertIn("--reference-serial-pair", command)
                self.assertIn("--profile-only", command)
                self.assertNotIn("--requests", command)
                self.assertEqual(command[command.index("--max-tokens") + 1], "5")
                return Mock(returncode=0)

            with (
                patch.object(entry, "ROOT", root),
                patch.object(sys, "platform", "linux"),
                patch.object(sys, "argv", ["entry", "--npu", "6"]),
                patch.object(entry.subprocess, "run", side_effect=child),
            ):
                self.assertEqual(entry.main(), 0)
                self.assertEqual(entry.main(), 0)
            self.assertEqual(outputs, ["native_reference_02", "native_reference_03"])
            self.assertEqual((previous / "summary.txt").read_text(), "retain existing data")
            with self.assertRaises(FileExistsError):
                runner.prepare_output(previous, ("python", "native"))


if __name__ == "__main__":
    unittest.main()
