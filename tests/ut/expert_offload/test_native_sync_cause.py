# SPDX-License-Identifier: Apache-2.0
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import run_native_sync_cause as runner  # noqa: E402


class SyncCauseTest(unittest.TestCase):
    def args(self):
        return SimpleNamespace(npu=3, port=8156, timing_port=18156, host_cpus="none", test_script=Path("test.sh"))

    def test_real_model_fixed_work_profile_only(self):
        for case in runner.VARIANTS:
            cmd = runner.command(self.args(), case, Path("out"))
            self.assertIn("--profile-only", cmd)
            for flag, value in (
                ("--max-tokens", "128"),
                ("--prefetch-experts", "1"),
                ("--requests", "1"),
                ("--warmup-requests", "5"),
                ("--case", "native"),
            ):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertEqual("--parallel-demand" in cmd, case == "parallel1")
            self.assertNotIn("--completion-mode", cmd)
            self.assertNotIn("--overlap-input-quant", cmd)
        with self.assertRaises(ValueError):
            runner.command(self.args(), "parallel_query1", Path("out"))

    def test_cache_clear_requires_confirmed_group_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(runner, "drop_page_cache") as drop:
                runner.clear_after_exit(root, self.args())
                drop.assert_not_called()
            (root / "run_details.log").write_text("HOST_SERVICE_GROUP_EXITED pgid=123\n")
            with (
                patch.object(runner, "group_members", return_value=[456]),
                patch.object(runner, "drop_page_cache") as drop,
            ):
                with self.assertRaises(runner.UnsafeRecovery):
                    runner.clear_after_exit(root, self.args())
                drop.assert_not_called()
            with (
                patch.object(runner, "group_members", return_value=[]),
                patch.object(runner, "wait_port_free") as ports,
                patch.object(runner, "drop_page_cache") as drop,
            ):
                runner.clear_after_exit(root, self.args())
                self.assertEqual(ports.call_count, 2)
                drop.assert_called_once()

    def test_missing_capture_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            text, complete = runner.summarize(Path(tmp))
            self.assertFalse(complete)
            self.assertIn("UNAVAILABLE baseline", text)
            self.assertIn("NOT_CHECKED", text)
            self.assertNotIn("EVIDENCE_COLLECTION_COMPLETE", text)


if __name__ == "__main__":
    unittest.main()
