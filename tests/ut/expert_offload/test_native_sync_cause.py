# SPDX-License-Identifier: Apache-2.0
import json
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
            self.assertIn("--diagnose-scheduler", cmd)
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

    def test_same_cpu_pair_forwarded_without_other_workload_changes(self):
        for case in runner.VARIANTS:
            original = runner.command(self.args(), case, Path("out"))
            args = self.args()
            args.host_cpus = "7,9"
            bound = runner.command(args, case, Path("out"))
            index = original.index("--host-cpus") + 1
            self.assertEqual(bound[index], "7,9")
            bound[index] = original[index]
            self.assertEqual(bound, original)

    def test_missing_capture_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            text, complete = runner.summarize(Path(tmp))
            self.assertFalse(complete)
            self.assertIn("UNAVAILABLE baseline", text)
            self.assertIn("NOT_CHECKED", text)
            self.assertNotIn("EVIDENCE_COLLECTION_COMPLETE", text)

    def test_oom_evidence_survives_missing_profile_and_duplicate_log_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "token128/baseline/native/profile.log"
            log.parent.mkdir(parents=True)
            data = dict(
                pid=10,
                tid=10,
                shape=[8],
                dtype="uint8",
                requested_bytes=8,
                successful_allocation_calls=20,
                cumulative_requested_bytes=500,
                unknown_size_calls=0,
                callers=[],
                scope="cumulative only",
                before_first_allocation={"host_kib": {"MemFree": 2097152}},
                at_failure={"wall_time_ns": 1, "nodes_kib": {"node1": {"MemFree": 1048576}}},
            )
            record = "(EngineCore) " + runner.HOST_ALLOC_FAILURE_MARKER + json.dumps(data) + "\n"
            log.write_text(record * 2, encoding="utf-8")
            text, complete = runner.summarize(root)
            self.assertFalse(complete)
            self.assertEqual(text.count("HOST_ALLOC_FAILURE log="), 1)
            self.assertIn('"node1": {"MemFree": 1.0}', text)
            self.assertIn('"requested_bytes": 8', text)
            self.assertIn("DIAGNOSIS_INCOMPLETE", text)


if __name__ == "__main__":
    unittest.main()
