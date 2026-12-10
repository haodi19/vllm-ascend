# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
retry = importlib.import_module("run_native_parallel_retry")


class ParallelRetryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        (root / retry.OWNER_FILE).write_text(json.dumps(dict(owner="owned")), encoding="utf-8")
        self.args = SimpleNamespace(
            output_root=root,
            owner="owned",
            npu=3,
            port=8156,
            timing_port=18156,
            host_cpus="none",
            test_script=Path("test.sh"),
        )

    def test_both_success_and_failure_clean_processes_before_cache_drop(self):
        for code in (0, 1):
            order = []
            child = Mock()
            child.poll.return_value = code
            child.wait.return_value = code
            with (
                patch.object(retry.subprocess, "Popen", return_value=child) as launch,
                patch.object(retry, "clean_owned_processes", side_effect=lambda order=order: order.append("cleanup")),
                patch.object(retry, "drop_page_cache", side_effect=lambda order=order: order.append("drop")),
                patch.object(retry, "report"),
            ):
                actual = retry.run_attempt(self.args, "parallel2", self.args.output_root / "attempt", threading.Event())
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index("--npu") + 1], "3")
                self.assertEqual(command[command.index("--max-tokens") + 1], "128")
                self.assertEqual(command[command.index("--host-cpus") + 1], "none")
            self.assertEqual(actual, code)
            self.assertEqual(order, ["cleanup", "drop"])

    def test_cleanup_failure_never_drops_cache_or_retries(self):
        child = Mock()
        child.poll.return_value = 1
        child.wait.return_value = 1
        with (
            patch.object(retry.subprocess, "Popen", return_value=child),
            patch.object(retry, "clean_owned_processes", side_effect=RuntimeError("still alive")),
            patch.object(retry, "drop_page_cache") as drop,
        ):
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                retry.run_attempt(self.args, "baseline", self.args.output_root / "attempt", threading.Event())
            drop.assert_not_called()

    def test_silent_stall_terminates_only_owned_attempt_then_cleans_and_drops(self):
        child, stop = Mock(), Mock()
        child.poll.return_value = None
        stop.wait.return_value = False
        stop.is_set.return_value = False
        with (
            patch.object(retry.subprocess, "Popen", return_value=child),
            patch.object(retry.time, "monotonic", side_effect=[0, retry.IDLE_SECONDS + 1]),
            patch.object(retry, "clean_owned_processes") as clean,
            patch.object(retry, "drop_page_cache") as drop,
            patch.object(retry, "report"),
        ):
            code = retry.run_attempt(self.args, "baseline", self.args.output_root / "attempt", stop)
        self.assertEqual(code, 124)
        child.terminate.assert_called_once()
        clean.assert_called_once()
        drop.assert_called_once()

    def test_retries_only_failed_group_and_retains_completed_siblings(self):
        calls, passed = [], set()
        stop = Mock()
        stop.is_set.return_value = False

        def attempt(args, variant, output, stop):
            calls.append(variant)
            output.mkdir(parents=True)
            (output / "retained.txt").write_text(variant)
            if variant == "prefetch2" and calls.count(variant) == 1:
                return 1
            passed.add(variant)
            return 0

        with (
            patch.object(retry, "run_attempt", side_effect=attempt),
            patch.object(retry, "completed", side_effect=lambda path, _: path.name in passed),
            patch.object(retry, "output_signature", return_value=["same"]),
            patch.object(retry, "analyze_group"),
            patch.object(retry, "summarize", return_value=True),
            patch.object(retry, "wait_port_free"),
            patch.object(retry, "report"),
        ):
            self.assertEqual(retry.retry_loop(self.args, stop), 0)
        self.assertEqual(calls, ["baseline", "prefetch2", "prefetch2", "parallel1", "parallel2"])
        for variant in retry.VARIANTS:
            self.assertEqual((self.args.output_root / "token128" / variant / "retained.txt").read_text(), variant)
        self.assertTrue((self.args.output_root / "last_failure_prefetch2.log").exists())

    def test_interruption_is_not_retried(self):
        stop = threading.Event()

        def attempt(*args):
            stop.set()
            return 130

        with (
            patch.object(retry, "run_attempt", side_effect=attempt) as run,
            patch.object(retry, "wait_port_free"),
            patch.object(retry, "report"),
        ):
            self.assertEqual(retry.retry_loop(self.args, stop), 130)
            run.assert_called_once()

    def test_query_preset_reuses_completed_groups_and_appends_diagnosis(self):
        self.args.completion_query = True
        calls = []
        with (
            patch.object(retry, "completed", return_value=True),
            patch.object(retry, "output_signature", return_value=["same"]),
            patch.object(retry, "analyze_group", side_effect=lambda output: calls.append(output.name)),
            patch.object(retry, "summarize", return_value=True),
            patch.object(retry, "append_completion_diagnosis", return_value=True) as diagnose,
            patch.object(retry, "run_attempt") as run,
            patch.object(retry, "report"),
        ):
            self.assertEqual(retry.retry_loop(self.args, threading.Event()), 0)
            self.assertEqual(calls, list(retry.COMPLETION_VARIANTS))
            run.assert_not_called()
            diagnose.assert_called_once_with(self.args.output_root)

    def test_query_api_failure_is_retained_without_infinite_retry(self):
        self.args.completion_query = True

        def fail(args, variant, output, stop):
            self.assertEqual(variant, "query1")
            output.mkdir(parents=True)
            (output / "run_details.log").write_text("FAILED aclrtStreamQuery failed: 100000", encoding="utf-8")
            return 1

        with (
            patch.object(retry, "completed", side_effect=lambda path, _: path.name == "baseline"),
            patch.object(retry, "output_signature", return_value=["same"]),
            patch.object(retry, "analyze_group"),
            patch.object(retry, "summarize", return_value=True),
            patch.object(retry, "wait_port_free"),
            patch.object(retry, "run_attempt", side_effect=fail) as run,
            patch.object(retry, "report"),
        ):
            self.assertEqual(retry.retry_loop(self.args, threading.Event()), 1)
            run.assert_called_once()
            self.assertTrue((self.args.output_root / "token128/query1/run_details.log").exists())


if __name__ == "__main__":
    unittest.main()
