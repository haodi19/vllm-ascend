# SPDX-License-Identifier: Apache-2.0
"""Group-local startup retries: preserve successes, logs and cleanup boundaries."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
import native_group_recovery as recovery  # noqa: E402


class GroupRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "token5/parallel1"
        self.args = SimpleNamespace(output_root=self.root, port=8156, timing_port=18156)
        self.messages = []

    def write_attempt(self, error=recovery.STARTUP_TIMEOUT_ERROR, cleanup=True):
        artifacts = self.output / "native"
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "run_status.json").write_text(json.dumps(dict(exit_code=1, error=error)), encoding="utf-8")
        (self.output / "run_details.log").write_text(
            "HOST_SERVICE_GROUP_EXITED pgid=12345\n" if cleanup else "cleanup failed\n", encoding="utf-8"
        )

    def success(self):
        self.write_attempt()
        artifacts = self.output / "native"
        (artifacts / "run_status.json").write_text(json.dumps(dict(exit_code=0, error="")), encoding="utf-8")
        (artifacts / "timing_result.json").write_text(
            json.dumps(dict(output_match=True, stream_samples=[dict(completion_tokens=5)] * 20)), encoding="utf-8"
        )
        (artifacts / "profile_report.json").write_text(json.dumps(dict(scan=dict(usable=True))), encoding="utf-8")

    def run_group(self):
        return recovery.run_group(self.args, 5, "parallel1", self.output, ["fake"], ROOT, self.messages.append)

    def test_timeout_retries_only_current_group_and_preserves_attempt(self):
        other = self.root / "token5/baseline"
        other.mkdir(parents=True)
        (other / "keep.txt").write_text("completed", encoding="utf-8")
        calls = []

        def child(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                self.write_attempt()
                return 1
            self.success()
            return 0

        with (
            patch.object(recovery, "verify_retryable") as verify,
            patch.object(recovery.subprocess, "call", side_effect=child),
            patch.object(recovery.time, "sleep") as sleep,
        ):
            self.assertEqual(self.run_group(), 0)
        self.assertEqual(len(calls), 2)
        verify.assert_called_once()
        sleep.assert_called_once_with(30)
        self.assertTrue((self.root / "retry_history/token5/parallel1/attempt_01/native/run_status.json").exists())
        self.assertEqual((other / "keep.txt").read_text(), "completed")

    def test_resume_skips_complete_group_without_launch(self):
        self.success()
        with patch.object(recovery.subprocess, "call") as child:
            self.assertEqual(self.run_group(), 0)
        child.assert_not_called()

    def test_window_study_is_timing_only(self):
        import run_native_overlap_suite as suite

        argv = ["suite", "--npu", "1", "--output-root", str(self.root), "--window-study"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(suite, "run_group", return_value=0) as run,
            patch.object(suite, "analyze_group") as analyze,
            patch.object(suite, "summarize", return_value=True),
        ):
            (self.root / "summary.txt").write_text("")
            self.assertEqual(suite.main(), 0)
            self.assertEqual(len(run.call_args_list), 7)
            self.assertEqual(tuple(call.args[2] for call in run.call_args_list), suite.WINDOW_STUDY)
            for call in run.call_args_list:
                self.assertEqual(call.args[1], 128)
                self.assertIn("--skip-profile", call.args[4])
            analyze.assert_not_called()

    def test_guard_study_and_audit(self):
        import run_native_overlap_suite as suite

        def run_group(args, tokens, name, output, command, *_a, **_kw):
            self.assertEqual(tokens, 128)
            self.assertIn("--guard-audit", command)
            self.assertIn("--skip-profile", command)
            self.assertNotIn("--hit-window", command)
            folder = output / "native"
            folder.mkdir(parents=True)
            ms = 4700 if name == suite.GUARD_STUDY[0] else 4680
            result = dict(
                parallel_trial=name.removeprefix("parallel2_"),
                output_match=True,
                expert_host_allocator="torch",
                instrumentation={"mode": "disabled_at_launch"},
                stream_samples=[dict(decode_us=ms * 1000, digest="x", usage={"completion_tokens": 128})] * 20,
                timing=dict(decode_ms={"raw": {"mean": ms}}, tpot_ms={"raw": {"mean": ms / 127}}),
            )
            (folder / "timing_result.json").write_text(json.dumps(result))
            audit = dict(
                pairs=5,
                requested=55,
                prefetched=10,
                loaded=24,
                reloaded=1,
                changed=3,
                peak_hits=6,
                margin_hits=7,
                wins=2,
                losses=1,
            )
            if args.guard_budget_study:
                self.assertEqual(command[command.index("--requests") + 1], "2")
                result["stream_samples"] = result["stream_samples"][:2]
                (folder / "timing_result.json").write_text(json.dumps(result))
                audit["budget"] = [1, 3, 1, 0] + [0] * 36
            if args.guard_dynamic_study and name == suite.GUARD_DYNAMIC_STUDY[0]:
                audit["budget"] = [1, 1, 0, 0] + [0] * 32 + [0, 3, 0, 0]
            if name == suite.GUARD_DYNAMIC_STUDY[1]:
                self.assertEqual(command[command.index("--requests") + 1], "20")
                audit.update(prefetched=8, loaded=25, eligible=5, reduced=2, skipped_needed=1)
            if name == suite.GUARD_WIDTH_STUDY[1]:
                audit.update(loaded=25, reloaded=0)
            (folder / "guard_audit.json").write_text(json.dumps(audit))
            return 0

        argv = ["suite", "--npu", "1", "--guard-study", "--output-root", str(self.root)]
        with patch.object(sys, "argv", argv), patch.object(suite, "run_group", side_effect=run_group) as run:
            self.assertEqual(suite.main(), 0)
        self.assertEqual(tuple(c.args[2] for c in run.call_args_list), suite.GUARD_STUDY)
        report = (self.root / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("4700.000/4680.000", report)
        self.assertEqual(report.count("净增加 +1"), 2)

        width_root = self.root / "width"
        argv = ["suite", "--npu", "1", "--guard-width-study", "--output-root", str(width_root)]
        with patch.object(sys, "argv", argv), patch.object(suite, "run_group", side_effect=run_group) as run:
            self.assertEqual(suite.main(), 0)
        self.assertEqual(tuple(c.args[2] for c in run.call_args_list), suite.GUARD_WIDTH_STUDY)
        report = (width_root / "summary.txt").read_text(encoding="utf-8")
        self.assertEqual(report.count("当次未使用 3"), 2)
        self.assertIn("立即重载 -1，其他按需加载 +2", report)
        self.assertIn("预取与按需总搬运 +1", report)
        path = width_root / "token128" / suite.GUARD_WIDTH_STUDY[1] / "native/guard_audit.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), requested=56)))
        self.assertTrue(suite.summarize(width_root, retest=True))
        self.assertIn("跳过搬运总量比较", (width_root / "summary.txt").read_text(encoding="utf-8"))

        dynamic_root = self.root / "dynamic"
        argv = ["suite", "--npu", "1", "--guard-dynamic-study", "--output-root", str(dynamic_root)]
        with patch.object(sys, "argv", argv), patch.object(suite, "run_group", side_effect=run_group) as run:
            self.assertEqual(suite.main(), 0)
        self.assertEqual(tuple(c.args[2] for c in run.call_args_list), suite.GUARD_DYNAMIC_STUDY)
        report = (dynamic_root / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("预计预取 -2，按需 +1，两批合计 -1", report)
        self.assertIn("实际减到一名 2 对", report)
        self.assertIn("预取与按需总搬运 -1", report)
        self.assertIn("动态减固定，按需 +0.2000", report)
        path = dynamic_root / "token128" / suite.GUARD_DYNAMIC_STUDY[1] / "native/guard_audit.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), skipped_needed=3)))
        self.assertFalse(suite.summarize(dynamic_root, retest=True))
        self.assertIn("GUARD_AUDIT_UNAVAILABLE", (dynamic_root / "summary.txt").read_text(encoding="utf-8"))

        budget_root = self.root / "budget"
        argv = ["suite", "--npu", "1", "--guard-budget-study", "--output-root", str(budget_root)]
        with patch.object(sys, "argv", argv), patch.object(suite, "run_group", side_effect=run_group) as run:
            self.assertEqual(suite.main(), 0)
        self.assertEqual([c.args[2] for c in run.call_args_list], [suite.GUARD_STUDY[1]])
        self.assertIn("全部 | 全部 | 5", (budget_root / "summary.txt").read_text(encoding="utf-8"))

    def test_window_split_study(self):
        import run_native_overlap_suite as suite

        argv = ["suite", "--npu", "0", "--window-split-study", "--output-root", str(self.root)]
        with (
            patch.object(sys, "argv", argv),
            patch.object(suite, "run_group", return_value=0) as run,
            patch.object(suite, "summarize", return_value=True),
        ):
            (self.root / "summary.txt").write_text("")
            self.assertEqual(suite.main(), 0)
        self.assertEqual(tuple(c.args[2] for c in run.call_args_list), suite.WINDOW_SPLIT_STUDY)
        self.assertEqual(len(set(suite.WINDOW_SPLIT_STUDY)), 4)
        for call in run.call_args_list:
            self.assertEqual(call.args[1], 128)
            self.assertIn("--skip-profile", call.args[4])
        timings = {
            n: dict(decode_ms={"raw": {"mean": x}}, tpot_ms={"raw": {"mean": x / 127}})
            for n, x in zip(suite.WINDOW_SPLIT_STUDY, (82, 100, 90, 95), strict=True)
        }
        signatures = dict.fromkeys(timings, "same")
        summary = suite.render_parallel_timing(timings, signatures)
        self.assertIn("交互增益 +3.0000", summary)
        self.assertIn("固定留二时 +10.0000", summary)
        self.assertIn("首轮后发布时 +5.0000", summary)
        signatures[suite.WINDOW_SPLIT_STUDY[0]] = "changed"
        self.assertNotIn("交互增益", suite.render_parallel_timing(timings, signatures))
        timings.pop(suite.WINDOW_SPLIT_STUDY[-1])
        self.assertNotIn("交互增益", suite.render_parallel_timing(timings, signatures))

    def test_window_split_report_checks_requests(self):
        import run_native_overlap_suite as suite

        for name, ms in zip(suite.WINDOW_SPLIT_STUDY, (82, 100, 90, 95), strict=True):
            folder = self.root / "token128" / name / "native"
            folder.mkdir(parents=True)
            result = dict(
                parallel_trial=name.removeprefix("parallel2_"),
                output_match=True,
                instrumentation={"mode": "disabled_at_launch"},
                stream_samples=[dict(decode_us=1000 * ms, digest="a", usage={"completion_tokens": 128})] * 20,
                timing=dict(decode_ms={"raw": {"mean": ms}}, tpot_ms={"raw": {"mean": ms / 127}}),
            )
            (folder / "timing_result.json").write_text(json.dumps(result))
        self.assertTrue(suite.summarize(self.root, retest=True))
        report = (self.root / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("交互增益 +3.0000", report)
        self.assertEqual(report.count("前后半均值"), 4)
        result["parallel_trial"] = "other"
        (folder / "timing_result.json").write_text(json.dumps(result))
        self.assertFalse(suite.summarize(self.root, retest=True))
        self.assertNotIn("交互增益", (self.root / "summary.txt").read_text(encoding="utf-8"))

    def test_timing_interaction_requires_four_consistent_outputs(self):
        import run_native_overlap_suite as suite

        names = (
            "parallel2_multi_combo_hits",
            "parallel2_multi_tail2_combo_hits",
            "parallel2_multi_next_event_combo_hits",
            "parallel2_multi_tail2_next_event_combo_hits",
        )
        timings = {
            n: dict(decode_ms={"raw": {"mean": x}}, tpot_ms={"raw": {"mean": x / 127}})
            for n, x in zip(names, (100, 95, 90, 82))
        }
        signatures = dict.fromkeys(names, "same")
        self.assertIn("交互增益 +3.0000", suite.render_parallel_timing(timings, signatures))
        signatures[names[-1]] = "different"
        self.assertNotIn("交互增益", suite.render_parallel_timing(timings, signatures))
        del timings[names[-1]]
        self.assertNotIn("交互增益", suite.render_parallel_timing(timings, signatures))

    def test_retest_has_no_profile_and_resumes_only_timing_runs(self):
        import run_native_overlap_suite as suite

        groups = ["parallel2_multi_tail2_next_event_combo_hits", "parallel2_multi_tail2_next_event_prep_combo_hits"]
        argv = [
            "suite",
            "--npu",
            "1",
            "--output-root",
            str(self.root),
            "--tokens",
            "128",
            "--variant",
            *groups,
            "--retest",
        ]

        def child(command, **kwargs):
            self.assertIn("--skip-profile", command)
            path = Path(command[command.index("--output-dir") + 1])
            data = path / "native"
            data.mkdir(parents=True)
            sample = dict(completion_tokens=128, digest="same", usage={"completion_tokens": 128})
            metrics = dict(raw=dict(mean=1.0))
            result = dict(
                instrumentation=dict(mode="disabled_at_launch"),
                stream_samples=[sample] * 20,
                output_match=True,
                timing=dict(decode_ms=metrics, tpot_ms=metrics),
            )
            (data / "timing_result.json").write_text(json.dumps(result), encoding="utf-8")
            (data / "run_status.json").write_text(json.dumps(dict(exit_code=0)), encoding="utf-8")
            self.assertTrue(recovery.completed(path, 128, retest=True))
            self.assertFalse(recovery.completed(path, 128))
            self.assertFalse(recovery.completed(path, 5, retest=True))
            return 0

        with (
            patch.object(sys, "argv", argv),
            patch.object(recovery.subprocess, "call", side_effect=child) as run,
            patch.object(suite, "hit_report") as report,
            patch.object(suite, "analyze_group") as analyze,
        ):
            self.assertEqual(suite.main(), 0)
            self.assertEqual(suite.main(), 0)
            self.assertEqual(run.call_count, 2)
            report.assert_not_called()
            analyze.assert_not_called()
            summary = (self.root / "summary.txt").read_text(encoding="utf-8")
            self.assertIn("OUTPUT_USAGE_MATCH=True", summary)
            self.assertIn(f"| {groups[0]} | {groups[1]} | True", summary)
            self.assertFalse(list(self.root.rglob("profile")))
            path = self.root / "token128" / groups[1] / "native/timing_result.json"
            path.write_text(path.read_text(encoding="utf-8").replace("same", "different"), encoding="utf-8")
            self.assertEqual(suite.main(), 1)
            self.assertIn("NOT_COMPARABLE", (self.root / "summary.txt").read_text(encoding="utf-8"))

    def test_failed_profile_does_not_restart_model_or_discard_timing(self):
        self.success()
        self.write_attempt(error="RuntimeError: profile validation failed")
        with patch.object(recovery.subprocess, "call") as child:
            self.assertEqual(self.run_group(), 1)
        child.assert_not_called()
        self.assertTrue((self.output / "native/timing_result.json").exists())

    def test_three_attempt_limit_survives_resume(self):
        def child(*args, **kwargs):
            self.write_attempt()
            return 1

        with (
            patch.object(recovery, "verify_retryable"),
            patch.object(recovery.subprocess, "call", side_effect=child) as invoke,
            patch.object(recovery.time, "sleep"),
        ):
            self.assertEqual(self.run_group(), 1)
            self.assertEqual(invoke.call_count, 3)
            self.assertEqual(self.run_group(), 1)
            self.assertEqual(invoke.call_count, 3)

    def test_missing_cleanup_aborts_before_any_restart(self):
        self.write_attempt(cleanup=False)
        with patch.object(recovery.subprocess, "call") as child, self.assertRaises(recovery.UnsafeRecovery):
            self.run_group()
        child.assert_not_called()

    def test_live_group_and_occupied_port_reject_recovery(self):
        self.write_attempt()
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(recovery, "group_members", return_value=[12346]),
            patch.object(recovery, "wait_port_free") as ports,
        ):
            with self.assertRaises(recovery.UnsafeRecovery):
                recovery.verify_retryable(self.output, (8156, 18156))
            ports.assert_not_called()
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(recovery, "group_members", return_value=[]),
            patch.object(recovery, "wait_port_free", side_effect=RuntimeError("port occupied")),
            self.assertRaises(recovery.UnsafeRecovery),
        ):
            recovery.verify_retryable(self.output, (8156, 18156))

    def test_confirmed_cleanup_and_free_ports_allow_recovery(self):
        self.write_attempt()
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(recovery, "group_members", return_value=[]) as members,
            patch.object(recovery, "wait_port_free") as ports,
        ):
            recovery.verify_retryable(self.output, (8156, 18156))
        members.assert_called_once_with(12345)
        self.assertEqual([call.args[0] for call in ports.call_args_list], [8156, 18156])

    def test_archive_rejects_destination_outside_run(self):
        self.write_attempt()
        with self.assertRaises(ValueError):
            recovery.archive_attempt(self.root, self.output, self.root.parent / "outside", 1)
        self.assertTrue(self.output.exists())


if __name__ == "__main__":
    unittest.main()
