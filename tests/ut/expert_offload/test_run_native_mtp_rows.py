# SPDX-License-Identifier: Apache-2.0
"""Exercise the route screening launcher without a model, profiler or NPU."""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import run_native_mtp_rows as runner  # noqa: E402


class TestMtpRows(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.base = Path(workspace.name).resolve()
        self.root = self.base / "measure"
        self.args = ["--npu", "1", "--numa", "0", "--output-root", str(self.root)]
        self.analyze = Mock(return_value="audit complete")
        self.stdout = io.StringIO()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(self.stdout))
        stack.enter_context(patch.dict(sys.modules, {"audit_native_mtp_rows": SimpleNamespace(analyze=self.analyze)}))
        self.launch = stack.enter_context(patch.object(runner.subprocess, "run"))

    def test_fixed_study_and_libnuma_fallback(self):
        with (
            patch.object(runner, "worker_cpus", return_value="63,62") as cpus,
            patch("moe_numa_exec.shutil.which", return_value=None),
        ):
            self.assertEqual(runner.main(self.args), 0)
        cpus.assert_called_once_with("auto", 0)
        self.launch.assert_called_once()
        cmd = self.launch.call_args.args[0]
        self.assertTrue(self.launch.call_args.kwargs["check"])
        self.assertEqual(Path(cmd[3]).name, "moe_numa_exec.py")
        self.assertEqual(cmd[4:6], ["--membind=0", "--"])
        self.assertEqual(Path(cmd[9]).name, "run_native_moe_compare.py")
        trial = "multi_tail2_next_event_guard_margin_combo_hits"
        group = self.root / "token128" / f"parallel2_{trial}"
        for flag, value in {
            "--npu": "1",
            "--case": "native",
            "--host-cpus": "63,62",
            "--port": "8178",
            "--timing-port": "18178",
            "--max-tokens": "128",
            "--prefetch-experts": "2",
            "--warmup-requests": "5",
            "--requests": "2",
            "--expert-host-allocator": "acl_legacy",
            "--parallel-trial": trial,
            "--output-dir": str(group),
        }.items():
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        for flag in ("--skip-profile", "--guard-audit", "--mtp-row-audit", "--parallel-demand"):
            self.assertEqual(cmd.count(flag), 1)
        self.analyze.assert_called_once_with(group / "native")
        self.assertEqual((self.root / "summary.txt").read_text(encoding="utf-8"), self.stdout.getvalue())
        self.assertIn("audit complete", self.stdout.getvalue())

    def test_auto_cpus_respect_node_allowed_set_and_smt(self):
        for cpu, node, core in ((0, 0, 0), (1, 0, 1), (2, 0, 1), (3, 0, 3), (4, 1, 4)):
            folder = self.base / f"cpu{cpu}"
            (folder / f"node{node}").mkdir(parents=True)
            topology = folder / "topology"
            topology.mkdir()
            (topology / "physical_package_id").write_text("0")
            (topology / "core_id").write_text(str(core))
        with patch.object(runner.os, "sched_getaffinity", create=True, return_value={0, 1, 2, 4}):
            self.assertEqual(runner.worker_cpus("auto", 0, self.base), "1,0")
            with self.assertRaises(ValueError):
                runner.worker_cpus("auto", 1, self.base)
            self.assertEqual(runner.worker_cpus("0,1", 0, self.base), "0,1")

    def test_tail_screen_launch_and_readback(self):
        module = SimpleNamespace(analyze=self.analyze)
        with (
            patch.object(runner, "worker_cpus", return_value="7,6"),
            patch.dict(sys.modules, {"analyze_native_tail_screen": module}),
            patch.object(runner, "ROOT", self.base),
        ):
            self.assertEqual(runner.main(["--npu", "1", "--numa", "0", "--tail-screen"]), 0)
            root = self.base / "bench_results/native_tail_screen_01"
            flags = self.launch.call_args.args[0]
            self.assertIn("--skip-profile", flags)
            self.assertIn("--guard-audit", flags)
            self.assertEqual(flags[-2:], ["--mtp-row-audit", "--tail-screen"])
            self.analyze.assert_called_once_with(root / "token128" / runner.GROUP / "native")
            self.assertEqual(runner.main(["--tail-screen", "--read", str(root)]), 0)
            self.launch.assert_called_once()
            self.assertEqual(self.analyze.call_count, 2)

    def test_existing_root_and_automatic_numbering(self):
        with patch.object(runner, "ROOT", self.base):
            first = runner.new_root(None)
            self.assertEqual(first, self.base / "bench_results/native_mtp_rows_01")
            with self.assertRaises(FileExistsError):
                runner.new_root(first)
            self.assertEqual(runner.new_root(None), first.with_name("native_mtp_rows_02"))

    def test_prefix_timeline_launch_and_readback(self):
        with (
            patch.object(runner, "worker_cpus", return_value="7,6"),
            patch.dict(sys.modules, {"verify_mtp_schedule": SimpleNamespace(report=self.analyze)}),
            patch.object(runner, "ROOT", self.base),
        ):
            self.assertEqual(runner.main(["--npu", "1", "--numa", "0", "--prefix-timeline"]), 0)
            root = self.base / "bench_results/native_prefix_timeline_01"
            flags = self.launch.call_args.args[0]
            for flag in ("--skip-profile", "--guard-audit", "--tail-screen", "--profile-only"):
                self.assertNotIn(flag, flags)
            self.assertEqual(flags[-2:], ["--mtp-row-audit", "--prefix-timeline"])
            self.assertEqual(flags[flags.index("--requests") + 1], "2")
            self.assertEqual(flags[flags.index("--warmup-requests") + 1], "5")
            self.assertEqual(flags[flags.index("--max-tokens") + 1], "128")
            self.analyze.assert_called_once_with(root / "token128" / runner.GROUP)
            self.assertEqual(runner.main(["--prefix-timeline", "--read", str(root)]), 0)
            self.launch.assert_called_once()
            self.assertEqual(self.analyze.call_count, 2)

    def test_prefix_timeline_excludes_tail_screen(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main([*self.args, "--tail-screen", "--prefix-timeline"])
        self.assertFalse(self.root.exists())
        self.launch.assert_not_called()

    def test_failure_keeps_log_and_skips_analysis(self):
        self.launch.side_effect = subprocess.CalledProcessError(1, ["launcher"])
        with (
            patch.object(runner, "worker_cpus", return_value="7,6"),
            patch("moe_numa_exec.shutil.which", return_value="/usr/bin/numactl"),
        ):
            self.assertEqual(runner.main(self.args), 1)
        self.assertEqual(self.launch.call_args.args[0][:2], ["numactl", "--membind=0"])
        self.analyze.assert_not_called()
        self.assertTrue((self.root / "run.log").is_file())
        summary = (self.root / "summary.txt").read_text(encoding="utf-8")
        self.assertIn("INCOMPLETE", summary)
        self.assertIn(str(self.root / "run.log"), summary)

    def test_read_only_and_no_launch(self):
        self.root.mkdir()
        summary = self.root / "summary.txt"
        summary.write_text("old report")
        with patch.object(runner, "worker_cpus") as cpus:
            self.assertEqual(runner.main(["--read", str(self.root)]), 0)
        cpus.assert_not_called()
        self.launch.assert_not_called()
        self.assertIn("audit complete", self.stdout.getvalue())
        self.analyze.assert_called_once_with(self.root / "token128" / runner.GROUP / "native")
        self.assertEqual(summary.read_text(), "old report")
        self.assertEqual(list(self.root.iterdir()), [summary])

    def test_invalid_launch_does_not_create_output(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main([*self.args, "--port", "18178"])
        self.assertFalse(self.root.exists())
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
