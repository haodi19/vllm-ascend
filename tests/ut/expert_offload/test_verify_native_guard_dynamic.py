# SPDX-License-Identifier: Apache-2.0
"""Exercise both orders using saved-request fixtures, without a service or NPU."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import run_native_moe_compare as runner  # noqa: E402
import run_native_overlap_suite as suite  # noqa: E402
import verify_native_guard_dynamic as verify  # noqa: E402

FIXED, DYNAMIC = suite.GUARD_DYNAMIC_STUDY


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def write_group(root, name, index=0, *, audit=True):
    folder = root / "token128" / name / "native"
    folder.mkdir(parents=True)
    dynamic = name == DYNAMIC
    cmd = runner.service_command(
        (suite.ROOT / "script/test_graph2.sh").read_text(encoding="utf-8"),
        "native",
        folder / "libsync.so",
        8176,
        host_cpus=(63, 62),
        prefetch_experts=2,
        parallel_demand=True,
        completed_fastpath=True,
        expert_host_allocator="acl_legacy",
        parallel_trial=suite.PARALLEL_TRIALS[name][1],
        guard_audit_dir=folder if audit else None,
    )
    if audit:
        counts = dict(
            pairs=1,
            requested=4,
            prefetched=1 if dynamic else 2,
            loaded=1,
            reloaded=0,
            changed=0,
            peak_hits=1,
            margin_hits=1,
            wins=0,
            losses=0,
        )
        if dynamic:
            counts.update(eligible=1, reduced=1, skipped_needed=0)
        else:
            counts["budget"] = [1] + [0] * 39
        save(folder / "guard_audit.json", counts)
    save(folder / "command.json", cmd)
    save(folder / "run_status.json", {"exit_code": 0})
    tpot = (40, 39, 37, 38)[index] * 1000
    decode = tpot * 127
    rows = []
    for i in range(20):
        start = 1_700_000_000_000_000 + index * 2_000_000_000 + i * 50_000_000
        rows.append(
            {
                "digest": "identical",
                "usage": {"prompt_tokens": 5, "completion_tokens": 128, "total_tokens": 133},
                "request_start_epoch_us": start,
                "request_end_epoch_us": start + decode + 2000,
                "decode_us": decode,
                "ttft_us": 1000,
                "tpot_us": tpot,
                "output_latency_us": decode + 1000,
                "http_wall_us": decode + 2000,
            }
        )
    save(
        folder / "timing_result.json",
        {
            "case": "native",
            "physical_npu": 1,
            "parallel_trial": name.removeprefix("parallel2_"),
            "expert_host_allocator": "acl_legacy",
            "host_affinity": {"planner": {"worker_cpu": 63}, "demand": {"worker_cpu": 62}, "idle_mode": "yield"},
            "instrumentation": {"mode": "disabled_at_launch"},
            "output_match": True,
            "requests": 20,
            "stream_samples": rows,
        },
    )
    return folder


class VerifyDynamicTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_load_checks_trial_and_evidence(self):
        for name, change in ((DYNAMIC, {"skipped_needed": 2}), (FIXED, {"budget": [0]})):
            with self.subTest(name=name):
                folder = write_group(self.root, name)
                self.assertEqual(verify.load_group(self.root, name, require_audit=True).tpot, 40)
                audit = folder / "guard_audit.json"
                save(audit, {**json.loads(audit.read_text(encoding="utf-8")), **change})
                with self.assertRaises(ValueError):
                    verify.load_group(self.root, name)

    def test_load_rejects_failed_incomplete_or_wrong_config(self):
        folder = write_group(self.root, DYNAMIC)
        save(folder / "run_status.json", {"exit_code": 1})
        with self.assertRaises(ValueError):
            verify.load_group(self.root, DYNAMIC)
        save(folder / "run_status.json", {"exit_code": 0})
        timing = folder / "timing_result.json"
        data = json.loads(timing.read_text(encoding="utf-8"))
        save(timing, {**data, "stream_samples": data["stream_samples"][:-1]})
        with self.assertRaises(ValueError):
            verify.load_group(self.root, DYNAMIC)
        save(timing, data)
        path = folder / "command.json"
        command = json.loads(path.read_text(encoding="utf-8"))
        pos = command.index("--additional-config") + 1
        config = json.loads(command[pos])
        config["expert_offload_config"]["native_guard_dynamic"] = False
        command[pos] = json.dumps(config)
        save(path, command)
        with self.assertRaises(ValueError):
            verify.load_group(self.root, DYNAMIC)

    def test_reject_out_of_order_requests(self):
        folder = write_group(self.root, FIXED)
        timing = folder / "timing_result.json"
        data = json.loads(timing.read_text(encoding="utf-8"))
        rows = data["stream_samples"]
        rows[5], rows[6] = rows[6], rows[5]
        save(timing, data)
        with self.assertRaisesRegex(ValueError, "request times"):
            verify.load_group(self.root, FIXED)

    def test_read_with_historical_timing_only_reverse_order(self):
        forward, reverse = self.root / "forward", self.root / "reverse"
        write_group(forward, FIXED, 0)
        write_group(forward, DYNAMIC, 1)
        write_group(reverse, DYNAMIC, 2, audit=False)
        write_group(reverse, FIXED, 3, audit=False)
        self.assertIsNone(verify.load_group(reverse, DYNAMIC).counts)
        with self.assertRaises(ValueError):
            verify.load_group(reverse, DYNAMIC, require_audit=True)
        args = ["verify", "--read", str(forward), str(reverse)]
        with patch.object(verify.subprocess, "run") as start, redirect_stdout(io.StringIO()) as output:
            with patch.object(sys, "argv", args):
                verify.main()
            with (
                patch.object(sys, "argv", [*args, "--max-tpot", "39"]),
                self.assertRaisesRegex(SystemExit, "INCOMPLETE"),
            ):
                verify.main()
            start.assert_not_called()
        report = output.getvalue()
        self.assertIn("TPOT 39.000 → 38.000", report)
        self.assertEqual(report.count("独立诊断"), 1)
        self.assertFalse((forward / "summary.txt").exists())

    def test_reject_overlap_wrong_order_different_setup_or_output(self):
        results = []
        for i, name in enumerate((FIXED, DYNAMIC, DYNAMIC, FIXED)):
            root = self.root / str(i)
            write_group(root, name, i)
            results.append(verify.load_group(root, name))
        a, b, c, d = results
        for invalid in (
            [a, b, c],
            [a, b, d, c],
            [a, b, replace(c, begin=b.end - 1), d],
            [a, b, c, replace(d, signature=("other", d.signature[1]))],
            [a, b, c, replace(d, config={**d.config, "npu": 2})],
        ):
            with self.assertRaises(ValueError):
                verify.compare(invalid)

    def test_reverse_flag_changes_actual_suite_order(self):
        args = ["suite", "--npu", "1", "--output-root", str(self.root), "--guard-reverse"]
        with patch.object(sys, "argv", args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            suite.main()
        (self.root / "summary.txt").write_text("", encoding="utf-8")
        with (
            patch.object(sys, "argv", [*args, "--guard-dynamic-study"]),
            patch.object(suite, "run_group", return_value=0) as start,
            patch.object(suite, "summarize", return_value=True),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(suite.main(), 0)
        self.assertEqual([call.args[2] for call in start.call_args_list], [DYNAMIC, FIXED])
        for call in start.call_args_list:
            self.assertIn("--skip-profile", call.args[4])
            self.assertIn("--guard-audit", call.args[4])

    def test_live_limit_stops_before_reverse_and_normal_run_completes(self):
        def launch(cmd, *, cwd, check):
            self.assertTrue(check)
            self.assertIn("--membind=1", cmd)
            directory = Path(cmd[cmd.index("--output-root") + 1])
            if "--guard-reverse" in cmd:
                write_group(directory, DYNAMIC, 2)
                write_group(directory, FIXED, 3)
            else:
                write_group(directory, FIXED, 0)
                write_group(directory, DYNAMIC, 1)

        args = ["verify", "--npu", "1", "--numa", "1", "--host-cpus", "63,62"]
        with (
            patch.object(verify, "resolve_host_cpus", return_value=(63, 62)),
            patch.object(verify, "snapshot"),
            patch.object(verify.subprocess, "run", side_effect=launch) as start,
            redirect_stdout(io.StringIO()),
        ):
            stopped = self.root / "slow"
            with (
                patch.object(sys, "argv", [*args, "--output-root", str(stopped), "--max-tpot", "39"]),
                self.assertRaisesRegex(SystemExit, "INCOMPLETE"),
            ):
                verify.main()
            self.assertEqual(start.call_count, 1)
            self.assertFalse((stopped / "summary.txt").exists())
            complete = self.root / "normal"
            with patch.object(sys, "argv", [*args, "--output-root", str(complete), "--max-tpot", "40"]):
                verify.main()
            self.assertEqual(start.call_count, 3)
            self.assertIn("TPOT 39.000 → 38.000", (complete / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
