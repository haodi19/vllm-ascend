# SPDX-License-Identifier: Apache-2.0
"""CPU-only smoke tests for the offline window-study diagnosis."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_window as audit  # noqa: E402


class WindowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def record(self, suite, variant=audit.BASE, decode=4700000, stamp=1):
        path = self.root / suite / "token128" / variant / audit.TIMING
        path.parent.mkdir(parents=True)
        row = dict(
            decode_us=decode,
            output_latency_us=decode + 100,
            ttft_us=100,
            http_wall_us=decode + 200,
            tpot_us=decode / 127,
            usage={"completion_tokens": 128, "prompt_tokens": 5},
            content_chunks=54,
            request_start_epoch_us=1e15,
            digest="abc",
        )
        data = dict(
            requests=20,
            stream_samples=[row] * 20,
            output_match=True,
            physical_npu=0,
            parallel_trial=variant.removeprefix("parallel2_"),
            host_affinity={"planner": {"worker_cpu": 63}, "demand": {"worker_cpu": 62}},
        )
        path.write_text(json.dumps(data))
        os.utime(path, (stamp, stamp))
        return path

    def test_compare_history_and_logs(self):
        self.record("prior")
        current = self.record("now", decode=32900000, stamp=2)
        self.record("now", audit.WINDOW, stamp=3)
        current.with_name("inference.log").write_text("SpecDecoding metrics: Mean acceptance length: 2.45")
        current.with_name("command.json").write_text(
            json.dumps(["python", "-m", "vllm", "serve", "m", "--speculative-config", '{"method":"mtp"}'])
        )
        before = set(self.root.rglob("*"))
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["audit", str(self.root / "now")]),
            patch.object(audit, "snapshot") as snapshot,
            redirect_stdout(output),
        ):
            audit.main()
        snapshot.assert_called_once_with(0, {62, 63})
        self.assertIn("median_ratio=7.000x", output.getvalue())
        self.assertIn("accept_len median=2.45", output.getvalue())
        self.assertIn("--speculative-config", output.getvalue())
        self.assertEqual(before, set(self.root.rglob("*")))

    def test_invalid_rows(self):
        path = self.record("invalid")
        for key, value in (("tpot_us", 0), ("digest", "xyz"), ("http_wall_us", 1)):
            data = json.loads(path.read_text())
            data["stream_samples"][0][key] = value
            with (
                self.subTest(key=key),
                patch.object(Path, "read_text", return_value=json.dumps(data)),
                self.assertRaises(ValueError),
            ):
                audit.requests(path)

    def test_changed_prompt_and_single_outlier(self):
        a = audit.requests(self.record("a"))
        b = audit.requests(self.record("b"))
        b["stream_samples"][0]["usage"]["prompt_tokens"] = 6
        b["stream_samples"][1]["decode_us"] *= 100
        self.assertEqual(audit.compare(a, b), "output_usage_match=False median_ratio=1.000x")

    def test_no_driver(self):
        output = io.StringIO()
        with patch.object(audit.subprocess, "run", side_effect=FileNotFoundError), redirect_stdout(output):
            audit.snapshot(1, [])
        self.assertIn("board unavailable", output.getvalue())
