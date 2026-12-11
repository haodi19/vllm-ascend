# SPDX-License-Identifier: Apache-2.0
import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
spec = importlib.util.spec_from_file_location("overlap_suite", ROOT / "script/run_native_overlap_suite.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class HandoffOrder(unittest.TestCase):
    def test_six_way_controls_keep_same_cap_allocator_and_timing(self):
        args = SimpleNamespace(
            npu=3,
            port=8156,
            timing_port=18156,
            host_cpus="63,62",
            test_script=Path("test.sh"),
            expert_host_allocator="acl_legacy",
        )
        self.assertEqual(suite.DEFAULT_VARIANTS, ("baseline", "prefetch2", "input_overlap", "combined"))
        for cap, (serial, parallel) in enumerate(suite.SERIAL_PARALLEL_COMPARISONS, 1):
            self.assertIn(serial, suite.PAIR_VARIANTS)
            self.assertIn(parallel, suite.PAIR_VARIANTS)
            before = suite.command(args, 128, serial, Path("out"))
            after = suite.command(args, 128, parallel, Path("out"))
            self.assertEqual(before[before.index("--prefetch-experts") + 1], str(cap))
            self.assertEqual(after, before + ["--parallel-demand", "--parallel-completed-fastpath"])
            self.assertEqual(before[before.index("--expert-host-allocator") + 1], "acl_legacy")
            self.assertEqual(before[before.index("--requests") + 1], "20")

    def test_same_cap_timing_checks_each_pair_output_before_reporting_reduction(self):
        results, signatures = {}, {}
        for serial, parallel in suite.SERIAL_PARALLEL_COMPARISONS:
            for name, scale in ((serial, 1), (parallel, 0.9)):
                results[name] = {
                    key: {"raw": {"mean": value * scale}} for key, value in (("decode_ms", 100), ("tpot_ms", 10))
                }
                signatures[name] = ("same", "usage")
        report = suite.render_parallel_timing(results, signatures)
        self.assertEqual(report.count("+10.00%"), 6)
        signatures["parallel2_fast"] = ("different", "usage")
        report = suite.render_parallel_timing(results, signatures)
        self.assertEqual(report.count("NOT_COMPARABLE"), 2)
        self.assertEqual(report.count("+10.00%"), 4)
        del results["parallel3_fast"]
        self.assertNotIn("| prefetch3 |", suite.render_parallel_timing(results, signatures))

    def test_suite_uses_native_and_independent_controls(self):
        args = SimpleNamespace(npu=6, port=8156, timing_port=18156, host_cpus="none", test_script=Path("test.sh"))
        for variant, (cap, enabled) in suite.VARIANTS.items():
            cmd = suite.command(args, 128, variant, Path("result"))
            self.assertEqual(cmd[cmd.index("--case") + 1], "native")
            self.assertEqual(cmd[cmd.index("--prefetch-experts") + 1], str(cap))
            self.assertEqual("--overlap-input-quant" in cmd, enabled)

    def test_summary_rejects_cross_group_output_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for variant in ("baseline", "input_overlap"):
                path = root / "token5" / variant / "native"
                path.mkdir(parents=True)
                row = dict(
                    output_match=True,
                    stream_samples=[dict(digest=variant, usage={"completion_tokens": 5})] * 20,
                    timing={key: {"raw": {"mean": 1}} for key in ("decode_ms", "tpot_ms")},
                )
                (path / "timing_result.json").write_text(json.dumps(row))
            with patch.object(suite, "rebuild", return_value="Host gaps and bubble report"):
                self.assertFalse(suite.summarize(root))
            self.assertIn("OUTPUT_USAGE_MATCH=False", (root / "summary.txt").read_text())

    def test_summary_distinguishes_insufficient_groups_from_mismatch(self):
        for variants, expected in ((["prefetch2"], "NOT_CHECKED"), (["baseline", "prefetch2"], "True")):
            with self.subTest(variants=variants), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for variant in variants:
                    path = root / "token5" / variant / "native"
                    path.mkdir(parents=True)
                    row = dict(
                        output_match=True,
                        stream_samples=[dict(digest="same", usage={"completion_tokens": 5})] * 20,
                        timing={key: {"raw": {"mean": 1}} for key in ("decode_ms", "tpot_ms")},
                    )
                    (path / "timing_result.json").write_text(json.dumps(row))
                with patch.object(suite, "rebuild", return_value="Host gaps and bubble report"):
                    suite.summarize(root)
                report = (root / "summary.txt").read_text()
                self.assertIn(f"OUTPUT_USAGE_MATCH={expected};", report)
                self.assertNotIn("Different outputs", report)

    def test_prepare_is_between_publish_and_strict_wait(self):
        tree = ast.parse((ROOT / "vllm_ascend/expert_offload/host_sync.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MteHostDispatcher")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "launch")
        scope = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "launch", "exec"), scope)
        for enabled in (False, True):
            order = []

            class Stream:
                @property
                def npu_stream(self, events=order):
                    events.append("drain")
                    return 7

            dispatcher = SimpleNamespace(
                _publish_task=lambda *a, order=order: order.append("publish") or (0, 7, 10, 20),
                _completion_address=lambda *a: 11,
                wait=lambda *a, order=order: order.append("strict_wait"),
                manager=SimpleNamespace(offload_config=SimpleNamespace()),
            )
            scope["launch"](
                dispatcher, Stream(), None, (), (lambda order=order: order.append("prepare")) if enabled else None
            )
            self.assertEqual(
                order, ["publish", "prepare", "drain", "strict_wait"] if enabled else ["publish", "strict_wait"]
            )


if __name__ == "__main__":
    unittest.main()
