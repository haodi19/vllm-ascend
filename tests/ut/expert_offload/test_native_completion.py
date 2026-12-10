# SPDX-License-Identifier: Apache-2.0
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
from run_native_moe_compare import service_command  # noqa: E402
from run_native_overlap_suite import append_completion_diagnosis, command  # noqa: E402

try:
    import _vllm_ascend_lrc as NATIVE
except ImportError:
    NATIVE = None

SPEC = importlib.util.spec_from_file_location("completion_config", ROOT / "vllm_ascend/expert_offload/native_update.py")
CONFIG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONFIG)


class CompletionConfigTest(unittest.TestCase):
    @unittest.skipUnless(NATIVE is not None, "requires CPU lrc extension")
    def test_constructor_and_fork_preserve_immutable_mode(self):
        original = NATIVE.NativeTransfers([[1]], [[2]], [1], 0, "", True)
        self.assertEqual(original.completion_mode, "stream_sync")
        query = NATIVE.NativeTransfers([[1]], [[2]], [1], 0, "", True, "stream_query")
        self.assertEqual(query.fork_stream(3).completion_mode, "stream_query")
        with self.assertRaises(AttributeError):
            query.completion_mode = "stream_sync"
        with self.assertRaises(ValueError):
            NATIVE.NativeTransfers([[1]], [[2]], [1], 0, "", True, "invalid")

    def test_diagnosis_appends_to_summary_and_preserves_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "summary.txt").write_text("existing timing\n", encoding="utf-8")
            result = SimpleNamespace(returncode=1, stdout="valid partial diagnostic\n", stderr="missing profile\n")
            with patch("run_native_overlap_suite.subprocess.run", return_value=result):
                self.assertFalse(append_completion_diagnosis(root))
            text = (root / "summary.txt").read_text(encoding="utf-8")
            self.assertTrue(text.startswith("existing timing\n"))
            self.assertIn("valid partial diagnostic", text)
            self.assertIn("missing profile", text)

    def test_default_and_opt_in_configuration(self):
        good = dict(
            host_update_backend="native", host_sync_backend="mte", cache_policy_backend="cpp", cache_policy_enabled=True
        )
        CONFIG.validate_native_update_config(good)
        CONFIG.validate_native_update_config(dict(good, native_completion_mode="stream_query"))
        for change in (
            dict(host_update_backend="python"),
            dict(host_update_backend="native_full"),
            dict(host_update_backend="native_pipeline"),
            dict(native_reference_serial=True),
            dict(native_completion_mode="unknown"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                CONFIG.validate_native_update_config(good | {"native_completion_mode": "stream_query"} | change)

    def test_service_resets_stale_mode_and_preserves_workload(self):
        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        original = service_command(source, "native", Path("lib.so"), 8156)
        query = service_command(source, "native", Path("lib.so"), 8156, completion_mode="stream_query")
        index = query.index("--additional-config") + 1
        a, b = json.loads(original[index]), json.loads(query[index])
        self.assertEqual(a["expert_offload_config"].pop("native_completion_mode"), "stream_sync")
        self.assertEqual(b["expert_offload_config"].pop("native_completion_mode"), "stream_query")
        self.assertEqual(a, b)
        for mode in ("python", "native_full", "native_pipeline"):
            with self.assertRaises(ValueError):
                service_command(source, mode, Path("lib.so"), 8156, completion_mode="stream_query")

    def test_suite_changes_only_completion_and_selected_parallelism(self):
        args = SimpleNamespace(npu=3, port=8156, timing_port=18156, host_cpus="none", test_script=Path("test.sh"))
        for old, new in (
            ("baseline", "query1"),
            ("prefetch2", "query2"),
            ("parallel1", "parallel_query1"),
            ("parallel2", "parallel_query2"),
        ):
            a, b = command(args, 128, old, Path("out")), command(args, 128, new, Path("out"))
            self.assertEqual(b[-2:], ["--completion-mode", "stream_query"])
            self.assertEqual(a, b[:-2])


if __name__ == "__main__":
    unittest.main()
