# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import shlex
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("repro", ROOT / "script/run_native_1125_repro.py")
REPRO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPRO)


class HistoricalLaunchTest(unittest.TestCase):
    def test_preserve_workload_remove_new_optimizations(self):
        config = {
            "expert_offload_config": {
                "native_parallel_demand": True,
                "native_overlap_input_quant": True,
                "host_sync_worker_cpu": 7,
                "expert_prefetch_num": 8,
                "num_device_experts": 24,
                "hot_experts_file": "rank.json",
            }
        }
        source = "vllm serve /models/model --seed 1024 --additional-config " + shlex.quote(json.dumps(config))
        words = shlex.split(REPRO.launch_source(source, ROOT))
        result = json.loads(words[words.index("--additional-config") + 1])["expert_offload_config"]
        self.assertEqual(result["expert_prefetch_num"], 1)
        self.assertEqual(result["num_device_experts"], 24)
        self.assertNotIn("native_parallel_demand", result)
        self.assertNotIn("native_overlap_input_quant", result)
        self.assertNotIn("host_sync_worker_cpu", result)
        self.assertEqual(result["hot_experts_file"], str((ROOT / "rank.json").resolve()))
        self.assertEqual(words[:5], ["vllm", "serve", "/models/model", "--seed", "1024"])

    def test_missing_launch_fails(self):
        with self.assertRaises(ValueError):
            REPRO.launch_source("echo no model", ROOT)


if __name__ == "__main__":
    unittest.main()
