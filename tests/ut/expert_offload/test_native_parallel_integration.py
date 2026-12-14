# SPDX-License-Identifier: Apache-2.0
"""Capture ordering and signed-gap/dual-stream statistics regression."""

import ast
import contextlib
import importlib.util
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
from native_parallel_profile import analyze_parallel, host_pairs  # noqa: E402
from run_native_overlap_suite import command  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "parallel_update_config", ROOT / "vllm_ascend/expert_offload/native_update.py"
)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class ParallelIntegration(unittest.TestCase):
    def test_completed_fastpath_is_opt_in_and_rejects_serial(self):
        from run_native_moe_compare import service_command

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        configs = []
        for enabled in (False, True):
            cmd = service_command(
                source, "native", Path("test.so"), 8156, parallel_demand=True, completed_fastpath=enabled
            )
            cfg = json.loads(cmd[cmd.index("--additional-config") + 1])["expert_offload_config"]
            runtime.validate_native_update_config(cfg)
            self.assertEqual(cfg.pop("native_parallel_completed_fastpath"), enabled)
            configs.append(cfg)
        self.assertEqual(*configs)
        for change in (dict(native_parallel_demand=False), dict(native_parallel_completed_fastpath=1)):
            with self.assertRaises(ValueError):
                runtime.validate_native_update_config(
                    dict(configs[0], native_parallel_completed_fastpath=True) | change
                )
        with self.assertRaises(ValueError):
            service_command(source, "native", Path("test.so"), 8156, completed_fastpath=True)

    def test_parallel_affinity_is_opt_in_and_reaches_second_worker(self):
        tree = ast.parse((ROOT / "vllm_ascend/expert_offload/host_sync.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MteHostDispatcher")
        init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        branch = next(
            node
            for node in init.body
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "demand_worker"
        )
        for demand, selected in ((False, 7), (True, 9), (True, -1)):
            config = SimpleNamespace(host_sync_worker_cpu=7, host_sync_demand_cpu=selected)
            values = dict(demand_worker=demand, manager=SimpleNamespace(offload_config=config))
            exec(compile(ast.Module(body=[branch], type_ignores=[]), "worker_config", "exec"), values)
            self.assertEqual(values["worker_config"].host_sync_worker_cpu, selected if demand else 7)
            if demand:
                self.assertEqual(values["worker_config"].host_sync_idle_mode, "yield")

    def test_parallel_binding_launch_and_validation(self):
        from run_native_moe_compare import service_command

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        for cpus in (None, (7, 9)):
            cmd = service_command(source, "native", Path("test.so"), 8156, cpus, parallel_demand=True)
            config = json.loads(cmd[cmd.index("--additional-config") + 1])["expert_offload_config"]
            self.assertEqual(config["host_sync_worker_cpu"], -1 if cpus is None else 7)
            self.assertEqual(config["host_sync_demand_cpu"], -1 if cpus is None else 9)
            self.assertEqual(config["host_sync_dma_cpu"], -1)
            runtime.validate_native_update_config(config)
        for change in (
            dict(host_sync_demand_cpu=True),
            dict(host_sync_demand_cpu=-2),
            dict(host_sync_demand_cpu=7),
            dict(native_parallel_demand=False),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                runtime.validate_native_update_config(dict(config, **change))

    def test_manager_closes_both_workers_before_transport(self):
        tree = ast.parse((ROOT / "vllm_ascend/expert_offload/expert_offload_manager.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ExpertOffloadManager")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "close")
        method.returns = None
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "manager_close", "exec"), namespace)
        log = []
        manager = SimpleNamespace(
            _host_dispatcher=SimpleNamespace(close=lambda: log.append("prefetch")),
            _parallel_demand_dispatcher=SimpleNamespace(close=lambda: log.append("demand")),
            _callback_timing=SimpleNamespace(close=lambda: log.append("timing")),
            h2d_transport=SimpleNamespace(
                synchronize=lambda stream: log.append("sync"), close=lambda: log.append("transport")
            ),
            load_stream=object(),
        )
        namespace["close"](manager)
        self.assertEqual(log, ["prefetch", "demand", "timing", "sync", "transport"])

    def test_config_does_not_enable_incompatible_modes(self):
        good = dict(
            host_update_backend="native",
            host_sync_backend="mte",
            cache_policy_backend="cpp",
            cache_policy_enabled=True,
            expert_prefetch_enabled=True,
            host_sync_diagnose_prefetch_wait_at_join=True,
            native_parallel_demand=True,
        )
        runtime.validate_native_update_config(good)
        for delta in (
            dict(host_update_backend="python"),
            dict(host_update_backend="native_pipeline"),
            dict(native_overlap_input_quant=True),
            dict(expert_prefetch_enabled=False),
            dict(expert_predictor="mode2_har"),
            dict(native_parallel_demand=1),
        ):
            with self.assertRaises(ValueError):
                runtime.validate_native_update_config(dict(good, **delta))

    def test_demand_publish_precedes_join_and_only_final_mapping_written(self):
        log = []

        class Buffer:
            shape = (3, 8)

            def __init__(self, name):
                self.name = name

            def __getitem__(self, key):
                return self

            def copy_(self, source, **kwargs):
                log.append(self.name)

            def to(self, **kwargs):
                return self

        instance = runtime.NativeUpdateRuntime.__new__(runtime.NativeUpdateRuntime)
        stream = SimpleNamespace(wait_event=lambda e: log.append("main_join"))
        instance.torch = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: stream), float32="float32")
        prefetch = SimpleNamespace(
            deferred_prefetch={1: ("token",)},
            deferred_waits={"token": (None, 7)},
            native_tasks={7: "prefetch_task"},
            finish_prefetch_at_join=lambda *a, **kw: log.append("gate_and_prefetch_wait") or "done",
        )
        demand = SimpleNamespace(launch=lambda *a: log.append("demand_publish_and_wait"))
        instance.manager = SimpleNamespace(
            _host_dispatcher=prefetch,
            _parallel_demand_dispatcher=demand,
            _prefetch_state_lock=contextlib.nullcontext(),
            _prefetch_layer_npu_event={},
            topk_ids_h=Buffer("demand_ids"),
            topk_weights_h=Buffer("demand_scores"),
            log2phy_h=Buffer("old_map_d2h"),
            log2phy_np=object(),
            moe_layers=[None, object()],
            offload_config=SimpleNamespace(cache_router_weight=1),
        )
        instance.update_parallel(1, Buffer("ids"), Buffer("scores"), Buffer("final_map_h2d"))
        self.assertEqual(
            log,
            [
                "gate_and_prefetch_wait",
                "demand_ids",
                "demand_scores",
                "old_map_d2h",
                "demand_publish_and_wait",
                "main_join",
                "final_map_h2d",
            ],
        )
        self.assertEqual(demand.parallel_prefetch_task, "prefetch_task")

    def test_pairing_retains_negative_gaps(self):
        rows = [
            dict(kind="prefetch", layer=1, start=Decimal(0), end=Decimal(100)),
            dict(kind="reactive", layer=1, start=Decimal(40), end=Decimal(200)),
        ]
        pair = host_pairs(rows)["prefetch->reactive"]
        self.assertEqual(pair["signed_gap"]["mean_us"], -60)
        self.assertEqual(pair["overlap"]["mean_us"], 60)
        self.assertEqual(pair["overlapping_pairs"], 1)

    def test_stream_union_counts_only_intervals_idle_on_both_streams(self):
        events = [dict(ph="M", name="process_name", pid=2, args={"name": "Ascend Hardware"})]
        for role, tid in (("prefetch", 56), ("demand", 60)):
            events.extend(
                [
                    dict(ph="M", name="thread_name", pid=2, tid=tid, args={"name": f"Stream {tid}"}),
                    dict(
                        ph="X",
                        name=f"moe_offload/loading_stream|schema=1|stream_id={tid}|device=0|role={role}",
                        pid=1,
                        tid=1,
                        ts=0,
                        dur=1,
                    ),
                ]
            )
        for kind, tid, start, end in (("prefetch", 10, 0, 100), ("reactive", 11, 40, 120)):
            events.append(
                dict(
                    ph="X",
                    name=f"moe_offload/host_callback|kind={kind}|layer=1|call={tid}",
                    pid=1,
                    tid=tid,
                    ts=start,
                    dur=end - start,
                )
            )
        for tid, start, end in ((56, 0, 20), (56, 60, 80), (60, 10, 70), (60, 100, 120)):
            events.append(dict(ph="X", name="MEMCPY_ASYNC", pid=2, tid=tid, ts=start, dur=end - start))
        events.append(
            dict(
                ph="X",
                pid=1,
                tid=11,
                ts=119,
                dur=1,
                name="moe_offload/parallel_execution|kind=reactive|layer=1|planned_inflight=1|copied_inflight=0|"
                "slot_fallback=0|reused_inflight=1|demand_loads=2",
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            trace.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            scan, details = analyze_parallel(trace, {"host_gaps": ["old"]}, Mock())
            events[-1]["name"] += "|parallel=1|call=3"
            hosts = [e for e in events if e["name"].startswith("moe_offload/host_callback|")]
            for i, event in enumerate(hosts, 2):
                event["name"] = event["name"].partition("|call=")[0] + f"|call={i}|parallel=1"
            events.extend(
                [
                    dict(hosts[1], name="moe_offload/host_callback|kind=reactive|layer=0|call=1", ts=-10, dur=5),
                    dict(
                        hosts[0],
                        name="moe_offload/host_callback|kind=prefetch|layer=2|call=4|parallel=1",
                        ts=130,
                        dur=20,
                    ),
                ]
            )
            for event in events:
                if "ts" in event:
                    event["ts"] += 10
            trace.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            recovered, _ = analyze_parallel(trace, {}, Mock())
            result = recovered["parallel_demand"]
            self.assertEqual(result["execution"]["excluded_tail_call"], 4)
            self.assertEqual(result["pairs"]["prefetch->reactive"]["unmatched"], 1)
            self.assertEqual(result["pairs"]["prefetch->reactive"]["overlapping_pairs"], 1)
            self.assertEqual(result["pairs"]["reactive->prefetch"]["signed_gap"]["count"], 2)
            events[-1]["name"] = events[-1]["name"].replace("call=4", "call=6")
            trace.write_text(json.dumps(events), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no verified trailing"):
                analyze_parallel(trace, {}, Mock())
            trace.write_text(json.dumps([e for e in events if "parallel_execution" not in e["name"]]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "parallel demand identities"):
                analyze_parallel(trace, {}, Mock())
        rows = [json.loads(line.split(" ", 1)[1]) for line in details.splitlines()]
        self.assertEqual([row["kept"]["mean"] for row in rows], [40, 30, 20])
        self.assertEqual(scan["host_gaps"], [])

    def test_suite_only_parallel_variant_adds_switch(self):
        args = SimpleNamespace(npu=6, port=8156, timing_port=18156, host_cpus="none", test_script=Path("test.sh"))
        for variant in (
            "baseline",
            "prefetch2",
            "parallel1",
            "parallel1_fast",
            "parallel2",
            "parallel2_fast",
            "parallel3",
            "parallel3_fast",
        ):
            cmd = command(args, 5, variant, Path("out"))
            self.assertEqual("--parallel-demand" in cmd, variant.startswith("parallel"))
            self.assertEqual(
                "--parallel-completed-fastpath" in cmd,
                variant in ("parallel1_fast", "parallel2_fast", "parallel3_fast"),
            )
            self.assertNotIn("--overlap-input-quant", cmd)
            if variant.startswith("parallel3"):
                self.assertEqual(cmd[cmd.index("--prefetch-experts") + 1], "3")


if __name__ == "__main__":
    unittest.main()
