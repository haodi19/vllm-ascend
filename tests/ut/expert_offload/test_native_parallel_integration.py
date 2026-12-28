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

import torch
import torch.nn.functional as F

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
    def test_target_router_scores_change_only_learned_graph_predictions(self):
        tree = ast.parse((ROOT / "vllm_ascend/expert_offload/expert_offload_manager.py").read_text(encoding="utf-8"))
        method = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "predict_next_layer_experts_npu"
        )
        context = SimpleNamespace(capturing=True)
        namespace = dict(
            torch=torch,
            F=F,
            _EXTRA_CTX=context,
            get_forward_context=lambda: SimpleNamespace(input_ids=torch.tensor([0, 1, 1])),
        )
        selector = ast.parse((ROOT / "vllm_ascend/ops/fused_moe/experts_selector.py").read_text(encoding="utf-8"))
        scoring = next(
            f for f in selector.body if isinstance(f, ast.FunctionDef) and f.name == "_expert_routing_scores"
        )
        exec(compile(ast.Module(body=[scoring, method], type_ignores=[]), "predict", "exec"), namespace)
        predict = namespace[method.name]
        hidden = torch.tensor([[1.0, 0.5, -0.5], [0.3, 0.8, 0.1], [0.9, 0.4, 0.0]])
        bias = torch.tensor([0.0, 0.0, 2.0])
        gate = SimpleNamespace(e_score_correction_bias=bias, tid2eid=None)
        manager = SimpleNamespace(
            moe_layers=[None, SimpleNamespace(gate=gate)],
            _gate_weights_npu=[None, torch.eye(3)],
            prefetch_tokens=3,
            topk=2,
            _reported_prediction_scoring=False,
        )
        original = predict(manager, 0, hidden)
        torch.testing.assert_close(original, tuple(hidden.softmax(dim=-1).topk(2)))
        manager._native_update = SimpleNamespace(guard_columns=1)
        expanded = predict(manager, 0, hidden)
        for full, primary in zip(expanded, original):
            torch.testing.assert_close(full[:, : manager.topk], primary)
        self.assertEqual(expanded[1].shape, (3, 3))
        manager._gate_weights_npu[1] = torch.eye(12)
        manager.topk = 6
        logits = torch.arange(36, dtype=torch.float32).reshape(3, 12) / 10
        for width in (2, 4):
            manager._native_update.guard_columns = width
            scores, ids = predict(manager, 0, logits)
            self.assertEqual(ids.shape, (3, 6 + width))
            torch.testing.assert_close((scores[:, :7], ids[:, :7]), tuple(logits.softmax(dim=-1).topk(7)))
        manager._gate_weights_npu[1] = torch.eye(3)
        manager.topk = 2
        context.capturing = False
        torch.testing.assert_close(predict(manager, 0, hidden), original)
        context.capturing = True
        manager._native_update.guard_columns = 0
        # One high peak wins under max, repeated strong scores win under sum.
        namespace["logger"] = SimpleNamespace(info_once=lambda *_: None)
        manager._sum_prefetch_scores = True
        rows = torch.tensor([[4.0, 1.0, 0.0], [0.0, 3.0, 1.0], [0.0, 3.0, 1.0]])
        weights, same_ids = predict(manager, 0, rows)
        probs = rows.softmax(dim=-1)
        self.assertEqual(probs.max(dim=0).values.argmax().item(), 0)
        torch.testing.assert_close(same_ids, probs.topk(2).indices)
        torch.testing.assert_close(weights, probs.sum(dim=0)[same_ids])
        self.assertEqual(same_ids.flatten()[weights.argmax()].item(), 1)
        torch.testing.assert_close(predict(manager, 0, rows[:1]), tuple(probs[:1].topk(2)))
        context.capturing = False
        torch.testing.assert_close(predict(manager, 0, hidden), original)
        context.capturing = True
        manager._sum_prefetch_scores = False
        for method, scores in (
            ("sqrtsoftplus", F.softplus(hidden).sqrt()),
            ("sigmoid", hidden.sigmoid()),
            ("softmax", hidden.softmax(dim=-1)),
        ):
            manager._prediction_scoring = method
            result = predict(manager, 0, hidden)
            torch.testing.assert_close(result, tuple((scores + bias).topk(2)))
            self.assertEqual(result[1][:, 0].tolist(), [2, 2, 2])
        self.assertTrue(manager._reported_prediction_scoring)
        context.capturing = False
        torch.testing.assert_close(predict(manager, 0, hidden), original)
        context.capturing = True
        gate.e_score_correction_bias = None
        with self.assertRaisesRegex(ValueError, "bias"):
            predict(manager, 0, hidden)
        manager._sum_prefetch_scores = True
        manager._native_update.guard_columns = 1
        gate.tid2eid = torch.tensor([[1, 2], [0, 2]])
        weights, experts = predict(manager, 0, hidden[:2])
        torch.testing.assert_close(experts, gate.tid2eid)
        torch.testing.assert_close(weights, torch.full((2, 2), 0.5))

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

    def test_split_wait_capture_requires_both_waits_in_order(self):
        tree = ast.parse((ROOT / "vllm_ascend/expert_offload/host_sync.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MteHostDispatcher")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "launch")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "launch", "exec"), namespace)
        log = []
        dispatcher = SimpleNamespace(
            parallel_prefetch_task=object(),
            w13_ready=[SimpleNamespace(data_ptr=lambda: 2)],
            _publish_task=lambda *args: (0, 1, 3, 4),
            _completion_address=lambda slot, request: request + 512,
            wait=lambda *args: log.append(args),
        )

        def capture(*phases):
            def callback(**waits):
                for key in phases:
                    waits[key]()

            namespace["launch"](dispatcher, SimpleNamespace(npu_stream=1), None, (), callback, split_w13=True)

        capture("wait_w13", "wait_w2")
        self.assertEqual(log, [(1, 2, 4), (1, 515, 4)])
        for order in ((), ("wait_w13",), ("wait_w2",), ("wait_w13", "wait_w13"), ("wait_w13", "wait_w2", "wait_w2")):
            with self.assertRaises(RuntimeError):
                capture(*order)
        dispatcher.parallel_prefetch_task = None
        with self.assertRaisesRegex(RuntimeError, "paired demand"):
            capture("wait_w13", "wait_w2")

    def test_parallel_link_preserves_legacy_arguments_and_consumes_pair_once(self):
        tree = ast.parse((ROOT / "vllm_ascend/expert_offload/host_sync.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MteHostDispatcher")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_publish_task")
        namespace = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "publish_task", "exec"), namespace)
        for fast, reuse, staged, fence, layer, extra in (
            (False, False, False, "off", 1, ()),
            (True, False, False, "off", 1, (False, True)),
            (True, True, False, "off", 1, (False, True, True)),
            (True, False, True, "off", 1, (False, True, False, True)),
            (True, False, False, "full", 1, (False, True, False, False, True, False, False)),
            (True, False, False, "weights", 1, (False, True, False, False, True, False, True)),
            (True, False, False, "weights", 3, (False, True)),
        ):
            with self.subTest(fast=fast, reuse=reuse, staged=staged, fence=fence, layer=layer):
                native = Mock(parallel_demand=True, completed_fastpath=fast, reuse_plan=reuse, stage_copy=staged)
                native.layer_fence = fence
                native.extra_layers = {1}
                native.native.link_native_parallel_tasks.return_value = SimpleNamespace(
                    stage_demand_copy=staged,
                    device_ordered=fence != "off" and layer == 1,
                    vote_third=False,
                    scale_tail=fence == "weights" and layer == 1,
                )
                native.task.return_value = "demand"
                dispatcher = Mock(
                    manager=SimpleNamespace(_native_update=native),
                    parallel_prefetch_task="prefetch",
                    parallel_pairs=[],
                    closed=False,
                    join_capture_failed=False,
                    next_slot=0,
                    SLOT_CAPACITY=2,
                    pipeline=None,
                    entries={},
                    native_tasks={},
                    allocated_scan=False,
                    entry_streams={},
                    alias=100,
                    stride=8,
                    state_base=200,
                    STATE_BYTES=8,
                )
                for _ in range(2):
                    namespace["_publish_task"](
                        dispatcher, SimpleNamespace(npu_stream=1), None, (None, None, None, layer, None, False)
                    )
                native.native.link_native_parallel_tasks.assert_called_once_with("prefetch", "demand", *extra)
                self.assertIsNone(dispatcher.parallel_prefetch_task)
                self.assertEqual(len(dispatcher.parallel_pairs), 1)

    def test_fast_event_changes_only_device_order(self):
        from run_native_moe_compare import service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=3, host_cpus="63,62", test_script="test.sh", port=8156, timing_port=18156)
        configs = []
        for name in ("parallel2_fast", "parallel2_fast_event"):
            cmd = command(args, 128, name, Path("out"))
            trial = cmd[cmd.index("--parallel-trial") + 1] if "--parallel-trial" in cmd else None
            config = service_command(
                source,
                "native",
                Path("test.so"),
                args.port,
                prefetch_experts=int(cmd[cmd.index("--prefetch-experts") + 1]),
                parallel_demand="--parallel-demand" in cmd,
                completed_fastpath="--parallel-completed-fastpath" in cmd,
                parallel_trial=trial,
            )
            cfg = json.loads(config[config.index("--additional-config") + 1])["expert_offload_config"]
            runtime.validate_native_update_config(cfg)
            self.assertEqual(cfg.get("expert_prefetch_tokens", 1), 1)
            self.assertEqual(cfg["expert_prefetch_num"], 2)
            self.assertTrue(cfg["native_parallel_completed_fastpath"])
            configs.append(cfg)
        self.assertEqual(configs[1], dict(configs[0], native_parallel_device_ordered=True))
        marker = "[MOE-NATIVE] COMPLETED_PREFETCH_FASTPATH=True"
        with self.assertRaises(RuntimeError):
            verify_parallel_trial("fast_event", marker)
        verify_parallel_trial("fast_event", marker + "\n[MOE-NATIVE] DEVICE_ORDERED=True")

    def test_multirow_ablations(self):
        from run_native_moe_compare import service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=3, host_cpus="63,62", test_script="test.sh", port=8156, timing_port=18156)
        for mode in ("multi", "router", "staged", "router_staged", "event", "vote"):
            for cap in (3,) if mode == "vote" else (2, 3):
                cmd = command(args, 128, f"parallel{cap}_{mode}", Path("out"))
                trial = cmd[cmd.index("--parallel-trial") + 1]
                self.assertEqual(trial, mode)
                self.assertIn("--parallel-completed-fastpath", cmd)
                self.assertIn("--parallel-demand", cmd)
                config = service_command(
                    source,
                    "native",
                    Path("test.so"),
                    args.port,
                    prefetch_experts=cap,
                    parallel_demand=True,
                    completed_fastpath=True,
                    parallel_trial=trial,
                )
                cfg = json.loads(config[config.index("--additional-config") + 1])["expert_offload_config"]
                runtime.validate_native_update_config(cfg)
                self.assertEqual(cfg["expert_prefetch_tokens"], 3)
                self.assertEqual(cfg["expert_prefetch_num"], cap)
                self.assertEqual(cfg.get("native_prefetch_router_scores", False), "router" in trial)
                self.assertEqual(cfg.get("native_parallel_stage_copy", False), "staged" in trial)
                log = "[MOE-NATIVE] PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3"
                if mode != "multi":
                    with self.assertRaises(RuntimeError):
                        verify_parallel_trial(trial, log)
                    with self.assertRaises(ValueError):
                        runtime.validate_native_update_config(dict(cfg, native_parallel_completed_fastpath=False))
                if "router" in mode:
                    log += "\n[MOE-NATIVE] PREDICTION_ROUTER=sqrtsoftplus BIAS=True"
                if "staged" in mode:
                    log += "\n[MOE-NATIVE] STAGED_DEMAND_COPY=True"
                self.assertEqual(cfg.get("native_parallel_device_ordered", False), mode == "event")
                self.assertEqual(cfg.get("native_parallel_vote_third", False), mode == "vote")
                if mode == "event":
                    log += "\n[MOE-NATIVE] DEVICE_ORDERED=True"
                if mode == "vote":
                    log += "\n[MOE-NATIVE] VOTE_THIRD=True"
                    with self.assertRaises(ValueError):
                        runtime.validate_native_update_config(dict(cfg, expert_prefetch_num=2))
                verify_parallel_trial(trial, log)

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
        runtime.validate_native_update_config(
            dict(good, native_parallel_completed_fastpath=True, native_parallel_reuse_plan=True)
        )
        for delta in (
            dict(host_update_backend="python"),
            dict(host_update_backend="native_pipeline"),
            dict(native_overlap_input_quant=True),
            dict(expert_prefetch_enabled=False),
            dict(expert_predictor="mode2_har"),
            dict(native_parallel_demand=1),
            dict(native_parallel_reuse_plan=True),
            dict(native_parallel_completed_fastpath=True, native_parallel_reuse_plan=1),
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
            finish_prefetch_at_join=lambda stream, index, **kw: (
                log.append("gate_and_prefetch_wait") or "done" if index == 1 else None
            ),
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
            moe_layers=[object(), object()],
            offload_config=SimpleNamespace(cache_router_weight=1),
        )
        for reuse_plan in (False, True):
            instance.reuse_plan = reuse_plan
            # The same worker also handles layer zero without a preceding
            # prefetch. Ensure it cannot reuse the previous pair's mapping.
            for index in (1, 0):
                with self.subTest(reuse_plan=reuse_plan, layer=index):
                    log.clear()
                    instance.update_parallel(index, Buffer("ids"), Buffer("scores"), Buffer("final_map_h2d"))
                    expected = ["gate_and_prefetch_wait"] if index else []
                    expected.extend(["demand_ids", "demand_scores"])
                    if not (index and reuse_plan):
                        expected.append("old_map_d2h")
                    expected.append("demand_publish_and_wait")
                    if index:
                        expected.append("main_join")
                    expected.append("final_map_h2d")
                    self.assertEqual(log, expected)
                    self.assertEqual(demand.parallel_prefetch_task, "prefetch_task" if index else None)

        def publish(*args, before_wait):
            log.append("publish")
            before_wait()
            log.append("wait")

        demand.launch = publish
        instance.reuse_plan = False
        for index in (1, 0):
            log.clear()
            instance.update_parallel(
                index,
                Buffer("ids"),
                Buffer("scores"),
                Buffer("final_map_h2d"),
                before_weight_wait=lambda: log.append("compute_hits"),
            )
            prefix = ["gate_and_prefetch_wait"] if index else []
            prefix += ["demand_ids", "demand_scores"]
            prefix += ["publish", "main_join"] if index else ["old_map_d2h", "publish"]
            self.assertEqual(log, prefix + ["compute_hits", "wait", "final_map_h2d"])

        for mode in ("prefix4", "tail2", "adaptive"):
            instance.hit_prefix4 = mode == "prefix4"
            instance.hit_tail2 = mode == "tail2"
            instance.hit_adaptive = mode == "adaptive"
            demand.next_slot = 3
            demand.wait_hit_prefix = lambda stream, slot, mapping: log.append(f"prefix_{slot}")
            for index in (1, 0):
                log.clear()
                instance.update_parallel(
                    index,
                    Buffer("ids"),
                    Buffer("scores"),
                    Buffer("final_map_h2d"),
                    before_weight_wait=lambda: log.append("compute_hits"),
                )
                join = ["main_join", "prefix_3"] if index else []
                self.assertEqual(
                    log[log.index("publish") :], ["publish", *join, "compute_hits", "wait", "final_map_h2d"]
                )

        instance.hit_tail2 = instance.hit_next_event = True
        instance.hit_adaptive = instance._reported_next_event = False
        instance.native = SimpleNamespace(link_native_next_prefetch=Mock())
        demand.native_tasks = {3: "current"}
        prefetch.next_slot = 8

        def prepare_next():
            prefetch.native_tasks[8] = "following"
            prefetch.deferred_prefetch[2] = ("next",)
            prefetch.deferred_waits["next"] = (None, 8)
            prefetch.next_slot += 1

        def capture(hook):
            instance.update_parallel(
                1, Buffer("ids"), Buffer("scores"), Buffer("final_map_h2d"), before_weight_wait=hook
            )

        instance.hit_prepare_tail = True
        for index in (0, 1):
            hook = Mock()
            instance.update_parallel(
                index, Buffer("ids"), Buffer("scores"), Buffer("final_map_h2d"), before_weight_wait=hook
            )
            hook.assert_called_once_with(**({"prepare_tail": True} if index else {}))
        instance.hit_prepare_tail = False
        capture(lambda: None)
        instance.native.link_native_next_prefetch.assert_not_called()
        capture(prepare_next)
        instance.native.link_native_next_prefetch.assert_called_once_with("current", "following")
        with self.assertRaisesRegex(RuntimeError, "capture slot"):
            capture(prepare_next)
        instance.hit_tail2 = False
        for window in (False, True):
            prefetch.next_slot = 8
            log.clear()
            instance.hit_window = window
            instance.native.link_native_next_prefetch.reset_mock()

            def publish_next(*, wait_prefix=None):
                log.append("next")
                prepare_next()
                if wait_prefix:
                    wait_prefix()

            capture(publish_next)
            instance.native.link_native_next_prefetch.assert_called_once_with("current", "following")
            self.assertEqual(
                log[log.index("main_join") :],
                ["main_join", "next", *(["prefix_3"] if window else []), "wait", "final_map_h2d"],
            )

        for window, stage, expected in (
            (False, "before_prefix", ["next", "prefix_3"]),
            (True, "after_first", ["prefix_3", "next"]),
        ):
            prefetch.next_slot = 8
            log.clear()
            instance.hit_tail2 = not window
            instance.hit_window = window
            instance.hit_next_stage = stage
            instance.native.link_native_next_prefetch.reset_mock()
            capture(publish_next)
            instance.native.link_native_next_prefetch.assert_called_once_with("current", "following")
            self.assertEqual(log[log.index("main_join") :], ["main_join", *expected, "wait", "final_map_h2d"])

    def test_adaptive_two_misses_and_control(self):
        from analyze_native_hit_overlap import HitTimeline, prefix_size, prefix_summary

        self.assertEqual([prefix_size(n, adaptive=True) for n in range(9)], [0, 0, 1, 2, 3, 4, 5, 5, 6])
        timeline = HitTimeline(prefix=True)
        for ts, name in (
            (1, "host_sync_publish"),
            (6, "host_sync_wait"),
            (9, "gmm"),
            (12, "gmm"),
            (15, "host_sync_wait"),
            (18, "gmm"),
            (21, "gmm"),
        ):
            timeline.observe("main", name, {"ts": ts, "dur": 2})
        control = dict(demand_call=3, shifted=0, demand_loaded=[1, 2])
        trial = dict(control, shifted=1)
        copies = {3: [(i, i + 1, 0) for i in range(4, 12)]}
        before = prefix_summary([control], timeline, copies, tail2=True)
        after = prefix_summary([trial], timeline, copies, adaptive=True)
        self.assertIn("HIT_SPLIT 实际按需加载2个", before)
        self.assertIn("时序核对 0/0", before)
        self.assertIn("时序核对 1/1", after)
        with self.assertRaisesRegex(ValueError, "plan"):
            prefix_summary([control], timeline, copies, adaptive=True)
        with self.assertRaisesRegex(ValueError, "last prefix"):
            prefix_summary([trial], timeline, {3: [(i, i + 1, 0) for i in range(5, 13)]}, adaptive=True)

    def test_tail2_checks_all_prefix_fields_and_exposed_work(self):
        from analyze_native_hit_overlap import HitTimeline, prefix_size, prefix_summary

        self.assertEqual([prefix_size(n, tail2=True) for n in (0, 1, 2, 3, 6, 7, 8, 16)], [0, 0, 0, 1, 4, 5, 6, 14])
        self.assertEqual(prefix_size(8), 4)
        timeline = HitTimeline(prefix=True)
        for ts, name, dur in (
            (1, "host_sync_publish", 1),
            (3, "host_sync_wait", 24),
            (28, "gmm", 1),
            (30, "gmm", 1),
            (32, "host_sync_wait", 5),
            (40, "gmm", 1),
            (43, "gmm", 1),
        ):
            timeline.observe("main", name, {"ts": ts, "dur": dur})
        pair = dict(demand_call=4, shifted=6, demand_loaded=list(range(8)))
        batches = {4: [(i, i + 1, 0) for i in range(3, 35)]}
        result = prefix_summary([pair], timeline, batches, tail2=True)
        self.assertIn("HIT_SPLIT 实际按需加载超过6个", result)
        self.assertIn("发布结束至第二轮结束 42.000", result)
        self.assertIn("搬运仍未结束 1/1", result)
        with self.assertRaisesRegex(ValueError, "plan"):
            prefix_summary([pair], timeline, batches)
        with self.assertRaisesRegex(ValueError, "last prefix"):
            prefix_summary([pair], timeline, {4: [(i, i + 1, 0) for i in range(4, 36)]}, tail2=True)

    def test_prefix_wait_is_not_the_final_demand_wait(self):
        from analyze_native_hit_overlap import HitTimeline, prefix_summary, stage_summary

        for enabled in (False, True):
            timeline = HitTimeline(prefix=enabled)
            for ts, name in (
                (1, "host_sync_publish"),
                (6, "host_sync_wait"),
                (10, "gmm"),
                (13, "gmm"),
                (16, "host_sync_wait"),
                (20, "gmm"),
                (23, "gmm"),
            ):
                timeline.observe("main", name, {"ts": ts, "dur": 2})
            self.assertEqual(len(list(timeline.hit_windows())), int(enabled))
        self.assertIn("发布结束至第二轮结束 22.000", stage_summary(timeline))
        pair = dict(demand_call=3, shifted=1, demand_loaded=[2, 3, 4])
        batches = {3: [(i, i + 1, 0) for i in range(3, 15)]}
        self.assertIn("1/1", prefix_summary([pair], timeline, batches))
        with self.assertRaisesRegex(ValueError, "plan"):
            prefix_summary([dict(pair, shifted=0)], timeline, batches)
        with self.assertRaisesRegex(ValueError, "before"):
            prefix_summary([pair], timeline, {3: [(i, i + 1, 0) for i in range(5, 17)]})

    def test_hit_activity_requires_local_publish_and_wait(self):
        from analyze_native_hit_overlap import Activity, HitTimeline, window_metrics

        timeline = HitTimeline()
        for start, name in (
            (1, "GroupedMatmul"),
            (4, "host_sync_publish_0"),
            (6, "aclnnGroupedMatmul"),
            (9, "gmm_swiglu"),
            (12, "host_sync_wait_0"),
            (15, "GroupedMatmul"),
            (20, "host_sync_publish"),
            (22, "GroupedMatmul"),
        ):
            timeline.observe("main", name, {"ts": start, "dur": 2})
        timeline.observe("other", "GroupedMatmul", {"ts": 8, "dur": 1})
        active = timeline.inside_handshake()
        self.assertEqual(active.duration(0, 40), 4)
        self.assertEqual(active.duration(7, 10), 2)
        metrics = window_metrics(timeline, Activity([(10, 14)]))
        self.assertEqual(metrics, dict(windows=1, before=6, tail=1, shared=1, wait=2, following=1, after=1, total=9))
        timeline.observe("main", "host_sync_wait", {"ts": 26, "dur": 2})
        timeline.observe("main", "host_sync_publish", {"ts": 29, "dur": 1})
        timeline.observe("main", "gmm", {"ts": 31, "dur": 2})
        self.assertEqual(window_metrics(timeline, Activity([]))["following"], 1)

    def test_multi_hit_trials_preserve_cap_and_check_ranking(self):
        from analyze_native_parallel_gain import case_name, contrasts
        from run_native_moe_compare import service_command, verify_parallel_trial

        args = SimpleNamespace(npu=0, port=8156, timing_port=18156, host_cpus="31,30", test_script=Path("test.sh"))
        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        groups = (
            "prefetch1_multi_combo_hits",
            "prefetch2_multi_combo_hits",
            "parallel2_multi_combo_hits",
            "prefetch2_sum_combo_hits",
            "parallel2_sum_combo_hits",
            "parallel2_multi_prefix4_combo_hits",
            "parallel2_multi_tail2_combo_hits",
            "parallel2_multi_adaptive_combo_hits",
            "parallel2_multi_tail2_next_combo_hits",
            "parallel2_multi_tail2_next_event_combo_hits",
            "parallel2_multi_tail2_next_event_prep_combo_hits",
            "parallel2_multi_tail2_next_event_w13_combo_hits",
            "parallel2_multi_tail2_next_event_guard_combo_hits",
            "parallel2_multi_next_event_combo_hits",
            "parallel2_multi_window_next_event_guard_combo_hits",
            "parallel2_multi_tail2_next_event_guard_early_combo_hits",
            "parallel2_multi_window_next_event_guard_late_combo_hits",
            "parallel2_multi_tail2_next_event_guard_margin_combo_hits",
            "parallel2_multi_tail2_next_event_guard_margin_wide_combo_hits",
            "parallel2_multi_tail2_next_event_guard_margin_dynamic_combo_hits",
        )
        work, routes = contrasts(groups)
        self.assertIn((groups[0], groups[1]), routes)
        self.assertNotIn((groups[0], groups[1]), work)
        for indices in (
            (1, 2),
            (3, 4),
            (1, 3),
            (2, 4),
            (2, 5),
            (2, 6),
            (5, 6),
            (6, 7),
            (6, 8),
            (6, 9),
            (9, 10),
            (9, 11),
            (9, 12),
            (2, 13),
            (13, 9),
            (12, 14),
            (12, 15),
            (12, 16),
            (15, 14),
            (16, 14),
            (12, 17),
            (17, 18),
            (17, 19),
        ):
            comparison = tuple(groups[i] for i in indices)
            self.assertIn(comparison, work)
            self.assertIn(comparison, routes)
        for name in groups:
            parallel = name.startswith("parallel")
            summed = "_sum_" in name
            cmd = command(args, 128, name, Path("out"))
            cap = int(cmd[cmd.index("--prefetch-experts") + 1])
            trial = cmd[cmd.index("--parallel-trial") + 1]
            self.assertEqual(case_name(cap, trial), name)
            self.assertEqual("--parallel-demand" in cmd, parallel)
            self.assertEqual("--parallel-completed-fastpath" in cmd, parallel)
            service = service_command(
                source,
                "native",
                Path("test.so"),
                args.port,
                host_cpus=(31, 30),
                prefetch_experts=cap,
                parallel_trial=trial,
                parallel_demand=parallel,
                completed_fastpath=parallel,
                expert_host_allocator="acl_legacy",
            )
            cfg = json.loads(service[service.index("--additional-config") + 1])["expert_offload_config"]
            runtime.validate_native_update_config(cfg)
            self.assertEqual(cfg["expert_prefetch_tokens"], 3)
            self.assertEqual(cfg["expert_prefetch_num"], cap)
            self.assertFalse(cfg.get("native_prefetch_extra_layers"))
            self.assertTrue(cfg["native_hit_prepare_merge"] and cfg["native_hit_early_prediction"])
            self.assertEqual(cfg.get("native_prefetch_sum_scores", False), summed)
            markers = [
                "HIT_OVERLAP_CAPTURED",
                "HIT_MERGE_CAPTURED",
                "HIT_EARLY_PREDICTION_CAPTURED",
                "PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3" if parallel else "SERIAL_PREDICTION_ROWS=3",
            ]
            log = "".join(f"[MOE-NATIVE] {m}\n" for m in markers)
            self.assertEqual(cfg.get("native_hit_prefix4", False), "prefix4" in name)
            self.assertEqual(cfg.get("native_hit_tail2", False), "tail2" in name)
            self.assertEqual(cfg.get("native_hit_adaptive", False), "adaptive" in name)
            self.assertEqual(cfg.get("native_hit_window", False), "window" in name)
            self.assertEqual(cfg.get("native_hit_event_only", False), name == groups[13])
            if "prefix4" in name or "tail2" in name or "adaptive" in name or "window" in name:
                with self.assertRaisesRegex(RuntimeError, "prefix"):
                    verify_parallel_trial(trial, log)
                for bad in (
                    {"native_hit_prepare_merge": False},
                    {"expert_prefetch_num": 3},
                    {"native_parallel_reuse_plan": True},
                    {"native_hit_prefix4": 1},
                    {"native_hit_tail2": 1},
                    {"native_hit_adaptive": 1},
                    {"native_hit_adaptive": True, "native_hit_tail2": True},
                    {"native_hit_prefix4": True, "native_hit_tail2": True},
                ):
                    with self.assertRaisesRegex(ValueError, "prefix4"):
                        runtime.validate_native_update_config({**cfg, **bad})
                marker = "HIT_TAIL2" if "tail2" in name else "HIT_PREFIX4"
                if "window" in name:
                    marker = "HIT_WINDOW"
                if "adaptive" in name:
                    marker = "HIT_ADAPTIVE"
                log += f"[MOE-NATIVE] {marker}_CAPTURED\n"
            self.assertEqual(cfg.get("native_hit_next_prefetch", False), "_next_" in name)
            if "_next_" in name:
                with self.assertRaisesRegex(RuntimeError, "next-layer"):
                    verify_parallel_trial(trial, log)
                log += "[MOE-NATIVE] HIT_NEXT_PREFETCH_CAPTURED\n"
                for bad in (
                    {"native_hit_tail2": False, "native_hit_event_only": False, "native_hit_window": False},
                    {"native_hit_next_prefetch": 1},
                    {"host_sync_diagnose_prefetch_wait_at_join": False},
                ):
                    with self.assertRaisesRegex(ValueError, "next_prefetch"):
                        runtime.validate_native_update_config({**cfg, **bad})
            self.assertEqual(cfg.get("native_hit_next_event", False), "_next_event_" in name)
            if "_next_event_" in name:
                with self.assertRaisesRegex(RuntimeError, "next-layer event"):
                    verify_parallel_trial(trial, log)
                log += "[MOE-NATIVE] HIT_NEXT_EVENT_CAPTURED\n"
                for bad in ({"native_hit_next_prefetch": False}, {"native_hit_next_event": 1}):
                    with self.assertRaisesRegex(ValueError, "next_event"):
                        runtime.validate_native_update_config({**cfg, **bad})
            self.assertEqual(cfg.get("native_prefetch_guard", False), "_guard_" in name)
            if "_guard_" in name:
                with self.assertRaisesRegex(RuntimeError, "prefetch guard"):
                    verify_parallel_trial(trial, log)
                for bad in ({"native_hit_next_event": False}, {"native_prefetch_guard": 1}):
                    with self.assertRaisesRegex(ValueError, "prefetch_guard"):
                        runtime.validate_native_update_config({**cfg, **bad})
                log += "[MOE-NATIVE] PREFETCH_GUARD_CAPTURED\n"
                stage = {groups[15]: "before_prefix", groups[16]: "after_first"}.get(name, "auto")
                self.assertEqual(cfg.get("native_hit_next_stage", "auto"), stage)
                with self.assertRaisesRegex(ValueError, "next_stage"):
                    runtime.validate_native_update_config(dict(cfg, native_hit_next_stage="wrong"))
                if stage != "auto":
                    with self.assertRaisesRegex(RuntimeError, "publication stage"):
                        verify_parallel_trial(trial, log)
                    with self.assertRaisesRegex(ValueError, "next_stage"):
                        runtime.validate_native_update_config(dict(cfg, native_prefetch_guard=False))
                    log += f"[MOE-NATIVE] HIT_NEXT_STAGE={stage}\n"
            self.assertEqual(cfg.get("native_hit_w13", False), "_w13_" in name)
            if "_w13_" in name:
                with self.assertRaisesRegex(RuntimeError, "W13"):
                    verify_parallel_trial(trial, log)
                log += "[MOE-NATIVE] HIT_W13_CAPTURED\n"
                for bad in ({"native_hit_next_event": False}, {"native_hit_w13": 1}, {"native_hit_prepare_tail": True}):
                    with self.assertRaisesRegex(ValueError, "hit_w13"):
                        runtime.validate_native_update_config({**cfg, **bad})
            self.assertEqual(cfg.get("native_hit_prepare_tail", False), "_prep_" in name)
            if "_prep_" in name:
                with self.assertRaisesRegex(RuntimeError, "tail dispatch"):
                    verify_parallel_trial(trial, log)
                log += "[MOE-NATIVE] HIT_PREPARE_TAIL_CAPTURED\n"
                for bad in ({"native_hit_next_event": False}, {"native_hit_prepare_tail": 1}):
                    with self.assertRaisesRegex(ValueError, "prepare_tail"):
                        runtime.validate_native_update_config({**cfg, **bad})
            self.assertEqual(cfg.get("native_guard_margin", False), "_margin_" in name)
            if "_margin_" in name:
                with self.assertRaisesRegex(RuntimeError, "guard ranking"):
                    verify_parallel_trial(trial, log)
                log += "[MOE-NATIVE] GUARD_MARGIN=True\n"
                width = 4 if "_wide_" in name else 2
                self.assertEqual(cfg["native_guard_columns"], width)
                with self.assertRaisesRegex(RuntimeError, "guard width"):
                    verify_parallel_trial(trial, log + f"[MOE-NATIVE] GUARD_COLUMNS={6 - width}\n")
                log += f"[MOE-NATIVE] GUARD_COLUMNS={width}\n"
                for invalid in (1, 3, True, 4.0):
                    with self.assertRaisesRegex(ValueError, "native_guard_columns"):
                        runtime.validate_native_update_config(dict(cfg, native_guard_columns=invalid))
                for bad in (
                    {"native_guard_margin": 1},
                    {"native_prefetch_guard": False},
                    {"native_hit_next_stage": "before_prefix"},
                ):
                    with self.assertRaisesRegex(ValueError, "guard ranking"):
                        runtime.validate_native_update_config({**cfg, **bad})
            self.assertEqual(cfg.get("native_guard_dynamic", False), "_dynamic_" in name)
            dynamic_marker = "[MOE-NATIVE] GUARD_DYNAMIC=True\n"
            if "_dynamic_" in name:
                with self.assertRaisesRegex(RuntimeError, "dynamic prefetch"):
                    verify_parallel_trial(trial, log)
                log += dynamic_marker
                for bad in (
                    dict(native_guard_dynamic=1),
                    dict(native_guard_margin=False),
                    dict(native_guard_columns=4),
                ):
                    with self.assertRaisesRegex(ValueError, "native_guard_dynamic"):
                        runtime.validate_native_update_config({**cfg, **bad})
            elif "_margin_" in name:
                with self.assertRaisesRegex(RuntimeError, "dynamic prefetch"):
                    verify_parallel_trial(trial, log + dynamic_marker)
            extra = "[MOE-NATIVE] SUM_PREFETCH_SCORES_CAPTURED\n"
            verify_parallel_trial(trial, log + (extra if summed else ""))
            with self.assertRaisesRegex(RuntimeError, "ranking"):
                verify_parallel_trial(trial, log + ("" if summed else extra))
            with self.assertRaisesRegex(ValueError, "sum_scores"):
                runtime.validate_native_update_config(
                    dict(cfg, native_prefetch_sum_scores=True, expert_prefetch_tokens=1)
                )

    def test_guard_audit_uses_one_extra_request_and_resets_after_errors(self):
        from guard_ranking import audit_request, summary

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            counts = runtime.guard_counters(root)
            with self.assertRaises(FileExistsError):
                runtime.guard_counters(root)
            reference = ("digest", {"completion_tokens": 128})

            def check():
                self.assertEqual(counts[0], 1)
                counts[1:] = [10, 100, 20, 40, 2, 6, 12, 15, 4, 1]
                return dict(digest=reference[0], usage=reference[1])

            with self.assertRaisesRegex(RuntimeError, "stopped"):
                audit_request(root, Mock(side_effect=RuntimeError("stopped")), reference)
            self.assertEqual(counts[0], 0)
            with self.assertRaisesRegex(ValueError, "output"):
                audit_request(root, lambda: dict(digest="changed", usage=reference[1]), reference)
            self.assertEqual(counts[0], 0)
            data = audit_request(root, check, reference)
            self.assertEqual(counts[0], 0)
            self.assertIn("净增加 +3", summary("trial", data, margin=True))
            self.assertIn("当次未使用 8", summary("control", data, margin=False))
            self.assertIn("当次未使用 5", summary("trial", data, margin=True))
            with self.assertRaisesRegex(ValueError, "fresh"):
                audit_request(root, check, reference)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                summary("trial", dict(data, changed=2), margin=True)
            counts._mmap.close()

    def test_second_slot_counter_layout_and_totals(self):
        from guard_ranking import audit_request, budget_summary

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            counts = runtime.guard_counters(root, budget=True)
            reference = ("digest", {"completion_tokens": 128})

            def check():
                counts[1:11] = [10, 100, 20, 40, 3, 0, 10, 10, 0, 0]
                counts[11:15] = [1, 3, 2, 1]
                counts[-4:] = [2, 1, 0, 0]
                return dict(digest=reference[0], usage=reference[1])

            data = audit_request(root, check, reference)
            counts._mmap.close()
            result = budget_summary(data)
            self.assertIn("全部 | 全部 | 10 | 3 | 4 | 2 | 1 | +2 | -8", result)
            self.assertIn("[0.40,+∞) | >0 | 3", result)
            with self.assertRaisesRegex(ValueError, "histogram"):
                budget_summary(dict(data, budget=[0] * 40))
            with self.assertRaisesRegex(ValueError, "histogram"):
                budget_summary(dict(data, budget=[0] * 39))

    def test_dynamic_second_slot_counters(self):
        from guard_ranking import audit_request, summary

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            counts = runtime.guard_counters(root, budget=True, dynamic=True)
            reference = ("digest", {"completion_tokens": 128})

            def check():
                counts[1:] = [10, 100, 16, 40, 3, 0, 10, 10, 0, 0, 9, 3, 1]
                return dict(digest=reference[0], usage=reference[1])

            data = audit_request(root, check, reference)
            counts._mmap.close()
            result = summary("trial", data, margin=True)
            self.assertIn("实际减到一名 3 对", result)
            self.assertIn("当次仍需加载 1 个", result)
            for invalid in (dict(skipped_needed=4), dict(prefetched=17), dict(eligible=11), dict(reduced=-1)):
                with self.assertRaisesRegex(ValueError, "dynamic prefetch"):
                    summary("trial", {**data, **invalid}, margin=True)

    def test_guard_descriptor_only_for_extended_predictions(self):
        updater = runtime.NativeUpdateRuntime.__new__(runtime.NativeUpdateRuntime)
        updater.manager = SimpleNamespace(topk=6, prefetch_topk=2, cache_policy=Mock())
        updater.native = Mock()
        updater._validate_decode_targets = Mock()
        updater.guard_columns = runtime.PREFETCH_GUARD_COLUMNS
        updater.tables = updater.demand_tables = [None]
        updater.extra_layers = frozenset()
        updater.parallel_demand = True
        ids = Mock()
        ids.device.type = "cpu"
        for prefetch, width in ((False, 6), (True, 6), (True, 8)):
            ids.shape = (3, width)
            updater.task((ids, None, None, 0, ids, prefetch))
        self.assertEqual(updater.native.native_update_task.call_count, 2)
        guarded = updater.native.guarded_prefetch_task
        guarded.assert_called_once()
        self.assertEqual(guarded.call_args.args[-1], 2)
        updater.native.configure_guard_ranking.assert_not_called()
        updater.guard_margin = True
        updater.guard_counts = None
        updater.reported_guard_ranking = False
        updater.task((ids, None, None, 0, ids, True))
        updater.native.configure_guard_ranking.assert_called_once_with(guarded.return_value, True, None)
        updater.guard_dynamic = True
        updater.task((ids, None, None, 0, ids, True))
        updater.native.configure_guard_ranking.assert_called_with(guarded.return_value, True, None, True)
        updater.guard_dynamic = False
        updater.guard_columns = runtime.WIDE_GUARD_COLUMNS
        ids.shape = (3, 10)
        updater.task((ids, None, None, 0, ids, True))
        self.assertEqual(guarded.call_args.args[-1], 4)
        ids.shape = (3, 7)
        with self.assertRaisesRegex(ValueError, "descriptor"):
            updater.task((ids, None, None, 0, ids, True))

    def test_prefetch_guard_counts_reloads_and_displaced_hits(self):
        from analyze_native_parallel_gain import guard_comparison

        old = dict(
            layer=1, requested=[2, 4, 5], demand_loaded=[2, 4], prefetch_evicted=[2], demand_bytes=2, prefetch_bytes=1
        )
        new = dict(old, demand_loaded=[4, 5], prefetch_evicted=[6], prefetch_loaded=[0], lrc_victims=[2])
        result = guard_comparison([old], [new])
        self.assertIn("保住当次需要的专家 1 个，另误驱逐 0 个", result)
        self.assertIn("立即重载 1→0", result)
        self.assertIn("按需少搬 1，新增 1，净变化 +0", result)
        with self.assertRaisesRegex(ValueError, "no guarded"):
            guard_comparison([old], [old])
        with self.assertRaisesRegex(ValueError, "no common"):
            guard_comparison([old], [dict(new, layer=2)])

    def test_changed_prefetch_reports_uses_only_for_matching_demands(self):
        from analyze_native_parallel_gain import changed_prefetch

        old = dict(layer=1, requested=[2, 4], prefetch_loaded=[1, 2], demand_loaded=[4])
        new = dict(old, prefetch_loaded=[2, 4], demand_loaded=[])
        text = changed_prefetch("compare", [old, old], [new, dict(new, requested=[3])])
        self.assertIn("同需求 1 对，实搬集合变化 1 对", text)
        self.assertIn("新增 1 个中本次按需使用 1，减少 1 个中本次按需需要 0", text)
        self.assertIn("按需加载总数变化 -1", text)

    def test_demand_wait_accounts_only_uniquely_contained_device_copies(self):
        from analyze_native_hit_overlap import demand_wait

        timeline = SimpleNamespace(hit_windows=lambda: [(1, [], 5, 20, 24), (15, [], 22, 30, 32)])
        pairs = [{"demand_call": n} for n in range(4)]
        batches = {0: [(3, 7, 0), (10, 14, 0)], 1: [(16, 17, 0)], 2: [(29, 31, 0)]}
        report = demand_wait(timeline, pairs, batches)
        self.assertIn("唯一匹配 1/4，零加载 1，未唯一匹配 2", report)
        self.assertIn("wait 15.000，其中按需拷贝 6.000，末笔按需拷贝后 6.000，其余 3.000", report)
        batches[3] = [(4, 6, 0)]
        self.assertIn("无可用窗口", demand_wait(timeline, pairs, batches))

    def test_hit_schedule_variants_require_matching_capture(self):
        from analyze_native_parallel_gain import case_name, contrasts
        from run_native_moe_compare import EXTRA_PREFETCH_LAYERS, service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=0, port=8156, timing_port=18156, host_cpus="31,30", test_script=Path("test.sh"))
        for base in ("baseline", "prefetch2_layered", "parallel2_layered"):
            parallel = base.startswith("parallel")
            cap = 1 if base == "baseline" else 2
            for option in ("merge", "early", "combo") if cap == 1 else ("combo",):
                name = f"{base}_{option}_hits"
                cmd = command(args, 128, name, Path("out"))
                self.assertEqual("--parallel-demand" in cmd, parallel)
                self.assertEqual("--parallel-completed-fastpath" in cmd, parallel)
                self.assertEqual(int(cmd[cmd.index("--prefetch-experts") + 1]), cap)
                trial = cmd[cmd.index("--parallel-trial") + 1]
                self.assertEqual(case_name(cap, trial), name)
                self.assertIn((base + "_hits", name), contrasts({base + "_hits", name})[0])
                service = service_command(
                    source,
                    "native",
                    Path("test.so"),
                    args.port,
                    host_cpus=(31, 30),
                    prefetch_experts=cap,
                    parallel_trial=trial,
                    parallel_demand=parallel,
                    completed_fastpath=parallel,
                    expert_host_allocator="acl_legacy",
                )
                cfg = json.loads(service[service.index("--additional-config") + 1])["expert_offload_config"]
                runtime.validate_native_update_config(cfg)
                self.assertTrue(cfg["native_overlap_hits"])
                self.assertEqual(cfg.get("native_hit_prepare_merge", False), option != "early")
                self.assertEqual(cfg.get("native_hit_early_prediction", False), option != "merge")
                self.assertEqual(cfg["host_sync_demand_cpu"], 30 if parallel else -1)
                self.assertEqual(cfg.get("expert_prefetch_tokens", 1), 1 if cap == 1 else 3)
                markers = ["HIT_OVERLAP_CAPTURED"]
                if cap == 2:
                    markers.append(f"PREFETCH_EXTRA_LAYERS={list(EXTRA_PREFETCH_LAYERS)}")
                    markers.append(
                        "PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3" if parallel else "SERIAL_PREDICTION_ROWS=3"
                    )
                if option != "early":
                    markers.append("HIT_MERGE_CAPTURED")
                if option != "merge":
                    markers.append("HIT_EARLY_PREDICTION_CAPTURED")
                log = "\n".join(f"[MOE-NATIVE] {m}" for m in markers)
                verify_parallel_trial(trial, log)
                with self.assertRaises(RuntimeError):
                    verify_parallel_trial(trial, log.rsplit("\n", 1)[0])
                with self.assertRaises(ValueError):
                    runtime.validate_native_update_config(dict(cfg, native_overlap_hits=False))
                with self.assertRaises(ValueError):
                    runtime.validate_native_update_config(dict(cfg, native_hit_prepare_merge=1))
                if option != "merge":
                    with self.assertRaisesRegex(ValueError, "FATE"):
                        runtime.validate_native_update_config(dict(cfg, expert_predictor="trained"))

    def test_bound_serial_baseline_hits_changes_only_compute(self):
        from analyze_native_parallel_gain import case_name, contrasts
        from run_native_moe_compare import service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=0, port=8156, timing_port=18156, host_cpus="31,30", test_script=Path("test.sh"))
        configs = []
        for name in ("baseline", "baseline_hits"):
            cmd = command(args, 128, name, Path("out"))
            self.assertEqual(cmd[cmd.index("--host-cpus") + 1], "31,30")
            self.assertEqual(cmd[cmd.index("--prefetch-experts") + 1], "1")
            self.assertNotIn("--parallel-demand", cmd)
            self.assertNotIn("--parallel-completed-fastpath", cmd)
            trial = cmd[cmd.index("--parallel-trial") + 1] if "--parallel-trial" in cmd else None
            self.assertEqual(trial, "serial_hits" if name.endswith("_hits") else None)
            service = service_command(
                source,
                "native",
                Path("test.so"),
                args.port,
                host_cpus=(31, 30),
                prefetch_experts=1,
                parallel_trial=trial,
                expert_host_allocator="acl_legacy",
            )
            cfg = json.loads(service[service.index("--additional-config") + 1])["expert_offload_config"]
            runtime.validate_native_update_config(cfg)
            self.assertEqual(cfg["host_sync_worker_cpu"], 31)
            self.assertEqual(cfg["host_sync_demand_cpu"], -1)
            self.assertEqual(cfg.get("expert_prefetch_tokens", 1), 1)
            self.assertFalse(cfg.get("native_prefetch_extra_layers"))
            self.assertFalse(cfg["native_parallel_demand"])
            configs.append(cfg)
        self.assertFalse(configs[0].get("native_overlap_hits", False))
        self.assertEqual(configs[1], dict(configs[0], native_overlap_hits=True))
        marker = "[MOE-NATIVE] HIT_OVERLAP_CAPTURED"
        verify_parallel_trial("serial_hits", marker)
        for log in (
            "",
            marker + "\n[MOE-NATIVE] PARALLEL_DEMAND ready",
            marker + "\n[MOE-NATIVE] SERIAL_PREDICTION_ROWS=3",
        ):
            with self.assertRaises(RuntimeError):
                verify_parallel_trial("serial_hits", log)
        for cap, parallel in ((2, False), (1, True)):
            with self.assertRaisesRegex(ValueError, "baseline_hits"):
                service_command(
                    source,
                    "native",
                    Path("test.so"),
                    args.port,
                    prefetch_experts=cap,
                    parallel_trial="serial_hits",
                    parallel_demand=parallel,
                )
        self.assertEqual(case_name(1, "serial_hits"), "baseline_hits")
        self.assertIn(("baseline", "baseline_hits"), contrasts({"baseline", "baseline_hits"})[0])

    def test_hit_overlap_is_independent_of_parallel_demand(self):
        from run_native_moe_compare import EXTRA_PREFETCH_LAYERS, service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=0, port=8156, timing_port=18156, host_cpus="31,30", test_script=Path("test.sh"))
        for parallel in (False, True):
            base = "parallel2_layered" if parallel else "prefetch2_layered"
            configs = []
            for suffix in ("", "_hits"):
                cmd = command(args, 128, base + suffix, Path("out"))
                self.assertEqual("--parallel-demand" in cmd, parallel)
                trial = cmd[cmd.index("--parallel-trial") + 1]
                service = service_command(
                    source,
                    "native",
                    Path("test.so"),
                    args.port,
                    prefetch_experts=2,
                    parallel_trial=trial,
                    parallel_demand=parallel,
                    completed_fastpath=parallel,
                )
                cfg = json.loads(service[service.index("--additional-config") + 1])["expert_offload_config"]
                runtime.validate_native_update_config(cfg)
                configs.append(cfg)
                mode = "PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3" if parallel else "SERIAL_PREDICTION_ROWS=3"
                log = f"[MOE-NATIVE] PREFETCH_EXTRA_LAYERS={list(EXTRA_PREFETCH_LAYERS)}\n[MOE-NATIVE] {mode}"
                marker = "\n[MOE-NATIVE] HIT_OVERLAP_CAPTURED"
                verify_parallel_trial(trial, log + (marker if suffix else ""))
                with self.assertRaisesRegex(RuntimeError, "resident"):
                    verify_parallel_trial(trial, log + ("" if suffix else marker))
            self.assertEqual(configs[1], dict(configs[0], native_overlap_hits=True))
            for conflict in (dict(native_overlap_input_quant=True), dict(native_overlap_hits="yes")):
                with self.assertRaises(ValueError):
                    runtime.validate_native_update_config({**configs[1], **conflict})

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
            self.assertNotIn("--parallel-trial", cmd)
            if variant.startswith("parallel3"):
                self.assertEqual(cmd[cmd.index("--prefetch-experts") + 1], "3")

    def test_serial_multi_control_only_changes_prediction_rows(self):
        from run_native_moe_compare import service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=3, port=8156, timing_port=18156, host_cpus="63,62", test_script=Path("test.sh"))
        for cap in (1, 2, 3):
            cmd = command(args, 128, f"prefetch{cap}_multi", Path("out"))
            self.assertNotIn("--parallel-demand", cmd)
            self.assertNotIn("--parallel-completed-fastpath", cmd)
            trial = cmd[cmd.index("--parallel-trial") + 1]
            self.assertEqual(trial, "serial_multi")
            self.assertEqual(cmd[cmd.index("--prefetch-experts") + 1], str(cap))
            configs = []
            for mode in (None, trial):
                service = service_command(
                    source, "native", Path("test.so"), args.port, prefetch_experts=cap, parallel_trial=mode
                )
                cfg = json.loads(service[service.index("--additional-config") + 1])["expert_offload_config"]
                runtime.validate_native_update_config(cfg)
                configs.append(cfg)
            self.assertEqual(configs[1], dict(configs[0], expert_prefetch_tokens=3))
        verify_parallel_trial(trial, "[MOE-NATIVE] SERIAL_PREDICTION_ROWS=3")
        with self.assertRaises(RuntimeError):
            verify_parallel_trial(trial, "[MOE-NATIVE] PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3")
        with self.assertRaises(ValueError):
            service_command(source, "native", Path("test.so"), args.port, parallel_demand=True, parallel_trial=trial)

    def test_parallel_trials_independently_control_plan_reuse_and_prediction_rows(self):
        from run_native_moe_compare import service_command, verify_parallel_trial

        source = (ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        args = SimpleNamespace(npu=6, port=8156, timing_port=18156, host_cpus="none", test_script=Path("test.sh"))
        for cap in (1, 2, 3):
            reference = None
            for trial, reuse, rows in (("fast", False, 1), ("lean", True, 1), ("multi", False, 3), ("both", True, 3)):
                variant = f"parallel{cap}_{trial}"
                with self.subTest(variant=variant):
                    cmd = command(args, 128, variant, Path("out"))
                    self.assertIn("--parallel-demand", cmd)
                    self.assertIn("--parallel-completed-fastpath", cmd)
                    self.assertNotIn("--overlap-input-quant", cmd)
                    self.assertEqual(cmd[cmd.index("--prefetch-experts") + 1], str(cap))
                    options = {}
                    if trial != "fast":
                        options["parallel_trial"] = cmd[cmd.index("--parallel-trial") + 1]
                        self.assertEqual(options["parallel_trial"], trial)
                    service = service_command(
                        source,
                        "native",
                        Path("test.so"),
                        args.port,
                        prefetch_experts=cap,
                        parallel_demand=True,
                        completed_fastpath=True,
                        **options,
                    )
                    cfg = json.loads(service[service.index("--additional-config") + 1])["expert_offload_config"]
                    runtime.validate_native_update_config(cfg)
                    self.assertEqual(cfg["expert_prefetch_num"], cap)
                    self.assertIs(cfg["native_parallel_completed_fastpath"], True)
                    self.assertIs(cfg.pop("native_parallel_reuse_plan", False), reuse)
                    self.assertEqual(cfg.pop("expert_prefetch_tokens", 1), rows)
                    if trial == "fast":
                        reference = cfg
                    else:
                        self.assertEqual(cfg, reference)
                        marker = f"[MOE-NATIVE] PARALLEL_REUSE_PLAN={reuse} PREDICTION_ROWS={rows}"
                        verify_parallel_trial(trial, f"(Engine pid=100) {marker}\n")
                        with self.assertRaises(RuntimeError):
                            verify_parallel_trial(trial, marker + "0")


if __name__ == "__main__":
    unittest.main()
