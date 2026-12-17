# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import socket
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[3] / "script"), *sys.path]):
    cost = importlib.import_module("analyze_native_parallel_cost")
    run = importlib.import_module("run_native_moe_compare")
    io = importlib.import_module("measure_native_h2d_overlap")


def sample():
    return dict(
        layer=1,
        prefetch_call=1,
        demand_call=2,
        prefetch_rows=3,
        demand_rows=3,
        requested=[5, 9],
        old_hits=0,
        supplied=1,
        prefetch_loaded=[5],
        demand_loaded=[9],
        prefetch_bytes=cost.EXPERT_BYTES,
        demand_bytes=cost.EXPERT_BYTES,
        prefetch_host_us=10.0,
        demand_host_us=12.0,
        signed_gap_us=-6.0,
        overlap_us=6.0,
        demand_sync_us=9.0,
        prefetch_cost=dict(after_sync=1.0),
        demand_cost=dict(before_submit=1.0, submit=1.0, before_sync=0.0, after_sync=1.0),
        span_us=16.0,
    )


def copies(start):
    return [(Decimal(t), Decimal(t + 1), None) for t in range(start, start + cost.PARTS)]


def service(name, mean, pairs=()):
    return dict(
        name=name,
        mean=mean,
        visits=cost.by_visit(pairs),
        output="reference",
        physical_npu=3,
        settings={"model": "test"},
    )


class TestNativeParallelCost(unittest.TestCase):
    def test_union_switch_gaps_and_zero_load(self):
        pair = sample()
        split = cost.device_cost(pair, {1: copies(1), 2: copies(3)})
        self.assertEqual((split["shared"], split["union"], split["switch"], split["outside"]), (2, 6, 0, 10))
        self.assertEqual(split["submit"], 5)
        first = copies(1)
        first[-1] = (Decimal(5), Decimal(6), None)
        split = cost.device_cost(pair, {1: first, 2: copies(8)})
        self.assertEqual(
            (split["shared"], split["union"], split["switch"], split["gaps"], split["outside"]), (0, 8, 2, 1, 5)
        )
        for role in ("prefetch", "demand"):
            pair[role + "_loaded"] = []
            pair[role + "_bytes"] = 0
        split = cost.device_cost(pair, {})
        self.assertEqual((split["union"], split["outside"]), (0, 16))

    def test_whole_capture_includes_unpaired_batches(self):
        report = cost.all_transfers({1: copies(2), 2: copies(4), 17: copies(10)})
        self.assertIn("12 笔", report)
        self.assertIn("交集 0.002 ms，并集 0.010 ms", report)
        self.assertIn("未搬运时间 0.002 ms", report)
        with self.assertRaisesRegex(ValueError, "no Decode copies"):
            cost.all_transfers({})

    def test_invalid_transfer_or_span(self):
        p = sample()
        with self.assertRaisesRegex(ValueError, "assignment"):
            cost.device_cost(p, {1: copies(1), 2: copies(5)[:-1]})
        p["span_us"] = 1
        with self.assertRaises(ValueError):
            cost.device_cost(p, {1: copies(1), 2: copies(5)})

    def test_serial_lane_and_dual_use_same_call_ids(self):
        markers = []
        callbacks = []
        for call, kind, t in ((1, "prefetch", 1), (2, "reactive", 6)):
            callbacks.append(dict(call=call, kind=kind, layer=1, tid="1", pid="7"))
            for stage, start, dur in (("load_submit", t, 1), ("synchronize", t + 1, 3), ("expert_load_evidence", t, 1)):
                name = f"moe_offload/{stage}|kind={kind}|layer=1|call={call}|loaded=1|bytes={cost.EXPERT_BYTES}"
                markers.append(dict(ph="X", pid=7, tid=1, ts=start, dur=dur, name=name))
            for i in range(4):
                markers.append(dict(ph="X", pid=9, tid=10, ts=t + i, dur=1, name="MEMCPY_ASYNC"))
        batches = {}
        with (
            patch.object(io, "events", return_value=markers),
            patch.object(io, "calibration", return_value=((0, 20), 0, {"9"})),
        ):
            io.copies(None, {("9", "10"): "serial"}, callbacks=callbacks, by_call=batches)
        self.assertEqual(batches, {1: copies(1), 2: copies(6)})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            io.select_decode_rows(copies(1), [(1, 5, 4, 1)], 0, "prefetch", by_call=batches)

    def test_same_loads_and_contributions(self):
        p = sample()
        p["cost"] = cost.device_cost(p, {1: copies(1), 2: copies(3)})
        q = dict(p, cost=dict(p["cost"], shared=0.0, span=17.0))
        z = dict(q, cost=dict(q["cost"], span=19.0))
        diff = dict(q, prefetch_loaded=[9], demand_loaded=[5])
        a = service("parallel2_multi", 100, [p, q, p])
        b = service("parallel2_event", 101, [q, z, diff])
        lines = cost.compare(a, b)
        self.assertIn("同加载 2/3", lines[0])
        self.assertIn("对并集变化贡献", lines[1])
        self.assertEqual([line.split(" | ")[-1] for line in lines[-3:]], ["+1.500", "+0.500", "+1.000"])
        fixed = service("prefetch2_multi", 101, [q, dict(q, layer=3)])
        direct = service("parallel2_multi", 100, [p, dict(z, layer=3)])
        rows = cost.compare(fixed, direct)
        self.assertIn("选中层 | 1 |", rows[-2])
        self.assertIn("其余层 | 1 |", rows[-1])
        b["output"] = "different"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            cost.compare(a, b)

    def test_variants_accept_actual_command_layout(self):
        def extract(_folder, *, serial, by_call):
            by_call.update({1: copies(1), 2: copies(6)})
            return [], []

        p = sample()
        result = dict(
            physical_npu=3,
            expert_host_allocator="acl_legacy",
            output_match=True,
            stream_samples=[dict(decode_us=2000)] * 20,
        )
        fixture = dict(output="test", pairs=[p], excluded={})
        text = (cost.ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "load_case", return_value=fixture),
            patch.object(cost, "read_model_rows", side_effect=extract),
        ):
            cases = []
            for name in (*cost.FAMILIES[1], *cost.LAYER_GROUPS[2:]):
                parallel = name.startswith("parallel")
                folder = Path(tmp) / name
                (folder / "native").mkdir(parents=True)
                argv = run.service_command(
                    text,
                    "native",
                    folder / "lib",
                    8156,
                    host_cpus=(63, 62),
                    prefetch_experts=2,
                    parallel_demand=parallel,
                    completed_fastpath=parallel,
                    expert_host_allocator="acl_legacy",
                    parallel_trial=cost.MODES[name],
                )
                # A resumed serial group uses a new control port in its saved same-service argv.
                port = 18157 if name == "prefetch2_multi" else 18156
                argv = run.profile_command(argv, folder / "profile", port)
                (folder / "native/command.json").write_text(json.dumps(argv))
                result["physical_npu"] = 1 if name == "prefetch2_multi" else 2
                (folder / "native/timing_result.json").write_text(json.dumps(result))
                cases.append(cost.measure(folder))
            self.assertEqual(cases[0]["settings"], cases[1]["settings"])
            self.assertEqual(cases[1]["settings"], cases[2]["settings"])
            self.assertEqual(cases[0]["mean"], 2.0)
            self.assertIn("callback_timing_port=18157", " ".join(cases[0]["lines"]))
            self.assertIn("跨卡 NPU 1→2", cost.compare(cases[0], cases[1])[0])
            original = cases[0]["settings"]
            for field in (
                "offload.host_sync_worker_cpu",
                "offload.callback_mstx_enabled",
                "callback_timing_enabled",
                "model",
                "speculative_config",
                "expert_host_allocator",
            ):
                self.assertIn(field, original)
                altered = dict(cases[0], settings={**original, field: None})
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    cost.compare(altered, cases[1])
            index = argv.index("--additional-config") + 1
            cfg = json.loads(argv[index])
            for invalid in (True, -1, 65536, "18156"):
                cfg["expert_offload_config"]["callback_timing_port"] = invalid
                argv[index] = json.dumps(cfg)
                (folder / "native/command.json").write_text(json.dumps(argv))
                with self.assertRaisesRegex(ValueError, "invalid callback_timing_port"):
                    cost.measure(folder)
            cfg["expert_offload_config"]["callback_timing_port"] = 18156
            argv[index] = json.dumps(cfg)
            (folder / "native/command.json").write_text(json.dumps(argv))
            for case in cases[3:]:
                self.assertEqual(case["settings"], cases[0]["settings"])
            p["layer"] = 3
            p["prefetch_loaded"] = [1, 2, 3]
            with self.assertRaisesRegex(ValueError, "shape"):
                cost.measure(folder)
            p["prefetch_loaded"] = [1]
            p["prefetch_rows"] = 1
            with self.assertRaisesRegex(ValueError, "shape"):
                cost.measure(folder)

    def test_layer_policy_keeps_changed_loads_and_counts_reload(self):
        before = dict(sample(), prefetch_evicted=[9], cost=dict(union=6, switch=2))
        after = dict(
            before,
            prefetch_loaded=[5, 9],
            prefetch_evicted=[1, 2],
            demand_loaded=[],
            prefetch_bytes=2 * cost.EXPERT_BYTES,
            demand_bytes=0,
            cost=dict(union=7, switch=0),
            span_us=15,
        )
        a = service("parallel2_multi", 100, [before, before])
        b = service("parallel2_layered", 99, [after, dict(after, requested=[7])])
        with self.assertRaisesRegex(ValueError, "no exact"):
            cost.compare(a, b)
        lines = cost.compare_layers(a, b)
        self.assertIn("选中层 | 1 | 1/1 | -1 | +50.000 | 1/0 | +0.000 | +1.000 | -2.000 | -1.000 | -1.000", lines)
        after["prefetch_evicted"] = None
        with self.assertRaisesRegex(ValueError, "eviction"):
            cost.compare_layers(a, b)
        b["output"] = "different"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            cost.compare_layers(a, b)

    def test_resumed_round_keeps_same_card_and_mixed_comparisons(self):
        p = dict(sample(), prefetch_evicted=[7], cost=cost.device_cost(sample(), {1: copies(1), 2: copies(6)}))
        rounds = [[dict(service(name, 100, [p]), physical_npu=2) for name in cost.LAYER_GROUPS] for _ in range(2)]
        resumed = rounds[1]
        resumed[0]["physical_npu"] = 1
        self.assertIn("跨卡 NPU 1→2", cost.compare_layers(resumed[0], resumed[2])[0])
        report = cost.balanced(rounds)
        self.assertIn("跨卡 NPU 2→2 / 1→2", report[1])
        self.assertNotIn("跨卡", report[2])
        self.assertIn("跨卡", report[3])
        self.assertNotIn("跨卡", report[4])
        self.assertIn("跨卡", report[5])
        for case in resumed:
            case["physical_npu"] = 1
        self.assertIn("轮间换卡", cost.balanced(rounds)[1])
        resumed[0]["settings"]["model"] = "different"
        with self.assertRaisesRegex(ValueError, "model"):
            cost.balanced(rounds)

    def test_layer_trial_requires_runtime_confirmation(self):
        marker = f"[MOE-NATIVE] PREFETCH_EXTRA_LAYERS={list(run.EXTRA_PREFETCH_LAYERS)}"
        for mode, base in (
            ("serial_layered", "SERIAL_PREDICTION_ROWS=3"),
            ("layered", "PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3"),
        ):
            log = f"[MOE-NATIVE] {base}"
            run.verify_parallel_trial(mode, marker + "\n" + log)
            for wrong in (log, marker.replace("42", "41") + "\n" + log):
                with self.assertRaisesRegex(RuntimeError, "layer-specific"):
                    run.verify_parallel_trial(mode, wrong)

    def test_layer_event_positions(self):
        batches = {1: copies(1) + copies(5), 2: copies(7)}
        report = cost.fence_report([sample()], batches, "layered_tail")
        self.assertIn("两侧大权重交集 0.000", report)
        self.assertIn("按需权重交集 2.000", report)
        with self.assertRaisesRegex(ValueError, "before full"):
            cost.fence_report([sample()], batches, "layered_full")
        batches[2] = copies(6)
        with self.assertRaisesRegex(ValueError, "before weights"):
            cost.fence_report([sample()], batches, "layered_tail")
        self.assertIn("两侧大权重交集 1.000", cost.fence_report([sample()], batches, "layered"))
        batches[2] = copies(9)
        cost.fence_report([sample()], batches, "layered_full")

    def test_layer_event_configuration_and_confirmation(self):
        text = (cost.ROOT / "script/test_graph2.sh").read_text(encoding="utf-8")
        for trial, fence in cost.LAYER_FENCES.items():
            command = run.service_command(
                text,
                "native",
                Path("lib"),
                8156,
                host_cpus=(63, 62),
                prefetch_experts=2,
                parallel_demand=True,
                completed_fastpath=True,
                parallel_trial=trial,
            )
            fields = json.loads(command[command.index("--additional-config") + 1])["expert_offload_config"]
            self.assertEqual(fields["native_parallel_layer_fence"], fence)
            self.assertFalse(fields.get("native_parallel_device_ordered", False))
            self.assertEqual(fields["expert_prefetch_tokens"], 3)
            layers = list(cost.EXTRA_PREFETCH_LAYERS)
            log = [
                f"[MOE-NATIVE] PREFETCH_EXTRA_LAYERS={layers}",
                "[MOE-NATIVE] PARALLEL_REUSE_PLAN=False PREDICTION_ROWS=3",
            ]
            log.extend(f"[MOE-NATIVE] LAYER_FENCE={fence} layer={i}" for i in layers)
            run.verify_parallel_trial(trial, "\n".join(log))
            with self.assertRaisesRegex(RuntimeError, "fence"):
                run.verify_parallel_trial(trial, "\n".join(log[:-1]))

    def test_one_round_fence_sweep(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "next_output", return_value=Path(tmp)),
            patch.object(cost, "wait_port_free"),
            patch.object(cost.subprocess, "run") as run_mock,
            patch.object(cost, "analyze") as analyze,
        ):
            self.assertEqual(cost.main(["--retest", "--fence-sweep", "--npu", "5", "--numa", "1", "--auto-ports"]), 0)
            cmd = run_mock.call_args.args[0]
            self.assertEqual(run_mock.call_count, 1)
            self.assertEqual(cmd[cmd.index("--npu") + 1], "5")
            self.assertEqual(tuple(cmd[cmd.index("--variant") + 1 : cmd.index("--output-root")]), cost.FENCE_GROUPS)
            self.assertEqual(analyze.call_args.args[1], cost.FENCE_GROUPS)

    def test_layer_sweep_reverses_all_four_and_reports_interaction(self):
        cases = [service(name, mean) for name, mean in zip(cost.LAYER_GROUPS, (100, 98, 101, 97))]
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "next_output", return_value=Path(tmp)),
            patch.object(cost, "wait_port_free"),
            patch.object(cost.subprocess, "run") as execute,
            patch.object(cost, "analyze", return_value=cases),
        ):
            self.assertEqual(cost.main(["--retest", "--layer-sweep", "--npu", "1", "--numa", "1", "--auto-ports"]), 0)
            self.assertEqual(execute.call_count, 2)
            for call, names in zip(execute.call_args_list, (cost.LAYER_GROUPS, cost.LAYER_GROUPS[::-1])):
                cmd = call.args[0]
                self.assertEqual(tuple(cmd[cmd.index("--variant") + 1 : cmd.index("--output-root")]), names)
            summary = (Path(tmp) / "summary.txt").read_text(encoding="utf-8")
            self.assertIn("额外 ΔDecode -2.000/-2.000 ms", summary)

    def test_retest_cli_hardware_applies_to_both_rounds(self):
        names = cost.FAMILIES[1]
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "next_output", return_value=Path(tmp)),
            patch.object(cost, "wait_port_free"),
            patch.object(cost.subprocess, "run") as execute,
            patch.object(cost, "analyze", return_value=[service(name, 100) for name in names]),
        ):
            args = ["--retest", "--npu", "0", "--numa", "0", "--host-cpus", "31,30"]
            self.assertEqual(cost.main([*args, "--port", "8157", "--timing-port", "18157"]), 0)
            self.assertEqual(execute.call_count, 2)
            for call in execute.call_args_list:
                cmd = call.args[0]
                self.assertEqual(cmd[:2], ["numactl", "--membind=0"])
                self.assertEqual(cmd[cmd.index("--npu") + 1], "0")
                self.assertEqual(cmd[cmd.index("--host-cpus") + 1], "31,30")
                self.assertEqual(cmd[cmd.index("--port") + 1], "8157")
                self.assertEqual(cmd[cmd.index("--timing-port") + 1], "18157")
            summary = (Path(tmp) / "summary.txt").read_text(encoding="utf-8")
            self.assertEqual(summary.count("NPU=0 NUMA=0 CPU=31,30"), 2)

    def test_invalid_hardware_or_offline_options_fail_before_output(self):
        with patch.object(cost, "next_output") as create:
            for args in (
                ["--retest", "--npu", "-1"],
                ["--retest", "--numa", "-1"],
                ["--source", "saved", "--npu", "0"],
                ["--numa", "0"],
                ["--host-cpus", "none"],
                ["--auto-ports"],
                ["--source", "saved", "--timing-port", "18157"],
                ["--retest", "--port", "0"],
                ["--retest", "--timing-port", "65536"],
                ["--retest", "--port", "18156"],
                ["--retest", "--auto-ports", "--port", "8157"],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    cost.main(args)
                self.assertEqual(error.exception.code, 2)
            create.assert_not_called()

    def test_auto_ports_reused_for_both_rounds(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "next_output", return_value=Path(tmp)),
            patch.object(cost, "wait_port_free") as probe,
            patch.object(cost.subprocess, "run") as execute,
            patch.object(cost, "analyze", return_value=[service(n, 100) for n in cost.FAMILIES[1]]),
        ):
            self.assertEqual(cost.main(["--retest", "--auto-ports"]), 0)
            pairs = []
            for call in execute.call_args_list:
                cmd = call.args[0]
                pairs.append(tuple(int(cmd[cmd.index(key) + 1]) for key in ("--port", "--timing-port")))
            self.assertEqual(len(pairs), 2)
            self.assertEqual(pairs[0], pairs[1])
            self.assertNotEqual(*pairs[0])
            self.assertTrue(all(1 <= port <= 65535 for port in pairs[0]))
            self.assertEqual([c.args[0] for c in probe.call_args_list], list(pairs[0]) * 2)

    def test_live_listener_stops_before_round_and_is_reported(self):
        with (
            TemporaryDirectory() as tmp,
            socket.socket() as listener,
            patch.object(cost, "next_output", return_value=Path(tmp)),
            patch.object(cost.subprocess, "run") as execute,
        ):
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            other = 8157 if port != 8157 else 8158
            self.assertEqual(cost.main(["--retest", "--port", str(port), "--timing-port", str(other)]), 1)
            execute.assert_not_called()
            self.assertIn(f"--port={port}", (Path(tmp) / "summary.txt").read_text(encoding="utf-8"))

    def test_child_error_propagates_to_summary(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "next_output", return_value=Path(tmp)),
            patch.object(cost, "wait_port_free"),
            patch.object(cost.subprocess, "run", side_effect=cost.subprocess.CalledProcessError(1, "suite")) as execute,
        ):
            folder = Path(tmp) / "round_01/token128/parallel2_event/native"
            folder.mkdir(parents=True)
            (folder / "run_status.json").write_text(json.dumps({"error": "Port 8156 is unavailable"}))
            self.assertEqual(cost.main(["--retest"]), 1)
            execute.assert_called_once()
            self.assertIn("FAILED parallel2_event Port 8156", (Path(tmp) / "summary.txt").read_text(encoding="utf-8"))

    def test_reversed_retest_and_output_gate(self):
        names = cost.FAMILIES[1]
        rounds = [[service(n, t) for n, t in zip(names, times)] for times in ((100, 98, 95), (102, 103, 94))]
        with (
            TemporaryDirectory() as tmp,
            patch.object(cost, "wait_port_free"),
            patch.object(cost.subprocess, "run") as execute,
            patch.object(cost, "analyze", side_effect=rounds),
        ):
            cost.retest(Path(tmp), lambda *_: None)
            self.assertEqual(execute.call_count, 2)
            for call, order in zip(execute.call_args_list, (names, names[::-1])):
                cmd = call.args[0]
                self.assertEqual(tuple(cmd[cmd.index("--variant") + 1 : cmd.index("--output-root")]), order)
                self.assertIn("--membind=1", cmd)
                self.assertEqual(cmd[cmd.index("--npu") + 1], "3")
                self.assertEqual(cmd[cmd.index("--host-cpus") + 1], "63,62")
                self.assertEqual(cmd[cmd.index("--port") + 1], "8156")
                self.assertEqual(cmd[cmd.index("--timing-port") + 1], "18156")
                self.assertIn("128", cmd)
        report = cost.balanced(rounds)
        self.assertIn("方向不一致", report[1])
        self.assertIn("两轮均缩短", report[2])
        rounds[1][2]["output"] = "different"
        with self.assertRaisesRegex(ValueError, "signatures"):
            cost.balanced(rounds)
