# SPDX-License-Identifier: Apache-2.0
"""Linux NUMA fallback, PCIe sampling boundaries and board discovery."""

import ctypes as ct
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import moe_decode_links as links  # noqa: E402
import moe_numa_exec as binding  # noqa: E402
import probe_moe_950 as probe  # noqa: E402


class LaunchTest(unittest.TestCase):
    def test_preserve_binding(self):
        with mock.patch.object(binding.shutil, "which", return_value="/usr/bin/numactl"):
            self.assertEqual(binding.launch_prefix(1), ["numactl", "--membind=1"])
        with mock.patch.object(binding.shutil, "which", return_value=None):
            self.assertIn("--membind=0", binding.launch_prefix(0))
            self.assertNotIn("--functional", binding.launch_prefix(0))
            argv = probe.bound_command(Path("probe"), 0, (63, 62))
            self.assertIn("--physcpubind=63,62", argv)
            self.assertIn("--functional", argv)

    def test_libnuma_mask(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(binding.ct, "CDLL") as lib:
            nodes = Path(tmp)
            node = binding.BITS_PER_WORD + 1
            (nodes / f"node{node}").mkdir()
            setter = lib.return_value.set_mempolicy
            setter.return_value = 0
            binding.bind_memory(node, nodes)
            mode, mask, length = setter.call_args.args
            self.assertEqual((mode, list(mask), length), (2, [0, 2], 2 * binding.BITS_PER_WORD))
            setter.return_value = -1
            with self.assertRaises(OSError):
                binding.bind_memory(node, nodes)
            with self.assertRaises(ValueError):
                binding.bind_memory(0, nodes)
        self.assertEqual(ct.sizeof(ct.c_ulong) * 8, binding.BITS_PER_WORD)

    def test_do_not_run_timing_when_policy_is_denied(self):
        for soft in (False, True):
            prefix = ["exec", "--membind=0", "--physcpubind=63,62"]
            argv = prefix + (["--functional"] if soft else []) + ["--", "probe", "--flag"]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(binding.os, "sched_getaffinity", create=True, return_value={63, 62}),
                mock.patch.object(binding.os, "sched_setaffinity", create=True) as pin,
                mock.patch.object(binding, "bind_memory", side_effect=PermissionError("denied")),
                mock.patch.object(binding.os, "execvp") as launch,
                redirect_stderr(io.StringIO()),
                redirect_stdout(io.StringIO()),
            ):
                if soft:
                    binding.main()
                    launch.assert_called_once_with("probe", ["probe", "--flag"])
                else:
                    with self.assertRaises(SystemExit):
                        binding.main()
                    launch.assert_not_called()
                pin.assert_called_once_with(0, {63, 62})

    def test_links_ignore_ttft_warmup_and_boundary_crossings(self):
        sampler = links.DecodeLinks("CPU 62\n0000:61:00.0 {}\n0000:60:01.1 {}\n")
        self.assertEqual(len(sampler.paths), 2)
        sampler.samples = [
            (a, b, dict.fromkeys(sampler.paths, label))
            for a, b, label in (
                (10, 19, "warmup"),
                (99, 111, "ttft"),
                (150, 154, "active"),
                (190, 210, "crossing"),
                (290, 296, "idle"),
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixed" / "native" / "timing_result.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    {"stream_samples": [{"request_start_epoch_us": 100, "ttft_us": 25, "output_latency_us": 100}]}
                )
            )
            text = sampler.report(path)
            self.assertEqual(text.count("requests=1/1 snapshots={'active': 1}"), 2)
            with links.DecodeLinks("") as empty:
                self.assertIn("UNAVAILABLE", empty.report(path))

    def test_board_id_without_chip_flag(self):
        replies = [(0, "NPU ID : 1\nNPU ID : 2"), (0, "BDF 0000:61:00.0"), (1, "no board"), (0, "BDF 65:00.0")]
        with (
            mock.patch.object(probe, "execute", side_effect=replies) as run,
            mock.patch.object(probe, "show_path") as show,
            redirect_stdout(io.StringIO()),
        ):
            probe.show_boards({1})
            self.assertNotIn("-c", run.call_args_list[1].args[0])
            self.assertEqual(show.call_args_list, [mock.call("0000:61:00.0"), mock.call("65:00.0")])
