# SPDX-License-Identifier: Apache-2.0
"""Validate optional hardware discovery, failure reporting, and device isolation."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import probe_moe_950 as probe  # noqa: E402


class TestProbe950(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": "1,2"})
        env.start()
        self.addCleanup(env.stop)
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_visibility(self):
        self.assertEqual(probe.selection(0, None)["ASCEND_RT_VISIBLE_DEVICES"], "0")
        self.assertEqual(probe.selection(2, "1, 2", 1)["ASCEND_RT_VISIBLE_DEVICES"], "2,1")
        for args in [(1, "", None), (1, None, 1), (1, "1", 2), (-2, None, 1), (1, None, -1)]:
            with self.assertRaises(ValueError):
                probe.selection(*args)

    def test_pcie(self):
        self.assertAlmostEqual(probe.link_rate("32.0 GT/s PCIe", "16"), 63.01538, places=4)
        self.assertAlmostEqual(probe.link_rate("5.0 GT/s", "4"), 2)
        for args in [("64 GT/s", "4"), ("32 GT/s", "?"), ("?", "8"), ("5 GT/s", "0")]:
            self.assertIsNone(probe.link_rate(*args))
        endpoint = self.root / "0000:ca:01.0"
        with mock.patch.object(probe, "read", side_effect=lambda p: "1" if p.name == "numa_node" else "?"):
            name, data = next(probe.pci_hops("CA:01.0", self.root))
        self.assertEqual(name, endpoint.name)
        self.assertEqual(data["numa_node"], "1")
        self.assertEqual(data["max_link_width"], "?")
        self.assertFalse(list(probe.pci_hops("../etc", self.root)))

    def test_aicpu_requires_both_markers_and_zero_exit(self):
        markers = "AICPU_EAGER PASS\nAICPU_GRAPH PASS\n"
        for response, expected in [((0, markers), True), ((0, markers.splitlines()[0]), False), ((1, markers), False)]:
            with mock.patch.object(probe, "execute", side_effect=[(0, ""), (0, ""), response]) as call:
                self.assertEqual(probe.test_kernel(self.root, 1, 0, (0, 2)), expected)
                self.assertEqual(call.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "1")
                self.assertIn("--membind=0", call.call_args.args[0])
        with mock.patch.object(probe, "execute", return_value=(1, "build failed")) as call:
            self.assertFalse(probe.test_kernel(self.root, 1, 0, (0, 2)))
            call.assert_called_once()

    def test_two_rank_check(self):
        with mock.patch.object(probe, "sdk_paths", return_value=None), mock.patch.object(probe, "execute") as call:
            self.assertFalse(probe.check_links(self.root, 2, 1, 1, (63, 62)))
            call.assert_not_called()
        with mock.patch.object(probe, "sdk_paths", return_value=(self.root, self.root)):
            for output, expected in [("CCU_LINKS INCONCLUSIVE", False), ("CCU_LINKS NO_BIDIRECTIONAL_CANDIDATE", True)]:
                with mock.patch.object(probe, "execute", side_effect=[(0, ""), (0, output)]) as call:
                    self.assertEqual(probe.check_links(self.root, 2, 1, 1, (63, 62)), expected)
                    self.assertEqual(call.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "2,1")

    def test_missing_instance_api_keeps_links_available(self):
        (self.root / "hccl").mkdir()
        (self.root / "hccl/hccl_ccu_res.h").touch()
        (self.root / "libhcomm.so").touch()
        replies = [(1, "instance symbol missing"), (0, ""), (0, "CCU_LINKS BIDIRECTIONAL_CANDIDATE")]
        with (
            mock.patch.object(probe, "sdk_paths", return_value=(self.root, self.root)),
            mock.patch.object(probe, "execute", side_effect=replies) as call,
        ):
            self.assertTrue(probe.check_links(self.root, 1, 2, 1, (63, 62)))
            self.assertIn("-DPROBE_CCU_INSTANCE", call.call_args_list[0].args[0])
            self.assertNotIn("-DPROBE_CCU_INSTANCE", call.call_args_list[1].args[0])
            self.assertIn("-lhcomm", call.call_args_list[1].args[0])
            self.assertNotIn("-lhccl", call.call_args_list[1].args[0])

    def test_probe_does_not_select_another_device_implicitly(self):
        argv = ["probe", "--npu", "1", "--numa", "1"]
        with (
            mock.patch.object(probe, "ROOT", self.root),
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(probe, "report"),
            mock.patch.object(probe, "resolve_host_cpus", return_value=(63, 62)),
            mock.patch.object(probe, "execute", return_value=(1, "")),
            mock.patch.object(probe, "test_kernel", return_value=False),
            mock.patch.object(probe, "check_links", return_value=True) as links,
        ):
            self.assertEqual(probe.main(), 1)
            links.assert_not_called()
            argv.extend(["--peer", "2"])
            self.assertEqual(probe.main(), 1)
            links.assert_called_once()
        self.assertEqual(list(self.root.iterdir()), [])
