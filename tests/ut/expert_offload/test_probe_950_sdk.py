# SPDX-License-Identifier: Apache-2.0
"""Exercise toolkit discovery and isolated compile invocations without a device."""

import io
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import probe_moe_950 as probe  # noqa: E402


class TestProbe950Sdk(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name)
        self.sdk = self.build / "CANN 9.1"
        self.sdk.mkdir()
        self.arch = self.sdk / "x86_64-linux"
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(probe.platform, "machine", return_value="x86_64"))
        stack.enter_context(mock.patch.dict(os.environ, {"ASCEND_HOME_PATH": str(self.sdk)}, clear=True))
        self.log = stack.enter_context(redirect_stdout(io.StringIO()))

    @staticmethod
    def touch(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_packages_in_arch_and_root(self):
        asc = self.touch(self.arch / "lib64/cmake/asc/ASCConfig.cmake")
        cpu = self.touch(self.sdk / "cmake/AICPU/aicpu-config.cmake")
        replies = [(0, ""), (0, ""), (0, "AICPU_EAGER PASS\nAICPU_GRAPH PASS\n")]
        with mock.patch.object(probe, "execute", side_effect=replies) as run:
            self.assertTrue(probe.test_kernel(self.build, 1, 0, (0, 2)))
        configure = run.call_args_list[0].args[0]
        self.assertIn(f"-DASC_DIR={asc.parent}", configure)
        self.assertIn(f"-DAICPU_DIR={cpu.parent}", configure)
        self.assertEqual(run.call_args_list[1].args[0][:2], ["cmake", "--build"])
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", os.environ)

    def test_explicit_package_and_shared_config_folder(self):
        folder = self.sdk / "compiler/latest/lib64/cmake/ASC"
        self.touch(folder / "ASCConfig.cmake")
        self.touch(folder / "AICPUConfig.cmake")
        override = self.touch(self.build / "extra/asc-config.cmake")
        result = probe.cmake_config_dirs((self.sdk,), {"ASC_DIR": str(override.parent)})
        self.assertEqual(result, {"ASC": override.parent, "AICPU": folder})

    def test_bisheng_direct_build_uses_device_archive(self):
        header = self.touch(self.arch / "include/ascendc/aicpu_api/aicpu_api.h")
        library = self.touch(self.arch / "lib64/device/lib64/libaicpu_api.a")
        self.touch(self.sdk / "include/acl/acl.h")
        compiler = str(self.arch / "ccec_compiler/bin/bisheng")
        replies = [(1, "missing ASCConfig.cmake"), (0, ""), (0, ""), (0, ""), (0, "AICPU_EAGER PASS\nAICPU_GRAPH PASS")]
        with (
            mock.patch.object(probe.shutil, "which", return_value=compiler),
            mock.patch.object(probe, "execute", side_effect=replies) as run,
        ):
            self.assertTrue(probe.test_kernel(self.build, 1, 0, (0, 2)))
        cmds = [call.args[0] for call in run.call_args_list]
        self.assertEqual(cmds[1][0], compiler)
        self.assertIn(f"--cce-aicpu-L{library.parent}", cmds[1])
        self.assertIn("--cce-aicpu-laicpu_api", cmds[1])
        self.assertIn(f"-I{header.parent}", cmds[1])
        self.assertIn("--npu-arch=dav-3510", cmds[2])
        self.assertEqual(cmds[3][-2:], ["-o", "probe"])

    def test_missing_aicpu_tools_do_not_launch_device(self):
        with (
            mock.patch.object(probe.shutil, "which", return_value=None),
            mock.patch.object(probe, "execute", return_value=(1, "configure failed")) as run,
        ):
            self.assertFalse(probe.test_kernel(self.build, 1, 0, (0, 2)))
        run.assert_called_once()
        for item in ("ASCConfig.cmake", "AICPUConfig.cmake", "bisheng", "aicpu_api.h", "libaicpu_api.a"):
            self.assertIn(item, self.log.getvalue())

    def test_ccu_header_in_nested_public_include(self):
        inc = self.sdk / "include"
        self.touch(inc / "hccl/hccl_rank_graph.h")
        self.touch(inc / "hccl/hccl_ccu_res.h")
        self.touch(self.arch / "lib64/libhcomm.so")
        os.environ["ASCEND_HOME_PATH"] = str(self.arch)
        for name in ("hcomm/ccu", "hccl/ccu", "ccu", "hcomm/ccu/types"):
            with self.subTest(directory=name):
                header = self.touch(self.arch / "include" / name / "ccu_types.h")
                with mock.patch.object(
                    probe, "execute", side_effect=[(0, ""), (0, "CCU_LINKS BIDIRECTIONAL_CANDIDATE")]
                ) as run:
                    self.assertTrue(probe.check_links(self.build, 1, 2, 1, (63, 62)))
                cmd = run.call_args_list[0].args[0]
                self.assertIn(f"-I{header.parent}", cmd)
                self.assertIn("-DPROBE_CCU_INSTANCE", cmd)
                self.assertIn("-lhcomm", cmd)
                self.assertIn(str(header), self.log.getvalue())
                header.unlink()
