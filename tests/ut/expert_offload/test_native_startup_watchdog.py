# SPDX-License-Identifier: Apache-2.0
"""Exercise post-load stall detection without a model or real-time sleeps."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
from native_startup_watchdog import StartupProgress  # noqa: E402


class StartupWatchdogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "inference.log"
        self.log.write_bytes(b"")
        self.clock = patch("native_startup_watchdog.time.monotonic", return_value=0).start()
        self.addCleanup(patch.stopall)
        self.progress = StartupProgress(self.log)

    def append(self, content):
        with self.log.open("ab") as out:
            out.write(content)

    def test_weight_loading_does_not_start_idle_timeout(self):
        self.append(b"Loading checkpoint shards: 50%\n")
        self.progress.stalled()
        self.clock.return_value = 600
        self.assertFalse(self.progress.stalled())

    def test_stall_expires_120_seconds_after_weight_load(self):
        self.clock.return_value = 298
        self.append(b"[OFFLOAD] weight load (safetensors -> CPU buffer): 298.0s over 66048 calls\n")
        self.assertFalse(self.progress.stalled())
        self.clock.return_value = 417
        self.assertFalse(self.progress.stalled())
        self.clock.return_value = 418
        self.assertTrue(self.progress.stalled())

    def test_new_startup_progress_resets_idle_clock(self):
        self.append(b"[OFFLOAD] weight load (safetensors -> CPU buffer): done\n")
        self.progress.stalled()
        self.clock.return_value = 110
        self.append(b"Graph capture progressing\n")
        self.assertFalse(self.progress.stalled())
        self.clock.return_value = 229
        self.assertFalse(self.progress.stalled())
        self.clock.return_value = 230
        self.assertTrue(self.progress.stalled())

    def test_marker_split_between_reads_is_recognized(self):
        self.append(b"[OFFLOAD] weight lo")
        self.progress.stalled()
        self.clock.return_value = 5
        self.append(b"ad (safetensors -> CPU buffer): done\n")
        self.progress.stalled()
        self.clock.return_value = 125
        self.assertTrue(self.progress.stalled())


if __name__ == "__main__":
    unittest.main()
