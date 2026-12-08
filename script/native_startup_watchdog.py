# SPDX-License-Identifier: Apache-2.0
"""Bound silent startup stalls after CPU expert weight loading completes."""

import time

POST_WEIGHT_IDLE_SECONDS = 120
READ_CHUNK_BYTES = 64 * 1024
WEIGHT_DONE_MARKER = b"[OFFLOAD] weight load (safetensors"


class StartupProgress:
    def __init__(self, log_path):
        self.log_path = log_path
        self.offset = 0
        self.tail = b""
        self.weight_done = False
        self.last_progress = time.monotonic()

    def stalled(self):
        now = time.monotonic()
        with self.log_path.open("rb") as source:
            source.seek(self.offset)
            while chunk := source.read(READ_CHUNK_BYTES):
                data = self.tail + chunk
                if WEIGHT_DONE_MARKER in data:
                    self.weight_done = True
                self.tail = data[-len(WEIGHT_DONE_MARKER):]
                self.last_progress = now
            self.offset = source.tell()
        return self.weight_done and now - self.last_progress >= POST_WEIGHT_IDLE_SECONDS
