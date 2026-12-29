# SPDX-License-Identifier: Apache-2.0
"""Read negotiated PCIe speed and width during existing Guard runs, without a profiler."""

import json
import threading
import time
from collections import Counter
from pathlib import Path

from audit_native_window import PCI_ADDRESS

POLL_SECONDS = 1
PCI_SYSFS = Path("/sys/bus/pci/devices")


def link_paths(snapshot, root=PCI_SYSFS):
    # The snapshot contains one line per BDF on the path to the root complex.
    paths = {}
    for line in snapshot.splitlines():
        bdf, _, _ = line.partition(" ")
        if PCI_ADDRESS.fullmatch(bdf):
            paths[bdf] = root / bdf
    return paths


def negotiated(path):
    try:
        speed = (path / "current_link_speed").read_text().strip()
        width = (path / "current_link_width").read_text().strip()
        return f"{speed} x{width}"
    except OSError:
        return "unavailable"


class DecodeLinks:
    def __init__(self, snapshot):
        self.paths = link_paths(snapshot)
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, name="GuardLinkSampler", daemon=True)

    def _poll(self):
        while not self.stop.is_set():
            start = time.time_ns() // 1000
            states = {bdf: negotiated(path) for bdf, path in self.paths.items()}
            self.samples.append((start, time.time_ns() // 1000, states))
            self.stop.wait(POLL_SECONDS)

    def __enter__(self):
        if self.paths:
            self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        if self.paths:
            self.thread.join()

    def report(self, path):
        """Filter to the first-to-last-content window of each successful timed request."""
        rows = json.loads(path.read_text(encoding="utf-8"))["stream_samples"]
        windows = []
        for row in rows:
            start = row["request_start_epoch_us"]
            windows.append((start + row["ttft_us"], start + row["output_latency_us"]))
        lines = []
        for bdf in self.paths:
            counts = Counter()
            covered = 0
            for first, last in windows:
                values = [states[bdf] for begin, end, states in self.samples if first <= begin <= end <= last]
                covered += bool(values)
                counts.update(values)
            lines.append(
                f"DECODE_LINK {path.parents[1].name} {bdf} requests={covered}/{len(rows)} snapshots={dict(counts)}"
            )
        return "\n".join(lines) or "DECODE_LINK UNAVAILABLE 缺少可用的 PCI 地址。"
