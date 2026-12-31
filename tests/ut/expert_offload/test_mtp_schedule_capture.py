# SPDX-License-Identifier: Apache-2.0

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_mtp_rows as audit  # noqa: E402
import mtp_schedule_capture as capture  # noqa: E402


class TestScheduleCapture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.group = Path(directory.name)
        self.native = self.group / "native"
        self.native.mkdir()
        sample = {"digest": "same", "usage": {"prompt_tokens": 5, "completion_tokens": 128}}
        timing = dict(
            parallel_trial=capture.MARGIN_TRIAL,
            output_match=True,
            requests=2,
            stream_samples=[sample, sample],
        )
        (self.native / "timing_result.json").write_text(json.dumps(timing), encoding="utf-8")
        (self.native / "profile_samples.json").write_text(json.dumps([sample]), encoding="utf-8")
        step = np.full((audit.LAYERS, audit.WORDS), audit.EMPTY, dtype=np.uint64)
        step[:, 0] = np.arange(audit.LAYERS)
        step[:, 1:4] = (3, 6, 2)
        step[:, 4:22] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 6, 0, 1, 2, 3, 5, 7]
        step[:, 22:24] = (6, 7)
        step[:, 40:48] = [0, 1, 2, 3, 4, 5, 8, 9]
        self.batch = [
            dict(
                layer=layer,
                rows=3,
                need=set(range(8)),
                dm={6, 7},
                pf={2, 3} if layer else set(),
                pf_ev={10, 11} if layer else set(),
                dm_ev={8, 9},
            )
            for layer in range(audit.LAYERS)
        ]
        # A previous partial graph, prefill, 42 complete dual-draft steps,
        # a truncated verifier step and three unlabeled asynchronous layers.
        self.labels = [dict(step=0, end=2, drafts=0, accepted=0)]
        for i in range(1, 44):
            self.labels.append(dict(step=i, end=2 + i * audit.LAYERS, drafts=2, accepted=2 if i <= 42 else 0))
        self.arena = np.vstack([np.zeros_like(step[:1]), step[-2:]] + [step] * 43 + [step[:3]])
        self.arena[0, 1] = len(self.arena) - 1
        self.visits = [dict(v) for v in self.batch * 43 + self.batch[:1]]

    def read(self):
        self.arena.tofile(self.native / "demand_rows.bin")
        (self.native / "route_steps.jsonl").write_text(
            "\n".join(json.dumps(item) for item in self.labels), encoding="utf-8"
        )
        return capture.read_routes(self.group, self.visits)

    def test_keeps_causal_row_order_and_complete_steps(self):
        rows, lines = self.read()
        self.assertEqual(len(rows), 42 * audit.LAYERS)
        self.assertEqual(rows[0][:2], (1, 0))
        self.assertEqual(rows[-1][:2], (42, 42 * audit.LAYERS - 1))
        self.assertEqual(rows[0][2].shape, (3, 6))
        self.assertEqual(rows[0][2][:, -1].tolist(), [5, 6, 7])
        self.assertIn("2/3", lines[-1])
        self.assertIn("0/1", lines[-1])

    def test_rejects_same_count_different_ids_and_reservations(self):
        original = self.visits[audit.LAYERS + 2]
        for key, value in (
            ("dm", {5, 7}),
            ("need", set(range(1, 9))),
            ("pf", {2, 6}),
            ("pf_ev", {2, 10}),
            ("dm_ev", {4, 8}),
            ("rows", 2),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Host alignment"):
                self.visits[audit.LAYERS + 2] = {**original, key: value}
                self.read()

    def test_ambiguous_boundary_requires_distinguishing_data(self):
        self.visits = self.batch + self.visits[:-1]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.read()
        self.visits[0] = {**self.visits[0], "dm": {1, 6}}
        rows, _ = self.read()
        self.assertEqual(rows[0][:2], (1, audit.LAYERS))

    def test_rejects_profile_output_mismatch(self):
        sample = {"digest": "different", "usage": {"prompt_tokens": 5, "completion_tokens": 128}}
        (self.native / "profile_samples.json").write_text(json.dumps([sample]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "profile output"):
            self.read()

    def test_incomplete_labels_or_host_coverage(self):
        self.visits = self.visits[:-2]
        with self.assertRaisesRegex(ValueError, "Host alignment"):
            self.read()
        self.labels.pop()
        with self.assertRaisesRegex(ValueError, "unfinished"):
            self.read()

    def test_bad_verifier_or_trailing_graph(self):
        self.arena[-1, 0] = 4
        with self.assertRaisesRegex(ValueError, "trailing graph"):
            self.read()
        self.labels[17]["accepted"] = None
        with self.assertRaisesRegex(ValueError, "acceptance"):
            self.read()

    def test_rejects_active_capture(self):
        self.arena[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "arena"):
            self.read()
