# SPDX-License-Identifier: Apache-2.0

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
import audit_native_mtp_rows as audit  # noqa: E402
import tail_capture_reader as reader  # noqa: E402
from guard_ranking import FIELDS  # noqa: E402


def write_capture(directory):
    # A suffix from a preceding request, then prefill, one full two-draft
    # pass, shorter passes, a cut-off pass and one lookahead pass.
    labels = [
        dict(step=0, drafts=2, accepted=2, end=42, gaps=None),
        dict(step=1, drafts=0, accepted=0, end=42, gaps=None),
    ]
    rows = []
    for step, (drafts, accepted) in enumerate([(2, 2)] + [(1, 1)] * 61 + [(2, 1), (2, 0)], start=2):
        batch = np.full((43, audit.WORDS), audit.EMPTY, dtype=np.uint64)
        batch[:, 0] = np.arange(43)
        batch[:, 1:4] = (drafts + 1, 6, 3)
        batch[:, 4 : 4 + (drafts + 1) * 6] = [0, 1, 24, 26, 27, 28] * (drafts + 1)
        batch[:, 22:25] = [26, 27, 28]
        batch[:, 40:] = [*range(22), 24, 25]
        if step == 2:
            rows.extend(batch[1:].copy())
        rows.extend(batch)
        labels.append(dict(step=step, drafts=drafts, accepted=accepted, end=len(rows), gaps=None))
    raw = np.vstack([np.zeros(audit.WORDS, dtype=np.uint64), rows])
    raw[0, 1] = len(rows)
    raw.tofile(directory / "demand_rows.bin")
    (directory / "route_steps.jsonl").write_text("\n".join(map(json.dumps, labels)), encoding="utf-8")
    pairs = int((raw[1:, 0] >= 3).sum())
    guard = dict.fromkeys(FIELDS, 0)
    guard.update(
        pairs=pairs, requested=6 * pairs, loaded=3 * pairs, prefetched=2 * pairs, margin_hits=pairs, peak_hits=pairs
    )
    (directory / "guard_audit.json").write_text(json.dumps(guard), encoding="utf-8")
    check = dict(digest="ok", usage=dict(prompt_tokens=5, completion_tokens=128), decode_us=4500000)
    timing = dict(requests=2, output_match=True, parallel_trial=audit.MARGIN_TRIAL, stream_samples=[check] * 2)
    (directory / "timing_result.json").write_text(json.dumps(timing), encoding="utf-8")
    data = dict(
        cursor=85,
        route_ids=np.tile([0, 1, 24, 26, 27, 28], (39, 3, 1)),
        weights=np.full((39, 3, 6), 0.25, dtype=np.float32),
        predicted_ids=np.tile([24, 25, 0, 1, 2, 3, 4, 5], (39, 3, 1)),
        probabilities=np.tile(np.arange(8, 0, -1) / 64.0, (39, 3, 1)),
        before=np.tile([*range(24), *([-1] * 8)], (39, 1)),
        projection=np.zeros((39, 3, 6, 7), dtype=np.float32),
    )
    np.savez(directory / "tail_step_85.npz", **data)
    return raw, data


class TestTailCaptureReader(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.raw, self.data = write_capture(self.directory)
        self.path = self.directory / "tail_step_85.npz"

    def test_exclusions_and_adjacent_layer_alignment(self):
        frames = reader.read_frames(self.directory)
        self.assertEqual([(f.step, f.layer) for f in frames], [(2, layer) for layer in range(3, 42)])
        self.assertEqual(frames[0].before, frozenset(range(24)))
        self.assertEqual(frames[0].requested, {0, 1, 24, 26, 27, 28})
        self.assertEqual(frames[0].evicted, {22, 23})
        self.assertEqual(frames[0].prefetched, {24, 25})
        self.assertEqual(frames[0].missing, (26, 27, 28))
        np.testing.assert_array_equal(frames[-1].next_route_ids, np.tile([0, 1, 24, 26, 27, 28], (3, 1)))
        np.testing.assert_array_equal(frames[0].projection, self.data["projection"][0])

    def test_missing_or_unrelated_snapshot(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            reader.read_frames(self.directory)
        np.savez(self.path, **{**self.data, "cursor": 84})
        with self.assertRaisesRegex(ValueError, "cursor"):
            reader.read_frames(self.directory)

    def test_bad_step_data(self):
        for key, index, value, error in (
            ("projection", (0, 0, 0, 0), np.nan, "projection"),
            ("probabilities", (0, 0, 1), 0.5, "probabilities"),
            ("before", (0, 0), 1, "duplicate"),
            ("predicted_ids", (0, 0, 0), 25, "predicted IDs"),
            ("route_ids", (0, 0, 0), 22, "route order"),
            ("weights", (0, 0, 1), -1, "weights"),
        ):
            with self.subTest(key=key):
                changed = self.data[key].copy()
                changed[index] = value
                np.savez(self.path, **{**self.data, key: changed})
                with self.assertRaisesRegex(ValueError, error):
                    reader.read_frames(self.directory)

    def test_reject_inconsistent_prefetch_and_protected_eviction(self):
        target = 1 + 42 + 4
        for offset, value, error in ((63, 29, "native prefetch"), (44, 22, "protected candidate")):
            with self.subTest(offset=offset):
                raw = self.raw.copy()
                raw[target, offset] = value
                raw.tofile(self.directory / "demand_rows.bin")
                with self.assertRaisesRegex(ValueError, error):
                    reader.read_frames(self.directory)

    def test_fixed_margin_order_and_ties(self):
        ids = np.array([[29, 28, 0, 1, 2, 3, 30, 31], [27, 28, 0, 1, 2, 3, 30, 31], [26, 28, 0, 1, 2, 3, 30, 31]])
        scores = np.tile(np.array([8, 7, 6, 5, 4, 3, 2, 1]) / 64, (3, 1))
        # 28 wins by accumulation. 29, 27, 26 tie by evidence and peak.
        resident = frozenset(range(24))
        self.assertEqual(reader.select_prefetch(ids, scores, resident), {28, 29})
        scores[1] *= 2
        self.assertEqual(reader.select_prefetch(ids, scores, resident), {27, 28})
        self.assertEqual(reader.select_prefetch(ids, scores, resident | {27, 28, 29}), {26})
        self.assertFalse(reader.select_prefetch(ids, scores, resident | {26, 27, 28, 29}))


if __name__ == "__main__":
    unittest.main()
