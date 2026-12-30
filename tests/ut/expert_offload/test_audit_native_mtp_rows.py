# SPDX-License-Identifier: Apache-2.0

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "script"))
sys.path.insert(0, str(ROOT / "vllm_ascend/expert_offload"))
import audit_native_mtp_rows as audit  # noqa: E402
from guard_ranking import FIELDS  # noqa: E402
from mtp_row_audit import MtpRowAudit  # noqa: E402
from run_native_moe_compare import route_capture  # noqa: E402


def layer(index):
    row = np.full(64, audit.EMPTY, dtype=np.uint64)
    row[:4] = (index, 3, 6, 3)
    row[4:22] = [0, 1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 6, 0, 1, 3, 6, 7, 8]
    row[22:25] = (6, 7, 8)
    row[40:46] = range(6)
    return row


class Tokens(np.ndarray):
    def cpu(self):
        return self


def tokens(seq):
    return np.array([seq]).view(Tokens)


class TestRoutes(unittest.TestCase):
    def test_exclude_hits_and_shared(self):
        self.assertEqual(audit.unpack(layer(0)), (3, 9, 3, (0, 0, 2)))
        for offset, value in ((4, 1), (22, 7), (26, 7), (40, 7)):
            row = layer(0)
            row[offset] = value
            with self.assertRaises(ValueError):
                audit.unpack(row)

    def test_load_owner_follows_row_order(self):
        row = layer(0)
        row[4:22] = row[4:22].reshape(3, 6)[::-1].flatten()
        self.assertEqual(audit.unpack(row), (3, 9, 3, (2, 0, 0)))

    def test_capture_is_gated_and_failure_closes(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            recorder = MtpRowAudit(path)
            recorder.verify(None, None, None, None)
            self.assertFalse((path / "route_steps.jsonl").exists())
            with self.assertRaisesRegex(RuntimeError, "stop"), route_capture(path, True):
                recorder.pending = [(20, 1.0), (30, 2.0)]
                meta = SimpleNamespace(num_draft_tokens=[2], draft_token_ids=tokens([20, 30]))
                recorder.verify(meta, tokens([20, 6, -1]), 100, [])
                recorder.verify(meta, tokens([20, 30, 6]), 100, [])
                recorder.verify(meta, tokens([5, 30, 6]), 100, [])
                raise RuntimeError("stop")
            self.assertEqual(recorder.arena[0, 0], 0)
            rows = [json.loads(line) for line in (path / "route_steps.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["accepted"] for r in rows], [1, 2, None])
            self.assertEqual([r["gaps"] for r in rows], [[1.0, 2.0], None, None])
            del recorder

    def test_end_to_end_with_prefill_and_truncation(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            # 1 prefill output, 42 full passes, one step cut short by the request limit.
            labels = [dict(step=0, end=0, drafts=0, accepted=0, gaps=None)]
            labels.extend(dict(step=i, end=43 * i, drafts=2, accepted=2, gaps=None) for i in range(1, 44))
            raw = np.vstack([np.zeros(64, dtype=np.uint64)] + [layer(i) for _ in range(43) for i in range(43)])
            raw[0, 1] = len(raw) - 1
            raw.tofile(path / "demand_rows.bin")
            (path / "route_steps.jsonl").write_text("\n".join(map(json.dumps, labels)), encoding="utf-8")
            guard = dict.fromkeys(FIELDS, 0)
            guard.update(pairs=43 * 40, requested=43 * 40 * 9, loaded=43 * 40 * 3)
            (path / "guard_audit.json").write_text(json.dumps(guard), encoding="utf-8")
            row = dict(digest="a", usage=dict(completion_tokens=128), decode_us=4700000)
            timing = dict(requests=2, output_match=True, parallel_trial=audit.MARGIN_TRIAL, stream_samples=[row, row])
            (path / "timing_result.json").write_text(json.dumps(timing), encoding="utf-8")
            text = audit.analyze(path)
            self.assertIn("0/0/42", text)
            self.assertIn("2 | 42 | 0 | 0 | 3612", text)
            with self.assertRaisesRegex(ValueError, "Guard"):
                audit.decode_steps(raw[1:], labels, {**guard, "pairs": 1})
            labels[1]["end"] -= 1
            with self.assertRaisesRegex(ValueError, "expected layers"):
                audit.decode_steps(raw[1:], labels, guard)
            raw[0, 2] = 1
            raw.tofile(path / "demand_rows.bin")
            with self.assertRaisesRegex(ValueError, "invalid demand"):
                audit.analyze(path)


if __name__ == "__main__":
    unittest.main()
