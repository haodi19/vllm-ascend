# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
audit = importlib.import_module("audit_native_compare")


def make_call(call_id, kind, start):
    base = f"|call={call_id}|layer=1|kind={kind}|parallel=1"
    loaded = "1" if kind == "prefetch" else "2"
    return [
        dict(name="moe_offload/" + stage + base + extra, ph="X", ts=start + offset, dur=duration, pid=1, tid=call_id)
        for stage, offset, duration, extra in (
            ("host_callback", 0, 40, ""),
            ("synchronize", 5, 20, ""),
            ("expert_load_evidence", 30, 1, f"|requested=1,2|loaded={loaded}|bytes=16"),
        )
    ]


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.calls = make_call(1, "prefetch", 10) + make_call(2, "reactive", 30)
        self.marker = dict(
            self.calls[-1], name="moe_offload/parallel_execution|call=2|layer=1|kind=reactive|parallel=1"
        )

    def test_missing_execution_does_not_invent_zero_reuse(self):
        info, rows = audit.audit(self.calls, [{"sample": 0}])
        self.assertEqual(info["clock"]["missing_count"], 1)
        self.assertEqual(info["missing"], 1)
        pair = audit.host_only(rows, 2)[0]
        self.assertEqual((pair["span_us"], pair["overlap_us"], pair["supplied"]), (60, 20, 1))
        self.assertNotIn("inflight_reused", pair)

    def test_wrong_thread_even_if_counts_match(self):
        info, _ = audit.audit(self.calls + [dict(self.marker, tid=99)], [])
        self.assertEqual((info["missing"], info["extra"]), (1, 1))

    def test_duplicate_and_unclosed(self):
        info, _ = audit.audit(self.calls + [self.marker, self.marker, dict(self.marker, ph="B")], [])
        self.assertEqual(info["duplicate_execution"], 1)
        self.assertEqual(info["execution_phases"], {"X": 2, "B": 1})

    def test_incomplete_host_evidence_rejected(self):
        with self.assertRaisesRegex(ValueError, "identities"):
            audit.host_only(self.calls[:-1], 2)
        with self.assertRaisesRegex(ValueError, "sequence"):
            audit.host_only(self.calls, 3)


if __name__ == "__main__":
    unittest.main()
