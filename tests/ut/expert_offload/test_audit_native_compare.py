# SPDX-License-Identifier: Apache-2.0
import importlib
import sqlite3
import sys
import tempfile
import unittest
from decimal import Decimal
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

    def test_exported_string_start_decimal_duration(self):
        origin = Decimal("1797222918417220.487")
        rows = [dict(e, ts=str(origin + e["ts"]), dur=Decimal(e["dur"])) for e in self.calls]
        self.assertEqual(audit.host_only(rows, 2)[0]["span_us"], 60)
        rows[-1]["ts"] = str(origin + Decimal("69.001"))
        with self.assertRaisesRegex(ValueError, "nesting"):
            audit.host_only(rows, 2)

    def test_capture_tail_recovery_for_both_observed_counts(self):
        for last_layer, expected in ((3, 4511), (4, 4513)):
            with self.subTest(layer=last_layer):
                events = []
                call = 0
                for visit in range(54):
                    for layer in range(43 if visit < 53 else last_layer + 1):
                        kinds = ["reactive"] if layer == 0 else ["prefetch", "reactive"]
                        if visit == 53 and layer == last_layer:
                            kinds = ["prefetch"]
                        for kind in kinds:
                            call += 1
                            rows = make_call(call, kind, call * 100)
                            if layer == 0:
                                rows[-1]["name"] = rows[-1]["name"].replace("loaded=2", "loaded=1,2")
                            elif kind == "reactive":
                                rows.append(
                                    dict(
                                        rows[-1],
                                        name=f"moe_offload/parallel_execution|call={call}|layer=1|kind=reactive|parallel=1|reused_inflight=0",
                                    )
                                )
                            for e in rows:
                                e["name"] = e["name"].replace("layer=1", f"layer={layer}")
                                if layer == 0:
                                    e["name"] = e["name"].replace("|parallel=1", "")
                            events.extend(rows)
                info, selected = audit.audit(reversed(events), [])
                self.assertEqual(info["verified_tail"][1:3], (expected, last_layer))
                details = {}
                pairs = audit.host_only(selected, expected, details=details)
                self.assertEqual(len(pairs), (expected - 55) // 2)
                self.assertEqual(details["excluded"], {"trailing_prefetch": 1, "unpaired_demand": 54})

    def test_database_must_match_existing_trace(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "ascend_pytorch_profiler_0.db"
            db = sqlite3.connect(path)
            try:
                db.executescript(
                    "CREATE TABLE STRING_IDS(id,value);CREATE TABLE MSTX_EVENTS(message,startNs,endNs,globalTid);"
                )
                for i, e in enumerate(self.calls):
                    db.execute("INSERT INTO STRING_IDS VALUES (?,?)", (i, e["name"]))
                    db.execute(
                        "INSERT INTO MSTX_EVENTS VALUES (?,?,?,?)",
                        (i, e["ts"] * 1000, (e["ts"] + e["dur"]) * 1000, e["tid"]),
                    )
                db.commit()
            finally:
                db.close()
            trace = path.with_name("trace_view.json")
            result = audit.recover_db(trace, self.calls[:1], 2)
            self.assertEqual(len(audit.host_only(result, 2)), 1)
            with self.assertRaisesRegex(ValueError, "disagree"):
                audit.recover_db(trace, [dict(self.calls[0], dur=42)], 2)


if __name__ == "__main__":
    unittest.main()
