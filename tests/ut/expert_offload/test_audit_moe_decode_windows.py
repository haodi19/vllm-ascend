# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the read-only Decode analysis."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_moe_decode_windows as audit  # noqa: E402


def visits():
    records = {}
    for layer in [*range(audit.LAYERS), 0]:
        for role in ["reactive", "prefetch"] if layer else ["reactive"]:
            call = len(records) + 1
            records[call] = dict(
                call=str(call), layer=str(layer), kind=role, rows="3", requested="1", loaded="", evicted="", shifted="0"
            )
    return records


def device_window():
    view = dict(
        layer=42,
        dm={1, 2, 3},
        prefetch=(),
        copies=[(x, x + 1, None) for x in (*range(10, 14), *range(20, 24))]
        + [(x, x + 8, None) for x in (50, 60, 70, 80)],
    )
    device = audit.Device()
    for (a, b), kind in zip([(0, 2), (3, 15), (16, 31), (33, 55), (56, 90), (92, 95), (96, 100)], audit.STAGE):
        name = "GroupedMatmul" if kind == "gmm" else "host_sync_" + kind
        device.observe(("9", "7"), name, dict(ts=a, dur=b - a))
    return view, device


def sample_window():
    return [
        audit.Signal(110, 120, "rejection_greedy_sample_triton", ("9", "4")),
        audit.Signal(121, 123, "aclnnGather_GatherElements_GatherElements", ("9", "5")),
        audit.Signal(123, 125, "aclnnSWhere_SelectV2AiCore_SelectV2", ("9", "5")),
        audit.Signal(155, 160, "ArgMax", ("9", "6")),
        audit.Signal(173, 180, "arg_max", ("9", "6")),
    ]


class TestDecode(unittest.TestCase):
    def test_interleaving_and_tail(self):
        records = visits()
        records[87] = dict(records[3], call="87")
        result = audit.decode_visits(records, {})
        self.assertEqual([v["layer"] for v in result], [*range(43), 0])
        self.assertFalse(result[-1]["dm"])
        records.pop(10)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.decode_visits(records, {})

    def test_inconsistent_evidence(self):
        records = visits()
        records[2].update(shifted="1")
        with self.assertRaisesRegex(ValueError, "Tail2"):
            audit.decode_visits(records, {})
        records[2].update(shifted="0", loaded="1", evicted="2")
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            audit.decode_visits(records, {})
        with self.assertRaisesRegex(ValueError, "projection"):
            audit.decode_visits(records, {2: [(i, i + 1, 32) for i in range(4)]})

    def test_projection_deadlines(self):
        v, device = device_window()
        audit.map_stages([v], device.stages())
        self.assertEqual((v["whole_us"], v["slack_us"], v["finished"]), (-5, 5, 100))
        with self.assertRaisesRegex(ValueError, "two demands"):
            audit.map_stages([v, v], device.stages())
        v["copies"][3] = (13, 16, None)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            audit.map_stages([v], device.stages())

    def test_sampling_is_conditional_and_excludes_union(self):
        v, device = device_window()
        audit.map_stages([v], device.stages())
        head = dict(copies=[(t, t + 10, None) for t in range(200, 280, 10)], dm={4, 5}, rows=3)
        trace = [{}] * 42 + [v, head]
        device.copies = [(145, 149), (147, 154)]
        device.signals = sample_window()
        rows, _, _ = audit.edge_rows(trace, device)
        self.assertEqual((rows[0]["quiet"], rows[0]["once"], rows[0]["added"]), (71, 20, 46))
        self.assertEqual(rows[0]["draft_gain"], 0)
        device.signals.append(audit.Signal(111, 112, "ArgMax", ("9", "6")))
        device.signals.append(audit.Signal(125, 126, "ArgMax", ("9", "6")))
        self.assertNotIn("once", audit.edge_rows(trace, device)[0][0])
        device.signals.append(audit.Signal(123, 124, "rejection_greedy_sample_triton", ("9", "4")))
        self.assertNotIn("quiet", audit.edge_rows(trace, device)[0][0])

    def test_release_capacity(self):
        head = dict(copies=[(i, i + 1, None) for i in range(4 * 14)], rows=3)
        self.assertEqual(
            audit.draft_limits((0, 99, 100), 100, head, audit.Activity([])),
            dict(once=0, seed=24, incremental=25, added=25, draft_gain=1),
        )

    def test_ascend_draft_kernel_pairs(self):
        arg = "aclnnArgMax_ArgMaxV2AiCore_ArgMaxV2"
        cast = "aclnnArgMax_CastAiCore_Cast"
        for sequence in ((arg, cast, arg, cast), (cast, arg, cast, arg)):
            device = audit.Device()
            device.signals = sample_window()[:3]
            for i, name in enumerate(sequence):
                device.observe(("9", "6"), name, dict(ts=140 + 10 * i, dur=4))
            device.observe(("9", "7"), "MoeGatingTopKHash", dict(ts=180, dur=4))
            device.observe(("9", "6"), arg, dict(ts=190, dur=4))
            anchors, _, order = audit.draft_anchors(device.signals, 120, 200, 3)
            self.assertEqual(anchors, (125, 154, 174))
            self.assertEqual(order.count("C@6"), 2)

    def test_ambiguous_drafts_are_not_inferred(self):
        events = sample_window()
        for bad in (
            events[:-1],
            events[2:],
            events + [events[-1]],
            events[:-1] + [events[-1]._replace(track=("9", "8"))],
            events[:-1] + [events[-1]._replace(start=159)],
            events[:-1] + [events[-1]._replace(name="aclnnArgMax_CastAiCore_Cast")],
            [*events[:-1], events[-1]._replace(name="MoeGatingTopKHash"), events[-1]],
        ):
            self.assertIsNone(audit.draft_anchors(bad, 120, 200, 3)[0])
        self.assertIsNone(audit.draft_anchors(events, 120, 200, 2)[0])

    def test_read_calibrated_trace_end_to_end(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "token128" / ("parallel2_" + audit.NEXT_EVENT_TRIAL)
            trace = folder / "profile" / "trace_view.json"
            trace.parent.mkdir(parents=True)
            (folder / "native").mkdir()
            (folder / "native/timing_result.json").write_text(json.dumps(dict(parallel_trial=audit.NEXT_EVENT_TRIAL)))
            events = [dict(ph="M", pid=9, tid=0, name="process_name", args={"name": "Ascend Hardware"})]

            def host(name, ts, dur):
                events.append(dict(ph="X", pid=7, tid=1, ts=ts, dur=dur, name="moe_offload/" + name))

            for role, tid in [("prefetch", 31), ("demand", 32)]:
                events.append(dict(ph="M", pid=9, tid=tid, name="thread_name", args={"name": f"Stream {tid}"}))
                host(f"loading_stream|schema=1|device=0|stream_id={tid}|role={role}", 0, 1)
            records = visits()
            records[3].update(loaded="2", evicted="5")
            records[84].update(requested="1,2,3", loaded="1,2,3", evicted="4,5,6", shifted="1")
            records[86].update(loaded="1", evicted="6")
            for call, row in records.items():
                start = call * 120
                ctx = "|".join(f"{key}={value}" for key, value in row.items())
                count = len([x for x in row["loaded"].split(",") if x])
                host(f"host_callback|{ctx}", start, 100)
                host(f"load_submit|{ctx}", start + 1, 2)
                host(f"synchronize|{ctx}", start + 4, 90)
                host(f"expert_load_evidence|{ctx}|bytes={sum(audit.COMPONENT_BYTES) * count}", start + 95, 1)
                if call == 84:
                    v, device = device_window()
                    for a, b, k in device.stages()[0]:
                        events.append(
                            dict(
                                ph="X",
                                pid=9,
                                tid=7,
                                ts=start + int(a),
                                dur=int(b - a),
                                name="gmm" if k == "gmm" else "host_sync_" + k,
                            )
                        )
                    dma = v["copies"]
                else:
                    dma = [(t, t + 1, None) for t in range(5, 5 + count * 4)]
                for a, b, _ in dma:
                    events.append(
                        dict(
                            ph="X",
                            pid=9,
                            tid=31 if row["kind"] == "prefetch" else 32,
                            ts=start + a,
                            dur=b - a,
                            name="MEMCPY_ASYNC",
                        )
                    )
            trace.write_text(json.dumps(events))
            trace.with_name("clock_alignment.json").write_text(
                json.dumps(
                    dict(
                        status="calibration_validated",
                        held_out_after={"outside_bracket_1us_tolerance": 0},
                        aligned_trace=str(trace),
                        calibration_layout="model_request_brackets",
                        endpoint_mapping_envelope_width_us=[1, 1],
                        device_pids=["9"],
                        trace_origin_us="-20",
                        host_span_us=[0, 12000],
                    )
                )
            )
            before = set(folder.rglob("*"))
            output = io.StringIO()
            with redirect_stdout(output):
                audit.audit(next(audit.cases(Path(temp))))
            self.assertIn("设备唯一匹配 1/1", output.getvalue())
            self.assertIn("42→0 共 1", output.getvalue())
            self.assertEqual(before, set(folder.rglob("*")))
