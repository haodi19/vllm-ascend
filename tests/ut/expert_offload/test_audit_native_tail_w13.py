# SPDX-License-Identifier: Apache-2.0
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_tail_w13 as audit  # noqa: E402


def capture(split):
    timeline = audit.HitTimeline(prefix=True)
    base = [(0, 1, "publish"), (2, 3, "wait"), (4, 5, "gmm"), (6, 7, "gmm")]
    if split:
        base.extend([(8, 12, "wait"), (13, 16, "gmm"), (17, 20, "wait"), (21, 22, "gmm")])
    else:
        base.extend([(8, 20, "wait"), (22, 25, "gmm"), (26, 27, "gmm")])
    timeline.tasks[0] = [(Decimal(a), Decimal(b), k) for a, b, k in base]
    lane = [(Decimal(a), Decimal(a + 2)) for a in (5, 9, 13, 17)]
    return timeline, lane


def test_intersection_excludes_idle_and_nonoverlap(capsys):
    before, after = [audit.device_costs(*capture(split), split) for split in (False, True)]
    assert before[4][0] == (4, 8, 6, 8, 26, 3, 0, 0)
    assert after[4][0] == (4, 8, 6, 3, 21, -6, 2, 100)
    audit.device_compare(before, after)
    assert "26.000 → 21.000 Δ-5.000" in capsys.readouterr().out


def test_bad_copy_bounds():
    timeline, lane = capture(True)
    with pytest.raises(ValueError, match="nonempty"):
        audit.device_costs(timeline, lane[:-1], True)
    lane[1] = (9, 13)
    with pytest.raises(ValueError, match="scale"):
        audit.device_costs(timeline, lane, True)
    with pytest.raises(ValueError, match="no common"):
        audit.device_compare({4: []}, {8: []})


def make_data(root, mismatch=False):
    for trial in audit.TRIALS:
        folder = root / "token128" / f"parallel2_{trial}"
        (folder / "native").mkdir(parents=True)
        output = dict(
            decode_us=100000, digest=str(mismatch and trial == audit.W13_TRIAL), usage={"completion_tokens": 128}
        )
        payload = dict(stream_samples=[output] * 20, parallel_trial=trial)
        (folder / "native/timing_result.json").write_text(json.dumps(payload), encoding="utf-8")
        (folder / "profile").mkdir()
        (folder / "profile/trace_view.json").write_text("[]", encoding="utf-8")


def test_unpublished_alignment_read_only(tmp_path, monkeypatch, capsys):
    make_data(tmp_path)
    traces = list(tmp_path.rglob("trace_view.json"))
    for trace in traces:
        aligned = trace.with_name("trace_view_aligned.json")
        aligned.write_text("[]", encoding="utf-8")
        mapping = dict(
            status="calibration_validated",
            held_out_after={"outside_bracket_1us_tolerance": 0},
            aligned_trace=str(aligned),
        )
        trace.with_name("clock_alignment.json").write_text(json.dumps(mapping), encoding="utf-8")
    calls = []

    def load(folder, *_args, cache_only):
        calls.append((folder.name, cache_only))
        return {"pairs": [1]}

    monkeypatch.setattr(audit, "load_case", load)
    monkeypatch.setattr(audit, "read_model_rows", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(audit, "prefix_summary", lambda *args, **kwargs: None)
    monkeypatch.setattr(audit, "adjacent_costs", lambda *args, **kwargs: {1: [(0,) * 22]})
    initial = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    audit.audit(tmp_path)
    assert "HIT_NEXT " in capsys.readouterr().out
    assert calls == [(f"parallel2_{t}", False) for t in audit.TRIALS]
    assert initial == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_unaligned_fallback(tmp_path, monkeypatch, capsys):
    make_data(tmp_path)
    captures = iter([capture(False), capture(True)])
    monkeypatch.setattr(audit, "scan", lambda _: next(captures))
    audit.audit(tmp_path)
    report = capsys.readouterr().out
    assert "MATCHED_UNAVAILABLE" in report and "DEVICE_ONLY" in report and "HIT_NEXT " not in report


def test_output_mismatch_stops_before_trace(tmp_path):
    make_data(tmp_path, mismatch=True)
    with pytest.raises(ValueError, match="inconsistent"):
        audit.audit(tmp_path)
