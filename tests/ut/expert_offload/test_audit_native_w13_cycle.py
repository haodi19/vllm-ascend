# SPDX-License-Identifier: Apache-2.0
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_w13_cycle as cycle  # noqa: E402
from analyze_native_hit_overlap import HitTimeline, adjacent_costs  # noqa: E402


def batch(*starts):
    return [(Decimal(t), Decimal(t + 2), None) for t in starts]


def example():
    key = tuple((layer, 3, 3, (2, 3), (2,), (3,)) for layer in (1, 2))
    return [
        key,
        (1, 23),
        (31, 56),
        batch(0, 2, 4, 6),
        batch(5, 9, 13, 17),
        batch(20, 22, 24, 26),
        batch(34, 36, 41, 43),
    ]


def test_nonoverlap_additive_without_double_counting():
    row = cycle.transition(*example())
    assert row["between"] == 6
    assert row["field_idle"] == row["within"] == 3
    assert row["overlap"] == 0
    assert row["union"] == 16
    assert row["head"] + row["union"] + row["between"] + row["within"] == row["cycle"] == 26
    assert row["lead"] + row["pending"] == row["cycle"]
    assert row["cycle"] + row["next_tail"] - row["tail"] == row["end_step"]


def test_overlap_and_late_prefetch(capsys):
    args = example()
    first = cycle.transition(*args)
    args[5] = batch(34, 37, 39, 45)
    row = cycle.transition(*args)
    assert row["overlap"] == 3 and row["union"] == 13
    assert row["field_idle"] == 0
    assert row["cycle"] == 28 and row["next_tail"] == 9
    assert row["head"] + row["union"] + row["between"] + row["within"] == row["cycle"]
    cycle.compare({args[0]: [first, first]}, {args[0]: [row]})
    report = capsys.readouterr().out
    assert "权重=1" in report and "26.000 → 28.000 Δ+2.000" in report
    with pytest.raises(ValueError, match="no common"):
        cycle.compare({args[0]: [first]}, {})


def test_invalid_order_and_count():
    args = example()
    args[5] = batch(16, 18, 20, 22)
    with pytest.raises(ValueError, match="order"):
        cycle.transition(*args)
    args[5].pop()
    with pytest.raises(ValueError, match="copy counts"):
        cycle.transition(*args)


@pytest.mark.parametrize("split", [False, True])
def test_matched_observer(split):
    timeline = HitTimeline(prefix=True)
    pairs, batches = [], {}
    for i in range(2):
        tasks = [(0, 1, "publish"), (3, 4, "wait"), (5, 6, "gmm"), (7, 8, "gmm")]
        if split:
            tasks.extend([(9, 12, "wait"), (13, 16, "gmm"), (16, 20, "wait"), (21, 22, "gmm")])
        else:
            tasks.extend([(10, 20, "wait"), (21, 22, "gmm"), (23, 24, "gmm")])
        timeline.tasks[0].extend((Decimal(a + i * 30), Decimal(b + i * 30), kind) for a, b, kind in tasks)
        pairs.append(
            dict(
                pid="1",
                layer=i + 1,
                prefetch_call=2 * i,
                demand_call=2 * i + 1,
                demand_rows=3,
                prefetch_rows=3,
                requested=[2, 3],
                prefetch_loaded=[2],
                demand_loaded=[3],
                shifted=0,
            )
        )
        batches[2 * i] = batch(*(i * 20 + t for t in (0, 2, 4, 6)))
        batches[2 * i + 1] = batch(*(i * 30 + t for t in (5, 9, 13, 17)))
    seen = []
    groups = adjacent_costs(
        timeline, pairs, batches, w13=split, observe_transition=lambda *a: seen.append(cycle.transition(*a))
    )
    assert len(groups) == len(seen) == 1
    assert seen[0]["cycle"] == seen[0]["end_step"] == 30


def test_timing_does_not_mix_runs(tmp_path, capsys):
    for trial in cycle.TRIALS:
        folder = tmp_path / "token128" / f"parallel2_{trial}" / "native"
        folder.mkdir(parents=True)
        sample = dict(decode_us=100000, digest="a", usage={"completion_tokens": 128})
        record = dict(stream_samples=[sample] * 20, parallel_trial=trial)
        path = folder / "timing_result.json"
        path.write_text(json.dumps(record), encoding="utf-8")
    cycle.timing_report(tmp_path)
    assert "中位数 100.000" in capsys.readouterr().out
    sample["digest"] = "b"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        cycle.timing_report(tmp_path)
