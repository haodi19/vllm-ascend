# SPDX-License-Identifier: Apache-2.0
import sys
from decimal import Decimal
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_prefetch_budget as budget  # noqa: E402


def example():
    def expert(start):
        return [(Decimal(i), Decimal(i + 1), None) for i in range(start, start + budget.PARTS)]

    pair = dict(
        prefetch_call=2,
        demand_call=3,
        layer=1,
        requested=[1, 3, 7, 10],
        prefetch_loaded=[1, 2],
        prefetch_evicted=[3, 5],
        demand_loaded=[3, 7, 10],
        supplied=1,
        shifted=1,
        prefetch_bytes=2 * budget.EXPERT_BYTES,
        demand_bytes=3 * budget.EXPERT_BYTES,
    )
    batches = {2: expert(0) + expert(4), 3: expert(6) + expert(10) + expert(14)}
    return pair, batches, budget.Activity([(a, b) for a, b, _ in batches[2]])


def test_reload_uses_actual_id_order_and_excludes_overlap(capsys):
    pair, batches, lane = example()
    first = budget.measure(pair, batches, lane)
    assert first == budget.Visit(1, 2, 1, 3, 1, 2, 6)
    pair["prefetch_evicted"] = [5, 10]
    last = budget.measure(pair, batches, lane)
    assert last.reload_exclusive_us == 4
    budget.report([first, last], 4)
    text = capsys.readouterr().out
    assert "末轮仍留两个 重载 2" in text
    assert "实测重载独占 3.000" in text
    assert "可避免 0～2" in text
    assert "按需增量 +0，总搬运增量 -4" in text


def test_zero_demand_retained_but_not_used_for_admission(capsys):
    pair, batches, lane = example()
    pair.update(requested=[1], demand_loaded=[], demand_bytes=0, shifted=0)
    del batches[3]
    row = budget.measure(pair, batches, lane)
    assert row.lead_us is None and row.reloads == 0
    budget.screen([row], 4)
    assert "无可筛查" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        {"prefetch_evicted": None},
        {"prefetch_evicted": [3]},
        {"prefetch_evicted": [2, 5]},
        {"shifted": 0},
        {"demand_loaded": [10, 7, 3]},
        {"prefetch_bytes": 0},
    ],
)
def test_bad_evidence(change):
    pair, batches, lane = example()
    with pytest.raises(ValueError):
        budget.measure(pair | change, batches, lane)
    batches[3].pop()
    with pytest.raises(ValueError):
        budget.measure(pair, batches, lane)


@pytest.mark.parametrize("lead", [0, 100, 370, 800])
def test_bounds_cover_all_unknown_rank_and_victim_orders(lead):
    t = 245
    for useful, reloads in product(range(3), repeat=2):
        row = budget.Visit(1, 2, useful, 4, reloads, 0, lead)
        outcomes = []
        for rank, victim in product(range(2), repeat=2):
            delta = int(rank < useful) - int(victim < reloads)
            before = max(2 * t, lead) + 4 * t
            after = max(t, lead) + (4 + delta) * t
            outcomes.append(before - after)
        assert budget.reduction_bounds(row, t) == (min(outcomes), max(outcomes))


def test_audit_reads_both_cases_without_writing(tmp_path, monkeypatch, capsys):
    pair, batches, _ = example()
    seen = []
    monkeypatch.setattr(budget, "timing_report", lambda root: None)

    def load(path, timing, tokens, mode, *, cache_only):
        seen.append(mode)
        return {"pairs": [pair], "output": "same"}

    def read(path, *, by_call):
        by_call.update(batches)
        return (batches[2], batches[3]), []

    monkeypatch.setattr(budget, "load_case", load)
    monkeypatch.setattr(budget, "read_model_rows", read)
    budget.audit(tmp_path)
    assert tuple(seen) == budget.TRIALS
    assert not list(tmp_path.iterdir())
    assert capsys.readouterr().out.count("拷贝占用中位数 4.00") == 2
