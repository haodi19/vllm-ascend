# SPDX-License-Identifier: Apache-2.0
"""Offline checks of dependency ordering, counterfactual replay and copy deadlines."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_mtp_prefix_window as audit  # noqa: E402
from audit_mtp_row_sets import prefix_length, replay  # noqa: E402
from tail_capture_reader import Frame, prefetch_priority  # noqa: E402


def frame(step=1):
    ids = np.array([[0, 1, 2, 3, 28, 29], [0, 1, 2, 3, 28, 29], [0, 1, 24, 25, 26, 27]])
    nxt = np.array([[0, 1, 2, 3, 34, 35], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 30]])
    return Frame(
        step=step,
        layer=3,
        route_ids=ids,
        weights=np.ones_like(ids),
        missing=tuple(range(24, 30)),
        predicted_ids=np.tile([31, 30, 0, 1, 2, 3, 4, 5], (3, 1)),
        probabilities=np.tile(np.arange(8, 0, -1) / 64, (3, 1)),
        projection=np.zeros((3, 6, 7)),
        before=frozenset(range(24)),
        requested=frozenset(nxt.flat),
        prefetched=frozenset([30, 31]),
        evicted=frozenset([22, 23]),
        next_route_ids=nxt,
    )


def test_first_use_matches_longest_and_never_duplicates_shared_groups():
    rng = np.random.default_rng(812)
    for _ in range(100):
        routes = np.stack([rng.choice(14, size=6, replace=False) for _ in range(3)])
        missing = tuple(sorted(set(routes.flat) - set(range(6))))
        for reserve in audit.RESERVES:
            size, eager, shared = audit.first_use(routes, missing, reserve)
            assert size == prefix_length(routes, missing, reserve, audit.LONGEST)
            if size:
                assert eager >= reserve
                assert shared == len(set(routes[:size].flat) & set(routes[size:].flat))
                assert eager == len(set(missing) - set(routes[:size].flat))
    with pytest.raises(ValueError, match="missing"):
        audit.first_use(routes, (999,), 2)


def test_backfill_has_no_independent_transfer_savings(capsys):
    a, b = frame(), frame(2)
    counts = audit.compare_splits([a, b], 2)
    assert counts["eager_tail"] == 8
    assert counts["moved"] == 4 and counts["plus_one"] == 2
    assert counts["shared"] == 4
    assert counts["saved"] == replay([a, b], 2, audit.LONGEST, audit.ROW)["saved"] == 2
    assert counts["attempts"] == counts["can_defer"] == 2
    audit.route_report([a, b])
    assert "全部 | 2 | 2 | 2/2 | 2 | 2/8" in capsys.readouterr().out
    with pytest.raises(ValueError, match="consecutive"):
        audit.compare_splits([a, a], 2)


def test_second_only_handles_duplicate_conflict_and_one_cold():
    a = frame()
    assert prefetch_priority(a.predicted_ids, a.probabilities, a.before) == (31, 30)
    # The committed prediction is unused. Only the second slot can be corrected.
    assert audit.lock_first(a, 1) == {31, 34}
    assert audit.compare_splits([a], 2, second_only=True)["saved"] == 0
    ids = a.next_route_ids.copy()
    ids[0, -1] = 31
    ids[2, -1] = 5
    b = replace(a, next_route_ids=ids, requested=frozenset(ids.flat))
    assert audit.lock_first(b, 1) == {31, 34}
    ids = ids.copy()
    ids[0, -1] = 4
    c = replace(a, next_route_ids=ids, requested=frozenset(ids.flat))
    assert audit.compare_splits([c], 2)["saved"] == 0
    assert audit.compare_splits([c], 2, second_only=True)["saved"] == 1
    conflict = replace(c, evicted=frozenset([1, 22]))
    assert audit.compare_splits([conflict], 2, second_only=True)["changed"] == 0
    with pytest.raises(ValueError, match="prediction"):
        audit.lock_first(replace(a, prefetched=frozenset([30, 32])), 1)


def example_trace():
    def copies(start):
        return [(start + i, start + i + 1, None) for i in range(8)]

    def stages(t):
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (9, 19), (20, 21), (22, 23)]
        return [(a + t, b + t, "") for a, b in pairs]

    current = dict(layer=3, rows=3, dm={1, 2}, copies=copies(5), prefetch=[])
    nxt = dict(layer=4, rows=3, dm={3, 4}, copies=copies(35), pf={5, 6}, prefetch=copies(14))
    return [current, nxt], [stages(0), stages(30)]


def test_both_deadlines_are_required_without_double_counting():
    rows, excluded = audit.deadlines(*example_trace())
    assert not excluded
    assert rows == [dict(demand=2, advance=None, prep=2, compute=10, first=5, second=9, full=8)]
    assert audit.fit(rows, 1, 0) == (1, 0, 1, 3, 0)
    assert audit.fit(rows, 0.5, 1) == (1, 1, 1, 0, 0)
    # Even a late second copy cannot release a busy compute stream.
    assert audit.fit([dict(rows[0], second=100, full=12)], 1, 1) == (0, 0, 0, 8, 2)


def test_extra_tail_uses_transfer_and_existing_wait_start():
    visits, stages = example_trace()
    visits[0]["dm"].add(3)
    visits[0]["copies"] = [(1 + i, 2 + i, None) for i in range(12)]
    stages[0][1] = (2, 5, "")
    stages[0][2] = (5, 6, "")
    rows, _ = audit.deadlines(visits, stages)
    assert rows[0]["advance"] == 3
    assert audit.fit(rows, 1, 0, extra_tail=True) == (1, 1, 1, 0, 0)


def test_reject_early_prefetch_and_nonadjacent_stages():
    visits, stages = example_trace()
    visits[1]["prefetch"][0] = (12, 13, None)
    with pytest.raises(ValueError, match="Event"):
        audit.deadlines(visits, stages)
    visits, stages = example_trace()
    visits[1]["copies"] = [(a + 30, b + 30, size) for a, b, size in visits[1]["copies"]]
    stages.append([(a + 30, b + 30, name) for a, b, name in stages[1]])
    with pytest.raises(ValueError, match="no eligible"):
        audit.deadlines(visits, stages)
