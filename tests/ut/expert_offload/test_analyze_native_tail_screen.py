# SPDX-License-Identifier: Apache-2.0
"""Deterministic accounting tests only. No performance assumptions."""

import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import analyze_native_tail_screen as screen  # noqa: E402
from tail_capture_reader import Frame, select_prefetch  # noqa: E402


def frame(step=1):
    routes = np.arange(18).reshape(3, 6)
    predicted = np.tile([24, 25, 26, 0, 1, 2, 3, 4], (3, 1))
    probabilities = np.tile(np.arange(8, 0, -1) / 64.0, (3, 1))
    projection = np.zeros((3, 6, 7))
    projection[0, 3, 2] = 100
    return Frame(
        step,
        3,
        routes,
        np.ones((3, 6)),
        (0, 1, 2, 3),
        predicted,
        probabilities,
        projection,
        frozenset(range(24)),
        frozenset([24, 26, 22]),
        frozenset([24, 25]),
        frozenset([22, 23]),
    )


def test_masks_hide_both_missing_experts_and_preserve_resident_contributions():
    f = frame()
    d = screen.plan(f)
    projected = screen.evidence(f, d)
    assert d.tails[d.by_id] == (2, 3)
    assert projected[d.by_id, 0, 2] == 0
    assert projected[-1, 0, 2] == 100
    assert projected[0, 0, 2] == 100
    extra = f.projection.copy()
    extra[0, 4, 6] = 2
    assert screen.evidence(replace(f, projection=extra), d)[d.by_id, 0, 2] == -2
    f.route_ids[1, 1] = 3
    f.projection[1, 1, 0] = 50
    assert screen.evidence(f, screen.plan(f))[d.by_id, 1, 0] == 0


@pytest.mark.parametrize("size", [0, 1, 2, 3, 4, 18])
def test_cardinality_and_duplicate_candidate_stable_ties(size):
    f = replace(frame(), missing=tuple(range(size)))
    d = screen.plan(f)
    assert len(d.tails) == len(list(combinations(range(size), min(size, 2))))
    assert d.tails[d.by_id] == tuple(range(size))[-2:]
    expected = select_prefetch(f.predicted_ids, f.probabilities, f.before)
    assert set(screen.rankings(d, screen.evidence(f, d), 0)[0, :2]) == expected
    for cold_count in [0, 1, 2]:
        warm = frozenset(range(27 - cold_count))
        d = screen.plan(replace(f, before=warm))
        assert screen.rankings(d, screen.evidence(f, d), 1).shape == (len(d.tails) + 1, cold_count)


def test_same_row_four_way_interaction_and_oracle():
    f = frame()
    d = screen.plan(f)
    additive = [sum(t) for t in d.tails]
    assert screen.unequal_pair_sums(f.route_ids, d, additive) == (True, False)
    additive[0] += 1
    assert screen.unequal_pair_sums(f.route_ids, d, additive) == (True, True)
    policies = {k: np.zeros(v.shape[1]) for k, v in d.features.items()}
    # Spread cold evidence across a single row to make an exposed route flip the decision.
    f.predicted_ids[1:] = np.arange(8)
    stats, gains = screen.evaluate(f, 1.0, policies)
    assert gains["original"] == gains["id"] == gains["joint"] == 1
    assert gains["oracle"] == gains["full"] == gains["late_second"] == gains["pool"] == 2
    assert stats["variable"] and stats["demand"] == 3


def test_no_future_information_in_scheduling_features():
    f = frame()
    d = screen.plan(f)
    future = replace(
        f, requested=frozenset(), projection=f.projection + 15, prefetched=frozenset(), evicted=frozenset()
    )
    for key, matrix in screen.plan(future).features.items():
        np.testing.assert_array_equal(d.features[key], matrix)
    f.weights[0, :4] = [0.1, 0.2, 0.3, 0.4]
    warm = screen.plan(replace(f, before=frozenset(range(26))))
    current = screen.plan(f)
    np.testing.assert_array_equal(warm.features["blind"], current.features["blind"])
    assert not np.array_equal(warm.features["joint"], current.features["joint"])


def test_stale_cache_only_changes_the_schedule():
    f = frame()
    f.predicted_ids[1:] = np.arange(8)
    f.weights[0, 3] = 0.5
    d = screen.plan(f)
    policies = {k: np.zeros(v.shape[1]) for k, v in d.features.items()}
    # Reward larger held-out mass on rows with more cold candidates.
    policies["joint"][1] = 1
    stats, gains = screen.evaluate(f, 1.0, policies, previous=frozenset(range(27)))
    assert stats["switched"]
    assert gains["joint"] == 2
    assert gains["stale"] == gains["id"] == 1
    assert gains["pool"] == 2


def test_end_to_end_report_holdout_and_failure_modes():
    frames = [frame(i) for i in range(8)]
    report = screen.report(frames)
    assert "后 4 步评估" in report
    assert "原预取 | 4 | 8 | 16 | +0" in report
    with pytest.raises(ValueError, match="four complete"):
        screen.report(frames[:3])
    with pytest.raises(ValueError, match="zero-correction"):
        screen.report(frames[:-1] + [replace(frames[-1], prefetched=frozenset())])
    with pytest.raises(ValueError, match="all expert projections zero"):
        screen.report([replace(f, projection=f.projection * 0) for f in frames])
