# SPDX-License-Identifier: Apache-2.0
"""Check set accounting without a model, GPU, NPU or performance assumptions."""

import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_mtp_row_sets as audit  # noqa: E402
from tail_capture_reader import Frame  # noqa: E402


def sample(step=0):
    # IDs 28 and 29 are shared across the cut. Only 24, 25 are last-row exclusive.
    routes = np.array([[0, 1, 2, 3, 28, 29], [0, 1, 2, 3, 26, 27], [0, 1, 24, 25, 28, 29]])
    following = np.array([[0, 1, 2, 3, 32, 33], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 30]])
    return Frame(
        step=step,
        layer=3,
        route_ids=routes,
        weights=np.ones_like(routes),
        missing=tuple(range(24, 30)),
        predicted_ids=np.tile([30, 31, 0, 1, 2, 3, 4, 5], (3, 1)),
        probabilities=np.tile(np.arange(8, 0, -1) / 64, (3, 1)),
        projection=np.zeros((3, 6, 7)),
        before=frozenset(range(24)),
        requested=frozenset(following.flat),
        prefetched=frozenset([30, 31]),
        evicted=frozenset([22, 23]),
        next_route_ids=following,
    )


def test_shared_experts_and_id_control():
    f = sample()
    assert audit.prefix_length(f.route_ids, f.missing, 2, audit.ID_ORDER) == 0
    assert audit.prefix_length(f.route_ids, f.missing, 2, audit.LONGEST) == 2
    assert audit.prefix_length(f.route_ids, f.missing, 3, audit.LONGEST) == 1
    assert audit.prefix_length(f.route_ids, f.missing, 3, audit.BOTH) == 0
    assert audit.prefix_length(f.route_ids, f.missing, 2, audit.FIRST) == 1
    assert audit.prefix_length(f.route_ids, (), 2, audit.LONGEST) == 0
    assert audit.screen(f, 2, audit.LONGEST)["saved"] == 1
    assert audit.screen(f, 2, audit.ID_ORDER)["saved"] == 0


def test_against_enumerating_every_tail():
    rng = np.random.default_rng(17)
    for _ in range(30):
        routes = np.stack([rng.choice(13, size=6, replace=False) for _ in range(3)])
        missing = tuple(sorted(set(routes.flat) - set(range(6))))
        for tail in audit.TAIL_COUNTS:
            possible = [
                size
                for choice in combinations(missing, tail)
                for size in (1, 2)
                if set(choice).isdisjoint(routes[:size].flat)
            ]
            assert audit.prefix_length(routes, missing, tail, audit.LONGEST) == max(possible, default=0)


def test_guard_conflict_and_no_suffix_leakage():
    f = sample()
    affected = replace(f, evicted=frozenset([0, 23]))
    counts = audit.screen(affected, 2, audit.LONGEST)
    assert counts["conflict"] == 1 and counts["saved"] == counts["enough"] == 0
    following = f.next_route_ids.copy()
    following[0, -1], following[2, 0] = 4, 33
    # The second cold expert remains in the final row, invisible at the cut.
    short = audit.screen(replace(f, next_route_ids=following), 2, audit.LONGEST)
    assert short["short"] == 1 and short["saved"] == short["enough"] == 0
    following = f.next_route_ids.copy()
    following[2, -1] = 31
    following[2, -2] = 30
    both = audit.screen(replace(f, next_route_ids=following, requested=frozenset(following.flat)), 2, audit.LONGEST)
    assert both["enough"] == 1 and both["saved"] == 0


def test_denominator_includes_single_slot_and_zero_load():
    f = sample()
    one = replace(f, prefetched=frozenset([30]), evicted=frozenset([23]))
    warm = np.tile(np.arange(6), (3, 1))
    zero = replace(f, next_route_ids=warm, requested=frozenset(warm.flat), prefetched=frozenset(), evicted=frozenset())
    result = audit.report([sample(-2), sample(-1), f, replace(one, step=1), replace(zero, step=2)])
    assert "后半 3 步，3 对，原预取两名 1 对，原无效预取 1，两批总搬运 7" in result
    assert "2 | 最长可完成前缀 | 1 | 1 | 0 | 0 | 1 | 1 | 1 | 14.29% | +1 | 1.0000" in result
    with pytest.raises(ValueError, match="mismatch"):
        audit.report([f, replace(sample(1), requested=frozenset())])
    with pytest.raises(ValueError, match="two complete"):
        audit.report([f])


def test_replay_separates_same_immediate_savings_from_successor_opportunity():
    f = sample()
    # All four cold experts are confirmed in two rows. The margin favors
    # the later row. The original two slots include one unused expert.
    routes = np.array([[0, 1, 2, 3, 32, 33], [0, 1, 2, 3, 30, 34], [0, 1, 2, 3, 4, 5]])
    predicted = np.tile([30, 31, 34, 0, 1, 2, 3, 4], (3, 1))
    f = replace(f, next_route_ids=routes, requested=frozenset(routes.flat), predicted_ids=predicted)
    assert audit.confirmed(f, 2, audit.MARGIN) == {30, 34}
    assert audit.confirmed(f, 2, audit.ROW) == {32, 33}
    following = replace(sample(), layer=4, missing=(32, 33, 34), route_ids=routes)
    assert audit.replay([f], 2, audit.LONGEST, audit.MARGIN)["saved"] == 1
    assert audit.replay([f], 2, audit.LONGEST, audit.ROW)["saved"] == 1
    assert audit.replay([f, following], 2, audit.LONGEST, audit.MARGIN)["saved"] == 1
    assert audit.replay([f, following], 2, audit.LONGEST, audit.ROW)["saved"] == 2
    assert audit.replay([f, following, sample(1)], 2, audit.LONGEST, audit.ROW)["saved"] == 3
    with pytest.raises(ValueError, match="nonconsecutive"):
        audit.replay([f, replace(following, missing=(32,))], 2, audit.LONGEST, audit.ROW)
