# SPDX-License-Identifier: Apache-2.0
"""Validate same-step attribution, real deadlines and leak-free grouping controls."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import verify_mtp_schedule as audit  # noqa: E402


def point(step=0, layer=3):
    return audit.Sample(
        step, audit.Features(layer, 6, (5, 4)), (0, 240, 480, 720, 960), 280, 260, 370, -7, 6, 30, 240, (None, 1)
    )


def test_same_route_eager_and_training_only():
    s = point()
    m = audit.calibrate([s])
    dynamic = audit.choose(s.features, audit.DUAL, m, (1, 1))
    eager = audit.choose(s.features, audit.EAGER, m, (1, 1))
    assert dynamic == audit.Cut(2, 3)
    assert eager == audit.Cut(2, 4)
    a = audit.evaluate(s, dynamic, (1, 1))
    b = audit.evaluate(s, eager, (1, 1))
    assert a.saved == b.saved == 1
    assert a.budget(240) - b.budget(240) == 11
    changed = replace(s, first=40, path=470, savings=(None, 2))
    actual = audit.projected([changed], audit.DUAL, m, (1, 1))[0]
    assert actual.decision == dynamic
    assert actual.wait == 220 and actual.saved == 0
    assert actual.budget(240) == -231


def test_paired_deadlines_can_bind_separately():
    a = replace(point(), path=250)
    b = replace(point(layer=4), compute=200, first=400, path=250)
    m = audit.calibrate([a, b])
    for row, loose, strict in [(a, audit.COMPUTE, audit.SUBMIT), (b, audit.SUBMIT, audit.COMPUTE)]:
        assert audit.choose(row.features, audit.DUAL, m, (1, 1)) == audit.Cut(2, 3)
        assert audit.choose(row.features, loose, m, (1, 1)) == audit.Cut(2, 2)
        assert audit.choose(row.features, strict, m, (1, 1)) == audit.Cut(2, 3)
    r = audit.evaluate(point(), audit.Cut(2, 2), (1, 1))
    assert (r.compute_late, r.submit_late, r.wait, r.saved) == (90, 140, 140, 0)


def test_cross_row_dependencies_and_no_guessed_release():
    m = audit.calibrate([point()])
    f = audit.Features(3, 6, (4, 2))
    assert audit.choose(f, audit.DUAL, m, (1, 1)) == audit.Cut(1, 3)
    assert audit.choose(f, "固定留三", m, (1, 1)) == audit.Cut(1, 3)
    assert audit.choose(f, "能留三就留三", m, (1, 1)) == audit.Cut(2, 2)
    assert audit.choose(audit.Features(3, 2, (2, 0)), audit.DUAL, m, (1, 1)) is None
    assert audit.choose(audit.Features(3, 6, (1, 0)), audit.DUAL, m, (1, 1)) is None
    with pytest.raises(ValueError, match="unsafe"):
        audit.evaluate(replace(point(), features=f), audit.Cut(2, 3), (1, 1))


def test_release_cannot_cross_inflight_preload_or_handshake():
    current = dict(dm={1, 2, 3, 4}, copies=[(x, x + 1, None) for x in range(16)], prefetch=[(0, 5, None)])
    assert audit.release_advances(current, (3, 9)) == (0, 3, 3)
    assert audit.release_advances(current, (7, 9)) == (0, 1, 1)


def test_confirmed_replacements_never_count_an_evicted_victim_as_cold():
    routes = np.arange(18).reshape(3, 6)
    nxt = dict(pf={1, 47}, pf_ev={20, 21}, dm={7, 17}, need=set(routes.flat))
    assert audit.possible_savings(nxt, routes) == (None, 1)
    assert audit.possible_savings(dict(nxt, pf_ev={7, 21}), routes) == (None, None)
    assert audit.possible_savings(dict(nxt, pf={1, 2}), routes) == (0, 0)


def test_extract_exact_adjacent_pair():
    def copies(start):
        return [(start + i, start + i + 1, None) for i in range(8)]

    def stages(t):
        return [(a + t, b + t, "") for a, b in [(0, 1), (2, 3), (4, 5), (6, 7), (9, 19), (20, 21), (22, 23)]]

    a = dict(layer=3, dm={12, 13}, copies=copies(5), prefetch=[])
    b = dict(
        layer=4, dm={3, 4}, copies=copies(35), prefetch=copies(14), need=set(range(18)), pf={30, 31}, pf_ev={20, 21}
    )
    ids = np.arange(18).reshape(3, 6)
    rows = [(1, 0, ids), (1, 1, ids)]
    (s,), dropped = audit.extract([a, b], [stages(0), stages(30)], rows, {1: (7, 10)})
    assert not dropped
    assert s.features == audit.Features(3, 2, (2, 2))
    assert (s.callback, s.submit, s.first, s.path, s.compute, s.reactive_lead) == (-2, 1, 5, 8, 10, 4)
    assert s.savings == (2, 2)
    with pytest.raises(ValueError, match="nonconsecutive"):
        audit.extract([a, b], [stages(0), stages(30)], [rows[0], (2, 1, ids)], {1: (7, 10)})
    with pytest.raises(ValueError, match="order"):
        audit.extract([a, b], [stages(0), stages(30)], rows, {1: (10, 7)})


def test_holdout_summary_keeps_skips_and_separates_costs():
    points = [point(step) for step in range(6)]
    text = "\n".join(audit.summary(points, 1))
    assert "评估 3 步 3 对" in text
    assert "不确定 0/0/3" in text
    assert "同前缀即算 | 3 | +11.00/+11.00/+11.00" in text
    assert "双限时 | 3 | 3 | 0/3/0" in text
    with pytest.raises(ValueError, match="too few"):
        audit.summary(points[:2], 1)


def test_frozen_policy_selected_before_evaluating_future_routes():
    points = [point(step) for step in range(6)]
    points[3:] = [replace(s, savings=(None, None), path=1) for s in points[3:]]
    text = "\n".join(audit.summary(points, 1))
    assert "简单对照为固定留三" in text
    assert "双限时 | 3 | 3 | 0/3/0 | 0 | 3 | 0" in text
