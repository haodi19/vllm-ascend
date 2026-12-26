# SPDX-License-Identifier: Apache-2.0
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_hit_prefix as audit  # noqa: E402
from analyze_native_hit_overlap import adjacent_costs, check_next_event, compare_adjacent  # noqa: E402


def capture(prefix):
    yield dict(pid=3, tid=5, ph="M", name="thread_name", args=dict(name="Stream 7"))
    yield dict(
        pid=2, tid=8, ph="X", ts=0, dur=1, name="moe_offload/loading_stream|schema=1|stream_id=7|device=0|role=demand"
    )
    for i in range(12):
        yield dict(pid=3, tid=5, ph="X", ts=4 + i * 2, dur=1, name="MEMCPY_ASYNC")
    for kind, ts in (
        ("host_sync_publish", 1),
        ("gmm", 13),
        ("gmm", 16),
        ("host_sync_wait", 30),
        ("gmm", 32),
        ("gmm", 34),
    ):
        yield dict(pid=3, tid=6, ph="X", ts=ts, dur=1, name=kind)
    if prefix:
        yield dict(pid=3, tid=6, ph="X", ts=3, dur=9, name="host_sync_wait")
    for stage, start, end in (
        ("host_callback", 2, 31),
        ("load_submit", 3, 5),
        ("synchronize", 6, 29),
        ("parallel_execution", 29, 30),
        ("expert_load_evidence", 30, 31),
    ):
        name = f"moe_offload/{stage}|kind=reactive|layer=1|rows=3|call=4"
        if stage == "expert_load_evidence":
            name += f"|requested=1,2,3,4|loaded=2,3,4|bytes={3 * audit.EXPERT_BYTES}"
            if prefix:
                name += "|shifted=1"
        yield dict(pid=2, tid=8, ph="X", ts=start, dur=end - start, name=name)


def test_device_sum_and_comparison(capsys):
    results = []
    for enabled in (False, True):
        data = audit.scan(capture(enabled), {"3"}, enabled)
        result = audit.samples(*data, 1)
        row = next(iter(result.values()))[0]
        assert sum(row[:5]) == row[5] == 33
        assert row[-2] == row[3] + row[4] == 8
        assert row[-1] == (9 if enabled else 0)
        results.append(result)
    audit.compare(*results)
    assert "前移1 共同权重=1" in capsys.readouterr().out


def test_missing_callback_never_accepted():
    timeline, lane, records = audit.scan(capture(True), {"3"}, True)
    records[("2", 4)].pop("host_callback")
    assert not audit.samples(timeline, lane, records, 1)
    assert len(list(timeline.hit_windows())) == 1


def test_reject_early_signal_and_partial_copy():
    timeline, lane, records = audit.scan(capture(True), {"3"}, True)
    assert not audit.samples(timeline, lane[:-1], records, 1)
    lane[3] = (10, 13)
    with pytest.raises(ValueError, match="before last"):
        audit.samples(timeline, lane, records, 1)


def test_gap_audit_only_uses_demand_lane(capsys):
    groups = []
    for enabled in (False, True):
        items = list(capture(enabled))
        for tid in [5, 9] if enabled else [9]:
            items.append(dict(pid=3, tid=tid, ph="X", ts=11.25, dur=0.5, name="host_sync_pipeline_complete"))
        signals = []
        data = audit.scan(items, {"3"}, enabled, signals=signals)
        gaps = audit.defaultdict(list)
        audit.samples(*data, 1, gaps=gaps, signals=signals)
        row = next(iter(gaps.values()))[0]
        assert row.total == 11 and row.boundary == 1
        assert row.signal == ((0.25, 0.5, 0.25) if enabled else None)
        groups.append(gaps)
    audit.compare_gaps(*groups)
    output = capsys.readouterr().out
    assert "Δ间隙=+0.000" in output and "信号=1/1" in output and "信号=0/1" in output


def test_five_misses_cut_and_nonboundary_gap():
    meta = dict(call=10, layer=7)
    batch = [(i * 2, i * 2 + 1) for i in range(20)]
    batch[-1] = (50, 51)
    row = audit.copy_gaps(batch, meta, [(23, 24)])
    assert row.signal == (0, 1, 0) and row.boundary == 1
    assert row.longest_after == 19 and row.longest == 13
    assert audit.copy_gaps(batch, meta, [(23, 25)]).signal is None
    assert audit.copy_gaps(batch, meta, [(23, 23.5), (23.5, 24)]).signal is None
    assert audit.copy_gaps(batch[:8], meta, []).boundary == 0


def test_gap_means_use_common_weights(capsys):
    short = audit.Gap(1, 1, 0, 0, 1, 0, None)
    long = audit.Gap(2, 2, 40, 10, 1, 30, None)
    a, b = (1, 3, "1,2,3", "1,2,3"), (2, 3, "1,2,3", "1,2,3")
    audit.compare_gaps({a: [short], b: [short]}, {a: [short] * 4, b: [long]})
    assert "Δ间隙=+20.000 Δ分界=+5.000 Δ其余=+15.000" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no common"):
        audit.compare_gaps({a: [short]}, {b: [long]})


def test_tail2_common_groups(capsys):
    row = (1.0,) * len(audit.COLUMNS)
    samples = {(1, 3, "1,2,3", "1,2,3"): [row], (2, 3, "0,1,2,3,4,5,6", "0,1,2,3,4,5,6"): [row]}
    audit.compare(samples, samples, tail2=True)
    report = capsys.readouterr().out
    assert "策略相同（按需1至6个） 共同权重=1" in report
    assert "改变策略（按需超过6个） 共同权重=1" in report


def test_tail_screen_uses_penultimate_final_field(capsys):
    data = audit.scan(capture(True), {"3"}, True)
    windows = []
    audit.samples(*data, 1, tail2=True, screen=windows)
    # Ready returns at 12, penultimate scale at 19, last scale at 27, wait starts at 30.
    assert windows == [audit.TailWindow(3, -3, 7, 8)]
    assert windows[0].estimate(2) == pytest.approx((-22.9, -9))
    audit.screen_tail1(windows)
    assert "M=3~6 | 1" in capsys.readouterr().out
    with pytest.raises(ValueError, match="requires tail2"):
        audit.samples(*data, 1, screen=[])


def test_tail_screen_overlap_and_late_ready():
    assert audit.TailWindow(8, 250, 200, 249).estimate(2) == pytest.approx((37.1, 10.9))
    assert audit.TailWindow(7, 220, 212, 249).estimate(2) == pytest.approx((-4.9, 6))
    assert audit.TailWindow(2, 50, -30, 248).estimate(5) == pytest.approx((39.1, 10.9))
    with pytest.raises(ValueError, match="two complete"):
        audit.tail_window((0, 1), 2, [(0, 1)] * 7)
    with pytest.raises(ValueError, match="no eligible"):
        audit.screen_tail1([])


def test_adaptive_audit_buckets_and_validation(capsys):
    data = audit.scan(capture(True), {"3"}, True)
    with pytest.raises(ValueError, match="prefix count"):
        audit.samples(*data, 1, adaptive=True)
    rows = {}
    for n in (1, 2, 3, 6, 7, 8):
        ids = ",".join(map(str, range(n)))
        rows[1, 3, ids, ids] = [(1.0,) * len(audit.COLUMNS)]
    audit.compare(rows, rows, adaptive=True)
    output = capsys.readouterr().out
    assert "改变策略（按需2至6个） 共同权重=3" in output
    assert "策略相同（按需1个或超过6个） 共同权重=3" in output
    assert "按需6个 共同权重=1" in output


def test_tail2_adjacent_device_comparison():
    timeline = audit.HitTimeline(prefix=True)
    pairs, batches = [], {}
    for i in range(2):
        for start, end, kind in (
            (0, 1, "publish"),
            (3, 4, "wait"),
            (5, 6, "gmm"),
            (7, 8, "gmm"),
            (10, 20, "wait"),
            (21, 22, "gmm"),
            (23, 24, "gmm"),
        ):
            timeline.tasks[0].append((Decimal(start + i * 30), Decimal(end + i * 30), kind))
        pairs.append(
            dict(
                pid="1",
                layer=i + 1,
                prefetch_call=i * 2,
                demand_call=i * 2 + 1,
                demand_rows=3,
                prefetch_rows=3,
                requested=[2, 3],
                prefetch_loaded=[2],
                demand_loaded=[3],
            )
        )
        batches[2 * i + 1] = [(Decimal(t + i * 30), Decimal(t + 2 + i * 30), None) for t in (5, 9, 13, 17)]

    def costs(start):
        batches[2] = [(Decimal(t), Decimal(t + 2), None) for t in range(start, start + 8, 2)]
        return adjacent_costs(timeline, pairs, batches)

    left, right = costs(21), costs(11)
    metrics = next(iter(right.values()))[0]
    assert metrics[:4] == (23, 7, 23, 53)
    assert metrics[4:7] == (-9, -8, 4)
    assert metrics[11:13] == (12, 0)
    assert metrics[13:] == (2, 10, 1, 4, 16, 0, 0, 5, 2)
    report = compare_adjacent(left, costs(19), prepared=True)
    assert "tail2_next_event → tail2_next_event_prep" in report
    assert "等待返回至第二轮首笔 GMM 开始 1.000" in report
    assert "同工作量权重=1" in compare_adjacent(left, right)
    assert "tail2_next_event" in compare_adjacent(left, costs(19), ordered=True)
    assert "0/1" in check_next_event(costs(19))
    with pytest.raises(ValueError, match="before demand"):
        check_next_event(right)
    with pytest.raises(ValueError, match="no adjacent"):
        check_next_event({})
    with pytest.raises(ValueError, match="order"):
        costs(7)
    with pytest.raises(ValueError, match="before demand"):
        check_next_event(adjacent_costs(timeline, pairs, batches, early_window=True))
    costs(19)
    unshifted = audit.HitTimeline(prefix=False)
    unshifted.tasks[0] = [item for item in timeline.tasks[0] if item[0] not in (3, 33)]
    assert "0/1" in check_next_event(adjacent_costs(unshifted, pairs, batches, no_prefix=True))
    pairs[1]["requested"] = [2, 3, 4]
    with pytest.raises(ValueError, match="no common"):
        compare_adjacent(left, costs(11))
    pairs[1]["layer"] += 1
    assert not costs(11)
    pairs[1]["layer"] -= 1
    batches[3] = []
    assert not costs(11)
    pairs[1]["requested"] = [2, 3]
    batches[3] = [(a + 30, b + 30, size) for a, b, size in batches[1]]
    batches[2] = [(Decimal(t), Decimal(t + 2), None) for t in range(19, 27, 2)]
    for pair in pairs:
        pair["shifted"] = 0
    for i in (0, 30):
        timeline.tasks[0].remove((i + 21, i + 22, "gmm"))
        timeline.tasks[0].remove((i + 10, i + 20, "wait"))
        timeline.tasks[0].extend([(i + 9, i + 12, "wait"), (i + 13, i + 16, "gmm"), (i + 16, i + 20, "wait")])
    split = adjacent_costs(timeline, pairs, batches, w13=True)
    assert next(iter(split.values()))[0][18:] == (2, 100, 5, -6)
    assert "tail2_next_event_w13" in compare_adjacent(left, split, w13=True)
    batches[1][1] = (9, 13, None)
    with pytest.raises(ValueError, match="projection wait"):
        adjacent_costs(timeline, pairs, batches, w13=True)
    timeline.tasks[0].remove((16, 20, "wait"))
    with pytest.raises(ValueError, match="invalid W13"):
        adjacent_costs(timeline, pairs, batches, w13=True)
