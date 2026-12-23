# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_hit_prefix as audit  # noqa: E402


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
