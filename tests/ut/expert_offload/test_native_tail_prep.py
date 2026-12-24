# SPDX-License-Identifier: Apache-2.0
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
import audit_native_tail_prep as audit  # noqa: E402


def trace(*, marker=True, offset=0):
    yield dict(pid=9, ph="M", name="process_name", args=dict(name="Ascend Hardware"))
    yield dict(pid=9, tid=7, ph="M", name="thread_name", args=dict(name="Stream 53"))
    yield dict(pid=3, tid=8, ph="X", name="moe_offload/host_callback|call=1", ts=1, dur=12)
    if marker:
        yield dict(
            pid=3,
            tid=8,
            ph="X",
            name="moe_offload/loading_stream|schema=1|stream_id=53|device=0|role=demand",
            ts=1,
            dur=1,
        )
    for t in (4, 6, 8, 10):
        yield dict(pid=9, tid=7, ph="X", name="MEMCPY_ASYNC", ts=t + offset, dur=1)
    for ts, name in (
        (0, "host_sync_publish"),
        (2, "host_sync_wait"),
        (4, "gmm"),
        (6, "gmm"),
        (11, "host_sync_wait"),
        (14, "gmm"),
        (16, "gmm"),
    ):
        yield dict(pid=9, tid=5, ph="X", name=name, ts=ts + offset, dur=1)
        yield dict(pid=3, tid=5, ph="X", name=name, ts=ts, dur=1)


def test_device_times_do_not_require_calibration():
    data = audit.summarize(*audit.scan(trace(offset=10**15)))
    assert data == audit.summarize(*audit.scan(trace()))
    assert data[0] == [(6, 4, 1, 2, 3, 10, 16)]
    row = data[1][4][0]
    assert sum(row[:5]) == sum(row[-5:]) == row[6]
    assert row[-5:] == (3, 4, 3, 1, 5)


def test_unknown_stream_does_not_suppress_compute_or_guess_copies(capsys):
    data = audit.summarize(*audit.scan(trace(marker=False)))
    assert data[0] and not data[1]
    audit.compare(data, data)
    assert "仅报告同流计算" in capsys.readouterr().out


def test_missing_gmm_and_ambiguous_hardware_rejected():
    with pytest.raises(ValueError, match="complete paired"):
        audit.summarize(*audit.scan(list(trace())[:-2]))
    with pytest.raises(ValueError, match="Hardware"):
        audit.scan([*trace(), dict(pid=10, ph="M", name="process_name", args=dict(name="Ascend Hardware"))])


@pytest.mark.parametrize("bad", ["crossing", "partial"])
def test_invalid_copy_batch_excluded(bad):
    timeline, lane = audit.scan(trace())
    if bad == "crossing":
        lane[-1] = (Decimal(10), Decimal(13))
    else:
        lane.pop()
    assert not audit.summarize(timeline, lane)[1]


def test_real_entrypoint_reads_existing_data_only(tmp_path, monkeypatch, capsys):
    for trial in (audit.NEXT_EVENT_TRIAL, audit.PREP_TRIAL):
        folder = tmp_path / "token128" / f"parallel2_{trial}"
        (folder / "profile").mkdir(parents=True)
        (folder / "native").mkdir()
        sample = dict(decode_us=1234, digest="a", usage=dict(completion_tokens=128))
        (folder / "native/timing_result.json").write_text(json.dumps(dict(stream_samples=[sample] * 20)))
        (folder / "profile/trace_view.json").write_text(json.dumps(list(trace())))
    monkeypatch.setattr(sys, "argv", ["audit", str(tmp_path)])
    audit.main()
    assert "按需拷贝占用 4.000 → 4.000" in capsys.readouterr().out
    assert len(list(tmp_path.rglob("*.json"))) == 4
