# SPDX-License-Identifier: Apache-2.0
"""CPU checks of graph destinations, step boundaries and the untimed projection."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend" / "expert_offload"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SOURCE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capture = load("tail_capture")
audit = load("mtp_row_audit")


@pytest.mark.parametrize("markers", [[], ["mtp_rows"], ["tail_screen"]])
def test_requires_both_markers(tmp_path, markers):
    for marker in markers:
        (tmp_path / f"{marker}.enabled").touch()
    recorder = audit.MtpRowAudit(tmp_path)
    assert recorder.tail_screen is None


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    for marker in ("mtp_rows", "tail_screen"):
        (tmp_path / f"{marker}.enabled").touch()
    monkeypatch.setitem(sys.modules, "vllm_ascend.expert_offload.tail_capture", capture)
    gates = [torch.arange(32 * 4).reshape(32, 4).float() + layer for layer in range(43)]
    result = audit.MtpRowAudit(tmp_path, gates=gates)
    try:
        yield result
    finally:
        result.arena._mmap.close()


def prefill(recorder):
    recorder.verify(None, None, None, None)  # gate closed
    assert recorder.steps == 0
    recorder.arena[0, :2] = [1, 42]
    recorder.verify(None, torch.tensor([[5]]), 32, [])
    assert recorder.tail_screen.cursor == 42


def replay(recorder, start=42):
    data = recorder.arena[start + 1 : start + 44]
    data[:, 0] = np.arange(43)
    data[:, 1:3] = [3, 6]
    data[:, 4:22] = np.arange(18)
    recorder.arena[0, 1] = start + 43
    screen = recorder.tail_screen
    for layer in range(43):
        mapping = torch.arange(32, dtype=torch.int32) - 1
        predicted = torch.arange(24).reshape(3, 8).roll(layer, dims=1)
        screen.prediction(layer, predicted, torch.full((3, 8), 0.125), mapping)
        mapping.zero_()
        ordered = (torch.arange(18 * 4).reshape(18, 4) + layer).bfloat16()
        screen.experts(layer, torch.arange(18).reshape(3, 6), torch.full((3, 6), 0.25), ordered)
        ordered.zero_()
    screen.experts(3, torch.zeros(2, 6), None, None)  # other graph size must not overwrite


def verify(recorder):
    meta = SimpleNamespace(num_draft_tokens=[2], draft_token_ids=torch.tensor([6, 7]))
    recorder.verify(meta, torch.tensor([[6, 7, 8]]), 32, [])


def test_records_untimed_premerge_projection(recorder, tmp_path):
    prefill(recorder)
    replay(recorder)
    verify(recorder)
    with np.load(tmp_path / "tail_step_85.npz", allow_pickle=False) as data:
        assert set(data.files) == {
            "route_ids",
            "weights",
            "predicted_ids",
            "probabilities",
            "before",
            "projection",
            "cursor",
        }
        assert data["cursor"].shape == () and data["cursor"] == 85
        assert data["projection"].shape == (39, 3, 6, 7)
        np.testing.assert_array_equal(data["route_ids"][0].reshape(-1), np.arange(18))
        np.testing.assert_array_equal(data["before"][0], np.arange(32) - 1)
        assert np.all(data["weights"] == 0.25) and np.all(data["probabilities"] == 0.125)
        for i in (0, 38):
            outputs = np.arange(18 * 4).reshape(3, 6, 4) + i + 3
            next_gate = np.arange(32 * 4).reshape(32, 4) + i + 4
            for row in range(3):
                columns = data["predicted_ids"][i, row, :7]
                np.testing.assert_array_equal(data["projection"][i, row], outputs[row] @ next_gate[columns].T)
    # Repeated routes alone must not make stale projections acceptable.
    recorder.arena[86:129] = recorder.arena[43:86]
    recorder.arena[0, 1] = 128
    with pytest.raises(ValueError, match="differ from native demand"):
        verify(recorder)
    assert not (tmp_path / "tail_step_128.npz").exists()


@pytest.mark.parametrize("bad", ["native", "prediction", "sequence", "cursor", "finite"])
def test_reject_bad_replay(recorder, tmp_path, bad):
    prefill(recorder)
    replay(recorder)
    if bad == "native":
        recorder.arena[46, 4] = 22
    elif bad == "prediction":
        recorder.tail_screen.predicted_ids[0, 0, 0] = -1
    elif bad == "sequence":
        recorder.arena[46, 0] = 4
    elif bad == "cursor":
        recorder.arena[0, 1] -= 1
    else:
        recorder.tail_screen.weights[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        verify(recorder)
    assert not list(tmp_path.glob("tail_step_*.npz"))
