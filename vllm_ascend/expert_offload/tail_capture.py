# SPDX-License-Identifier: Apache-2.0
"""Capture one step of unweighted expert projections for an untimed Guard audit."""

import numpy as np
import torch

FIRST = 3
LAYERS = 43
SOURCES = LAYERS - FIRST - 1
ROWS = 3
TOP_K = 6
GUARD_WIDTH = TOP_K + 2
PROJECTIONS = TOP_K + 1
ROUTE_OFFSET = 4  # NativeDemandAudit::kRoutes


class TailCapture:
    """Fixed graph destinations, shared by the 3-row replays of a single-request diagnostic."""

    def __init__(self, directory, gates):
        self.directory = directory
        self.gates = [] if gates is None else gates[FIRST + 1 : LAYERS]
        if len(self.gates) != SOURCES or any(g is None or g.ndim != 2 for g in self.gates):
            raise ValueError("tail screen needs one learned target gate per layer 4..42")
        gate = self.gates[0]
        if any(g.shape != gate.shape or g.device != gate.device for g in self.gates):
            raise ValueError("inconsistent target gate shapes or devices")
        experts, self.hidden = gate.shape
        # Allocate outside graph capture. Only constant-index copies go into the graph.
        self.route_ids = torch.empty((SOURCES, ROWS, TOP_K), dtype=torch.int32, device=gate.device)
        self.weights = torch.empty_like(self.route_ids, dtype=torch.float32)
        self.outputs = torch.empty((SOURCES, ROWS * TOP_K, self.hidden), dtype=torch.float32, device=gate.device)
        self.predicted_ids = torch.empty((SOURCES, ROWS, GUARD_WIDTH), dtype=torch.int32, device=gate.device)
        self.probabilities = torch.empty_like(self.predicted_ids, dtype=torch.float32)
        self.before = torch.empty((SOURCES, experts), dtype=torch.int32, device=gate.device)
        self.cursor = None

    def prediction(self, layer, ids, probabilities, mapping):
        if not FIRST <= layer < LAYERS - 1 or ids.size(0) != ROWS:
            return
        index = layer - FIRST
        if (
            ids.shape != (ROWS, GUARD_WIDTH)
            or probabilities.shape != ids.shape
            or mapping.shape != self.before[index].shape
        ):
            raise ValueError("unexpected Guard prediction shape")
        self.predicted_ids[index].copy_(ids)
        self.probabilities[index].copy_(probabilities)
        self.before[index].copy_(mapping)

    def experts(self, layer, ids, weights, ordered):
        if not FIRST <= layer < LAYERS - 1 or ids.size(0) != ROWS:
            return
        index = layer - FIRST
        if ids.shape != (ROWS, TOP_K) or weights.shape != ids.shape or ordered.shape != (ROWS * TOP_K, self.hidden):
            raise ValueError("unexpected expanded expert shape")
        self.route_ids[index].copy_(ids)
        self.weights[index].copy_(weights)
        self.outputs[index].copy_(ordered)

    def _invalidate(self):
        # A missing copy on a later replay must fail even if the previous routes were identical.
        self.predicted_ids.fill_(-1)
        self.route_ids.fill_(-1)

    def snapshot(self, arena, item):
        """Called after the sampler's CPU read and only while the diagnostic is enabled."""
        cursor = item["end"]
        if self.cursor is None:
            # An async suffix from the previous request may precede the prompt boundary.
            if item["drafts"] == 0 and item["accepted"] == 0:
                self.cursor = cursor
                self._invalidate()
            return
        start, self.cursor = self.cursor, cursor
        if item["drafts"] != ROWS - 1 or item["accepted"] is None:
            self._invalidate()
            return
        if cursor != start + LAYERS or cursor >= len(arena) or int(arena[0, 1]) != cursor or arena[0, 2]:
            raise ValueError("invalid native cursor for tail capture")
        records = arena[start + 1 : cursor + 1]
        if not np.array_equal(records[:, 0], np.arange(LAYERS)) or not np.all(records[:, 1:3] == [ROWS, TOP_K]):
            raise ValueError("incomplete three-row layer sequence for tail capture")
        route_ids = self.route_ids.detach().cpu().numpy()
        actual = records[FIRST:-1, ROUTE_OFFSET : ROUTE_OFFSET + ROWS * TOP_K]
        if not np.array_equal(actual, route_ids.reshape(SOURCES, -1)):
            raise ValueError("expanded expert IDs differ from native demand")
        predicted_ids = self.predicted_ids.detach().cpu().numpy()
        if np.any(predicted_ids < 0) or np.any(predicted_ids >= self.before.size(1)):
            raise ValueError("missing or invalid captured prediction IDs")
        # Project only on the six candidates and Guard's first excluded expert.
        # Keep all activation vectors and model weights out of the saved evidence.
        outputs = self.outputs.detach().cpu().numpy().reshape(SOURCES, ROWS, TOP_K, self.hidden)
        projection = np.empty((SOURCES, ROWS, TOP_K, PROJECTIONS), dtype=np.float32)
        for i, gate in enumerate(self.gates):
            indices = self.predicted_ids[i, :, :PROJECTIONS].reshape(-1).long()
            selected = gate.detach().index_select(0, indices).float().cpu().numpy()
            projection[i] = np.einsum("rkh,rjh->rkj", outputs[i], selected.reshape(ROWS, PROJECTIONS, self.hidden))
        weights = self.weights.detach().cpu().numpy()
        probabilities = self.probabilities.detach().cpu().numpy()
        if not all(np.isfinite(x).all() for x in (weights, probabilities, projection)):
            raise ValueError("nonfinite tail evidence")
        with (self.directory / f"tail_step_{cursor}.npz").open("xb") as stream:
            np.savez(
                stream,
                route_ids=route_ids,
                weights=weights,
                predicted_ids=predicted_ids,
                probabilities=probabilities,
                before=self.before.detach().cpu().numpy(),
                projection=projection,
                cursor=cursor,
            )
        self._invalidate()
