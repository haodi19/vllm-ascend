# SPDX-License-Identifier: Apache-2.0
"""Bounded, opt-in evidence for one untimed, single-request MTP replay."""

import json
import math
from pathlib import Path

import numpy as np

# DemandAudit in native_update.h. One extra record contains the control words.
RECORD_WORDS = 64
LAYERS = 43
MAX_STEPS = 128 + 4  # allow outstanding async work at the end of the request


class MtpRowAudit:
    """Join native callback counts and actual verifier labels; never log raw token IDs."""

    def __init__(self, directory, *, gates=None):
        self.directory = Path(directory)
        shape = (MAX_STEPS * LAYERS + 1, RECORD_WORDS)
        with (self.directory / "demand_rows.bin").open("x+b") as stream:
            stream.truncate(math.prod(shape) * np.dtype(np.uint64).itemsize)
            self.arena = np.memmap(stream, mode="r+", dtype=np.uint64, shape=shape)
        self.pending = []
        self.steps = 0
        self.tail_screen = None
        if (self.directory / "mtp_rows.enabled").is_file() and (self.directory / "tail_screen.enabled").is_file():
            from vllm_ascend.expert_offload.tail_capture import TailCapture

            self.tail_screen = TailCapture(self.directory, gates)

    def draft(self, logits, ids):
        if self.arena[0, 0] != 1 or len(self.pending) >= 2:
            return
        # This request is for classification only. The small host reads
        # synchronize and must never be used for timing the normal path.
        top = logits[:1].topk(2, dim=-1).values.float().cpu().tolist()[0]
        chosen = int(ids.reshape(-1)[:1].cpu().tolist()[0])
        gap = float(top[0] - top[1])
        self.pending.append((chosen, gap if math.isfinite(gap) else None))

    def verify(self, metadata, sampled, vocab_size, discarded):
        if self.arena[0, 0] != 1:
            return
        pending, self.pending = self.pending, []
        if self.steps >= MAX_STEPS:
            raise RuntimeError("route audit exceeded the single-request limit")
        proposed = [] if metadata is None else [int(n) for n in metadata.num_draft_tokens]
        if len(proposed) > 1 or sampled.shape[0] != 1:
            raise ValueError("route audit requires batch size 1")
        values = sampled[0].reshape(-1).cpu().tolist()
        # Read the native cursor only after sampler completion. The graph's
        # last weight handshake dominates the sampling operation.
        cursor = int(self.arena[0, 1])
        valid = []
        for value in values:
            if not 0 <= value < vocab_size:
                break
            valid.append(int(value))
        n = proposed[0] if proposed else 0
        drafts = [] if not n else [int(x) for x in metadata.draft_token_ids.reshape(-1)[:n].cpu().tolist()]
        accept = len(valid) - 1
        ok = (
            not len(discarded)
            and 0 <= accept <= n
            and len(drafts) == n
            and drafts[:accept] == valid[:accept]
            and all(0 <= d < vocab_size for d in drafts)
            and all(not 0 <= v < vocab_size for v in values[len(valid) :])
        )
        gaps = None
        if n == 2 and drafts == [token for token, _ in pending] and all(g is not None for _, g in pending):
            gaps = [gap for _, gap in pending]
        item = dict(step=self.steps, end=cursor, drafts=n, accepted=accept if ok else None, gaps=gaps)
        if self.tail_screen is not None:
            self.tail_screen.snapshot(self.arena, item)
        with (self.directory / "route_steps.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
        self.steps += 1
