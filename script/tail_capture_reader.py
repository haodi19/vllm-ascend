# SPDX-License-Identifier: Apache-2.0
"""Join a fixed Guard+margin MTP audit to its per-step projection records."""

import json
from dataclasses import dataclass
from pathlib import Path

import audit_native_mtp_rows as audit
import numpy as np

ROWS = audit.DRAFTS + 1
SLOTS = audit.WORDS - audit.RESIDENT
GUARDS = 2
CAP = 2
WIDTH = audit.TOP_K + GUARDS
LAYERS = range(audit.FIRST_LEARNED, audit.LAYERS - 1)


@dataclass(frozen=True)
class Frame:
    """One L -> L+1 transition. Cache and demand evidence refers to L+1."""

    step: int
    layer: int
    route_ids: np.ndarray
    weights: np.ndarray
    missing: tuple[int, ...]
    predicted_ids: np.ndarray
    probabilities: np.ndarray
    projection: np.ndarray
    before: frozenset[int]
    requested: frozenset[int]
    prefetched: frozenset[int]
    evicted: frozenset[int]
    next_route_ids: np.ndarray | None = None


def prefetch_priority(predicted_ids, probabilities, before):
    """Return GuardRanking::select priority before native ID sorting for transfer."""
    peak, evidence = {}, {}
    for ids, scores in zip(predicted_ids, probabilities, strict=True):
        cutoff = float(scores[audit.TOP_K])
        for col in range(audit.TOP_K):
            expert = int(ids[col])
            if expert in before:
                continue
            value = float(scores[col])
            peak[expert] = max(peak.get(expert, 0.0), value)
            evidence.setdefault(expert, 0.0)
            if value > cutoff:
                evidence[expert] += 1.0 - cutoff / value
    # With <= CAP cold candidates the native code uses peak-only priority.
    if len(peak) <= CAP:
        return tuple(sorted(peak, key=lambda e: -peak[e]))
    ranked = sorted(peak, key=lambda e: (-evidence[e], -peak[e]))
    return tuple(ranked[:CAP])


def select_prefetch(predicted_ids, probabilities, before):
    """Replay the fixed-cap selection as an unordered set."""
    return frozenset(prefetch_priority(predicted_ids, probabilities, before))


def _load_step(path, end):
    shape = (len(LAYERS), ROWS)
    fields = {
        "route_ids": (shape + (audit.TOP_K,), "iu"),
        "weights": (shape + (audit.TOP_K,), "f"),
        "predicted_ids": (shape + (WIDTH,), "iu"),
        "probabilities": (shape + (WIDTH,), "f"),
        "projection": (shape + (audit.TOP_K, audit.TOP_K + 1), "f"),
    }
    with np.load(path, allow_pickle=False) as data:
        cursor = data["cursor"]
        if cursor.shape != () or cursor.dtype.kind not in "iu" or int(cursor) != end:
            raise ValueError(f"{path.name}: wrong verifier cursor")
        slots = data["before"]
        if slots.ndim != 2 or slots.shape[0] != len(LAYERS) or slots.dtype.kind != "i":
            raise ValueError(f"{path.name}: invalid prefetch mapping")
        occupied = np.sort(slots, axis=1)
        if (
            slots.shape[1] < SLOTS
            or not np.all(occupied[:, :-SLOTS] == -1)
            or not np.all(occupied[:, -SLOTS:] == np.arange(SLOTS))
        ):
            raise ValueError(f"{path.name}: stale or duplicate prefetch slots")
        arrays = {"before": slots}
        for key, (expected, kinds) in fields.items():
            array = data[key]
            if array.shape != expected or array.dtype.kind not in kinds or not np.isfinite(array).all():
                raise ValueError(f"{path.name}: malformed {key}")
            arrays[key] = array
    ids = arrays["predicted_ids"]
    scores = arrays["probabilities"]
    if (ids < 0).any() or (ids >= slots.shape[1]).any() or (np.diff(np.sort(ids, axis=-1)) == 0).any():
        raise ValueError(f"{path.name}: invalid predicted IDs")
    if (
        scores.dtype.itemsize < np.dtype(np.float32).itemsize
        or (scores < 0).any()
        or (scores > 1).any()
        or (np.diff(scores, axis=-1) > 0).any()
    ):
        raise ValueError(f"{path.name}: invalid top-k probabilities")
    if (arrays["weights"] < 0).any() or (arrays["weights"].sum(axis=-1) <= 0).any():
        raise ValueError(f"{path.name}: invalid true route weights")
    return arrays


def _frame(step, layer, current, following, route_ids, weights, predicted_ids, probabilities, before, projection):
    tag = f"step {step}, layer {layer}"
    if not np.array_equal(current[4 : audit.MISSING], route_ids.ravel()):
        raise ValueError(f"{tag}: route order does not match the native demand audit")
    next_ids = following[4 : audit.MISSING].reshape(ROWS, audit.TOP_K)
    if (current[4 : audit.MISSING] >= before.size).any() or (next_ids >= before.size).any():
        raise ValueError(f"{tag}: out-of-range demand ID")
    missing = tuple(sorted(map(int, current[audit.MISSING : audit.MISSING + int(current[3])])))
    requested = frozenset(map(int, next_ids.flat))
    after = frozenset(map(int, following[audit.RESIDENT :]))
    if len(after) != SLOTS or max(after) >= before.size:
        raise ValueError(f"{tag}: incomplete post-prefetch resident set")
    resident = frozenset(map(int, np.flatnonzero(before >= 0)))
    prefetched = after - resident
    evicted = resident - after
    if prefetched != select_prefetch(predicted_ids, probabilities, resident):
        raise ValueError(f"{tag}: native prefetch differs from fixed margin replay")
    # At most 3 x 8 unique predictions and 24 slots. Every cold primary
    # admitted leaves room for one victim outside the entire protected set.
    if not evicted.isdisjoint(predicted_ids.ravel()):
        raise ValueError(f"{tag}: unexpected eviction of a protected candidate")
    cold = frozenset(map(int, following[audit.MISSING : audit.MISSING + int(following[3])]))
    if cold != requested - ((resident - evicted) | prefetched):
        raise ValueError(f"{tag}: inconsistent next-layer demand loads")
    return Frame(
        step,
        layer,
        route_ids,
        weights,
        missing,
        predicted_ids,
        probabilities,
        projection,
        resident,
        requested,
        prefetched,
        evicted,
        next_ids.copy(),
    )


def read_frames(directory):
    """Require a complete fixed-budget audit and one matching snapshot per eligible cursor."""
    directory = Path(directory)
    # Includes output/usage comparison, Guard totals, cursor sequence, layer
    # order, MTP boundaries, trailing replay and per-layer demand checks.
    audit.analyze(directory)
    records = np.fromfile(directory / "demand_rows.bin", dtype=np.uint64).reshape(-1, audit.WORDS)
    records = records[1 : int(records[0, 1]) + 1]
    steps = [json.loads(line) for line in (directory / "route_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    timing = json.loads((directory / "timing_result.json").read_text(encoding="utf-8"))
    prompt_tokens = timing["stream_samples"][0]["usage"].get("prompt_tokens")
    if prompt_tokens != audit.PROMPT_TOKENS:
        raise ValueError("expected the fixed five-token MTP prompt")
    prefill = audit._prefill(records, steps, prompt_tokens)
    produced = 1
    frames = []
    experts = None
    for label in steps[prefill + 1 :]:
        if produced >= audit.TOKENS:
            break
        step, end, drafts = label["step"], label["end"], label["drafts"]
        eligible = drafts == audit.DRAFTS and produced + drafts + 1 <= audit.TOKENS
        produced += label["accepted"] + 1
        if not eligible:
            continue
        arrays = _load_step(directory / f"tail_step_{end}.npz", end)
        if experts is not None and arrays["before"].shape[1] != experts:
            raise ValueError(f"step {step}: inconsistent expert count")
        experts = arrays["before"].shape[1]
        span = records[end - audit.LAYERS : end]
        for index, layer in enumerate(LAYERS):
            values = {name: array[index] for name, array in arrays.items()}
            frames.append(_frame(step, layer, span[layer], span[layer + 1], **values))
    if not frames:
        raise ValueError("missing full two-draft projection frames")
    return frames
