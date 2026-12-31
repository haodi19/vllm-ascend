# SPDX-License-Identifier: Apache-2.0
"""Validate a single Guard+margin request against its own per-row and profiler evidence."""

import json
from pathlib import Path

import audit_native_mtp_rows as audit
import numpy as np
from analyze_native_pair_process import MARGIN_TRIAL

CHECKS = 2
ROUTE_START = 4


def _outputs(directory):
    timing = json.loads((directory / "timing_result.json").read_text(encoding="utf-8"))
    samples = timing["stream_samples"]
    profile = json.loads((directory / "profile_samples.json").read_text(encoding="utf-8"))
    if (
        timing["parallel_trial"] != MARGIN_TRIAL
        or timing["output_match"] is not True
        or timing["requests"] != CHECKS
        or len(samples) != CHECKS
        or len(profile) != 1
    ):
        raise ValueError("expected two fixed Guard+margin checks and a single profile request")
    digest, usage = profile[0]["digest"], profile[0]["usage"]
    if (
        not digest
        or usage["prompt_tokens"] != audit.PROMPT_TOKENS
        or usage["completion_tokens"] != audit.TOKENS
        or any(s["digest"] != digest or s["usage"] != usage for s in samples)
    ):
        raise ValueError("profile output or token usage differs from the two checks")


def _steps(records, labels):
    """Identify complete verifier steps before consulting the profiler, including partial output at the cap."""
    audit._check_cursors(records, labels)
    prefill = audit._prefill(records, labels, audit.PROMPT_TOKENS)
    first = cursor = labels[prefill]["end"]
    produced = 1
    selected = {}
    stop = None
    for label in labels[prefill + 1 :]:
        end, step, n = label["end"], label["step"], label["drafts"]
        if list(records[cursor:end, 0]) != list(range(audit.LAYERS)):
            raise ValueError(f"step {step}: expected layers 0..42")
        if produced < audit.TOKENS:
            accepted = label["accepted"]
            if type(accepted) is not int or not 0 <= accepted <= n:
                raise ValueError(f"step {step}: missing acceptance evidence")
            if n == audit.DRAFTS:
                if not np.all(records[cursor:end, 1] == n + 1):
                    raise ValueError(f"step {step}: incomplete verifier rows")
                if produced + n + 1 <= audit.TOKENS:
                    selected[cursor - first] = step
            produced += accepted + 1
            if produced >= audit.TOKENS:
                stop = end
        cursor = end
    if stop is None or not selected:
        raise ValueError(f"unfinished verification request or no eligible steps: output={produced}")
    if len(records) - stop > audit.LAYERS or list(records[stop:, 0]) != list(range(len(records) - stop)):
        raise ValueError("invalid trailing graph after reaching the output cap")
    return first, stop, selected


def _matches(record, visit):
    layer, count, k, misses = map(int, record[:ROUTE_START])
    requested = set(map(int, record[ROUTE_START : ROUTE_START + count * k]))
    loaded = set(map(int, record[audit.MISSING : audit.MISSING + misses]))
    resident = set(map(int, record[audit.RESIDENT :])) - {audit.EMPTY}
    return (
        layer == visit["layer"]
        and count == visit["rows"]
        and requested == visit["need"]
        and loaded == visit["dm"]
        and visit["pf"] <= resident
        and resident.isdisjoint(visit["pf_ev"])
        and visit["dm_ev"] <= resident
        and requested.isdisjoint(visit["dm_ev"])
    )


def _offset(records, visits):
    # A preceding asynchronous graph can be included only at the boundary.
    # Match one contiguous sequence. Never skip a mismatching interior step.
    offsets = []
    for start in (0, audit.LAYERS):
        if 0 <= len(visits) - start - len(records) <= audit.LAYERS and all(
            _matches(row, visits[start + index]) for index, row in enumerate(records)
        ):
            offsets.append(start)
    if len(offsets) != 1:
        raise ValueError(
            f"ambiguous or missing Host alignment: candidates={offsets}, request={len(records)}, Host={len(visits)}"
        )
    return offsets[0]


def read_routes(group: Path, visits: list[dict]) -> tuple[list[tuple[int, int, np.ndarray]], list[str]]:
    """Return verifier label, verified visit index and original route rows for every eligible layer."""
    directory = group / "native"
    _outputs(directory)
    path = directory / "demand_rows.bin"
    if not path.stat().st_size or path.stat().st_size % (audit.WORDS * np.dtype(np.uint64).itemsize):
        raise ValueError("invalid demand arena length")
    arena = np.fromfile(path, dtype=np.uint64).reshape(-1, audit.WORDS)
    enabled, count, error = map(int, arena[0, :3])
    if enabled or error or not 0 < count < len(arena):
        raise ValueError(f"invalid demand arena: active={enabled} rows={count} fault={error}")
    records = arena[1 : count + 1]
    labels = [json.loads(line) for line in (directory / "route_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in records:
        audit.unpack(row)
    first, stop, selected = _steps(records, labels)
    current = records[first:stop]
    offset = _offset(current, visits)
    routes = []
    for start, step in selected.items():
        for i in range(start, start + audit.LAYERS):
            ids = current[i, ROUTE_START : audit.MISSING].reshape(audit.DRAFTS + 1, audit.TOP_K)
            routes.append((step, offset + i, ids))
    lines = [
        f"两次校验与同次采集请求输出和用量一致。按层核对行数、需求及实搬 ID 共 {len(current)} 层，"
        f"完整双草稿步 {len(selected)}，排除非双草稿或截尾 {len(current) // audit.LAYERS - len(selected)} 步。",
        f"排除边界（前/后）路由 {first}/{count - stop} 层，Host {offset}/{len(visits) - offset - len(current)} 层。",
    ]
    return routes, lines
