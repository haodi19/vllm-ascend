# SPDX-License-Identifier: Apache-2.0
"""Per-row attribution of MoE loads during MTP verification. No changes to generation."""

import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass

import numpy as np
from analyze_native_pair_process import MARGIN_TRIAL
from guard_ranking import validate

LAYERS = 43
FIRST_LEARNED = 3
TOP_K = 6
DRAFTS = 2
TOKENS = 128
PROMPT_TOKENS = 5
WORDS = 64
MISSING = 22
RESIDENT = 40
EMPTY = int(np.iinfo(np.uint64).max)


@dataclass(frozen=True)
class Verification:
    accepted: int
    gaps: tuple[float, float] | None
    exclusive: tuple[tuple[int, ...], ...]


def unpack(row):
    layer, n, k, misses = map(int, row[:4])
    if not (0 <= layer < LAYERS and 1 <= n <= DRAFTS + 1 and k == TOP_K and 0 <= misses <= n * k):
        raise ValueError(f"invalid route header {list(row[:4])}")
    ids = [int(x) for x in row[4 : 4 + n * k]]
    groups = [set(ids[i : i + k]) for i in range(0, n * k, k)]
    requested = set(ids)
    loaded = set(map(int, row[MISSING : MISSING + misses]))
    resident = set(map(int, row[RESIDENT:])) - {EMPTY}
    if (
        EMPTY in requested
        or any(len(g) != k for g in groups)
        or len(loaded) != misses
        or requested - resident != loaded
        or any(int(x) != EMPTY for x in row[4 + n * k : MISSING])
        or any(int(x) != EMPTY for x in row[MISSING + misses : RESIDENT])
    ):
        raise ValueError(f"layer {layer}: route, cache and demand mismatch")
    unique = tuple(len((group & loaded) - set().union(*groups[:i], *groups[i + 1 :])) for i, group in enumerate(groups))
    return n, len(requested), misses, unique


def _inventory(records, steps):
    """Describe raw boundaries without using them to guess missing labels."""
    boundaries = []
    shapes = Counter()
    start = 0
    for i, label in enumerate(steps):
        end = label["end"]
        if type(end) is not int or not start <= end <= len(records):
            boundaries.append(f"step={i} cursor={start}->{end} invalid")
            break
        span = records[start:end]
        ids = list(map(int, span[:, 0]))
        shape = "empty" if not ids else f"{ids[0]}..{ids[-1]}"
        if ids and ids != list(range(ids[0], ids[-1] + 1)):
            shape = repr(ids[: LAYERS + 1])
        shapes[shape] += 1
        if i < 2 or i >= len(steps) - 2 or len(ids) != LAYERS or label["accepted"] is None:
            boundaries.append(
                f"step={i} drafts={label['drafts']} accepted={label['accepted']} end={end} layers={shape}"
            )
        start = end
    return (
        f"records={len(records)} labels={len(steps)} unlabeled={len(records) - start} shapes={dict(shapes)}\n"
        + "\n".join(boundaries[:8])
    )


def _prefill(records, steps, prompt_tokens):
    # The five-token eager prefill uses the full-layer pool, with no demand
    # callbacks. The sampler sees a zero-draft label and one output token.
    # The audit flag may also catch the previous request's last graph, with
    # its own sampler label or only as a suffix before that prefill cursor.
    if prompt_tokens != PROMPT_TOKENS:
        return None
    candidates = [i for i, s in enumerate(steps) if s["drafts"] == 0 and s["accepted"] == 0]
    if not candidates:
        raise ValueError("missing 5-token prefill label")
    index = candidates[0]
    end = steps[index]["end"]
    if index > 1 or (index and (steps[0]["drafts"] == 0 or steps[0]["end"] != end)):
        raise ValueError("ambiguous labels before prefill")
    if end > LAYERS or list(records[:end, 0]) != list(range(LAYERS - end, LAYERS)):
        raise ValueError("records before prefill must be an ordered suffix ending at layer 42")
    return index


def _check_cursors(records, steps):
    start = 0
    for step, label in enumerate(steps):
        end, n = label["end"], label["drafts"]
        if (
            label["step"] != step
            or type(end) is not int
            or not start <= end <= len(records)
            or type(n) is not int
            or not 0 <= n <= DRAFTS
        ):
            raise ValueError(f"step {step}: invalid verifier cursor {start} -> {end}")
        start = end


def _audit_rows(records, guard):
    # Guard covers the entire capture, including rows excluded from attribution.
    totals = Counter()
    unique_rows = []
    for index, row in enumerate(records):
        try:
            _, requested, loaded, unique = unpack(row)
        except ValueError as error:
            raise ValueError(f"record {index}: {error}") from error
        if row[0] >= FIRST_LEARNED:
            totals.update(pairs=1, requested=requested, loaded=loaded)
        unique_rows.append(unique)
    for key in ("pairs", "requested", "loaded"):
        if totals[key] != guard[key]:
            raise ValueError(f"Guard {key} differs: {totals[key]} vs {guard[key]}")
    return unique_rows, totals


def decode_steps(records, steps, guard, *, prompt_tokens=None):
    _check_cursors(records, steps)
    prefill = _prefill(records, steps, prompt_tokens)
    unique_rows, totals = _audit_rows(records, guard)
    start = 0
    produced = 0
    visits = []
    for step, label in enumerate(steps):
        end, n, accepted = label["end"], label["drafts"], label["accepted"]
        if prefill is not None and step <= prefill:
            if step == prefill:
                totals["leading_rows"] = end
                totals["leading_labels"] = prefill
                start = end
                produced = 1
            continue
        layers = records[start:end]
        exclusive = unique_rows[start:end]
        start = end
        if not len(layers) and step == 0 and not n and accepted == 0:
            produced += 1
            continue
        if len(layers) != LAYERS or list(layers[:, 0]) != list(range(LAYERS)):
            raise ValueError(f"step {step}: expected layers 0..42, got {len(layers)}, cursor={end}")
        if n == DRAFTS and any(len(group) != DRAFTS + 1 for group in exclusive):
            raise ValueError(f"step {step}: incomplete verification rows")
        if produced >= TOKENS:
            totals["lookahead"] += 1
            continue
        if type(accepted) is not int or not 0 <= accepted <= n:
            raise ValueError(f"step {step}: missing acceptance evidence")
        if n == DRAFTS and produced + n + 1 <= TOKENS:
            gaps = label["gaps"]
            if gaps is not None and (len(gaps) != DRAFTS or any(not math.isfinite(g) or g < 0 for g in gaps)):
                raise ValueError(f"step {step}: invalid MTP logit gap")
            visits.append(Verification(accepted, None if gaps is None else tuple(gaps), tuple(exclusive)))
        else:
            totals["other"] += 1
        produced += accepted + 1
    if produced < TOKENS or not visits:
        raise ValueError(
            f"unfinished request: observed={start}/{len(records)} output={produced} eligible={len(visits)}"
        )
    # After the output limit the service can issue one more async graph.
    # Never borrow those records to finish a preceding verifier step.
    trailing = len(records) - start
    if trailing and (prefill is None or trailing > LAYERS or list(records[start:, 0]) != list(range(trailing))):
        raise ValueError(f"unverified trailing records after cursor {start}: {trailing}")
    totals["trailing_rows"] = trailing
    return visits, totals


def analyze(directory):
    timing = json.loads((directory / "timing_result.json").read_text(encoding="utf-8"))
    guard = json.loads((directory / "guard_audit.json").read_text(encoding="utf-8"))
    validate(guard)
    checks = timing["stream_samples"]
    if (
        timing["parallel_trial"] != MARGIN_TRIAL
        or timing["output_match"] is not True
        or len(checks) != timing["requests"]
        or len(checks) != 2
        or not checks[0]["digest"]
        or checks[0]["digest"] != checks[1]["digest"]
        or checks[0]["usage"] != checks[1]["usage"]
        or checks[0]["usage"]["completion_tokens"] != TOKENS
    ):
        raise ValueError("missing matching fixed Guard output checks")
    tpot = statistics.mean(r["decode_us"] / (TOKENS - 1) for r in checks)
    if not math.isfinite(tpot) or tpot <= 0:
        raise ValueError("invalid Decode duration")
    raw = np.fromfile(directory / "demand_rows.bin", dtype=np.uint64).reshape(-1, WORDS)
    enabled, count, error = map(int, raw[0, :3])
    if enabled or error or not 0 < count < len(raw):
        raise ValueError(f"invalid demand audit: active={enabled} rows={count} fault={error}")
    steps = [json.loads(line) for line in (directory / "route_steps.jsonl").read_text(encoding="utf-8").splitlines()]
    records = raw[1 : count + 1]
    try:
        visits, totals = decode_steps(records, steps, guard, prompt_tokens=checks[0]["usage"].get("prompt_tokens"))
    except ValueError as exc:
        raise ValueError(f"{exc}\nMTP_BOUNDARIES {_inventory(records, steps)}") from exc
    hist = Counter(v.accepted for v in visits)
    usable = sum(v.gaps is not None for v in visits)
    out = [
        f"MTP_BOUNDARIES {_inventory(records, steps)}",
        f"首个预填充边界前排除 {totals['leading_rows']} 层、{totals['leading_labels']} 条标签，"
        f"达到输出上限后另排除 {totals['trailing_rows']} 层无标签记录。边界记录只参与 Guard 总量核对。",
        f"MTP_ROWS 路由与 Guard 交叉核对通过，按需记录 {count}，完整双草稿步 {len(visits)}，"
        f"接受 0/1/2 枚 {hist[0]}/{hist[1]}/{hist[2]}，草稿分差可用 {usable}。"
        f"排除非双草稿或截尾 {totals['other']}，超出预算 {totals['lookahead']}。",
        f"两次输出校验 TPOT 均值 {tpot / 1000:.3f} ms，仅用于识别运行环境。",
        "只计实际按需搬运且仅一行使用的专家，排除驻留、在途预取和多行共享。"
        "下表按两枚草稿的实际接受数汇总，独占次数不等于可省时间。",
        "接受数 | 步数 | 输入行独占 | 草稿一独占 | 草稿二独占",
    ]
    for accepted in range(DRAFTS + 1):
        rows = [row for v in visits if v.accepted == accepted for row in v.exclusive]
        sums = [sum(row[i] for row in rows) for i in range(DRAFTS + 1)]
        out.append(" | ".join(map(str, (accepted, hist[accepted], *sums))))
    out.append("完整步序号 接受数 两枚草稿的前两名logit分差 每层独占数（分行列出，每位为一层，0..42）")
    for index, v in enumerate(visits):
        label = "-" if v.gaps is None else ",".join(f"{g:.6g}" for g in v.gaps)
        columns = ["".join(map(str, column)) for column in zip(*v.exclusive, strict=True)]
        out.append(f"{index} {v.accepted} {label} " + " ".join(columns))
    return "\n".join(out)
