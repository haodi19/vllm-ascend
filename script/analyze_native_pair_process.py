# SPDX-License-Identifier: Apache-2.0
"""Pair Host spans with expert evidence, without Torch/NPU or new captures."""

import argparse
import collections
import json
import statistics
from decimal import Decimal
from pathlib import Path

from analyze_callback_gaps import MAX_INTERVALS, events, fields

SCHEMA = 1
FILENAME = "pair_process.json"
MARKER = "\nNATIVE_PAIR_PROCESS\n"
VARIANTS = ("baseline", "prefetch2", "parallel1", "parallel2", "query1", "query2", "parallel_query1", "parallel_query2")
STAGES = ("host_callback", "expert_load_evidence", "synchronize", "parallel_execution")


def analyze(items):
    records = {}
    for event in items:
        name = str(event.get("name", ""))
        stage = name.split("|", 1)[0].removeprefix("moe_offload/")
        if not name.startswith("moe_offload/") or event.get("ph") != "X" or stage not in STAGES:
            continue
        meta = fields(event)
        if meta.get("kind") not in ("prefetch", "reactive"):
            continue
        key = str(event["pid"]), int(meta["call"])
        record = records.setdefault(key, {})
        if stage in record:
            raise ValueError(f"duplicate call/stage: {key}/{stage}")
        start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
        if not start.is_finite() or not duration.is_finite() or duration < 0:
            raise ValueError("invalid Host timestamp")
        record[stage] = dict(start=start, end=start + duration, meta=meta)
        if len(records) > MAX_INTERVALS:
            raise ValueError("too many Host calls")
    groups = collections.defaultdict(list)
    for key, row in records.items():
        if "host_callback" in row:
            meta = row["host_callback"]["meta"]
            groups[key[0], int(meta["layer"])].append((key, row))
    pairs, excluded = [], collections.Counter()
    for (pid, layer), visits in groups.items():
        by_kind = {
            kind: sorted(
                [(key, row) for key, row in visits if row["host_callback"]["meta"]["kind"] == kind],
                key=lambda item: item[1]["host_callback"]["start"],
            )
            for kind in ("prefetch", "reactive")
        }
        prefetch, demand = by_kind["prefetch"], by_kind["reactive"]
        if len(prefetch) != len(demand):
            if prefetch:
                excluded["unpaired_prefetch"] += len(prefetch)
            if demand:
                excluded["unpaired_demand"] += len(demand)
            continue
        previous_end = None
        for (pf_key, pf), (key, row) in zip(prefetch, demand):
            p, host = pf["host_callback"], row["host_callback"]
            first = min(p["start"], host["start"])
            last = max(p["end"], host["end"])
            if previous_end is not None and first < previous_end:
                raise ValueError(f"ambiguous overlapping layer visits: {pid}/{layer}")
            previous_end = last
            if not all("expert_load_evidence" in r and "synchronize" in r for r in (pf, row)):
                excluded["missing_evidence_or_sync"] += 1
                continue
            p, d = pf["host_callback"], host
            pe, de = pf["expert_load_evidence"]["meta"], row["expert_load_evidence"]["meta"]
            if any(e["layer"] != h["meta"]["layer"] or e["kind"] != h["meta"]["kind"] for e, h in ((pe, p), (de, d))):
                raise ValueError("expert evidence metadata differs from Host call")
            ids = lambda value: {int(x) for x in value.split(",") if x}
            need, pl, dl = ids(de["requested"]), ids(pe["loaded"]), ids(de["loaded"])
            useful = need & pl
            if not dl <= need or useful & dl:
                raise ValueError("inconsistent paired expert loads")
            inflight = int(row.get("parallel_execution", {}).get("meta", {}).get("reused_inflight", 0))
            if not 0 <= inflight <= len(useful):
                raise ValueError("invalid in-flight reuse count")
            pairs.append(
                dict(
                    layer=layer,
                    pid=pid,
                    prefetch_call=pf_key[1],
                    demand_call=key[1],
                    requested=sorted(need),
                    prefetch_loaded=sorted(pl),
                    demand_loaded=sorted(dl),
                    old_hits=len(need - useful - dl),
                    supplied=len(useful),
                    inflight_reused=inflight,
                    prefetch_bytes=int(pe["bytes"]),
                    demand_bytes=int(de["bytes"]),
                    span_us=float(max(p["end"], d["end"]) - min(p["start"], d["start"])),
                    signed_gap_us=float(d["start"] - p["end"]),
                    overlap_us=float(max(Decimal(0), min(p["end"], d["end"]) - max(p["start"], d["start"]))),
                    prefetch_host_us=float(p["end"] - p["start"]),
                    demand_host_us=float(d["end"] - d["start"]),
                    prefetch_sync_us=float(pf["synchronize"]["end"] - pf["synchronize"]["start"]),
                    demand_sync_us=float(row["synchronize"]["end"] - row["synchronize"]["start"]),
                )
            )
    if not pairs:
        raise ValueError("no complete pairs with expert evidence")
    pairs.sort(key=lambda p: (p["pid"], p["prefetch_call"]))
    return dict(pairs=pairs, excluded=dict(excluded))


def analyze_group(folder):
    traces = list((folder / "profile").rglob("trace_view.json"))
    if len(traces) != 1:
        raise ValueError(f"expected one trace, found {len(traces)}")
    trace = traces[0]
    stamp = dict(path=str(trace.resolve()), size=trace.stat().st_size, mtime_ns=trace.stat().st_mtime_ns)
    output = folder / "native" / FILENAME
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("schema") == SCHEMA and previous.get("source") == stamp:
            return previous
    data = dict(schema=SCHEMA, source=stamp, **analyze(events(trace, parse_float=Decimal)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def work_key(pair):
    # Compare the same layer and load/hit counts, not arbitrary mean hit rates.
    return (
        pair["layer"],
        len(pair["requested"]),
        pair["old_hits"],
        pair["supplied"],
        len(pair["prefetch_loaded"]),
        len(pair["demand_loaded"]),
        pair["prefetch_bytes"],
        pair["demand_bytes"],
    )


def matched(before, after):
    groups = []
    for pairs in (before, after):
        buckets = collections.defaultdict(list)
        for pair in pairs:
            buckets[work_key(pair)].append(pair["span_us"])
        groups.append(buckets)
    weight = total_a = total_b = 0
    for key in groups[0].keys() & groups[1].keys():
        a, b = groups[0][key], groups[1][key]
        w = min(len(a), len(b))
        weight += w
        total_a += w * statistics.mean(a)
        total_b += w * statistics.mean(b)
    return dict(weight=weight, before=total_a / weight if weight else None, after=total_b / weight if weight else None)


def render_suite(root, *, sources=None):
    sources = sources or {}
    lines = [
        MARKER,
        "同层总过程=较晚Host结束−较早Host开始（通常为预取开始）；同一Host时钟，含零加载，不做IQR。",
        "不是整层计算或设备可消费时延。同进程同层按访问序号配对，数量不同的层不强行配对。",
        "缓存分类：旧缓存直接满足 / 本次预取提供 / 按需自行加载；在途复用是本次预取提供的子集。",
    ]
    for tokens in (5, 128):
        data = {}
        for name in VARIANTS:
            folder = sources.get((tokens, name), root / f"token{tokens}" / name)
            if (tokens, name) in sources:
                lines.append(
                    f"PROFILE_REPLACEMENT token{tokens}/{name}: {folder.resolve()}; "
                    "仅使用补采profile进行逐对比较；正式计时和原始采集保持不变，属于不同次采集。"
                )
            saved = folder / "native" / FILENAME
            if saved.exists():
                data[name] = json.loads(saved.read_text(encoding="utf-8"))
            elif saved.parent.parent.exists():
                lines.append(f"PAIR_PROCESS_UNAVAILABLE token{tokens}/{name}: 尚无完整逐对分析")
        if not data:
            continue
        lines += [
            f"token{tokens}: 每次配对均值，单位μs；字节单位MiB。",
            "| 组 | 配对n | 总过程 | 重叠 | 请求专家 | 旧缓存命中 | 预取提供 | "
            "预取加载 | 按需加载 | H2D MiB | 预取同步 | 按需同步 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, result in data.items():
            ps = result["pairs"]
            mean = lambda fn, ps=ps: statistics.mean(fn(p) for p in ps)
            values = [mean(lambda p, k=k: p[k]) for k in ("span_us", "overlap_us")]
            values += [
                mean(lambda p: len(p["requested"])),
                mean(lambda p: p["old_hits"]),
                mean(lambda p: p["supplied"]),
                mean(lambda p: len(p["prefetch_loaded"])),
                mean(lambda p: len(p["demand_loaded"])),
                mean(lambda p: (p["prefetch_bytes"] + p["demand_bytes"]) / 2**20),
            ]
            values += [mean(lambda p, k=k: p[k]) for k in ("prefetch_sync_us", "demand_sync_us")]
            lines.append(f"| {name} | {len(ps)} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
            lines.append(
                f"PAIR_EXCLUDED {name}: {result['excluded']}; inflight_reused_total="
                f"{sum(p['inflight_reused'] for p in ps)}"
            )
        lines += [
            "同工作量分层比较：同层、相同需求数/旧命中数/预取提供数/两阶段加载数及字节数；",
            "共同分层按两组较小样本数加权。不是逐请求配对，未控制专家ID、完整缓存状态及服务器状态。",
            "| 对照 | 共同权重n | 覆盖率(前/后) | 总过程前μs | 总过程后μs | 变化 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for a, b in (
            ("baseline", "prefetch2"),
            ("baseline", "parallel1"),
            ("prefetch2", "parallel2"),
            ("baseline", "parallel2"),
            ("baseline", "query1"),
            ("parallel1", "parallel_query1"),
            ("query1", "parallel_query1"),
            ("prefetch2", "query2"),
            ("parallel2", "parallel_query2"),
            ("query2", "parallel_query2"),
        ):
            if a not in data or b not in data:
                continue
            pa, pb = data[a]["pairs"], data[b]["pairs"]
            row = matched(pa, pb)
            if row["weight"]:
                change = f"{100 * (row['after'] / row['before'] - 1):+.2f}%" if row["before"] else "—"
                lines.append(
                    f"| {a}→{b} | {row['weight']} | {row['weight'] / len(pa):.1%}/{row['weight'] / len(pb):.1%} | "
                    f"{row['before']:.3f} | {row['after']:.3f} | {change} |"
                )
            else:
                lines.append(f"| {a}→{b} | 0 | 0/0 | — | — | 无共同分层 |")
            routing = [[(p["layer"], p["requested"]) for p in pairs] for pairs in (pa, pb)]
            lines.append(f"SAME_DEMAND_SEQUENCE {a}/{b}: {routing[0] == routing[1]}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prefetch2-source", type=Path, help="Use a replacement token128/prefetch2 capture directory")
    args = parser.parse_args()
    sources = {}
    if args.prefetch2_source:
        source = args.prefetch2_source.resolve(strict=True)
        profiles = json.loads((source / "native/profile_report.json").read_text(encoding="utf-8"))
        samples = json.loads((source / "native/profile_samples.json").read_text(encoding="utf-8"))
        if (
            profiles.get("scan", {}).get("usable") is not True
            or len(samples) != 1
            or samples[0]["completion_tokens"] != 128
        ):
            parser.error("Replacement must have one accepted token128 profile")
        sources[128, "prefetch2"] = source
    print("只读已有profile；不加载模型/NPU；写逐对分析JSON及summary附表。", flush=True)
    failed = False
    for tokens in (5, 128):
        for name in VARIANTS:
            folder = sources.get((tokens, name), args.root / f"token{tokens}" / name)
            if not folder.exists():
                continue
            print(f"PAIR_PROCESS token{tokens}/{name} START", flush=True)
            try:
                analyze_group(folder)
            except (OSError, ValueError, KeyError) as exc:
                failed = True
                print(f"UNAVAILABLE token{tokens}/{name}: {exc}", flush=True)
    report = render_suite(args.root, sources=sources)
    path = args.root / "summary.txt"
    original = path.read_text(encoding="utf-8") if path.exists() else ""
    path.write_text(original.split(MARKER)[0] + report, encoding="utf-8")
    print(report, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
