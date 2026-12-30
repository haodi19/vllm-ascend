# SPDX-License-Identifier: Apache-2.0
"""Read one calibrated token128 Tail2 capture. No model, NPU, or output files."""

import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import fmean, median

from analyze_native_hit_overlap import HitTimeline
from analyze_native_pair_process import DYNAMIC_GUARD_TRIAL, GUARD_TRIAL, MARGIN_TRIAL, NEXT_EVENT_TRIAL, TAIL2_TRIAL
from audit_moe_slot_reuse import CACHE_SLOTS, screen
from diagnose_native_long_bubbles import interval
from diagnose_native_synchronize import Activity
from measure_native_h2d_overlap import COMPONENT_BYTES, PARTS, read_model_rows

ROOT = Path(__file__).resolve().parents[1] / "bench_results"
TRIALS = (MARGIN_TRIAL, DYNAMIC_GUARD_TRIAL, GUARD_TRIAL, NEXT_EVENT_TRIAL, TAIL2_TRIAL)
LAYERS = 43
FANOUT = 6
MAX_ROWS = 3
TAIL = 2
RELEASE_COSTS = (0, 10, 20, 50)
STAGE = ("publish", "wait", "gmm", "gmm", "wait", "gmm", "gmm")
ERRORS = (OSError, KeyError, ValueError, ArithmeticError, TypeError, IndexError)


def ids(record, key):
    values = [int(x) for x in record[key].split(",") if x]
    if len(set(values)) != len(values) or any(x < 0 for x in values):
        raise ValueError(f"invalid {key} IDs")
    return frozenset(values)


def decode_visits(records, batches):
    """Expect L0 demand then 42 PF/demand pairs per step. Allow a final partial step."""
    if sorted(records) != list(range(1, len(records) + 1)) or set(batches) - records.keys():
        raise ValueError("incomplete Host call numbers or orphan copies")
    visits = []
    call = 1
    while call <= len(records):
        layer = len(visits) % LAYERS
        if (
            layer
            and call == len(records)
            and records[call]["kind"] == "prefetch"
            and int(records[call]["layer"]) == layer
        ):
            break
        group = {}
        for _ in range(2 if layer else 1):
            rec = records[call]
            if int(rec["layer"]) != layer or rec["kind"] in group or rec["kind"] not in ("prefetch", "reactive"):
                raise ValueError(f"unexpected layer or duplicate role at call {call}, expected layer {layer}")
            loaded = ids(rec, "loaded")
            rows = batches.get(call, ())
            if len(rows) != PARTS * len(loaded) or len(loaded) != len(ids(rec, "evicted")):
                raise ValueError(f"copy or eviction count mismatch at call {call}")
            for i, (_, _, size) in enumerate(rows):
                if size is not None and size != COMPONENT_BYTES[i % PARTS]:
                    raise ValueError(f"unexpected projection order at call {call}")
            group[rec["kind"]] = rec, rows
            call += 1
        if "reactive" not in group:
            raise ValueError("missing demand at the step boundary")
        d, dma = group["reactive"]
        p, pfa = group["prefetch"] if layer else ({"loaded": "", "evicted": ""}, ())
        need, dm, pf = ids(d, "requested"), ids(d, "loaded"), ids(p, "loaded")
        n = int(d["rows"])
        if not 1 <= n <= MAX_ROWS or len(need) > min(CACHE_SLOTS, n * FANOUT) or not dm <= need or dm & pf:
            raise ValueError(f"inconsistent demand at call {d['call']}")
        if layer and int(d["shifted"]) != max(0, len(dm) - TAIL):
            raise ValueError(f"not a Tail2 pair at call {d['call']}")
        visits.append(
            dict(
                layer=layer,
                need=need,
                dm=dm,
                pf=pf,
                pf_ev=ids(p, "evicted"),
                dm_ev=ids(d, "evicted"),
                rows=n,
                copies=dma,
                prefetch=pfa,
            )
        )
    if len(visits) <= LAYERS:
        raise ValueError("no complete step boundary")
    return visits


class Device:
    def __init__(self):
        self.timeline = HitTimeline(prefix=True)
        self.copies = []
        self.signals = []

    def observe(self, track, name, event):
        self.timeline.observe(track, name, event)
        lower = name.lower().replace("_", "")
        if "memcpy" in lower:
            self.copies.append(interval(event))
        elif any(tag in lower for tag in ("argmax", "reject", "gather", "where", "selectv2", "topk")):
            self.signals.append((*interval(event), name))

    def stages(self):
        result = []
        matched_tracks = 0
        for track in self.timeline.tasks.values():
            events = sorted(track)
            before = len(result)
            for i, (_, _, kind) in enumerate(events):
                if kind != "publish":
                    continue
                stage = events[i : i + len(STAGE)]
                if tuple(x[2] for x in stage) != STAGE:
                    continue
                if any(a >= b for a, b, _ in stage) or any(x[1] > y[0] for x, y in zip(stage, stage[1:])):
                    raise ValueError("bad device stage order")
                result.append(stage)
            matched_tracks += int(len(result) > before)
        if matched_tracks != 1:
            raise ValueError(f"expected one complete Tail2 compute stream, got {matched_tracks}")
        return sorted(result, key=lambda item: item[0][1])


def map_stages(visits, stages):
    """Use device containment, never ordinal alignment of compute and Host records."""
    starts = [s[0][1] for s in stages]
    if any(a[4][1] > b[0][1] for a, b in zip(stages, stages[1:])):
        raise ValueError("overlapping candidate handshakes")
    used = set()
    for visit in visits:
        dma = visit["copies"]
        if not visit["layer"] or not dma:
            continue
        index = bisect_right(starts, dma[0][0]) - 1
        if index < 0 or dma[-1][1] > stages[index][4][1]:
            continue
        if index in used:
            raise ValueError("two demands in one device handshake")
        used.add(index)
        _, ready, up, down, _, _, last = stages[index]
        if visit["prefetch"] and visit["prefetch"][-1][1] > up[0]:
            raise ValueError("prefetch not complete at first GMM")
        visit["finished"] = last[1]
        if len(visit["dm"]) <= TAIL:
            continue
        if dma[-TAIL * PARTS - 1][1] > ready[1]:
            raise ValueError("early snapshot read before prefix DMA completion")
        # NativeTransfers issues W13, W2, scale13, scale2 in these variants.
        # Both scales are overwritten after their respective weight, so the
        # earliest overwrite of each projection is the stricter condition.
        w13, w2 = dma[-PARTS][0], dma[-PARTS + 1][0]
        visit["whole_us"] = float(w13 - down[1])
        visit["slack_us"] = float(min(w13 - up[1], w2 - down[1]))


def retirement_report(visits):
    eligible = [v for v in visits if v["layer"] and len(v["dm"]) > TAIL]
    timed = [v for v in eligible if "slack_us" in v]
    print(f"TAIL2 首轮至少提前计算一名按需专家，设备唯一匹配 {len(timed)}/{len(eligible)}")
    if not timed:
        return
    print("整槽余量为末专家首搬减首轮 W2 结束。分开覆盖取 W13、W2 各自首次写入减上次计算结束的较小值。")
    print("设备余量中位数μs 整槽/分开", *(round(median(v[k] for v in timed), 2) for k in ("whole_us", "slack_us")))
    print("假设通知成本μs | 整槽可覆盖 | 分开可覆盖 | 仅分开可覆盖 | 整槽/分开新增等待μs每对")
    for delay in RELEASE_COSTS:
        whole, split = ([v[k] - delay for v in timed] for k in ("whole_us", "slack_us"))
        a, b = (sum(t >= 0 for t in col) for col in (whole, split))
        x, y = (fmean(max(0, -t) for t in col) for col in (whole, split))
        print(f"{delay} | {a} | {b} | {b - a} | {x:.2f}/{y:.2f}")
    print("假设原搬运、计算顺序和时长不变。缺少真实释放通知，不能据此直接覆盖权重。")


def draft_limits(window, start, stop, head, transfers):
    """Optimistic service under three candidate releases. No row IDs are inferred."""
    argmax = [(a, b) for a, b, name in window if "argmax" in name.lower().replace("_", "") and start <= a < b <= stop]
    if head["rows"] != MAX_ROWS or len(argmax) != 2 or argmax[0][1] > argmax[1][0]:
        return {}
    # Even if every known row contained six distinct misses, it could not
    # bring more than its service budget forward before the next release.
    spans = [sum(b - a for a, b, _ in head["copies"][i : i + PARTS]) for i in range(0, len(head["copies"]), PARTS)]
    spans.sort(reverse=True)
    free = [stop - t - transfers.duration(t, stop) for t in (start, argmax[0][1], argmax[1][1])]
    return dict(
        once=min(sum(spans), free[-1]),
        incremental=min(sum(spans), *(sum(spans[: i * FANOUT]) + t for i, t in enumerate(free))),
    )


def edge_rows(visits, device):
    """Step edges only. Bound the work movable into the gap, even allowing partial copies."""
    transfers = Activity(device.copies)
    signals = sorted(device.signals)
    starts = [s[0] for s in signals]
    result = []
    inventory = Counter()
    excluded = Counter()
    for i in range(LAYERS, len(visits), LAYERS):
        prev, head = visits[i - 1], visits[i]
        rows = head["copies"]
        endings = [group[-1][1] for group in (prev["copies"], prev["prefetch"]) if group]
        if not endings or not rows:
            excluded["empty_last_or_first"] += 1
            continue
        left, right = max(endings), rows[0][0]
        if right < left:
            raise ValueError("first layer started before prior last copy")
        busy = sum((b - a for a, b, _ in rows), Decimal(0))
        row = dict(gap=right - left, other=transfers.duration(left, right), busy=busy, n=len(head["dm"]))
        row["gross"] = min(row["gap"], busy)
        lower = prev.get("finished")
        if lower is not None:
            if not left <= lower <= right:
                raise ValueError("last GMM outside step edge")
            row["post_gmm"] = min(right - lower, busy)
            window = signals[bisect_left(starts, lower) : bisect_left(starts, right)]
            counts = Counter(name for _, b, name in window if b <= right)
            inventory.update(counts.keys())
            rejects = [
                b for _, b, name in window if "rejectiongreedysample" in name.lower().replace("_", "") and b <= right
            ]
            if len(rejects) == 1:
                # Upper estimate only. The final gather/where may run later.
                after = right - rejects[0]
                row["post_sample"] = min(after, busy)
                row["quiet"] = min(after - transfers.duration(rejects[0], right), busy)
                row.update(draft_limits(window, rejects[0], right, head, transfers))
                if "once" in row:
                    row["added"] = row["incremental"] - row["once"]
        result.append(row)
    return result, inventory, excluded


def step_report(visits, device):
    heads = [v for v in visits if v["layer"] == 0]
    print(f"STEP_EDGE 0层 {len(heads)} 次，按需 {sum(len(v['dm']) for v in heads)} 名，含首次及零搬运。")
    edges, names, excluded = edge_rows(visits, device)
    print(
        f"42→0 共 {len(heads) - 1} 个边界，可量 {len(edges)}，排除 {dict(excluded)}。"
        "锚点仅限同次设备时间。只考虑将第0层已观测搬运前移，允许部分搬运。"
    )
    print("范围 | n | 均值μs | 中位μs | 覆盖样本合计ms")
    for k, label in (
        ("gap", "末层搬完至0层首搬"),
        ("other", "其中其他可见 MEMCPY 并集"),
        ("busy", "第0层按需占用"),
        ("gross", "以末层搬完为起点"),
        ("post_gmm", "以末层第二轮 W2 结束为起点"),
        ("post_sample", "以唯一贪心拒绝采样候选结束为起点"),
        ("quiet", "再扣所有可见 MEMCPY"),
        ("once", "两笔 ArgMax 候选均完成后"),
        ("incremental", "按3行逐步释放的乐观当量"),
        ("added", "逐行比等齐多出的当量"),
    ):
        values = [row[k] for row in edges if k in row]
        if values:
            print(f"{label} | {len(values)} | {fmean(values):.2f} | {median(values):.2f} | {sum(values) / 1000:.3f}")
        else:
            print(f"{label} | 未识别")
    print("采样候选及其他算子出现的边界数", names.most_common(12))
    print(
        "从第四行起逐边界以第0层搬运占用封顶，各行不可相加。采样候选不等于输入或草稿 ID 已就绪。"
        "最后三行仅限3行且存在唯一拒绝采样后恰两笔不重叠 ArgMax 的窗口，排除其他可见拷贝。"
        "假设依次得到3行 ID，每行最多增加6个缺失专家，允许拆分，未扣提交和依赖开销。"
    )


def audit(folder):
    timing = json.loads((folder / "native/timing_result.json").read_text(encoding="utf-8"))
    if folder.name != "parallel2_" + timing["parallel_trial"] or timing["parallel_trial"] not in TRIALS:
        raise ValueError("wrong group or unsupported protocol")
    print("READ", folder, flush=True)
    device = Device()
    evidence, batches = {}, {}
    _, info = read_model_rows(folder, by_call=batches, observe_device=device.observe, evidence=evidence)
    visits = decode_visits(evidence, batches)
    map_stages(visits, device.stages())
    if not any("slack_us" in row for row in visits):
        raise ValueError("no unique Tail2 match with at least three demand loads")
    print(*info, sep="\n")
    print(f"HOST_VISITS {len(visits)}，每轮层序0..42，末轮允许截断。")
    step_report(visits, device)
    retirement_report(visits)
    print(*screen([v for v in visits if v["layer"]]), sep="\n")


def cases(root):
    if root.name.startswith("parallel2_"):
        yield root
        return
    for mode in TRIALS:
        name = "parallel2_" + mode
        for trial in sorted(root.glob(f"**/token128/{name}"), reverse=True):
            if (trial / "profile").is_dir() and (trial / "native/timing_result.json").is_file():
                yield trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    print("只读一份真实 token128 的对齐采集，优先固定 Guard+margin。无模型、不访问 NPU、不写文件。")
    for folder in cases(args.root):
        try:
            audit(folder)
        except ERRORS as exc:
            print("SKIP", folder, str(exc))
            continue
        print("SCREENED", folder, "仅用于筛选，非正式性能结果；旧版采集不能代表新版效果。")
        return 0
    print("NO_TRACE 未找到可用的 Tail2 对齐采集。可在旧服务器运行同一命令。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
