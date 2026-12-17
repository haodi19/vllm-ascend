# SPDX-License-Identifier: Apache-2.0
"""Compare real token128 native Decode profiles. Offline unless --retest is given."""

import argparse
import json
import socket
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean, pstdev

from analyze_native_pair_process import EXTRA_PREFETCH_LAYERS, FENCE_GROUPS, LAYER_FENCES, LAYER_TRIALS, work_key
from analyze_native_parallel_gain import by_visit, early_submission, expert_metrics, load_case, read, timeline
from analyze_native_prediction_gain import MIB, effect
from diagnose_native_synchronize import Activity
from measure_native_h2d_overlap import EXPERT_BYTES, PARTS, ROOT, read_model_rows
from native_group_recovery import read_status
from run_native_moe_compare import wait_port_free
from run_native_serial_baseline import next_output

TOKENS = 128
REQUESTS = 20
PREDICTION_ROWS = 3
MODES = {
    "prefetch2_layered": "serial_layered",
    "parallel2_layered": "layered",
    **{f"parallel2_{mode}": mode for mode in LAYER_FENCES},
    "prefetch2": "serial",
    "parallel2_fast": "fast",
    "parallel2_fast_event": "fast_event",
    "prefetch2_multi": "serial_multi",
    "parallel2_multi": "multi",
    "parallel2_event": "event",
    "prefetch3_multi": "serial_multi",
    "parallel3_multi": "multi",
    "parallel3_staged": "staged",
    "parallel3_event": "event",
}
FAMILIES = (
    ("prefetch2", "parallel2_fast", "parallel2_fast_event"),
    ("prefetch2_multi", "parallel2_multi", "parallel2_event"),
    ("prefetch3_multi", "parallel3_multi", "parallel3_staged", "parallel3_event"),
)
LAYER_GROUPS = ("prefetch2_multi", "parallel2_multi", "prefetch2_layered", "parallel2_layered")
# Same policy, then same execution mode. Avoid changing both factors at once.
LAYER_COMPARISONS = ((0, 1), (2, 3), (0, 2), (1, 3))
NUMA = 1
NPU = 3
CPUS = "63,62"
DEFAULT_PORT = 8156
DEFAULT_TIMING_PORT = 18156
METRICS = ("submit", "p", "d", "shared", "union", "switch", "gaps", "outside", "span")
HEADER = (
    "串并行比较使用同层同访问序号、相同按需专家集合与行数，再要求两阶段的实际加载 ID、字节及命中数均相同。",
    "整笔设备拷贝按提交顺序和同步范围唯一归属。Host 总过程含零加载。时间单位 μs/对。",
    "并集=预取占用+按需占用−交集。总过程=并集+两批间隔+其余设备间隙+余项。",
    "两批间隔只计预取末笔结束到按需首笔开始的正间隔。余项为 Host 总过程减首末拷贝跨度，含前后处理与时钟误差。",
    "整段拷贝跨度和分组配对使用不同范围。首末拷贝之间的间隙包括模型计算，不能当成纯等待。",
    "Δ 均为后组减前组，各分组贡献=分组差值×该组对数占比。分组与结果有关，不能用来直接证明因果。",
    "按需提交起点以较早 Host 入口为零，单列、不可再相加。分组按直接并行侧有无交集，仅用于定位差值。",
)


def device_cost(pair, batches):
    """No clipping at Host timestamps. Preserve partially concurrent tasks at full duration."""
    lanes = []
    for role in ("prefetch", "demand"):
        rows = batches.get(pair[f"{role}_call"], [])
        count = len(pair[f"{role}_loaded"])
        if len(rows) != count * PARTS or pair[f"{role}_bytes"] != count * EXPERT_BYTES:
            raise ValueError(f"inconsistent {role} assignment at layer {pair['layer']}")
        lanes.append([(a, b) for a, b, _ in rows])
    p, d = lanes
    active = Activity(d)
    shared = sum(active.duration(a, b) for a, b in p)
    dp, dd = (sum(b - a for a, b in spans) for spans in lanes)
    union = dp + dd - shared
    copies = p + d
    window = max(b for _, b in copies) - min(a for a, _ in copies) if copies else 0
    switch = max(0, d[0][0] - p[-1][1]) if p and d else 0
    gaps = window - union - switch
    if gaps < 0 or not 0 <= shared <= min(dp, dd):
        raise ValueError("invalid device interval partition")
    return dict(
        submit=timeline(pair)["submission"],
        p=float(dp),
        d=float(dd),
        shared=float(shared),
        union=float(union),
        switch=float(switch),
        gaps=float(gaps),
        outside=pair["span_us"] - float(window),
        span=pair["span_us"],
    )


def all_transfers(batches):
    """Whole-device span of assigned Decode copies, including unpaired head/tail batches."""
    intervals = [(a, b) for rows in batches.values() for a, b, _ in rows]
    if not intervals:
        raise ValueError("no Decode copies")
    merged = Activity(intervals).spans
    window = merged[-1][1] - merged[0][0]
    union = sum(b - a for a, b in merged)
    shared = sum(b - a for a, b in intervals) - union
    return (
        f"含未配对调用的 Decode 拷贝 {len(intervals)} 笔，首笔开始至末笔结束 {window / 1000:.3f} ms，"
        f"交集 {shared / 1000:.3f} ms，并集 {union / 1000:.3f} ms，跨度内未搬运时间 {(window - union) / 1000:.3f} ms。"
    )


def fence_report(pairs, batches, mode):
    """Check both device lanes against the event position in the four-part Decode layout."""
    selected = [p for p in pairs if p["layer"] in EXTRA_PREFETCH_LAYERS]
    active = [p for p in selected if p["prefetch_loaded"] and p["demand_loaded"]]
    if not active:
        raise ValueError("no active two-sided transfers in selected layers")
    weight_parts = 2
    weight_overlap, tail_overlap = [], []
    fence = LAYER_FENCES.get(mode, "off")
    for pair in active:
        prefetch = batches[pair["prefetch_call"]]
        demand = batches[pair["demand_call"]]
        last_weight = prefetch[-PARTS + weight_parts - 1][1]
        boundary = prefetch[-1][1] if fence == "full" else last_weight
        if fence != "off" and demand[0][0] < boundary:
            raise ValueError(f"demand MEMCPY started before {fence} event at layer {pair['layer']}")
        demand_weights = Activity([(a, b) for i, (a, b, _) in enumerate(demand) if i % PARTS < weight_parts])
        weight_overlap.append(
            float(
                sum(demand_weights.duration(a, b) for i, (a, b, _) in enumerate(prefetch) if i % PARTS < weight_parts)
            )
        )
        tail_overlap.append(float(sum(demand_weights.duration(a, b) for a, b, _ in prefetch[-PARTS + weight_parts :])))
    return (
        f"选中层策略={fence}，双方均加载 {len(active)}/{len(selected)} 对，按双方均加载取均值（含零交集）。"
        f"两侧大权重交集 {fmean(weight_overlap):.3f} μs，末专家 scale 与按需权重交集 {fmean(tail_overlap):.3f} μs。"
    )


def measure(folder):
    name = folder.name
    mode = MODES[name]
    serial = mode in ("serial", "serial_multi", "serial_layered")
    extra = EXTRA_PREFETCH_LAYERS if mode in LAYER_TRIALS else ()
    ordered = mode in ("event", "fast_event")
    cap = 3 if name in FAMILIES[2] else 2
    rows = 1 if name in FAMILIES[0] else PREDICTION_ROWS
    saved = read(folder / "native/timing_result.json")
    npu = saved["physical_npu"]
    if type(npu) is not int or npu < 0:
        raise ValueError(f"{name} invalid physical_npu")
    samples = saved["stream_samples"]
    if (
        len(samples) != REQUESTS
        or saved["output_match"] is not True
        or any(not 0 < s["decode_us"] < float("inf") for s in samples)
    ):
        raise ValueError("incomplete timing")
    command = read(folder / "native/command.json")
    offload = json.loads(command[command.index("--additional-config") + 1])["expert_offload_config"]
    if (
        offload["host_update_backend"] != "native"
        or tuple(offload.get("native_prefetch_extra_layers") or ()) != extra
        or offload["expert_prefetch_num"] != cap
        or offload.get("expert_prefetch_tokens", 1) != rows
        or offload["native_parallel_demand"] != (not serial)
        or offload["native_parallel_completed_fastpath"] != (not serial)
        or offload.get("native_parallel_layer_fence", "off") != LAYER_FENCES.get(mode, "off")
        or offload.get("native_parallel_device_ordered", False) != ordered
        or offload.get("native_parallel_stage_copy", False) != (mode == "staged")
    ):
        raise ValueError(f"{name} configuration mismatch")
    # A resumed service may select a fresh port. Keep the control mode and MSTX flag comparable.
    port = offload.get("callback_timing_port", 0)
    if type(port) is not int or (port and not 1024 <= port <= 65535):
        raise ValueError(f"{name} invalid callback_timing_port")
    if offload.get("native_parallel_reuse_plan"):
        raise ValueError("plan reuse in direct control")
    case = load_case(folder, folder, TOKENS, mode, cache_only=False)
    pairs = case["pairs"]
    if any(
        not p.get("demand_rows")
        or p["prefetch_rows"] != min(p["demand_rows"], rows)
        or len(p["prefetch_loaded"]) > cap + int(p["layer"] in extra)
        for p in pairs
    ):
        raise ValueError("unexpected prediction shape or count")
    batches = {}
    _, audit = read_model_rows(folder, serial=serial, by_call=batches)
    for pair in pairs:
        pair["cost"] = device_cost(pair, batches)
        if (ordered or serial) and pair["cost"]["shared"] > 0:
            raise ValueError("overlap on an ordered transfer")
    timing = [s["decode_us"] / 1000 for s in samples]
    denom = sum(p["cost"]["union"] for p in pairs)
    if not denom:
        raise ValueError("no copies in pairs")
    row = expert_metrics(pairs)
    count = len(pairs)
    early = [early_submission(p) for p in pairs]
    if None in early:
        raise ValueError("incomplete Host stages")
    mean = fmean(timing)
    avg = {k: fmean(p["cost"][k] for p in pairs) for k in METRICS}
    lines = [
        f"{name} 正式 Decode {mean:.3f} ms，标准差 {pstdev(timing):.3f}，TPOT {mean / (TOKENS - 1):.3f} ms/token，"
        f"配对 {count}，排除 {case['excluded']}，命中 {row['hit_pct']:.3f}%，H2D {row['mib']:.3f} MiB/对。",
        f"按需请求 {fmean(len(p['requested']) for p in pairs):.3f}，旧命中 {row['old']:.3f}，"
        f"预取提供 {row['supplied']:.3f}，预取加载 {row['loaded']:.3f}，按需加载 {row['demand']:.3f}。",
        f"Host 重叠 {sum(p['overlap_us'] > 0 for p in pairs) / count:.2%}，按需提前提交 {sum(early) / count:.2%}，"
        f"设备有交集的对数占比 {sum(p['cost']['shared'] > 0 for p in pairs) / count:.2%}，"
        f"交集/并集时间 {sum(p['cost']['shared'] for p in pairs) / denom:.2%}。",
        f"预取 {avg['p']:.3f}，按需 {avg['d']:.3f}，交集 {avg['shared']:.3f}，并集 {avg['union']:.3f}，"
        f"两批间隔 {avg['switch']:.3f}，其余设备间隙 {avg['gaps']:.3f}，余项 {avg['outside']:.3f}，"
        f"总过程 {avg['span']:.3f}。",
        f"{name} NPU={npu} callback_timing_port={port}（比较控制服务是否开启，允许端口号不同）。",
        all_transfers(batches),
        *audit,
    ]
    if name in FENCE_GROUPS and (
        mode in LAYER_FENCES or any(p["layer"] in extra and p["prefetch_loaded"] and p["demand_loaded"] for p in pairs)
    ):
        lines.append(fence_report(pairs, batches, mode))
    if extra:
        active = [p["layer"] for p in pairs if len(p["prefetch_loaded"]) > cap]
        counts = {i: active.count(i) for i in extra}
        lines.append(f"实际加载第 3 个专家的次数（目标层从 0 编号） {counts}")
        if not active:
            lines.append("本次配对中未触发额外加载，无法验证增加预取量的收益。")
    # Keep system settings and request signatures for cross-service checks.
    reserved = {
        "native_parallel_demand",
        "native_parallel_completed_fastpath",
        "native_parallel_device_ordered",
        "native_parallel_layer_fence",
        "native_parallel_stage_copy",
        "native_prefetch_extra_layers",
        "callback_timing_port",
        "host_sync_library",
        "host_sync_demand_cpu",
    }
    return dict(
        name=name,
        mean=mean,
        visits=by_visit(pairs),
        output=case["output"],
        lines=lines,
        # A resumed group can use any free card. Keep its ID for reporting only.
        physical_npu=npu,
        settings={
            "expert_host_allocator": saved["expert_host_allocator"],
            "callback_timing_enabled": bool(port),
            "model": command[command.index("serve") + 1],
            "speculative_config": command[command.index("--speculative-config") + 1],
            **{f"offload.{k}": v for k, v in offload.items() if k not in reserved},
        },
    )


def load_identity(pair):
    return (work_key(pair), tuple(sorted(pair["prefetch_loaded"])), tuple(sorted(pair["demand_loaded"])))


def npu_note(*groups):
    """Mark only the comparisons affected by device changes, in report order."""
    cards = [tuple(case["physical_npu"] for case in group) for group in groups]
    if len({card for row in cards for card in row}) == 1:
        return ""
    label = "跨卡" if any(len(set(row)) > 1 for row in cards) else "轮间换卡"
    details = " / ".join("→".join(map(str, row)) for row in cards)
    return f"【{label} NPU {details}】"


def check_compatible(a, b, context="comparison"):
    """Report changed keys without logging request content or secrets."""
    left, right = a["settings"], b["settings"]
    changed = sorted(k for k in left.keys() | right.keys() if k not in left or k not in right or left[k] != right[k])
    if a["output"] != b["output"]:
        changed.append("output digest or usage")
    if changed:
        raise ValueError(f"{context} mismatch {a['name']} vs {b['name']}: {', '.join(changed)}")


def compare(a, b):
    check_compatible(a, b)
    x, y = a["visits"], b["visits"]
    visits = x.keys() & y.keys()
    same = [k for k in visits if load_identity(x[k]) == load_identity(y[k])]
    common = [(x[k]["cost"], y[k]["cost"]) for k in same]
    if not common:
        raise ValueError("no exact matches")
    direct = {"parallel2_layered", "parallel2_fast", "parallel2_multi", "parallel3_multi"}
    label = f"{a['name']} → {b['name']}{npu_note((a, b))}"
    change = 100 * (b["mean"] / a["mean"] - 1)
    lines = [
        f"{label} 正式 Decode 变化 {change:+.3f}%，同需求 {len(visits)}，"
        f"同加载 {len(common)}/{len(x)},{len(common)}/{len(y)}。",
        "样本 | 对数 | Δ提交起点 | Δ预取 | Δ按需 | Δ交集 | Δ并集 | Δ两批间隔 | "
        "Δ其余设备间隙 | Δ余项 | Δ总过程 | 对并集变化贡献 | 对总变化贡献",
    ]
    sections = [("全部", common)]
    if a["name"] in direct or b["name"] in direct:
        side = 0 if a["name"] in direct else 1
        sections.extend(
            (label, [r for r in common if (r[side]["shared"] > 0) == flag])
            for label, flag in (("有交集", True), ("无交集", False))
        )
    if all(c["name"] in (*LAYER_GROUPS, *FENCE_GROUPS) for c in (a, b)):
        lines.insert(1, "分别按设备交集和目标层拆分同加载配对，两类拆分各自独立。")
        for title, selected in (("选中层", True), ("其余层", False)):
            part = [pair for key, pair in zip(same, common) if (key[0] in EXTRA_PREFETCH_LAYERS) == selected]
            if part:
                sections.append((title, part))
            else:
                lines.append(f"{title} | 0 | 无同加载访问")
    for title, part in sections:
        if not part:
            continue
        deltas = [fmean(new[k] - old[k] for old, new in part) for k in METRICS]
        weight = len(part) / len(common)
        weighted = [deltas[METRICS.index(k)] * weight for k in ("union", "span")]
        lines.append(" | ".join([title, str(len(part)), *(f"{v:+.3f}" for v in deltas + weighted)]))
    return lines


def compare_layers(a, b):
    """Condition on demand, never on the loads modified by the policy."""
    check_compatible(a, b)
    x, y = a["visits"], b["visits"]
    matched = [(x[k], y[k], None) for k in x if k in y]
    if not matched:
        raise ValueError("no same-demand layer visits")
    lines = [
        f"{a['name']} → {b['name']}{npu_note((a, b))} 正式 Decode 变化 {100 * (b['mean'] / a['mean'] - 1):+.3f}%，"
        f"同层同序同需求 {len(matched)}/{len(x)},{len(matched)}/{len(y)}，允许实际加载不同。",
        "新增预取按专家 ID 差集统计，使用指本次按需用到。驱逐后重载为当次按需重新加载的被驱逐专家数。",
        "层 | 对数 | 新增预取中使用/新增 | Δ按需加载总数 | Δ命中率(百分点) | 驱逐后重载前/后 | "
        "ΔMiB/对 | Δ并集 | Δ两批间隔 | Δ总过程 | 对总过程变化贡献",
    ]
    groups = [("全部", matched)]
    for title, selected in (("选中层", True), ("其余层", False)):
        groups.append((title, [r for r in matched if (r[0]["layer"] in EXTRA_PREFETCH_LAYERS) == selected]))
    groups.extend((str(i), [r for r in matched if r[0]["layer"] == i]) for i in EXTRA_PREFETCH_LAYERS)
    for title, rows in groups:
        if not rows:
            lines.append(f"{title} | 0 | 无匹配访问")
            continue
        if any(p.get("prefetch_evicted") is None for left, right, _ in rows for p in (left, right)):
            raise ValueError("missing eviction evidence")
        c = effect(rows)
        n = len(rows)
        hits = c["saved"] - c["extra"]
        hit_change = f"{100 * hits / c['requests']:+.3f}" if c["requests"] else "—"
        union, switch = (
            fmean(after["cost"][k] - before["cost"][k] for before, after, _ in rows) for k in ("union", "switch")
        )
        lines.append(
            f"{title} | {n} | {c['used']}/{c['added']} | {-hits:+d} | {hit_change} | "
            f"{c['reloaded_before']}/{c['reloaded_after']} | {c['bytes'] / MIB / n:+.3f} | "
            f"{union:+.3f} | {switch:+.3f} | {c['span'] / n:+.3f} | {c['span'] / len(matched):+.3f}"
        )
    return lines


def analyze(root, names, log):
    cases = []
    log(f"SOURCE={root}", f"各组原始统计与重统计见 {root / 'summary.txt'}")
    for name in names:
        print(f"READ {name}", flush=True)
        case = measure(root / "token128" / name)
        log(*case["lines"])
        cases.append(case)
    if tuple(names) == LAYER_GROUPS:
        for i, j in LAYER_COMPARISONS:
            fn = compare_layers if names[i].endswith("_layered") != names[j].endswith("_layered") else compare
            log(*fn(cases[i], cases[j]))
    else:
        for a, b in combinations(cases, 2):
            log(*compare(a, b))
    return cases


def balanced(rounds):
    names = tuple(c["name"] for c in rounds[0]) if rounds else ()
    if len(rounds) != 2 or names not in (FAMILIES[1], LAYER_GROUPS) or tuple(c["name"] for c in rounds[1]) != names:
        raise ValueError("need both complete multi-row rounds")
    first = rounds[0][0]
    for number, run in enumerate(rounds, 1):
        for case in run:
            check_compatible(first, case, f"round {number} signatures or settings")
    lines = ["正反两轮按服务等权，正数表示变慢。两轮只检查方向与顺序漂移，不能证明长期稳定性。"]
    for i, j in LAYER_COMPARISONS if names == LAYER_GROUPS else combinations(range(len(names)), 2):
        base = [run[i]["mean"] for run in rounds]
        new = [run[j]["mean"] for run in rounds]
        deltas = [v - u for u, v in zip(base, new)]
        direction = "两轮均缩短" if max(deltas) < 0 else "两轮均增加" if min(deltas) > 0 else "方向不一致或持平"
        lines.append(
            f"{rounds[0][i]['name']} → {rounds[0][j]['name']}  ΔDecode {deltas[0]:+.3f}/{deltas[1]:+.3f} ms，"
            f"合并 {100 * (fmean(new) / fmean(base) - 1):+.3f}%，{direction}"
            + npu_note(*[(run[i], run[j]) for run in rounds])
        )
    if names == LAYER_GROUPS:
        interaction = [(d["mean"] - c["mean"]) - (b["mean"] - a["mean"]) for a, b, c, d in rounds]
        lines.append(
            f"按层调整后并行相对串行的额外 ΔDecode {interaction[0]:+.3f}/{interaction[1]:+.3f} ms，"
            f"均值 {fmean(interaction):+.3f} ms。负值表示并行收益扩大。" + npu_note(*rounds)
        )
    return lines


def choose_ports():
    """Keep both sockets bound during selection so the two ports differ."""
    with socket.socket() as service, socket.socket() as timing:
        service.bind(("0.0.0.0", 0))
        timing.bind(("0.0.0.0", 0))
        return service.getsockname()[1], timing.getsockname()[1]


def retest(
    root,
    log,
    *,
    npu=None,
    numa=None,
    host_cpus=None,
    port=DEFAULT_PORT,
    timing_port=DEFAULT_TIMING_PORT,
    layer_sweep=False,
    fence_sweep=False,
):
    npu = NPU if npu is None else npu
    numa = NUMA if numa is None else numa
    host_cpus = CPUS if host_cpus is None else host_cpus
    names = FENCE_GROUPS if fence_sweep else (LAYER_GROUPS if layer_sweep else FAMILIES[1])
    directories = []
    orders = (names,) if fence_sweep else (names, names[::-1])
    for index, order in enumerate(orders, 1):
        directory = root / f"round_{index:02d}"
        command = [
            "numactl",
            f"--membind={numa}",
            sys.executable,
            "-u",
            "-B",
            str(ROOT / "script/run_native_overlap_suite.py"),
            "--npu",
            str(npu),
            "--host-cpus",
            host_cpus,
            "--port",
            str(port),
            "--timing-port",
            str(timing_port),
            "--expert-host-allocator",
            "acl_legacy",
            "--tokens",
            str(TOKENS),
            "--variant",
            *order,
            "--output-root",
            str(directory),
        ]
        path = root / f"round_{index:02d}.log"
        log(
            f"真实模型第 {index} 轮 NPU={npu} NUMA={numa} CPU={host_cpus} "
            f"port={port} timing_port={timing_port} 顺序={order} 日志={path}"
        )
        # Fail before launching a round on a busy port. The
        # service runner still checks again immediately before each launch.
        for option, selected in (("--port", port), ("--timing-port", timing_port)):
            try:
                wait_port_free(selected)
            except RuntimeError as exc:
                raise RuntimeError(f"{option}={selected} 不可用，可改用 --auto-ports。{exc}") from exc
        try:
            with path.open("x", encoding="utf-8") as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            for name in order:
                try:
                    status = read_status(directory / f"token{TOKENS}" / name)
                except (OSError, ValueError):
                    continue
                if isinstance(status, dict) and status.get("error"):
                    log(f"FAILED {name} {status['error']}")
            raise RuntimeError(f"第 {index} 轮退出码 {exc.returncode}，详见 {path}") from exc
        log(f"完成第 {index} 轮，原报告 {directory / 'summary.txt'}")
        directories.append(directory)
    rounds = [analyze(directory, names, log) for directory in directories]
    if len(rounds) == 2:
        log(*balanced(rounds))


def analyze_saved(source, log):
    found = False
    for family in FAMILIES:
        names = [name for name in family if (source / "token128" / name).is_dir()]
        if len(names) >= 2:
            found = True
            analyze(source, names, log)
    if not found:
        raise ValueError(f"no comparable real profiles in {source}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--source", type=Path, help="existing run containing token128/ or model/token128/")
    options.add_argument(
        "--retest", action="store_true", help="run real multi-row model groups in forward and reverse order"
    )
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument(
        "--fence-sweep",
        action="store_true",
        help="one round of direct, full and scale-tail ordering on selected layers",
    )
    sweep.add_argument(
        "--layer-sweep", action="store_true", help="compare fixed and layer-specific caps in serial and parallel"
    )
    hardware = parser.add_argument_group("Hardware for --retest")
    hardware.add_argument("--npu", type=int, help=f"Physical NPU ID (default: {NPU})")
    hardware.add_argument("--numa", type=int, help=f"Memory node for numactl --membind (default: {NUMA})")
    hardware.add_argument("--host-cpus", help=f"WORKER_CPU,DEMAND_CPU, auto or none (default: {CPUS})")
    ports = parser.add_argument_group("Ports for --retest")
    ports.add_argument("--port", type=int, help=f"Model service port (default: {DEFAULT_PORT})")
    ports.add_argument("--timing-port", type=int, help=f"Profile control port (default: {DEFAULT_TIMING_PORT})")
    ports.add_argument("--auto-ports", action="store_true", help="Select two available ports for both rounds")
    args = parser.parse_args(argv)
    if args.fence_sweep and not (args.retest or args.source):
        parser.error("--fence-sweep requires --retest or --source")
    if args.layer_sweep and not (args.retest or args.source):
        parser.error("--layer-sweep requires --retest or --source")
    manual_ports = args.port is not None or args.timing_port is not None
    hardware_set = any(v is not None for v in (args.npu, args.numa, args.host_cpus))
    if not args.retest and (manual_ports or args.auto_ports or hardware_set):
        parser.error("hardware and port options require --retest")
    if args.auto_ports and manual_ports:
        parser.error("--auto-ports cannot be combined with --port or --timing-port")
    port = DEFAULT_PORT if args.port is None else args.port
    timing_port = DEFAULT_TIMING_PORT if args.timing_port is None else args.timing_port
    if port == timing_port or not all(1 <= value <= 65535 for value in (port, timing_port)):
        parser.error("--port and --timing-port must be distinct and in 1..65535")
    if any(v is not None and v < 0 for v in (args.npu, args.numa)):
        parser.error("--npu and --numa must be non-negative")
    root = next_output(ROOT, "native_parallel_cost")
    summary = root / "summary.txt"

    def log(*lines):
        text = "\n".join(lines) + "\n"
        with summary.open("a", encoding="utf-8") as f:
            f.write(text)
        print(text, end="", flush=True)

    log(f"SUMMARY_FILE={summary}", *HEADER)
    try:
        if args.retest:
            if args.auto_ports:
                port, timing_port = choose_ports()
            retest(
                root,
                log,
                npu=args.npu,
                numa=args.numa,
                host_cpus=args.host_cpus,
                port=port,
                timing_port=timing_port,
                layer_sweep=args.layer_sweep,
                fence_sweep=args.fence_sweep,
            )
        else:
            source = args.source or ROOT / "bench_results/native_h2d_retest_02"
            if (source / "model/token128").is_dir():
                source = source / "model"
            if args.fence_sweep:
                directory = source / "round_01" if (source / "round_01").is_dir() else source
                analyze(directory, FENCE_GROUPS, log)
            elif args.layer_sweep and (source / "round_01").is_dir():
                rounds = [analyze(source / f"round_{i:02d}", LAYER_GROUPS, log) for i in (1, 2)]
                log(*balanced(rounds))
            elif args.layer_sweep:
                analyze(source, LAYER_GROUPS, log)
            else:
                analyze_saved(source, log)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        ArithmeticError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        log(f"INCOMPLETE {exc}", f"SUMMARY_FILE={summary}")
        return 1
    log(f"SUMMARY_FILE={summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
