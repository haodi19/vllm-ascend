# SPDX-License-Identifier: Apache-2.0
"""Read recent Guard timings and contrast comparable runs without loading a model."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_native_window import TIMING, service_log
from verify_native_guard_dynamic import DYNAMIC, FIXED, INVALID, ORDERS, load_group

RECENT = 4
HARDWARE_CHARS = 2048


def _read(path, name):
    root = path.parents[3]
    result = load_group(root, name)
    samples = json.loads(path.read_text(encoding="utf-8"))["stream_samples"]
    ttft = median(s["ttft_us"] for s in samples) / 1000
    chunks = sorted({s.get("content_chunks", 0) for s in samples})
    # load_group compares the parsed configs and removes group-specific paths.
    # Also check the remaining serve arguments (seed, parallelism, etc.).
    argv = json.loads(path.with_name("command.json").read_text(encoding="utf-8"))
    for option in ("--port", "--additional-config", "--compilation-config", "--speculative-config"):
        if option in argv:
            i = argv.index(option)
            del argv[i : i + 2]
    numa = None
    if root.name in dict(ORDERS):
        manifest = root.parent / "experiment.json"
        if manifest.is_file():
            numa = json.loads(manifest.read_text(encoding="utf-8"))["numa"]
    key = json.dumps((result.config, result.signature, argv, numa), sort_keys=True)
    return result, path, key, ttft, chunks, numa


def report(parent: Path, physical_npu: int):
    print("历史 Guard 仅作排查。按实测时间排序，快慢按 Decode 中位数选取。相同卡号不能证明同一物理设备。")
    shown = set()
    for label, name in (("fixed", FIXED), ("dynamic", DYNAMIC)):
        groups = []
        skipped = 0
        for prefix in ("*", *(f"*/{order}" for order, _ in ORDERS)):
            for path in parent.glob(f"{prefix}/token128/{name}/{TIMING}"):
                try:
                    groups.append(_read(path, name))
                except INVALID + (AttributeError, OverflowError):
                    skipped += 1
        groups.sort(key=lambda group: group[0].begin, reverse=True)
        matched = defaultdict(list)
        for group in groups:
            if group[0].config["npu"] == physical_npu:
                matched[group[2]].append(group)
        comparable = next((rows for rows in matched.values() if len(rows) > 1), [])
        print(f"HISTORY {label} 有效={len(groups)} 跳过={skipped} NPU={physical_npu} 最近可比组数={len(comparable)}")
        selected = {}
        if comparable:
            ordered = sorted(comparable, key=lambda group: group[0].middle)
            selected = {ordered[0][1]: "FAST", ordered[-1][1]: "SLOW"}
        for index, (result, path, _, ttft, chunks, numa) in enumerate(groups):
            if index >= RECENT and path not in selected:
                continue
            root = path.parents[3]
            try:
                log = service_log(path)
            except (OSError, ValueError):
                log = "log unavailable"
            print(
                label,
                selected.get(path, "RECENT"),
                root.relative_to(parent),
                f"NPU={result.config['npu']} CPU={result.config['cpus']} NUMA={numa if numa is not None else '?'}",
                f"allocator={result.config['allocator']} TTFT中位={ttft:.1f}ms Decode中位/均值="
                f"{result.middle:.1f}/{result.decode:.1f}ms TPOT={result.tpot:.3f}ms/token",
                f"tokens={result.signature[1]['completion_tokens']} chunks={chunks if chunks != [0] else '?'}",
                log,
            )
            if root.name in dict(ORDERS) and root not in shown:
                shown.add(root)
                hardware = root.parent / f"{root.name}_hardware.txt"
                try:
                    with hardware.open(encoding="utf-8", errors="replace") as stream:
                        print("启动前快照", hardware.relative_to(parent), stream.read(HARDWARE_CHARS).strip())
                except OSError:
                    print("缺少启动前快照", hardware.relative_to(parent))
