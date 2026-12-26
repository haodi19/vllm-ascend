# SPDX-License-Identifier: Apache-2.0
"""Diagnose a slow token128 window study from saved requests, with no profile or model."""

import argparse
import json
import math
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median, pstdev

TOKENS = 128
REQUESTS = 20
BASE = "parallel2_multi_combo_hits"
GUARD = "parallel2_multi_tail2_next_event_guard_combo_hits"
WINDOW = "parallel2_multi_window_next_event_guard_combo_hits"
TIMING = "native/timing_result.json"
LOG_TAIL_BYTES = 2 * 1024 * 1024
PCI_ADDRESS = re.compile(r"\b(?:[\da-f]{4}:)?[\da-f]{2}:[\da-f]{2}\.[0-7]\b", re.I)
METRICS = {
    "accept_len": re.compile(r"Mean acceptance length:\s*([\d.]+)", re.I),
    "generation_tok_s": re.compile(r"Avg generation throughput:\s*([\d.]+)", re.I),
}


def requests(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["stream_samples"]
    if len(rows) != REQUESTS or len(rows) != data["requests"] or data.get("output_match") is not True:
        raise ValueError("incomplete or inconsistent requests")
    if data.get("parallel_trial") != path.parents[1].name.removeprefix("parallel2_"):
        raise ValueError("unexpected trial")
    for row in rows:
        usage = row["usage"]
        if usage["completion_tokens"] != TOKENS or not row["digest"]:
            raise ValueError("wrong completion count or missing digest")
        if (row["digest"], usage) != (rows[0]["digest"], rows[0]["usage"]):
            raise ValueError("output or usage changed within group")
        decode = row["decode_us"]
        if not (
            0 < decode <= row["http_wall_us"]
            and 0 <= row["ttft_us"] <= row["http_wall_us"]
            and math.isclose(row["output_latency_us"] - row["ttft_us"], decode, abs_tol=0.001)
            and math.isclose(row["tpot_us"] * (TOKENS - 1), decode, abs_tol=0.001)
            and row["output_latency_us"] <= row["http_wall_us"]
        ):
            raise ValueError("invalid timing identity")
    return data


def settings(path, data):
    affinity = data.get("host_affinity") or {}
    config = {
        "npu": data.get("physical_npu"),
        "cpus": tuple((affinity.get(key) or {}).get("worker_cpu") for key in ("planner", "demand")),
        "idle": affinity.get("idle_mode"),
        "allocator": data.get("expert_host_allocator"),
        "instrumentation": data.get("instrumentation", {}).get("mode"),
    }
    command = path.with_name("command.json")
    if not command.is_file():
        return {**config, "argv": "missing"}
    argv = json.loads(command.read_text(encoding="utf-8"))
    for key in ("--additional-config", "--compilation-config", "--speculative-config"):
        if key in argv:
            config[key] = json.loads(argv[argv.index(key) + 1])
    config["eager"] = "--enforce-eager" in argv
    config["model"] = argv[4]
    return config


def service_log(path):
    log = path.with_name("inference.log")
    if not log.is_file():
        return "log unavailable"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - LOG_TAIL_BYTES))
        text = stream.read().decode(errors="replace")
    fields = []
    for label, pattern in METRICS.items():
        values = [float(v) for v in pattern.findall(text)]
        if values:
            fields.append(f"{label} median={median(values):.2f} n={len(values)}")
    return " ".join(fields) or "no metrics"


def report(path, data):
    rows = data["stream_samples"]
    durations = [row["decode_us"] / 1000 for row in rows]
    first = rows[0]
    start = datetime.fromtimestamp(first["request_start_epoch_us"] / 1e6, tz=timezone.utc)
    chunks = Counter(row["content_chunks"] for row in rows)
    stats = (min(durations), median(durations), fmean(durations), max(durations), pstdev(durations))
    ttft = fmean(row["ttft_us"] for row in rows) / 1000
    http = fmean(row["http_wall_us"] for row in rows) / 1000
    print(
        f"{path.parents[3].name}/{path.parents[1].name} {start:%m-%d %H:%M} UTC "
        f"Decode={'/'.join(f'{s:.1f}' for s in stats)} TTFT={ttft:.1f} HTTP={http:.1f} "
        f"chunks={dict(chunks)} prompt={first['usage'].get('prompt_tokens')} digest={first['digest'][:12]} "
        f"{service_log(path)}"
    )


def compare(previous, current):
    a, b = previous["stream_samples"], current["stream_samples"]
    same = all((x["digest"], x["usage"]) == (y["digest"], y["usage"]) for x, y in zip(a, b, strict=True))
    ratio = median(x["decode_us"] for x in b) / median(x["decode_us"] for x in a)
    return f"output_usage_match={same} median_ratio={ratio:.3f}x"


def snapshot(device, cpus):
    print(f"当前状态，无法追溯测试期间的负载或链路。NPU {device}")
    for cpu in sorted(cpus):
        nodes = [p.name for p in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node*")]
        print(f"CPU {cpu} NUMA={nodes or 'unknown'}")
    try:
        info = subprocess.run(
            ["npu-smi", "info", "-t", "board", "-i", str(device)],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=8,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"board unavailable {exc}")
        return
    addresses = set(PCI_ADDRESS.findall(info.lower()))
    if not addresses:
        print("PCI address unavailable")
    for address in sorted(addresses):
        bdf = address if address.count(":") == 2 else "0000:" + address
        path = (Path("/sys/bus/pci/devices") / bdf).resolve()
        for hop in (path, *path.parents):
            if not PCI_ADDRESS.fullmatch(hop.name):
                continue
            fields = {}
            for name in ("numa_node", "current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
                try:
                    fields[name] = (hop / name).read_text().strip()
                except OSError:
                    continue
            print(hop.name, fields or "sysfs unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="suite root, default newest window study")
    args = parser.parse_args()
    if args.root is None:
        paths = Path("bench_results").glob(f"*/token128/{WINDOW}/{TIMING}")
        newest = max(paths, key=lambda p: p.stat().st_mtime, default=None)
        if newest is None:
            parser.error("no window timing found under bench_results, specify the suite root")
        root = newest.parents[3]
    else:
        root = args.root
    print(f"READ_ONLY {root} 20次，单位 ms，Decode 最小/中位/平均/最大/标准差。chunks 是非空输出段数。")
    print("日志指标来自服务日志末段，可能含预热及空闲。历史比较只用于排查，配置差异只列键名。")
    groups = {}
    devices = {}
    for path in sorted((root / "token128").glob(f"parallel2_*_combo_hits/{TIMING}")):
        try:
            data = requests(path)
            config = settings(path, data)
            report(path, data)
            groups[path.parents[1].name] = (data, config, path.stat().st_mtime)
            if isinstance(config["npu"], int):
                devices.setdefault(config["npu"], set()).update(x for x in config["cpus"] if isinstance(x, int))
        except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
            print(f"INVALID {path} {exc}")
    if BASE not in groups:
        parser.error("no valid combo control in this suite")
    reference = groups[BASE][1]
    print("CONTROL", {k: v for k, v in reference.items() if not k.startswith("--") and k != "model"})
    for variant, (_, config, _) in groups.items():
        if variant != BASE:
            diff = [k for k in reference if k != "--additional-config" and reference[k] != config.get(k)]
            if diff:
                print("CONTROL_DIFF", variant, diff)
    for variant in (BASE, GUARD):
        if variant not in groups:
            continue
        current, config, modified = groups[variant]
        candidates = root.parent.glob(f"*/token128/{variant}/{TIMING}")
        older = [p for p in candidates if p.parents[3] != root and p.stat().st_mtime < modified]
        found = 0
        for path in sorted(older, key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                old = requests(path)
                previous = settings(path, old)
                report(path, old)
                changed = sorted(k for k in config.keys() | previous.keys() if config.get(k) != previous.get(k))
                print(
                    "HISTORY",
                    compare(old, current),
                    "config_diff",
                    changed,
                    "old_npu",
                    previous["npu"],
                    "old_cpus",
                    previous["cpus"],
                )
            except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
                print(f"SKIP {path} {exc}")
                continue
            found += 1
            if found == 2:
                break
        if not found:
            print("NO_HISTORY", variant)
    for device, cpus in devices.items():
        snapshot(device, cpus)


if __name__ == "__main__":
    main()
