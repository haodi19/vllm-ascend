# SPDX-License-Identifier: Apache-2.0
"""Read-only CPU scheduling evidence for the real-model completion diagnosis."""

import json
import re
import time
from pathlib import Path


def require_schedstats(proc=Path("/proc")):
    try:
        enabled = (proc / "sys/kernel/sched_schedstats").read_text().strip()
        counters = (proc / "thread-self/schedstat").read_text().split()
        valid = len(counters) == 3 and all(int(v) >= 0 for v in counters)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Scheduler counters unavailable; no model started: {exc}") from exc
    if enabled != "1" or not valid:
        raise RuntimeError(
            "Runqueue evidence is disabled/unavailable; no model started. "
            "On the HOST enable kernel.sched_schedstats=1 for this diagnosis, "
            "then rerun in the container. Restore the original setting afterwards."
        )


def _read(path, errors):
    try:
        return path.read_text().strip()
    except OSError as exc:
        errors[str(path)] = str(exc)
        return None


def _cpu_cgroups(proc, pids, errors):
    records = {}
    for pid in pids:
        entries = _read(proc / str(pid) / "cgroup", errors)
        mounts = _read(proc / str(pid) / "mountinfo", errors)
        if entries is None or mounts is None:
            continue
        for line in mounts.splitlines():
            parts = line.split()
            if "-" not in parts:
                continue
            sep = parts.index("-")
            fs = parts[sep + 1]
            if fs not in ("cgroup", "cgroup2"):
                continue
            if fs == "cgroup" and not {"cpu", "cpuset"}.intersection(parts[sep + 3].split(",")):
                continue

            def unescape(value):
                return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value)

            mount_root, mount_point = Path(unescape(parts[3])), Path(unescape(parts[4]))
            targets = {mount_point}
            for entry in entries.splitlines():
                _, controllers, relative = entry.split(":", 2)
                if fs == "cgroup" and not set(controllers.split(",")).intersection(parts[sep + 3].split(",")):
                    continue
                if fs == "cgroup2" and controllers:
                    continue
                try:
                    rel = Path(relative).relative_to(mount_root)
                except ValueError:
                    continue
                if ".." in rel.parts:
                    continue
                current = mount_point / rel
                while current != mount_point:
                    targets.add(current)
                    current = current.parent
            for target in targets:
                key = str(target)
                if key in records:
                    continue
                values = {}
                for name in (
                    "cpu.max",
                    "cpu.stat",
                    "cpu.pressure",
                    "cpu.weight",
                    "cpu.cfs_quota_us",
                    "cpu.cfs_period_us",
                    "cpu.shares",
                    "cpuset.cpus.effective",
                    "cpuset.cpus",
                    "cpuset.mems.effective",
                ):
                    if (target / name).is_file():
                        values[name] = _read(target / name, errors)
                if values:
                    records[key] = values
    return records


def snapshot(pgid, proc=Path("/proc")):
    """Service process group only. Sampling brackets requests, not individual APIs."""
    errors, processes, threads = {}, {}, {}
    for path in proc.glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) != pgid or fields[0] in ("Z", "X"):
                continue
        except (OSError, ValueError, IndexError):
            continue
        pid = path.parent.name
        processes[pid] = {"cgroup": _read(path.parent / "cgroup", errors)}
        for task in (path.parent / "task").glob("[0-9]*"):
            status = _read(task / "status", errors)
            stat = _read(task / "stat", errors)
            sched = _read(task / "schedstat", errors)
            if status is None or stat is None:
                continue
            info = {
                key: value.strip()
                for key, value in re.findall(
                    r"^(Name|NSpid|Cpus_allowed_list|Mems_allowed_list):\s*(.*)$", status, re.M
                )
            }
            info["pid"] = pid
            fields = stat.rsplit(")", 1)[1].split()
            info["start_ticks"] = int(fields[19])
            info["last_cpu"] = int(fields[36])
            if sched:
                parts = sched.split()
                if len(parts) == 3:
                    info["runtime_ns"], info["runqueue_ns"], info["slices"] = map(int, parts)
            threads[task.name] = info
    return dict(
        wall_time_ns=time.time_ns(),
        monotonic_ns=time.monotonic_ns(),
        schedstats=_read(proc / "sys/kernel/sched_schedstats", errors),
        loadavg=_read(proc / "loadavg", errors),
        cpu_pressure=_read(proc / "pressure/cpu", errors),
        processes=processes,
        threads=threads,
        cgroups=_cpu_cgroups(proc, processes, errors),
        errors=errors,
    )


def safe_snapshot(pgid):
    try:
        return snapshot(pgid)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _stat_numbers(text):
    return {key: int(value) for key, value in re.findall(r"^(\w+) (\d+)$", text or "", re.M)}


def render_resources(path, rows):
    if not path.is_file():
        return ["CPU_RESOURCES_UNAVAILABLE: older capture has no request-window CPU snapshot"]
    data = json.loads(path.read_text(encoding="utf-8"))
    before, after = data["before"], data["after"]
    lines = ["CPU_RESOURCES: request window only; cgroup counters include other tasks sharing that cgroup."]
    for stage, value in (("before", before), ("after", after)):
        lines.append(
            f"CPU_HOST {stage}: "
            + json.dumps(
                {k: value.get(k) for k in ("monotonic_ns", "schedstats", "loadavg", "cpu_pressure", "errors", "error")}
            )
        )
    roles = {}
    for row in rows:
        if row.get("tid") is not None:
            roles.setdefault(row["tid"], set()).add(row["kind"])
    for tid, kinds in sorted(roles.items()):
        lines.append(
            "WORKER_CPU "
            + json.dumps(
                dict(
                    tid=tid,
                    kinds=sorted(kinds),
                    before=before.get("threads", {}).get(tid),
                    after=after.get("threads", {}).get(tid),
                )
            )
        )
    for group in sorted(set(before.get("cgroups", {})) | set(after.get("cgroups", {}))):
        a, b = before.get("cgroups", {}).get(group, {}), after.get("cgroups", {}).get(group, {})
        x, y = _stat_numbers(a.get("cpu.stat")), _stat_numbers(b.get("cpu.stat"))
        delta = {k: y[k] - x[k] for k in x.keys() & y.keys() if y[k] >= x[k]}
        lines.append("CPU_CGROUP " + json.dumps(dict(path=group, before=a, after=b, cpu_stat_delta=delta)))
    runtimes = []
    for tid, last in after.get("threads", {}).items():
        first = before.get("threads", {}).get(tid)
        if first is None or first.get("start_ticks") != last.get("start_ticks"):
            continue
        if "runtime_ns" not in first or "runtime_ns" not in last:
            continue
        delta = last["runtime_ns"] - first["runtime_ns"]
        if delta >= 0:
            runtimes.append(
                dict(
                    tid=tid,
                    name=last.get("Name"),
                    cpu_ms=delta / 1e6,
                    allowed=last.get("Cpus_allowed_list"),
                    worker=tid in roles,
                )
            )
    lines.append("SERVICE_CPU_TOP " + json.dumps(sorted(runtimes, key=lambda r: r["cpu_ms"], reverse=True)[:8]))
    return lines
