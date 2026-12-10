# SPDX-License-Identifier: Apache-2.0
"""Temporary background token128 four-way retry; inherited NUMA policy, NPU 3."""

import argparse
import contextlib
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from analyze_native_pair_process import analyze_group
from moe_host_memory import drop_page_cache
from native_group_recovery import completed
from run_native_moe_compare import wait_port_free
from run_native_moe_memory_retry import (
    OWNER_FILE,
    PR_SET_CHILD_SUBREAPER,
    clean_owned_processes,
    report,
    verify_root,
)
from run_native_overlap_suite import append_completion_diagnosis, command, summarize
from run_native_serial_baseline import next_output

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("baseline", "prefetch2", "parallel1", "parallel2")
COMPLETION_VARIANTS = ("baseline", "query1", "parallel1", "parallel_query1")
IDLE_SECONDS = 180
RETRY_SECONDS = 30
TAIL_BYTES = 16384


def output_signature(output):
    data = json.loads((output / "native/timing_result.json").read_text(encoding="utf-8"))
    return [(s["digest"], json.dumps(s["usage"], sort_keys=True)) for s in data["stream_samples"]]


def clear_failed_group(args, variant):
    verify_root(args.output_root, args.owner)
    if variant not in (*VARIANTS, *COMPLETION_VARIANTS):
        raise ValueError("unexpected group")
    target = args.output_root / "token128" / variant
    if not target.exists() and not target.is_symlink():
        return
    if target.is_symlink() or target.resolve() != target or not target.is_relative_to(args.output_root):
        raise RuntimeError("failed group path changed; refusing deletion")
    for directory, children, _ in os.walk(target, followlinks=False):
        if os.path.ismount(directory) or any(os.path.ismount(Path(directory) / name) for name in children):
            raise RuntimeError("mounted path in failed group; refusing deletion")
    lines = []
    for relative in ("run_details.log", "native/inference.log", "build.log"):
        path = target / relative
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as source:
                source.seek(0, os.SEEK_END)
                source.seek(max(0, source.tell() - TAIL_BYTES))
                lines += [relative, source.read().decode("utf-8", errors="replace")]
    (args.output_root / f"last_failure_{variant}.log").write_text("\n".join(lines), encoding="utf-8")
    shutil.rmtree(target)
    report(f"CLEARED_FAILED_GROUP {variant}; successful groups retained")


def progress_stamp(output):
    paths = [output / "run_details.log", output / "build.log", output / "native/inference.log"]
    return tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in paths)


def capture_finished(output):
    path = output / "run_details.log"
    if not path.exists():
        return False
    with path.open("rb") as source:
        source.seek(0, os.SEEK_END)
        source.seek(max(0, source.tell() - 65536))
        return b"LOADING_STREAM_RUNTIME " in source.read()


def run_attempt(args, variant, output, stop):
    argv = command(args, 128, variant, output) + ["--request-timeout", "180"]
    child = subprocess.Popen(argv, cwd=ROOT, start_new_session=True)
    stamp, last = progress_stamp(output), time.monotonic()
    try:
        while child.poll() is None:
            if stop.wait(1):
                break
            current = progress_stamp(output)
            if current != stamp:
                stamp, last = current, time.monotonic()
            elif time.monotonic() - last >= IDLE_SECONDS and not capture_finished(output):
                # Export has its own bounded timeout; offline trace analysis may
                # legitimately be silent longer than model startup/inference.
                report(f"STALL {variant}: no build/service/runner log progress for {IDLE_SECONDS}s")
                break
        if child.poll() is not None:
            return child.wait()
        return 130 if stop.is_set() else 124
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        # Subreaper tracks only this job's descendants, even if services set sid.
        # Do not clear caches or retry until they have actually exited.
        clean_owned_processes()
        drop_page_cache()
        report("DROP_CACHES_PASS echo 1 > /proc/sys/vm/drop_caches; after owned-process cleanup")


def retry_loop(args, stop):
    root = args.output_root
    state = dict(status="running", npu=args.npu, tokens=128, completed=[], attempts={})
    reference = None
    completion_comparison = getattr(args, "completion_query", False)
    selected = COMPLETION_VARIANTS if completion_comparison else VARIANTS
    for variant in selected:
        output = root / "token128" / variant
        while not stop.is_set():
            verify_root(root, args.owner)
            if completed(output, 128):
                signature = output_signature(output)
                if reference is None or signature == reference:
                    # Retry offline analysis alone if it failed; never reload a successful model for it.
                    try:
                        analyze_group(output)
                    except (OSError, ValueError, KeyError) as exc:
                        report(f"ANALYSIS_RETRY {variant}: {exc}; model results retained")
                        stop.wait(RETRY_SECONDS)
                        continue
                    reference = signature
                    state["completed"].append(variant)
                    report(f"SUCCESS {variant}")
                    summarize(root)
                    break
                report(f"OUTPUT_MISMATCH {variant}; retry this group, reference retained")
            clear_failed_group(args, variant)
            try:
                wait_port_free(args.port, timeout=2)
                wait_port_free(args.timing_port, timeout=2)
            except (OSError, RuntimeError) as exc:
                report(f"WAIT_PORT {exc}; no service started or unrelated process stopped")
                stop.wait(RETRY_SECONDS)
                continue
            state["attempts"][variant] = state["attempts"].get(variant, 0) + 1
            state["current"] = variant
            (root / "retry_state.json").write_text(json.dumps(state), encoding="utf-8")
            report(f"START token128/{variant}; attempt={state['attempts'][variant]}; physical_npu={args.npu}")
            code = run_attempt(args, variant, output, stop)
            with (root / "status.txt").open("a", encoding="utf-8") as log:
                log.write(f"token=128 variant={variant} attempt={state['attempts'][variant]} exit={code}\n")
            if stop.is_set():
                break
            if code != 0 or not completed(output, 128):
                if "query" in variant:
                    log_path = output / "run_details.log"
                    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
                    if "aclrtStreamQuery" in log or "strict graph parity exit=" in log:
                        state["status"] = "query_preflight_or_runtime_failed"
                        (root / "retry_state.json").write_text(json.dumps(state), encoding="utf-8")
                        summarize(root)
                        report(
                            f"QUERY_CHECK_FAILED {variant}; results retained; "
                            "no endless retry of an unsupported/failed completion API"
                        )
                        return 1
                report(f"FAILED {variant}; exit={code}; retry in {RETRY_SECONDS}s")
                clear_failed_group(args, variant)
                stop.wait(RETRY_SECONDS)
        if stop.is_set():
            state["status"] = "stopped"
            (root / "retry_state.json").write_text(json.dumps(state), encoding="utf-8")
            return 130
    if not summarize(root):
        raise RuntimeError("final cross-group validation failed; results retained")
    if completion_comparison and not append_completion_diagnosis(root):
        raise RuntimeError("completion diagnosis failed; measured results retained in summary.txt")
    state["status"] = "complete"
    (root / "retry_state.json").write_text(json.dumps(state), encoding="utf-8")
    report(f"ALL_SUCCESS SUMMARY_FILE={root / 'summary.txt'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", type=int, default=3)
    parser.add_argument(
        "--completion-query", action="store_true", help="Cap1 serial/parallel x sync/query completion comparison"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--owner", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform != "linux" or args.npu < 0:
        parser.error("Run inside the Linux container with env.sh active")
    if not args.worker:
        root = next_output(ROOT, "native_completion_retry" if args.completion_query else "native_parallel_retry")
        owner = uuid.uuid4().hex
        (root / OWNER_FILE).write_text(json.dumps(dict(owner=owner)), encoding="utf-8")
        with (root / "run.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--npu",
                    str(args.npu),
                    "--output-root",
                    str(root),
                    "--owner",
                    owner,
                    *(["--completion-query"] if args.completion_query else []),
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (root / "background.pid").write_text(str(child.pid), encoding="utf-8")
        print(
            f"BACKGROUND_PID={child.pid}\nRESULTS={root}\nLIVE: tail -f '{root / 'run.log'}'\n"
            f"STOP: kill -TERM {child.pid}",
            flush=True,
        )
        return 0
    if args.output_root is None or args.owner is None:
        parser.error("worker requires its launcher-created output and owner")
    args.output_root = args.output_root.resolve(strict=True)
    verify_root(args.output_root, args.owner)
    # Ordinary worker/stream configuration; retain the caller's NUMA memory policy.
    args.port, args.timing_port, args.host_cpus = 8156, 18156, "none"
    args.test_script = ROOT / "script/test_graph2.sh"
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot enable owned descendant cleanup")
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    try:
        return retry_loop(args, stop)
    finally:
        with contextlib.suppress(Exception):
            clean_owned_processes()


if __name__ == "__main__":
    raise SystemExit(main())
