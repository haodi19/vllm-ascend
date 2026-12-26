# SPDX-License-Identifier: Apache-2.0
"""Retry only a cleaned-up native service startup timeout, one group at a time."""

import json
import re
import subprocess
import time
from pathlib import Path

from moe_host_memory import group_members
from run_native_moe_compare import wait_port_free

MAX_GROUP_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 30
LOG_TAIL_BYTES = 1024 * 1024
STARTUP_TIMEOUT_ERROR = "TimeoutError: native startup timeout"


class UnsafeRecovery(RuntimeError):
    """Stop the batch if the old service's termination cannot be established."""


def read_status(output):
    return json.loads((output / "native/run_status.json").read_text(encoding="utf-8"))


def completed(output, tokens, *, retest=False, expected_requests=20):
    try:
        status = read_status(output)
        timing = json.loads((output / "native/timing_result.json").read_text(encoding="utf-8"))
        if retest:
            mode_ok = timing.get("instrumentation", {}).get("mode") == "disabled_at_launch"
        else:
            profile = json.loads((output / "native/profile_report.json").read_text(encoding="utf-8"))
            mode_ok = profile["scan"]["usable"] is True
        samples = timing["stream_samples"]
        return (
            status["exit_code"] == 0
            and timing.get("output_match") is True
            and len(samples) == expected_requests
            and all(s["completion_tokens"] == tokens for s in samples)
            and mode_ok
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def verify_retryable(output, ports):
    """A timeout alone is insufficient: verify cleanup before starting another model.

    Existing runners already save both the exact failure and the process-group
    drain marker. This also supports resuming their failed groups without
    changing model startup or killing processes discovered in old logs.
    """
    status = read_status(output)
    if status.get("exit_code") != 1 or status.get("error") != STARTUP_TIMEOUT_ERROR:
        raise ValueError("not a service startup timeout; retain results without automatic retry")
    with (output / "run_details.log").open("rb") as source:
        source.seek(0, 2)
        source.seek(max(0, source.tell() - LOG_TAIL_BYTES))
        tail = source.read().decode("utf-8", errors="replace")
    groups = re.findall(r"^HOST_SERVICE_GROUP_EXITED pgid=(\d+)\s*$", tail, re.MULTILINE)
    if not groups:
        raise UnsafeRecovery("service cleanup was not confirmed; do not start another model")
    if not Path("/proc/self/stat").exists():
        raise UnsafeRecovery("retry requires Linux /proc process-group verification")
    members = group_members(int(groups[-1]))
    if members:
        raise UnsafeRecovery(f"service process group still has live processes: {members}; no restart")
    for port in ports:
        try:
            wait_port_free(port, timeout=10)
        except (OSError, RuntimeError) as exc:
            raise UnsafeRecovery(f"port {port} was not released; no restart") from exc


def archive_attempt(root, output, history, attempt):
    """Keep failed logs, moving only the selected group within its run directory."""
    root = root.resolve()
    source = output.resolve()
    destination = (history / f"attempt_{attempt:02d}").resolve()
    if (
        output.is_symlink()
        or source == root
        or not source.is_relative_to(root)
        or not destination.is_relative_to(root)
        or destination.is_relative_to(source)
        or destination.exists()
    ):
        raise ValueError("unsafe or occupied retry archive path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.rename(destination)
    return destination


def run_group(args, tokens, variant, output, argv, cwd, report=print):
    root = args.output_root.resolve()
    history = root / "retry_history" / f"token{tokens}" / variant
    attempt = 1
    if history.exists():
        previous = [int(p.name[8:]) for p in history.glob("attempt_*") if p.name[8:].isdigit()]
        attempt += max(previous, default=0)
    label = f"token{tokens}/{variant}"
    while True:
        if output.exists():
            if completed(
                output,
                tokens,
                retest=getattr(args, "retest", False),
                expected_requests=2 if getattr(args, "guard_budget_study", False) else 20,
            ):
                report(f"SKIP_COMPLETED {label}; existing results retained")
                return 0
            try:
                verify_retryable(output, (args.port, args.timing_port))
                if attempt >= MAX_GROUP_ATTEMPTS:
                    report(f"RETRY_EXHAUSTED {label}; attempts={attempt}; results retained")
                    return 1
                archive = archive_attempt(root, output, history, attempt)
            except UnsafeRecovery:
                raise
            except OSError as exc:
                raise UnsafeRecovery(f"cannot verify saved group state: {exc}") from exc
            except (ValueError, RuntimeError) as exc:
                report(f"RETRY_STOP {label}: {exc}; existing files retained")
                return 1
            attempt += 1
            report(f"RETRY {label}; next_attempt={attempt}/{MAX_GROUP_ATTEMPTS}; previous={archive}")
            time.sleep(RETRY_DELAY_SECONDS)
        report(f"START {label}; attempt={attempt}/{MAX_GROUP_ATTEMPTS}")
        code = subprocess.call(argv, cwd=cwd)
        with (root / "status.txt").open("a", encoding="utf-8") as log:
            log.write(f"token={tokens} variant={variant} attempt={attempt} exit={code}\n")
        if code == 0:
            return 0
        if code < 0 or code == 130:
            raise UnsafeRecovery(f"{label}: runner interrupted (exit={code}); cleanup is not confirmed")
        if not output.exists():
            report(f"RETRY_STOP {label}; child exit={code}; no confirmed startup timeout")
            return code or 1
        # Re-enter only after the child has returned through its cleanup path.
