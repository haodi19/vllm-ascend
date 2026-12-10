# SPDX-License-Identifier: Apache-2.0
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script"))
from diagnose_native_synchronize import Activity, measure, render  # noqa: E402
from native_scheduler_evidence import render_resources, require_schedstats, snapshot  # noqa: E402


class SchedulerEvidenceTest(unittest.TestCase):
    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_preflight_rejects_disabled_or_missing_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            self.write(proc / "sys/kernel/sched_schedstats", "0")
            self.write(proc / "thread-self/schedstat", "1 0 1")
            with self.assertRaisesRegex(RuntimeError, "no model started"):
                require_schedstats(proc)
            self.write(proc / "sys/kernel/sched_schedstats", "1")
            require_schedstats(proc)
            (proc / "thread-self/schedstat").unlink()
            with self.assertRaisesRegex(RuntimeError, "no model started"):
                require_schedstats(proc)

    def stat(self, pid, group):
        fields = ["0"] * 50
        fields[0], fields[2], fields[19], fields[36] = "R", str(group), "42", "7"
        return f"{pid} (engine thread) " + " ".join(fields)

    def test_actual_group_threads_and_visible_cpu_quota_ancestors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc, cg = root / "proc", root / "cg"
            self.write(proc / "10/stat", self.stat(10, 10))
            self.write(proc / "20/stat", self.stat(20, 20))
            self.write(proc / "10/cgroup", "0::/job")
            self.write(proc / "10/mountinfo", f"1 0 0:1 / {cg.as_posix()} rw - cgroup2 cgroup rw")
            self.write(proc / "10/task/11/stat", self.stat(11, 10))
            self.write(proc / "10/task/11/status", "Name:\tworker\nCpus_allowed_list:\t6-7\nMems_allowed_list:\t1\n")
            self.write(proc / "10/task/11/schedstat", "1000 500 2")
            self.write(proc / "sys/kernel/sched_schedstats", "1")
            self.write(proc / "loadavg", "1 2 3 4/5 6")
            self.write(proc / "pressure/cpu", "some avg10=1 total=3")
            self.write(cg / "cpu.max", "max 100000")
            self.write(cg / "job/cpu.max", "100000 100000")
            self.write(cg / "job/cpu.stat", "nr_throttled 9\nthrottled_usec 600")
            result = snapshot(10, proc)
            self.assertEqual(set(result["processes"]), {"10"})
            self.assertEqual(result["threads"]["11"]["Cpus_allowed_list"], "6-7")
            self.assertEqual(result["threads"]["11"]["runqueue_ns"], 500)
            self.assertEqual(result["threads"]["11"]["last_cpu"], 7)
            self.assertEqual(result["cgroups"][str(cg / "job")]["cpu.max"], "100000 100000")
            self.assertEqual(result["cgroups"][str(cg)]["cpu.max"], "max 100000")
            self.assertEqual(result["errors"], {})

    def test_request_window_throttle_delta_and_worker_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resources.json"
            before = dict(
                threads={"11": dict(start_ticks=1, runtime_ns=10, Name="worker")},
                cgroups={"/cg": {"cpu.stat": "nr_throttled 3\nthrottled_usec 500"}},
            )
            after = dict(
                threads={"11": dict(start_ticks=1, runtime_ns=1010, Name="worker")},
                cgroups={"/cg": {"cpu.stat": "nr_throttled 5\nthrottled_usec 700"}},
            )
            path.write_text(json.dumps(dict(before=before, after=after)))
            lines = render_resources(path, [dict(tid="11", kind="prefetch")])
            self.assertTrue(any('"nr_throttled": 2' in line for line in lines))
            self.assertTrue(any('"throttled_usec": 200' in line for line in lines))
            self.assertTrue(any('"worker": true' in line for line in lines))
            self.assertTrue(any(line.startswith("WORKER_CPU") for line in lines))

    def test_signed_runqueue_residual_is_not_clamped_into_blocking_time(self):
        empty = Activity([])
        row = dict(
            kind="prefetch",
            loaded=1,
            completion=dict(
                mode="stream_sync",
                wall_us=100,
                cpu_us=20,
                queries=0,
                schedule=dict(runqueue_us=85, probe_us=10, voluntary_switches=0, involuntary_switches=1),
            ),
            api_coverage_us=None,
            **measure((Decimal(0), Decimal(100)), empty, empty, empty, empty, Decimal(1)),
        )
        data = dict(
            streams={},
            margin_us=1,
            calibration_status="test",
            outside_calibration_span=0,
            excluded={},
            api_names={},
            rows=[row],
            submission_order=dict(rows=[], unmatched_calls=0),
            device_tasks={},
        )
        lines = render("test", data)
        item = json.loads(next(line.split(" ", 1)[1] for line in lines if line.startswith("COMPLETION_RUNQUEUE ")))
        self.assertEqual(item["residual_mean_us"], -5)


if __name__ == "__main__":
    unittest.main()
