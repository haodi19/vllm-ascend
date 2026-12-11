# SPDX-License-Identifier: Apache-2.0
"""Deterministic replay/concurrency tests without Torch or an NPU."""

import threading
import time
import unittest

import numpy as np

try:
    import _vllm_ascend_lrc as lrc
except ImportError:
    lrc = None


@unittest.skipUnless(lrc is not None, "build lrc_policy extension")
class ParallelDemand(unittest.TestCase):
    completed_fastpath = False

    def fixture(self, demand=(4, 5), prefetch=(4,), cap=1, hold=True):
        self.policy = lrc.Policy(1, 8, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)
        self.source = np.arange(8 * 16, dtype=np.uint8).reshape(8, 16)
        self.destination = self.source[:4].copy()
        self.mapping = np.array([0, 1, 2, 3, -1, -1, -1, -1], dtype=np.int32)
        self.demand_mapping = self.mapping.copy()
        self.table = lrc.NativeTransfers(
            [[row.ctypes.data] for row in self.source],
            [[row.ctypes.data] for row in self.destination],
            [16],
            0,
            "",
            True,
        )
        self.tasks = []
        self.ids = [np.array([prefetch], dtype=np.int64), np.array([demand], dtype=np.int64)]
        for index in range(2):
            self.tasks.append(
                lrc.native_update_task(
                    self.policy,
                    self.table if index == 0 else self.table.fork_stream(0),
                    0,
                    self.ids[index],
                    None,
                    self.mapping if index == 0 else self.demand_mapping,
                    index == 0,
                    cap,
                    (self.source, self.destination),
                )
            )
        self.state = lrc.link_native_parallel_tasks(*self.tasks, hold, self.completed_fastpath)
        self.errors = []
        self.threads = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.state.release_cpu_test()
        for thread in self.threads:
            thread.join(5)
            self.assertFalse(thread.is_alive(), "worker failed to stop")

    def start(self, index):
        def run():
            try:
                lrc.run_native_update_for_test(self.tasks[index])
            except Exception as exc:
                self.errors.append(exc)

        thread = threading.Thread(target=run)
        self.threads.append(thread)
        thread.start()
        return thread

    def until(self, predicate):
        deadline = time.monotonic() + 3
        while not predicate():
            self.assertLess(time.monotonic(), deadline, str(self.errors))
            time.sleep(0.001)

    def assert_weights(self):
        for expert in self.ids[1][0]:
            slot = self.demand_mapping[expert]
            self.assertGreaterEqual(slot, 0)
            np.testing.assert_array_equal(self.destination[slot], self.source[expert])
        resident = self.demand_mapping[self.demand_mapping >= 0]
        self.assertEqual(len(set(resident)), len(resident))

    def test_demand_copies_while_prefetch_blocked_and_cannot_complete_early(self):
        self.fixture()
        # Demand may reach its worker before prefetch has even published a plan.
        demand = self.start(1)
        self.start(0)
        self.until(lambda: self.state.status()["demand_copied"])
        self.assertTrue(demand.is_alive())
        self.assertFalse(self.state.status()["done"])
        self.assertEqual(self.state.status()["completed_fastpath_calls"], 0)
        self.assertEqual(self.state.status()["consumed"], 0)
        # Expert 5 is copied independently; expert 4 is still in flight, never
        # duplicated/overwritten by demand. Its destination retains old bytes.
        self.assertTrue(any(np.array_equal(row, self.source[5]) for row in self.destination))
        self.assertFalse(any(np.array_equal(row, self.source[4]) for row in self.destination))
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assert_weights()
        self.assertFalse(self.errors)

    def test_slot_shortage_waits_then_reclaims_unused_prefetch(self):
        self.fixture(demand=(0, 1, 6, 7), prefetch=(4, 5), cap=2)
        self.start(0)
        self.until(lambda: self.state.status()["ready"])
        self.start(1)
        time.sleep(0.02)
        self.assertFalse(self.state.status()["demand_copied"])
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assert_weights()
        self.assertFalse(self.errors)

    def test_serial_completion_and_replay_use_fresh_mapping(self):
        self.fixture(hold=False)
        for step in range(20):
            self.ids[0][:] = 4 if step % 2 else 6
            self.ids[1][:] = (4, 5) if step % 2 else (6, 7)
            lrc.run_native_update_for_test(self.tasks[0])
            lrc.run_native_update_for_test(self.tasks[1])
            self.assert_weights()
            self.mapping[:] = self.demand_mapping  # next replay's mapping D2H
            self.assertEqual(self.state.status()["consumed"], step + 1)
        self.assertEqual(self.policy.step(0), 20)
        self.assertEqual(self.state.status()["completed_fastpath_calls"], 20 if self.completed_fastpath else 0)

    def test_prefetch_failure_wakes_demand_without_success(self):
        self.fixture()
        self.mapping[0] = 50
        self.start(1)
        self.start(0)
        self.until(lambda: len(self.errors) == 2)
        self.assertTrue(self.state.status()["failed"])
        self.assertEqual(self.state.status()["consumed"], 0)
        self.assertFalse(self.state.status()["demand_copied"])

    def test_zero_load_pair_and_invalid_duplicate_link(self):
        self.fixture(demand=(0, 1), prefetch=(0,), hold=False)
        with self.assertRaises(ValueError):
            lrc.link_native_parallel_tasks(*self.tasks)
        lrc.run_native_update_for_test(self.tasks[0])
        lrc.run_native_update_for_test(self.tasks[1])
        self.assert_weights()
        self.assertEqual(self.state.status()["consumed"], 1)


class CompletedFastPath(ParallelDemand):
    completed_fastpath = True

    def test_done_fastpath_matches_original_across_changing_cache(self):
        rng = np.random.default_rng(721)
        sequence = [(rng.choice(8, 2, replace=False), rng.choice(8, 4, replace=False)) for _ in range(100)]
        snapshots = []
        for enabled in (False, True):
            self.completed_fastpath = enabled
            self.fixture(prefetch=(4, 5), demand=(0, 1, 6, 7), cap=2, hold=False)
            current = []
            for pf, demand in sequence:
                self.ids[0][:] = pf
                self.ids[1][:] = demand
                lrc.run_native_update_for_test(self.tasks[0])
                lrc.run_native_update_for_test(self.tasks[1])
                self.assert_weights()
                current.append((self.demand_mapping.copy(), self.destination.copy()))
                self.mapping[:] = self.demand_mapping
            self.assertEqual(self.state.status()["completed_fastpath_calls"], 100 if enabled else 0)
            snapshots.append(current)
        for left, right in zip(*snapshots):
            for a, b in zip(left, right):
                np.testing.assert_array_equal(a, b)

    def test_done_fastpath_retains_capacity_failure(self):
        self.fixture(prefetch=(4,), demand=(0, 1, 2, 3, 4), hold=False)
        lrc.run_native_update_for_test(self.tasks[0])
        with self.assertRaises(RuntimeError):
            lrc.run_native_update_for_test(self.tasks[1])
        self.assertTrue(self.state.status()["failed"])
        self.assertEqual(self.state.status()["consumed"], 0)


if __name__ == "__main__":
    unittest.main()
