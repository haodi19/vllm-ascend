# SPDX-License-Identifier: Apache-2.0
"""Deterministic replay/concurrency tests without Torch or an NPU."""

import mmap
import threading
import time
import unittest

import numpy as np

try:
    import _vllm_ascend_lrc as lrc
except ImportError:
    lrc = None

STALE_MAPPING = -777
AUDIT_WORDS = 64
AUDIT_EMPTY = np.iinfo(np.uint64).max


@unittest.skipUnless(lrc is not None, "build lrc_policy extension")
class ParallelDemand(unittest.TestCase):
    completed_fastpath = False
    reuse_plan = False

    def fixture(
        self,
        demand=(4, 5),
        prefetch=(4,),
        cap=1,
        hold=True,
        prefetch_scores=None,
        staged=False,
        event=False,
        vote=False,
        tail=False,
        split=False,
        guard=0,
        ranking=None,
    ):
        self.policy = lrc.Policy(1, 8, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)
        self.source = np.arange(8 * 16, dtype=np.uint8).reshape(8, 16)
        self.destination = self.source[:4].copy()
        self.mapping = np.array([0, 1, 2, 3, -1, -1, -1, -1], dtype=np.int32)
        self.demand_mapping = self.mapping.copy()
        if self.reuse_plan:
            self.demand_mapping.fill(STALE_MAPPING)
        offsets = (0, 8, 12, 14) if split else (0,)
        self.table = lrc.NativeTransfers(
            [[row.ctypes.data + offset for offset in offsets] for row in self.source],
            [[row.ctypes.data + offset for offset in offsets] for row in self.destination],
            [8, 4, 2, 2] if split else [16],
            0,
            "",
            True,
        )
        self.tasks = []
        self.ids = [np.array(ids, dtype=np.int64, ndmin=2) for ids in (prefetch, demand)]
        for index in range(2):
            guarded = guard and index == 0
            factory = lrc.guarded_prefetch_task if guarded else lrc.native_update_task
            self.tasks.append(
                factory(
                    self.policy,
                    self.table if index == 0 else self.table.fork_stream(0),
                    0,
                    self.ids[index],
                    prefetch_scores if index == 0 else None,
                    self.mapping if index == 0 else self.demand_mapping,
                    index == 0,
                    cap,
                    (self.source, self.destination),
                    *((guard,) if guarded else ()),
                )
            )
        if ranking is not None:
            lrc.configure_guard_ranking(self.tasks[0], *ranking)
        # Keep exercising the original four-argument binding in the reference variants.
        extra = (True,) if self.reuse_plan else ()
        if staged:
            extra = (self.reuse_plan, True)
        if event or vote or tail:
            extra = (self.reuse_plan, staged, event, vote)
        if tail:
            extra += (True,)
        self.state = lrc.link_native_parallel_tasks(*self.tasks, hold, self.completed_fastpath, *extra)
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
        for expert in self.ids[1].flat:
            slot = self.demand_mapping[expert]
            self.assertGreaterEqual(slot, 0)
            np.testing.assert_array_equal(self.destination[slot], self.source[expert])
        self.assertTrue(np.all(self.demand_mapping >= -1))
        for expert in np.flatnonzero(self.demand_mapping >= 0):
            np.testing.assert_array_equal(self.destination[self.demand_mapping[expert]], self.source[expert])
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
        arena = np.zeros((2, AUDIT_WORDS), dtype=np.uint64)
        lrc.configure_demand_audit(self.tasks[1], arena)
        arena[0, 0] = 1
        self.start(0)
        self.until(lambda: self.state.status()["ready"])
        resident = np.flatnonzero(self.mapping >= 0)
        self.start(1)
        time.sleep(0.02)
        self.assertFalse(self.state.status()["demand_copied"])
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assert_weights()
        self.assertFalse(self.errors)
        np.testing.assert_array_equal(arena[0, :3], [1, 1, 0])
        np.testing.assert_array_equal(arena[1, 40:44], resident)

    def test_demand_audit_captures_ordered_rows_and_actual_post_prefetch_mapping(self):
        demand = ((4, 5, 4, 5, 6, 4), (5, 4, 6, 6, 5, 4), (6, 4, 5, 4, 6, 5))
        self.fixture(demand=demand, hold=False)
        storage = mmap.mmap(-1, 3 * AUDIT_WORDS * np.dtype(np.uint64).itemsize)
        arena = np.ndarray((3, AUDIT_WORDS), dtype=np.uint64, buffer=storage)
        lrc.configure_demand_audit(self.tasks[1], arena)
        arena[0, 0] = 1
        for index in (1, 2):
            lrc.run_native_update_for_test(self.tasks[0])
            resident = np.flatnonzero(self.mapping >= 0)
            if self.reuse_plan:
                self.demand_mapping.fill(STALE_MAPPING)
            lrc.run_native_update_for_test(self.tasks[1])
            self.assert_weights()
            row = np.full(AUDIT_WORDS, AUDIT_EMPTY, dtype=np.uint64)
            row[:4] = [0, 3, 6, 2 if index == 1 else 0]
            row[4:22] = np.ravel(demand)
            if index == 1:
                row[22:24] = [5, 6]
            row[40:44] = resident
            np.testing.assert_array_equal(arena[0, :3], [1, index, 0])
            np.testing.assert_array_equal(arena[index], row)
            self.mapping[:] = self.demand_mapping

    def test_demand_audit_disabled_overflow_and_reset(self):
        self.fixture(hold=False)
        arena = np.zeros((2, AUDIT_WORDS), dtype=np.uint64)
        lrc.configure_demand_audit(self.tasks[1], arena)
        for enable, count, error in ((0, 0, 0), (2, 0, 0), (1, 1, 0), (1, 1, 1)):
            arena[0, 0] = enable
            before = arena[1].copy()
            lrc.run_native_update_for_test(self.tasks[0])
            lrc.run_native_update_for_test(self.tasks[1])
            self.assert_weights()
            self.mapping[:] = self.demand_mapping
            np.testing.assert_array_equal(arena[0, :3], [enable, count, error])
            if enable != 1 or error:
                np.testing.assert_array_equal(arena[1], before)
        arena[0] = 0
        arena[0, 0] = 1
        lrc.run_native_update_for_test(self.tasks[0])
        lrc.run_native_update_for_test(self.tasks[1])
        np.testing.assert_array_equal(arena[0, :3], [1, 1, 0])

    def test_demand_audit_registration(self):
        self.fixture(hold=False)
        arena = np.zeros((2, AUDIT_WORDS), dtype=np.uint64)
        with self.assertRaises(ValueError):
            lrc.configure_demand_audit(self.tasks[0], arena)
        readonly = arena.view()
        readonly.flags.writeable = False
        for bad in (readonly, arena.astype(np.int64), arena[0], arena[:1], arena[:, :-1].copy(), arena[:, ::-1]):
            with self.assertRaises(ValueError):
                lrc.configure_demand_audit(self.tasks[1], bad)
        lrc.configure_demand_audit(self.tasks[1], arena)
        with self.assertRaises(ValueError):
            lrc.configure_demand_audit(self.tasks[1], arena)

    def test_demand_audit_unsupported_prefill_shape_is_not_truncated(self):
        self.fixture(demand=((4,), (5,), (4,), (5,)), hold=False)
        arena = np.zeros((2, AUDIT_WORDS), dtype=np.uint64)
        lrc.configure_demand_audit(self.tasks[1], arena)
        arena[0, 0] = 1
        lrc.run_native_update_for_test(self.tasks[0])
        lrc.run_native_update_for_test(self.tasks[1])
        self.assert_weights()
        np.testing.assert_array_equal(arena[0, :3], [1, 0, 2])

    def test_demand_audit_serial_and_parallel_share_arena(self):
        self.fixture(hold=False)
        ids = np.array([[2, 4, 2]], dtype=np.int32)
        mapping = self.mapping.copy()
        serial = lrc.native_update_task(self.policy, self.table, 0, ids, None, mapping, False, 1, None)
        arena = np.zeros((3, AUDIT_WORDS), dtype=np.uint64)
        for task in (serial, self.tasks[1]):
            lrc.configure_demand_audit(task, arena)
        arena[0, 0] = 1
        lrc.run_native_update_for_test(serial)
        self.mapping[:] = mapping
        lrc.run_native_update_for_test(self.tasks[0])
        lrc.run_native_update_for_test(self.tasks[1])
        self.assert_weights()
        np.testing.assert_array_equal(arena[0, :3], [1, 2, 0])
        np.testing.assert_array_equal(arena[1, :8], [0, 1, 3, 1, 2, 4, 2, AUDIT_EMPTY])
        np.testing.assert_array_equal(arena[1, 40:44], [0, 1, 2, 3])
        np.testing.assert_array_equal(arena[2, :6], [0, 1, 2, 1, 4, 5])

    def test_serial_completion_and_replay_use_fresh_mapping(self):
        self.fixture(hold=False)
        for step in range(20):
            self.ids[0][:] = 4 if step % 2 else 6
            self.ids[1][:] = (4, 5) if step % 2 else (6, 7)
            if self.reuse_plan:
                self.demand_mapping.fill(STALE_MAPPING)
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

    def test_guard_ranking_replays_actual_cache_and_both_choices(self):
        for margin in (False, True):
            rng = np.random.default_rng(20261226)
            scores = np.empty((2, 4))
            counts = np.zeros(11, dtype=np.uint64)
            counts[0] = 1
            expected = counts.copy()
            self.fixture(
                prefetch=((4, 5, 0, 2), (6, 7, 1, 3)),
                demand=(6, 7, 2),
                hold=False,
                cap=2,
                guard=2,
                prefetch_scores=scores,
                ranking=(margin, counts),
            )
            for _ in range(64):
                self.mapping[:] = self.demand_mapping
                old = set(np.flatnonzero(self.mapping >= 0))
                scores[:] = np.sort(rng.random((2, 4)))[:, ::-1]
                self.ids[1][0] = rng.integers(8, size=3)
                need = set(self.ids[1][0])
                peaks, margins = {}, {}
                for row, values in zip(self.ids[0], scores, strict=True):
                    row[:] = rng.choice(8, size=4, replace=False)
                    for col, expert in enumerate(row[:2]):
                        if expert not in old:
                            peaks[expert] = max(peaks.get(expert, 0), values[col])
                            margins[expert] = margins.get(expert, 0) + (1 - values[2] / values[col])
                a = set(sorted(peaks, key=peaks.get, reverse=True)[:2])
                b = set(sorted(margins, key=margins.get, reverse=True)[:2])
                lrc.run_native_update_for_test(self.tasks[0])
                new = set(np.flatnonzero(self.mapping >= 0))
                self.assertEqual(new - old, b if margin else a)
                lrc.run_native_update_for_test(self.tasks[1])
                self.assert_weights()
                hits_a, hits_b = len(a & need), len(b & need)
                expected += np.array(
                    [
                        0,
                        1,
                        len(need),
                        len(a),
                        len(need - new),
                        len(need & (old - new)),
                        a != b,
                        hits_a,
                        hits_b,
                        hits_b > hits_a,
                        hits_b < hits_a,
                    ],
                    dtype=np.uint64,
                )
                np.testing.assert_array_equal(counts, expected)

    def test_second_slot_audit_preserves_real_mapping_and_replays_one_slot(self):
        # The real cap-2 path orders two misses by peak. With cap 1, ID 5
        # wins by margin and victim 2 is chosen before 3, despite the
        # reversed slot assignment when both 0 and 1 are protected.
        for demand, outcome in (((5,), 0), ((4, 5), 1), ((3, 5), 2), ((3, 4, 5), 3)):
            counts = np.zeros(51, dtype=np.uint64)
            counts[0] = 1
            self.fixture(
                prefetch=((4, 0, 1), (5, 0, 1)),
                demand=demand,
                hold=False,
                cap=2,
                guard=2,
                prefetch_scores=np.array([[0.5, 0.49, 0.01], [0.4, 0.2, 0.1]]),
                ranking=(True, counts),
            )
            for task in self.tasks:
                lrc.run_native_update_for_test(task)
            self.assert_weights()
            self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1, 4, 5})
            self.assertEqual(counts[11:].sum(), 1)
            self.assertEqual(counts[11 + outcome], 1)
            self.assertEqual(counts[5], int(3 in demand))
            counts[0] = 0
            for task in self.tasks:
                lrc.run_native_update_for_test(task)
            self.assertEqual(counts[11:].sum(), 1)

    def test_dynamic_second_slot_live_and_diagnostic(self):
        # ID 4 wins by peak, ID 5 wins by margin. Dropping 4 keeps resident 3.
        # At exactly 0.40 retain both, with the original victim selection.
        for cutoff, selected in ((0.49, {0, 1, 3, 5}), (0.30, {0, 1, 4, 5})):
            for enabled in (None, 0, 1):
                counts = None if enabled is None else np.zeros(14, dtype=np.uint64)
                if counts is not None:
                    counts[0] = enabled
                self.fixture(
                    prefetch=((4, 0, 1), (5, 0, 1)),
                    demand=(4, 5),
                    hold=False,
                    cap=2,
                    guard=2,
                    prefetch_scores=np.array([[0.5, cutoff, 0.01], [0.4, 0.2, 0.1]]),
                    ranking=(True, counts, True),
                )
                for task in self.tasks:
                    lrc.run_native_update_for_test(task)
                self.assert_weights()
                self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), selected)
                if enabled:
                    dropped = int(4 not in selected)
                    self.assertEqual(list(counts[3:5]), [2 - dropped, dropped])
                    self.assertEqual(list(counts[11:]), [1, dropped, dropped])
                    # Replay with only resident candidates. Do not carry over the skipped ID.
                    self.ids[0][:, 0] = 5
                    for task in self.tasks:
                        lrc.run_native_update_for_test(task)
                    self.assert_weights()
                    self.assertEqual(list(counts[11:]), [1, dropped, dropped])
                elif counts is not None:
                    self.assertFalse(counts.any())

    def test_dynamic_prefetch_keeps_first_candidate_with_inflight_reuse(self):
        counts = np.zeros(14, dtype=np.uint64)
        counts[0] = 1
        # The cumulative margins put 6 first and 5 second. Demand uses 6
        # in flight and loads 4, leaving the suppressed candidate 5 unused.
        self.fixture(
            prefetch=((4, 5, 0, 1), (6, 5, 0, 1)),
            demand=(4, 6),
            cap=2,
            guard=2,
            prefetch_scores=np.array([[0.25, 0.24, 0.23, 0.1], [0.21, 0.20, 0.19, 0.1]]),
            ranking=(True, counts, True),
        )
        self.start(0)
        self.until(lambda: self.state.status()["ready"])
        self.start(1)
        self.until(lambda: self.state.status()["demand_copied"])
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assert_weights()
        self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1, 3, 6})
        self.assertEqual(list(counts[11:]), [1, 1, 0])

    def test_dynamic_single_candidate_never_skipped(self):
        counts = np.zeros(14, dtype=np.uint64)
        counts[0] = 1
        self.fixture(
            prefetch=(4, 0, 1),
            demand=(4,),
            cap=2,
            hold=False,
            guard=2,
            prefetch_scores=np.array([[0.30, 0.29, 0.20]]),
            ranking=(True, counts, True),
        )
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assert_weights()
        self.assertEqual(list(counts[3:5]), [1, 0])
        self.assertEqual(list(counts[11:]), [0, 0, 0])

    def test_dynamic_prefetch_validation(self):
        for cap, margin, words in ((1, True, 14), (2, False, 14), (2, True, 51)):
            with self.assertRaisesRegex(ValueError, "dynamic prefetch|counters"):
                self.fixture(
                    prefetch=(4, 5, 0, 1),
                    prefetch_scores=np.ones((1, 4)),
                    cap=cap,
                    guard=2,
                    ranking=(margin, np.zeros(words, dtype=np.uint64), True),
                )

    def test_guard_margin_changes_nonresident_ranking_with_identical_victims(self):
        # 4 and 5 have the highest absolute scores but nearly miss the cutoff.
        # 6 and 7 are both well clear of it in the second row.
        for margin, selected in ((False, {4, 5}), (True, {6, 7})):
            counts = np.zeros(11, dtype=np.uint64)
            counts[0] = 1
            self.fixture(
                prefetch=((4, 5, 0, 1), (6, 7, 0, 1)),
                demand=(6, 7, 2),
                hold=False,
                cap=2,
                guard=2,
                prefetch_scores=np.array([[0.25, 0.23, 0.22, 0.20], [0.19, 0.18, 0.01, 0.005]]),
                ranking=(margin, counts),
            )
            for task in self.tasks:
                lrc.run_native_update_for_test(task)
            self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1} | selected)
            self.assert_weights()
            self.assertEqual(list(counts), [1, 1, 3, 2, 1 if margin else 3, 1, 1, 0, 2, 1, 0])
            before = counts.copy()
            counts[0] = 0
            for task in self.tasks:
                lrc.run_native_update_for_test(task)
            self.assert_weights()
            np.testing.assert_array_equal(counts[1:], before[1:])

    def test_guard_margin_repeated_rows_and_inflight_reuse(self):
        # Repeated 5 wins across both rows, with each individual score lower than 4.
        self.fixture(
            prefetch=((4, 5, 0, 2), (1, 5, 0, 2)),
            demand=(5, 1),
            cap=1,
            guard=2,
            prefetch_scores=np.array([[0.34, 0.25, 0.10, 0.05], [0.33, 0.27, 0.12, 0.04]]),
            ranking=(True, None),
        )
        self.start(0)
        self.until(lambda: self.state.status()["ready"])
        self.start(1)
        self.until(lambda: self.state.status()["demand_copied"])
        np.testing.assert_array_equal(self.destination, self.source[:4])
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1, 2, 5})
        self.assert_weights()

    def test_guard_margin_ties_and_zero_miss_clear_old_evidence(self):
        counts = np.zeros(11, dtype=np.uint64)
        counts[0] = 1
        self.fixture(
            prefetch=((4, 5, 0, 2), (6, 7, 1, 2)),
            demand=(4,),
            hold=False,
            cap=1,
            guard=2,
            prefetch_scores=np.ones((2, 4)),
            ranking=(True, counts),
        )
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assert_weights()
        self.ids[0][:, :2] = (0, 4)
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assert_weights()
        self.assertEqual(list(counts), [1, 2, 2, 1, 0, 0, 0, 1, 1, 0, 0])

    def test_guard_ranking_validation(self):
        with self.assertRaisesRegex(ValueError, "unlinked guarded"):
            self.fixture(ranking=(True, None))
        for invalid in (np.zeros(10, dtype=np.uint64), np.zeros(11, dtype=np.float32)):
            with self.assertRaisesRegex(ValueError, "counters"):
                self.fixture(prefetch=(4, 5), prefetch_scores=np.ones((1, 2)), guard=1, ranking=(True, invalid))

    def test_guard_keeps_secondary_residents_without_loading_extra_candidates(self):
        self.fixture(
            prefetch=((4, 5, 0, 6), (4, 5, 1, 7)),
            demand=(4, 5, 0, 1),
            hold=False,
            prefetch_scores=np.array([[0.9, 0.8, 0.1, 0.05], [0.9, 0.8, 0.1, 0.05]]),
            guard=2,
            cap=2,
        )
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1, 4, 5})
        self.assert_weights()
        # On replay, both primary candidates hit. The guard-only misses must stay absent.
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1, 4, 5})
        self.assert_weights()

    def test_guard_falls_back_to_lrc_when_all_slots_protected(self):
        self.fixture(
            prefetch=((4, 5, 0, 1), (4, 5, 2, 3)),
            demand=(4, 5, 2, 3),
            hold=False,
            prefetch_scores=np.ones((2, 4)),
            guard=2,
            cap=2,
        )
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {2, 3, 4, 5})
        self.assert_weights()

    def test_guard_does_not_override_primary_exclusions(self):
        self.fixture(prefetch=(4, 1, 0, 2), demand=(4, 1), hold=False, prefetch_scores=np.ones((1, 4)), guard=2, cap=2)
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assertEqual(set(np.flatnonzero(self.mapping >= 0)), {0, 1, 2, 4})
        self.assert_weights()

    def test_guard_rejects_empty_primary_set(self):
        with self.assertRaisesRegex(ValueError, "guard columns"):
            self.fixture(prefetch=(4, 5), prefetch_scores=np.ones((1, 2)), guard=2)

    def test_event_gates_demand_until_record_and_skips_empty_prefetch(self):
        self.fixture(event=True)
        self.assertTrue(self.state.device_ordered)
        self.start(1)
        self.start(0)
        self.until(lambda: self.policy.step(0) == 1)
        self.assertFalse(self.state.status()["demand_copied"])
        np.testing.assert_array_equal(self.destination, self.source[:4])
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assertFalse(self.errors)
        self.assert_weights()
        self.mapping[:] = self.demand_mapping
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assertEqual(self.state.status()["event_waits"], 1)
        self.assert_weights()

    def test_scale_tail_two_experts_then_empty_prefetch(self):
        self.fixture(prefetch=(4, 5), demand=(5, 6), cap=2, hold=False, event=True, tail=True, split=True)
        self.assertTrue(self.state.scale_tail)
        for _ in range(2):
            for task in self.tasks:
                lrc.run_native_update_for_test(task)
            self.mapping[:] = self.demand_mapping
            self.assert_weights()
        self.assertEqual(self.state.status()["event_waits"], 1)
        self.assertEqual(self.state.status()["consumed"], 2)

    def test_invalid_scale_tail(self):
        for event, split in ((False, True), (True, False)):
            with self.assertRaisesRegex(ValueError, "scale tail"):
                self.fixture(event=event, split=split, tail=True)

    def test_event_consumed_even_when_demand_has_no_new_copy(self):
        self.fixture(demand=(4,), hold=False, event=True)
        for task in self.tasks:
            lrc.run_native_update_for_test(task)
        self.assertEqual(self.state.status()["event_waits"], 1)
        self.assert_weights()

    def test_third_vote_preserves_first_two_and_counts_distinct_rows(self):
        for rows, expected in [(((4, 6, 6), (5, 5, 4)), False), (((4, 6, 6), (5, 6, 4)), True)]:
            with self.subTest(rows=rows):
                self.fixture(demand=(4, 5, 6), prefetch=rows, hold=False, cap=3, vote=True)
                lrc.run_native_update_for_test(self.tasks[0])
                self.assertTrue(np.all(self.mapping[4:6] >= 0))
                self.assertEqual(self.mapping[6] >= 0, expected)
                lrc.run_native_update_for_test(self.tasks[1])
                self.assert_weights()

    def test_invalid_parallel_trials(self):
        with self.assertRaises(ValueError):
            self.fixture(staged=True, event=True)
        with self.assertRaises(ValueError):
            self.fixture(vote=True, cap=2)

    def test_staged_plan_finishes_before_copy_but_does_not_write_early(self):
        self.fixture(staged=True)
        self.assertTrue(self.state.stage_demand_copy)
        self.start(1)
        self.start(0)
        self.until(lambda: self.state.status()["staged_calls"] == 1)
        self.assertEqual(self.policy.step(0), 1)
        self.assertFalse(self.state.status()["demand_copied"])
        np.testing.assert_array_equal(self.destination, self.source[:4])
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assertFalse(self.errors)
        self.assert_weights()
        self.mapping[:] = self.demand_mapping
        lrc.run_native_update_for_test(self.tasks[0])
        lrc.run_native_update_for_test(self.tasks[1])
        self.assert_weights()
        self.assertEqual(self.state.status()["staged_calls"], 1)
        self.assertEqual(self.state.status()["completed_fastpath_calls"], 1)

    def test_staged_zero_new_demand_copies_still_waits_for_prefetch(self):
        self.fixture(staged=True, demand=(4,))
        self.start(0)
        demand = self.start(1)
        self.until(lambda: self.state.status()["demand_copied"])
        self.assertEqual(self.state.status()["staged_calls"], 0)
        self.assertTrue(demand.is_alive())
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assertFalse(self.errors)
        self.assert_weights()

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


class ReusePlan(ParallelDemand):
    completed_fastpath = True
    reuse_plan = True

    def test_reuse_requires_completed_fastpath(self):
        self.completed_fastpath = False
        with self.assertRaises(ValueError):
            self.fixture()

    def test_reuse_matches_completed_fastpath_on_changing_routes(self):
        rng = np.random.default_rng(812)
        routes = [(rng.choice(8, 3), rng.choice(8, 4)) for _ in range(40)]
        reference = []
        for enabled in (False, True):
            self.reuse_plan = enabled
            self.fixture(prefetch=(4, 5, 6), demand=(0, 1, 6, 7), cap=3, hold=False)
            for step, (predicted, routed) in enumerate(routes):
                self.ids[0][:] = predicted
                self.ids[1][:] = routed
                self.demand_mapping[:] = STALE_MAPPING if enabled else self.mapping
                lrc.run_native_update_for_test(self.tasks[0])
                lrc.run_native_update_for_test(self.tasks[1])
                self.assert_weights()
                self.assertEqual(self.policy.step(0), step + 1)
                if enabled:
                    np.testing.assert_array_equal(self.demand_mapping, reference[step][0])
                    np.testing.assert_array_equal(self.destination, reference[step][1])
                else:
                    reference.append((self.demand_mapping.copy(), self.destination.copy()))
                self.mapping[:] = self.demand_mapping

    def test_reuse_selects_best_missing_experts_across_prediction_rows(self):
        # Resident 0 has the highest score. Expert 4 wins among misses only in row two.
        scores = np.array([[0.05, 0.76, 0.51, 0.99], [0.85, 0.62, 0.67, 0.99]], dtype=np.float32)
        self.fixture(
            prefetch=((4, 5, 6, 0), (4, 6, 7, 0)),
            prefetch_scores=scores,
            demand=((4, 5), (4, 7)),
            cap=2,
            hold=False,
        )
        lrc.run_native_update_for_test(self.tasks[0])
        loaded = {i for i in range(4, 8) if any(np.array_equal(row, self.source[i]) for row in self.destination)}
        self.assertEqual(loaded, {4, 5})
        self.assertEqual(self.policy.step(0), 0)
        lrc.run_native_update_for_test(self.tasks[1])
        self.assert_weights()
        self.assertEqual(self.policy.step(0), 2)

    def test_duplicate_ids_reuse_two_inflight_slots_at_exact_capacity(self):
        self.fixture(prefetch=(4, 5), demand=((4, 5, 6), (4, 6, 7)), cap=2)
        self.start(0)
        self.until(lambda: self.state.status()["ready"])
        demand = self.start(1)
        self.until(lambda: self.state.status()["demand_copied"])
        self.assertTrue(demand.is_alive())
        for i in range(4, 8):
            self.assertEqual(any(np.array_equal(row, self.source[i]) for row in self.destination), i >= 6)
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assert_weights()
        self.assertEqual(self.policy.step(0), 2)
        self.assertFalse(self.errors)

    def test_capacity_uses_actual_residents_when_one_slot_is_unmapped(self):
        self.fixture(prefetch=(4, 5), demand=(4, 6, 7), cap=2)
        self.mapping[3] = -1
        self.start(0)
        self.until(lambda: self.state.status()["ready"])
        self.start(1)
        time.sleep(0.02)
        self.assertFalse(self.state.status()["demand_copied"])
        self.assertFalse(self.errors)
        self.state.release_cpu_test()
        self.until(lambda: self.state.status()["consumed"] == 1)
        self.assert_weights()
        self.assertEqual(self.demand_mapping[5], -1)
        self.assertEqual(self.policy.step(0), 1)
        self.assertFalse(self.errors)

    def test_unserviceable_demand_marks_pair_failed(self):
        self.fixture(demand=(0, 1, 2, 3, 4), hold=False)
        lrc.run_native_update_for_test(self.tasks[0])
        with self.assertRaises(RuntimeError):
            lrc.run_native_update_for_test(self.tasks[1])
        self.assertTrue(self.state.status()["failed"])
        self.assertEqual(self.state.status()["consumed"], 0)


@unittest.skipUnless(lrc is not None, "build lrc_policy extension")
class DemandPrefix(unittest.TestCase):
    def test_dynamic_prefix_and_generation(self):
        self.check_prefix(())

    def test_tail_dispatch_slots_are_private_until_completion(self):
        self.check_prefix(("tail2_prep",), following=True)

    def test_w13_generation_with_and_without_loads(self):
        self.check_prefix(("tail2_w13",), following=True)

    def test_tail2_and_generation(self):
        self.check_prefix(("tail2",))

    def test_adaptive_tail_and_generation(self):
        self.check_prefix(("adaptive",))

    def test_window_chooses_tail_from_unique_requests(self):
        self.check_prefix(("window",), following=True)
        self.check_prefix(("window",), following=True, width=12)
        self.check_prefix(("window",), following=True, width=13)

    def test_cross_layer_event_without_prefix(self):
        self.check_prefix(None, following=True)
        self.check_prefix(None, following=True, trailing=True)

    def test_cross_layer_event(self):
        self.check_prefix(("tail2",), following=True)

    def test_cross_layer_trailing_prefetch(self):
        self.check_prefix(("tail2",), following=True, trailing=True)

    def check_prefix(self, policy_args, following=False, trailing=False, width=8):
        policy = lrc.Policy(2 if following else 1, width * 2, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)
        source = np.arange(width * 2 * 16, dtype=np.uint8).reshape(width * 2, 16)
        destination = source[:width].copy()

        def parts(array):
            return [[row.ctypes.data + i for i in (0, 8, 12, 14)] for row in array]

        table = lrc.NativeTransfers(parts(source), parts(destination), [8, 4, 2, 2], 0, "", True)
        initial = np.array(list(range(width)) + [-1] * width, dtype=np.int32)
        pf, final, visible = (initial.copy() for _ in range(3))
        ids = np.zeros((1, width), dtype=np.int64)
        tasks = [
            lrc.native_update_task(policy, table, 0, np.array([[0]]), None, pf, True, 2, (source, destination)),
            lrc.native_update_task(policy, table.fork_stream(0), 0, ids, None, final, False, 2, (source, destination)),
        ]
        signal = np.zeros(3, dtype=np.uint64)
        mode_args = (*policy_args, signal.ctypes.data + 16) if policy_args == ("tail2_w13",) else (policy_args or ())

        def link(snapshot, mode=mode_args):
            return lrc.link_native_parallel_tasks(
                *tasks,
                completed_fastpath=True,
                hit_prefix=(snapshot, signal.ctypes.data, signal.ctypes.data + 8, "", *mode),
            )

        for mode in (("unknown",), (True,), ("tail2", "tail2"), ("tail2_w13",), ("tail2_w13", signal.ctypes.data)):
            with self.assertRaises(ValueError):
                link(visible, mode)

        for invalid in (pf, final, visible[:-1], visible.astype(np.float32)):
            with self.assertRaises(ValueError):
                link(invalid)
        if policy_args is None:
            lrc.link_native_parallel_tasks(*tasks, completed_fastpath=True)
        else:
            link(visible)
        if following:
            second = source[:width].copy()
            dest = lrc.NativeTransfers(parts(source), parts(second), [8, 4, 2, 2], 0, "", True)
            post, result = initial.copy(), initial.copy()
            predicted = np.array([[width]], dtype=np.int64)
            nxt = lrc.native_update_task(policy, dest, 1, predicted, None, post, True, 2, (source, second))
            with self.assertRaises(ValueError):
                lrc.link_native_next_prefetch(tasks[0], nxt)
            with self.assertRaises(ValueError):
                lrc.link_native_next_prefetch(tasks[1], tasks[0])
            lrc.link_native_next_prefetch(tasks[1], nxt)
            with self.assertRaises(ValueError):
                lrc.link_native_next_prefetch(tasks[1], nxt)
            if not trailing:
                consumer = lrc.native_update_task(
                    policy, dest.fork_stream(0), 1, predicted, None, result, False, 2, (source, second)
                )
                lrc.link_native_parallel_tasks(nxt, consumer, completed_fastpath=True)

        for gen, n in enumerate((8, 0, 1, 6, 2, 3, 5, 4, 7), 1):
            signal[0] = gen
            pf[:] = initial
            destination[:] = source[:width]
            ids[0] = np.arange(n, n + width)
            lrc.run_native_update_for_test(tasks[0])
            if following:
                # Exercise both empty producers and empty consumers, including consumer-first scheduling.
                post[:] = initial
                second[:] = source[:width]
                predicted[0, 0] = 0 if n == 2 else width
                errors = []

                def consume(errors=errors):
                    try:
                        lrc.run_native_update_for_test(nxt)
                    except Exception as exc:
                        errors.append(exc)

                worker = threading.Thread(target=consume)
                worker.start()
            lrc.run_native_update_for_test(tasks[1])
            if following:
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                if not trailing:
                    lrc.run_native_update_for_test(consumer)
                    np.testing.assert_array_equal(result, post)
                expert = predicted[0, 0]
                self.assertGreaterEqual(post[expert], 0)
                np.testing.assert_array_equal(second[post[expert]], source[expert])
            if policy_args is None:
                self.assertEqual(signal[1], 0)
                np.testing.assert_array_equal(destination[final[ids[0]]], source[ids[0]])
                continue
            if policy_args == ("window",):
                moved = max(0, n - (1 if width <= 12 else 2))
            elif policy_args == ("adaptive",):
                moved = (0, 0, 1, 2, 3, 4, 5, 5, 6)[n]
            else:
                moved = max(0, n - 2) if policy_args else min(4, max(0, n - 2))
            self.assertEqual(signal[1], gen)
            self.assertEqual(np.flatnonzero(visible >= 0).tolist(), list(range(n, width + moved)))
            self.assertEqual(np.flatnonzero(final >= 0).tolist(), ids[0].tolist())
            np.testing.assert_array_equal(destination[final[ids[0]]], source[ids[0]])
            np.testing.assert_array_equal(visible[visible >= 0], final[visible >= 0])
            if policy_args == ("tail2_w13",):
                self.assertEqual(signal[2], gen)
            if policy_args in (("tail2_prep",), ("tail2_w13",)):
                pending = (visible < 0) & (final >= 0)
                self.assertEqual(pending.sum(), min(2, n))
                np.testing.assert_array_equal(-2 - visible[pending], final[pending])
                np.testing.assert_array_equal(visible[final < 0], -1)
                self.assertTrue((final >= -1).all())
        if policy_args is None:
            return
        lrc.run_native_update_for_test(tasks[0])
        with self.assertRaisesRegex(RuntimeError, "generation"):
            lrc.run_native_update_for_test(tasks[1])
        if following:
            with self.assertRaisesRegex(RuntimeError, "next-prefetch event failed"):
                lrc.run_native_update_for_test(nxt)


if __name__ == "__main__":
    unittest.main()
