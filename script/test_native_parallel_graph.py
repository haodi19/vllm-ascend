# SPDX-License-Identifier: Apache-2.0
"""Small NPU test of two workers/streams, in-flight dependencies and graph replay."""

import argparse
import ctypes
import os
import sys
import time
import traceback
from pathlib import Path

STALE_MAPPING = -777


def run(
    path,
    completion_mode="stream_sync",
    completed_fastpath=False,
    reuse_plan=False,
    stage_copy=False,
    device_ordered=False,
    vote=False,
    scale_tail=False,
    hit_prefix4=False,
    hit_tail2=False,
    hit_adaptive=False,
    hit_next_event=False,
    hit_prepare_tail=False,
    hit_w13=False,
    hit_window=False,
    next_stage="auto",
):
    if sum((hit_prefix4, hit_tail2, hit_adaptive, hit_window)) > 1:
        raise ValueError("select only one demand prefix policy")
    if hit_w13 and (not hit_next_event or hit_prepare_tail):
        raise ValueError("--hit-w13 requires --hit-next-event without --hit-prepare-tail")
    if hit_prepare_tail and not hit_next_event:
        raise ValueError("--hit-prepare-tail requires --hit-next-event")
    if hit_next_event and (
        hit_adaptive or hit_prefix4 or not completed_fastpath or stage_copy or reuse_plan or device_ordered or vote
    ):
        raise ValueError("--hit-next-event requires direct completed fast path")
    if (hit_w13 or hit_prepare_tail) and not hit_tail2:
        raise ValueError("projection experiments require --hit-tail2")
    if hit_window and not hit_next_event:
        raise ValueError("--hit-window requires --hit-next-event")
    if next_stage != "auto" and not (
        hit_next_event and (hit_tail2 or hit_window) and not hit_prepare_tail and not hit_w13
    ):
        raise ValueError("--next-stage override requires tail2 or window and next event")
    publish_first = hit_window if next_stage == "auto" else next_stage == "before_prefix"
    prefix = hit_prefix4 or hit_tail2 or hit_adaptive or hit_window
    capacity = 8 if hit_tail2 or hit_adaptive or hit_window else 4
    experts = 2 * capacity
    storage_rows = capacity + int(prefix)
    if prefix and (not completed_fastpath or reuse_plan or vote or stage_copy or device_ordered):
        raise ValueError("demand prefix requires direct parallel fast path")
    if scale_tail and not device_ordered:
        raise ValueError("--scale-tail requires --device-ordered")
    if vote and (stage_copy or device_ordered or not completed_fastpath or reuse_plan):
        raise ValueError("--vote requires the direct completed-prefetch fast path")
    if device_ordered and (stage_copy or not completed_fastpath):
        raise ValueError("--device-ordered requires the fast path without --stage-copy")
    if stage_copy and not completed_fastpath:
        raise ValueError("--stage-copy requires --completed-fastpath")
    if reuse_plan and not completed_fastpath:
        raise ValueError("--reuse-plan requires --completed-fastpath")

    import _vllm_ascend_lrc as native
    import torch
    import torch_npu  # noqa: F401
    import vllm_ascend_host_sync as hs

    torch.npu.set_device(0)
    library = ctypes.CDLL(str(path.resolve()))
    publish, wait = library.host_sync_publish_launch, library.host_sync_wait_strict_launch
    for fn in (publish, wait):
        fn.argtypes, fn.restype = [ctypes.c_void_p] * 3, None
    compute, prefetch = torch.npu.Stream(), torch.npu.Stream()
    loads = [torch.npu.Stream(), torch.npu.Stream()]
    source = torch.empty((experts, 1024 * 1024), dtype=torch.uint8, pin_memory=True)
    for eid in range(experts):
        source[eid].fill_(eid + 11)
    storage = source[:storage_rows].to("npu")
    destination = storage[:capacity] if prefix else storage
    # Include transposed, already packed scales as well as weight bytes.
    scales = torch.empty_strided((experts, 16, 16), (256, 1, 16), dtype=torch.uint8, pin_memory=True)
    for eid in range(experts):
        scales[eid].copy_((torch.arange(256).reshape(16, 16) + eid).to(torch.uint8))
    scale_storage = torch.empty_strided((storage_rows, 16, 16), (256, 1, 16), dtype=torch.uint8, device="npu")
    target_scales = scale_storage[:capacity] if prefix else scale_storage
    target_scales.copy_(scales[:capacity])
    maps = [torch.tensor(list(range(capacity)) + [-1] * capacity, dtype=torch.int32).pin_memory() for _ in range(2)]
    device_map = maps[0].to("npu")

    def candidates(pf):
        if vote:
            a, b = pf
            c = (b + 1) % len(source)
            # c has one vote in the warmup and two on selected replays.
            return [[a, c], [b, c if a != 4 else a], [a, b]]
        if not reuse_plan:
            return [pf]
        # Three speculative rows with repeats and one extra candidate beyond cap=2.
        a, b = pf
        c = (b + 1) % len(source)
        return [pf, [b, c], [a, c]]

    initial_demand = list(range(capacity)) if hit_tail2 or hit_adaptive or hit_window else [0, 1, 6, 7]
    device_ids = [torch.tensor(candidates([4, 5]), device="npu"), torch.tensor([initial_demand], device="npu")]
    ids = [torch.empty(t.shape, dtype=torch.int64, pin_memory=True) for t in device_ids]
    # The second row can change which misses win the two-slot budget.
    scores = device_scores = None
    if reuse_plan:
        scores = torch.empty(ids[0].shape, dtype=torch.float32, pin_memory=True)
        device_scores = torch.tensor([[0.2, 0.4], [0.9, 0.8], [0.5, 0.6]], dtype=scores.dtype, device="npu")
    states = [torch.zeros(4, dtype=torch.int64, device="npu") for _ in range(2)]
    torch.npu.synchronize()

    half_scale = scales[0].numel() // 2

    def parts(weight, scale):
        if scale_tail or prefix or hit_next_event:
            return [
                weight.data_ptr(),
                weight.data_ptr() + weight.numel() // 2,
                scale.data_ptr(),
                scale.data_ptr() + half_scale,
            ]
        return [weight.data_ptr(), scale.data_ptr()]

    half = source.shape[1] // 2
    table = native.NativeTransfers(
        [parts(source[e], scales[e]) for e in range(experts)],
        [parts(destination[s], target_scales[s]) for s in range(capacity)],
        [half, half, half_scale, half_scale] if scale_tail or prefix or hit_next_event else [source.shape[1], 256],
        int(loads[0].npu_stream),
        "",
        False,
        *([completion_mode] if completion_mode != "stream_sync" else []),
    )
    policy = native.Policy(2 if hit_next_event else 1, experts, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)
    tasks = [
        native.native_update_task(
            policy,
            table if i == 0 else table.fork_stream(int(loads[1].npu_stream)),
            0,
            ids[i].numpy(),
            scores.numpy() if i == 0 and scores is not None else None,
            maps[i].numpy(),
            i == 0,
            3 if vote else 2,
            (source, destination, scales, target_scales, ids, maps, scores),
        )
        for i in range(2)
    ]
    link_options = [False, True] if completed_fastpath else []
    if reuse_plan:
        link_options.append(True)
    if stage_copy:
        link_options = [False, True, reuse_plan, True]
    if device_ordered:
        link_options = [False, True, reuse_plan, False, True]
    if vote:
        link_options = [False, True, False, False, False, True]
    if scale_tail:
        link_options.extend([False, True])
    options = {}
    if prefix:
        prefix_map = torch.empty_like(maps[1], pin_memory=True)
        ready = torch.zeros_like(states[1])
        visible = torch.empty_like(device_map)
        # An extra immutable dummy row keeps masked gathers away from pending slots.
        first_weights = torch.empty_like(source, device="npu")
        first_scales = torch.empty_like(scales.transpose(1, 2), device="npu")
        demand_session = hs.Session(slots=1, backend="acl", device_id=0)
        options["hit_prefix"] = (
            prefix_map.numpy(),
            demand_session.info()["host_address"],
            ready.data_ptr(),
            str(path.resolve()),
        )
        if hit_w13:
            w13_ready = torch.zeros_like(ready)
            w13_weights = torch.empty_like(first_weights[:, :half])
            scale_rows = half_scale // first_scales.size(2)
            w13_scales = torch.empty_like(first_scales[:, :scale_rows])
            options["hit_prefix"] += ("tail2_w13", w13_ready.data_ptr())
        elif hit_window:
            options["hit_prefix"] += ("window",)
        elif hit_tail2:
            options["hit_prefix"] += ("tail2_prep" if hit_prepare_tail else "tail2",)
        elif hit_adaptive:
            options["hit_prefix"] += ("adaptive",)
        torch.npu.synchronize()
    pair = native.link_native_parallel_tasks(*tasks, *link_options, **options)
    if scale_tail and not pair.scale_tail:
        raise RuntimeError("missing scale tail ordering")
    if vote and not pair.vote_third:
        raise RuntimeError("missing third-candidate voting")
    if device_ordered and not pair.device_ordered:
        raise RuntimeError("missing device event ordering")
    if stage_copy and not pair.stage_demand_copy:
        raise RuntimeError("staged submission missing")
    if reuse_plan and not pair.reuse_plan:
        raise RuntimeError("native pair did not enable plan reuse")
    if hit_next_event:
        # A trailing next-layer prefetch uses its own cache and the same prefetch worker.
        next_weights = destination.clone()
        next_scales = torch.empty_like(target_scales)
        next_scales.copy_(target_scales)
        next_map = maps[0].clone().pin_memory()
        next_ids = torch.tensor([[capacity]], dtype=torch.int64, pin_memory=True)
        next_table = native.NativeTransfers(
            [parts(source[e], scales[e]) for e in range(experts)],
            [parts(next_weights[s], next_scales[s]) for s in range(capacity)],
            [half, half, half_scale, half_scale],
            int(loads[0].npu_stream),
            "",
            False,
        )
        following = native.native_update_task(
            policy,
            next_table,
            1,
            next_ids.numpy(),
            None,
            next_map.numpy(),
            True,
            2,
            (source, scales, next_weights, next_scales, next_map, next_ids),
        )
        native.link_native_next_prefetch(tasks[1], following)
        next_state = torch.zeros_like(states[0])
        torch.npu.synchronize()
    sessions, aliases, dones, errors = [], [], [], []

    def forbidden():
        raise RuntimeError("unexpected Python replay callback")

    for task in tasks:
        ordered_worker = hit_next_event and task is tasks[0]
        if prefix and task is tasks[1]:
            session = demand_session
        else:
            session = hs.Session(slots=2 if ordered_worker else 1, backend="acl", device_id=0)
        session.register_task(0, forbidden)
        if ordered_worker:
            session.register_task(1, forbidden)
            session.install_native_task(1, following)
        session.install_native_task(0, task)
        session.start()
        sessions.append(session)
        aliases.append(session.begin_device_access())
        info = session.info()
        if info["done_offset"] != 512 or info["error_offset"] != 520:
            raise RuntimeError("unknown protocol layout")
        dones.append(ctypes.c_uint64.from_address(info["host_address"] + 512))
        errors.append(ctypes.c_uint64.from_address(info["host_address"] + 520))
    if hit_next_event:
        info = sessions[0].info()
        next_alias = aliases[0] + info["slot_stride"]
        next_host = info["host_address"] + info["slot_stride"]
        dones.append(ctypes.c_uint64.from_address(next_host + info["done_offset"]))
        errors.append(ctypes.c_uint64.from_address(next_host + info["error_offset"]))
    events = []  # keep captured event objects alive

    def enqueue(force_completed):
        ids[0].copy_(device_ids[0], non_blocking=True)
        if scores is not None:
            scores.copy_(device_scores, non_blocking=True)
        maps[0].copy_(device_map, non_blocking=True)
        fork = compute.record_event()
        with torch.npu.stream(prefetch):
            prefetch.wait_event(fork)
            publish(int(prefetch.npu_stream), aliases[0], states[0].data_ptr())
        gate = compute.record_event()
        with torch.npu.stream(prefetch):
            prefetch.wait_event(gate)
            wait(int(prefetch.npu_stream), aliases[0] + 512, states[0].data_ptr())
            done = prefetch.record_event()
        if force_completed:
            compute.wait_event(done)
        ids[1].copy_(device_ids[1], non_blocking=True)
        if not reuse_plan:
            maps[1].copy_(device_map, non_blocking=True)
        publish(int(compute.npu_stream), aliases[1], states[1].data_ptr())
        if prefix or hit_next_event:
            compute.wait_event(done)
        if publish_first:
            publish(int(compute.npu_stream), next_alias, next_state.data_ptr())
        if prefix:
            wait(int(compute.npu_stream), ready.data_ptr(), states[1].data_ptr())
            visible.copy_(prefix_map, non_blocking=True)
            slots = torch.where(visible >= 0, visible, capacity).long()
            first_weights.copy_(storage.index_select(0, slots))
            first_scales.copy_(scale_storage.transpose(1, 2).index_select(0, slots))
        if hit_next_event and not publish_first:
            publish(int(compute.npu_stream), next_alias, next_state.data_ptr())
        if hit_w13:
            wait(int(compute.npu_stream), w13_ready.data_ptr(), states[1].data_ptr())
            pending_slots = torch.where(visible <= -2, -2 - visible, capacity).long()
            w13_weights.copy_(storage[:, :half].index_select(0, pending_slots))
            w13_scales.copy_(scale_storage.transpose(1, 2)[:, :scale_rows].index_select(0, pending_slots))
        wait(int(compute.npu_stream), aliases[1] + 512, states[1].data_ptr())
        if hit_next_event:
            wait(int(compute.npu_stream), next_alias + 512, next_state.data_ptr())
        if not prefix and not hit_next_event:
            compute.wait_event(done)
        device_map.copy_(maps[1], non_blocking=True)
        events.extend((fork, gate, done))

    if reuse_plan:
        # Any attempt to plan from a stale demand map must fail. The paired
        # prefetch mapping is authoritative, including entries with no slot.
        maps[1].fill_(STALE_MAPPING)
    with torch.npu.stream(compute):
        enqueue(force_completed=completed_fastpath)
    compute.synchronize()
    if vote:
        slot4, slot5, slot6 = maps[0][4:7].tolist()
        if min(slot4, slot5) < 0 or slot6 != -1:
            raise RuntimeError("single-row third candidate should have been skipped")
    if reuse_plan:
        if pair.status()["completed_fastpath_calls"] != 1:
            raise RuntimeError("forced completed-prefetch warmup did not use the fast path")
        # With [0,1,2,3] initially resident and cap=2, the second row's
        # experts 5 and 6 outrank expert 4 from the first row.
        slot4, slot5, slot6 = maps[0][4:7].tolist()
        if slot4 != -1 or min(slot5, slot6) < 0:
            raise RuntimeError("multi-row prefetch did not select the two highest-scoring misses")
        torch.testing.assert_close(device_map.cpu(), maps[1], rtol=0, atol=0)
        if STALE_MAPPING in maps[1].tolist():
            raise RuntimeError("completed-prefetch warmup left stale mapping entries")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=compute):
        # Keep the original forced-completion test. Reuse also tests the real
        # order on replay, where demand can arrive while prefetch is in flight.
        enqueue(
            force_completed=completed_fastpath and not (reuse_plan or stage_copy or device_ordered or vote or prefix)
        )
    compute.synchronize()
    if pair.status()["consumed"] != 1:
        raise RuntimeError("capture unexpectedly executed the pair")
    patterns = [([4, 5], [0, 1, 6, 7]), ([2, 3], [2, 3, 6, 7]), ([0, 1], [0, 1, 2, 3])]
    if prefix:
        patterns = [([0, 1], [0, 1, 2, 3]), ([0, 1], [4, 5, 6, 7]), ([4, 5], [4, 5, 6, 7])]
        if hit_tail2:
            low, high = list(range(capacity)), list(range(capacity, experts))
            patterns = [(low[:2], low), (low[:2], high), (high[:2], high)]
        moved_counts = set()
        if hit_adaptive or hit_window:
            # The previous eight distinct requested experts fill the whole cache.
            # Prefetch only resident IDs so we can force both sides of the cutoff.
            patterns = []
            resident = list(range(capacity))
            for misses in (0, 2, 6, 7, 8, 3, 4, 5, 1, 2, 6, 8):
                absent = sorted(set(range(experts)) - set(resident))
                demand = sorted(resident[: capacity - misses] + absent[:misses])
                patterns.append((resident[:2], demand))
                resident = demand
            observed_misses = set()
    for generation in range(2, 14):
        pf, demand = patterns[generation - 2 if hit_adaptive or hit_window else generation % len(patterns)]
        if reuse_plan:
            maps[1].fill_(STALE_MAPPING)
        if hit_next_event:
            next_expert = capacity + generation % capacity
            next_ids.fill_(next_expert)
        device_ids[0].copy_(torch.tensor(candidates(pf), device="npu"))
        device_ids[1].copy_(torch.tensor([demand], device="npu"))
        torch.npu.synchronize()
        with torch.npu.stream(compute):
            graph.replay()
        previous = sys.getswitchinterval()
        try:
            sys.setswitchinterval(60)
            deadline = time.monotonic() + 35
            while (
                any(d.value != generation for d in dones)
                and not any(e.value for e in errors)
                and time.monotonic() < deadline
            ):
                pass  # completion must not require the Python GIL
        finally:
            sys.setswitchinterval(previous)
        if any(e.value for e in errors) or any(d.value != generation for d in dones):
            raise RuntimeError("parallel strict completion failed")
        compute.synchronize()
        torch.testing.assert_close(device_map.cpu(), maps[1], rtol=0, atol=0)
        if reuse_plan and sorted(maps[1].tolist()) != [-1, -1, -1, -1, 0, 1, 2, 3]:
            raise RuntimeError("paired prefetch plan did not fully replace stale mapping")
        if hit_next_event:
            slot = int(next_map[next_expert])
            if slot < 0:
                raise RuntimeError("next-layer prefetch missing after ordered copy")
            torch.testing.assert_close(next_weights[slot].cpu(), source[next_expert], rtol=0, atol=0)
            torch.testing.assert_close(next_scales[slot].cpu(), scales[next_expert], rtol=0, atol=0)
        if prefix:
            missing = sorted(e for e in demand if maps[0][e] < 0)
            shifted = max(0, len(missing) - 2)
            if hit_window:
                observed_misses.add(len(missing))
                shifted = max(0, len(missing) - 1)
            if hit_adaptive:
                observed_misses.add(len(missing))
                shifted = (0, 0, 1, 2, 3, 4, 5, 5, 6)[len(missing)]
            moved_counts.add(shifted)
            expected = maps[1].clone()
            pending = missing[shifted:]
            expected[pending] = -2 - maps[1][pending] if hit_prepare_tail or hit_w13 else -1
            if hit_w13:
                for e in pending:
                    torch.testing.assert_close(w13_weights[e].cpu(), source[e, :half], rtol=0, atol=0)
                    torch.testing.assert_close(w13_scales[e].cpu(), scales[e].T[:scale_rows], rtol=0, atol=0)
            torch.testing.assert_close(visible.cpu(), expected, rtol=0, atol=0)
            for e, slot in enumerate(expected.tolist()):
                if slot >= 0:
                    torch.testing.assert_close(first_weights[e].cpu(), source[e], rtol=0, atol=0)
                    torch.testing.assert_close(first_scales[e].cpu().T, scales[e], rtol=0, atol=0)
        for expert in demand:
            slot = int(maps[1][expert])
            if slot < 0:
                raise RuntimeError("demand expert missing")
            torch.testing.assert_close(destination[slot].cpu(), source[expert], rtol=0, atol=0)
            torch.testing.assert_close(target_scales[slot].cpu(), scales[expert], rtol=0, atol=0)
    graph.reset()
    if (hit_adaptive or hit_window) and observed_misses != set(range(capacity + 1)):
        raise RuntimeError("adaptive graph did not exercise the full miss-count range")
    if prefix and not {0, capacity - (1 if hit_window else 2)} <= moved_counts:
        raise RuntimeError("prefix graph missed empty or nonempty replay")
    if device_ordered and pair.status()["event_waits"] < 2:
        raise RuntimeError("device event not reused across replays")
    if (
        completed_fastpath
        and not (reuse_plan or stage_copy or device_ordered or vote or prefix)
        and pair.status()["completed_fastpath_calls"] != 13
    ):
        raise RuntimeError("completed-prefetch fast path was not exercised on every test replay")
    for session in sessions:
        session.end_device_access(stream_synchronized=True)
        session.stop()
        session.close()
    print(
        "PASS parallel demand graph: 12 replays; strict completion, weight/scale/map parity, GIL-free workers",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--completion-mode", choices=("stream_sync", "stream_query"), default="stream_sync")
    parser.add_argument("--completed-fastpath", action="store_true")
    parser.add_argument("--reuse-plan", action="store_true")
    parser.add_argument("--vote", action="store_true")
    parser.add_argument("--device-ordered", action="store_true")
    parser.add_argument("--scale-tail", action="store_true")
    parser.add_argument("--stage-copy", action="store_true")
    parser.add_argument("--hit-prefix4", action="store_true")
    parser.add_argument("--hit-tail2", action="store_true")
    parser.add_argument("--hit-adaptive", action="store_true")
    parser.add_argument("--hit-next-event", action="store_true")
    parser.add_argument("--hit-window", action="store_true")
    parser.add_argument("--next-stage", choices=("auto", "before_prefix", "after_first"), default="auto")
    parser.add_argument("--hit-w13", action="store_true")
    parser.add_argument("--hit-prepare-tail", action="store_true")
    args = parser.parse_args()
    try:
        run(
            args.library,
            args.completion_mode,
            args.completed_fastpath,
            args.reuse_plan,
            args.stage_copy,
            args.device_ordered,
            args.vote,
            args.scale_tail,
            args.hit_prefix4,
            args.hit_tail2,
            args.hit_adaptive,
            args.hit_next_event,
            args.hit_prepare_tail,
            args.hit_w13,
            args.hit_window,
            args.next_stage,
        )
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # never free buffers still referenced by a failed strict wait
