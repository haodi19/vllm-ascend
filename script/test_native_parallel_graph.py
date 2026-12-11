# SPDX-License-Identifier: Apache-2.0
"""Small NPU test of two workers/streams, in-flight dependencies and graph replay."""

import argparse
import ctypes
import os
import sys
import time
import traceback
from pathlib import Path


def run(path, completion_mode="stream_sync", completed_fastpath=False):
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
    source = torch.empty((8, 1024 * 1024), dtype=torch.uint8, pin_memory=True)
    for eid in range(8):
        source[eid].fill_(eid + 11)
    destination = source[:4].to("npu")
    # Include transposed, already packed scales as well as weight bytes.
    scales = torch.empty_strided((8, 16, 16), (256, 1, 16), dtype=torch.uint8, pin_memory=True)
    for eid in range(8):
        scales[eid].copy_((torch.arange(256).reshape(16, 16) + eid).to(torch.uint8))
    target_scales = torch.empty_strided((4, 16, 16), (256, 1, 16), dtype=torch.uint8, device="npu")
    target_scales.copy_(scales[:4])
    maps = [torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32).pin_memory() for _ in range(2)]
    device_map = maps[0].to("npu")
    ids = [torch.empty((1, width), dtype=torch.int64, pin_memory=True) for width in (2, 4)]
    device_ids = [torch.tensor([[4, 5]], device="npu"), torch.tensor([[0, 1, 6, 7]], device="npu")]
    states = [torch.zeros(4, dtype=torch.int64, device="npu") for _ in range(2)]
    torch.npu.synchronize()
    table = native.NativeTransfers(
        [[source[e].data_ptr(), scales[e].data_ptr()] for e in range(8)],
        [[destination[s].data_ptr(), target_scales[s].data_ptr()] for s in range(4)],
        [source.shape[1], 256],
        int(loads[0].npu_stream),
        "",
        False,
        *([completion_mode] if completion_mode != "stream_sync" else []),
    )
    policy = native.Policy(1, 8, 32, 0.9, 1.0, 0.5, 0.3, 0.01, True)
    tasks = [
        native.native_update_task(
            policy,
            table if i == 0 else table.fork_stream(int(loads[1].npu_stream)),
            0,
            ids[i].numpy(),
            None,
            maps[i].numpy(),
            i == 0,
            2,
            (source, destination, scales, target_scales, ids, maps),
        )
        for i in range(2)
    ]
    pair = native.link_native_parallel_tasks(*tasks, *([False, True] if completed_fastpath else []))
    sessions, aliases, dones, errors = [], [], [], []

    def forbidden():
        raise RuntimeError("unexpected Python replay callback")

    for task in tasks:
        session = hs.Session(slots=1, backend="acl", device_id=0)
        session.register_task(0, forbidden)
        session.install_native_task(0, task)
        session.start()
        sessions.append(session)
        aliases.append(session.begin_device_access())
        info = session.info()
        if info["done_offset"] != 512 or info["error_offset"] != 520:
            raise RuntimeError("unknown protocol layout")
        dones.append(ctypes.c_uint64.from_address(info["host_address"] + 512))
        errors.append(ctypes.c_uint64.from_address(info["host_address"] + 520))
    events = []  # keep captured event objects alive

    def enqueue():
        ids[0].copy_(device_ids[0], non_blocking=True)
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
        if completed_fastpath:
            # Force the completed branch in this small parity test. Real model
            # execution keeps its original publication/dependency placement.
            compute.wait_event(done)
        ids[1].copy_(device_ids[1], non_blocking=True)
        maps[1].copy_(device_map, non_blocking=True)
        publish(int(compute.npu_stream), aliases[1], states[1].data_ptr())
        wait(int(compute.npu_stream), aliases[1] + 512, states[1].data_ptr())
        compute.wait_event(done)
        device_map.copy_(maps[1], non_blocking=True)
        events.extend((fork, gate, done))

    with torch.npu.stream(compute):
        enqueue()
    compute.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=compute):
        enqueue()
    compute.synchronize()
    if pair.status()["consumed"] != 1:
        raise RuntimeError("capture unexpectedly executed the pair")
    patterns = [([4, 5], [0, 1, 6, 7]), ([2, 3], [2, 3, 6, 7]), ([0, 1], [0, 1, 2, 3])]
    for generation in range(2, 14):
        pf, demand = patterns[generation % len(patterns)]
        device_ids[0].copy_(torch.tensor([pf], device="npu"))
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
        for expert in demand:
            slot = int(maps[1][expert])
            if slot < 0:
                raise RuntimeError("demand expert missing")
            torch.testing.assert_close(destination[slot].cpu(), source[expert], rtol=0, atol=0)
            torch.testing.assert_close(target_scales[slot].cpu(), scales[expert], rtol=0, atol=0)
    graph.reset()
    if completed_fastpath and pair.status()["completed_fastpath_calls"] != 13:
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
    args = parser.parse_args()
    try:
        run(args.library, args.completion_mode, args.completed_fastpath)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # never free buffers still referenced by a failed strict wait
