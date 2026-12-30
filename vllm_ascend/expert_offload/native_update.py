# SPDX-License-Identifier: Apache-2.0
"""Opt-in, GIL-free graph replay of single-card expert weight updates.

Python prepares immutable buffer descriptors once. Captured MTE tasks then
execute native planning, ACL H2D and completion without calling Python/Torch.
"""

import importlib
import json
from pathlib import Path

PREFETCH_GUARD_COLUMNS = 2
WIDE_GUARD_COLUMNS = 4
GUARD_AUDIT_WORDS = 11  # GuardRanking::Counter, uint64. The first word enables the independent audit.


def guard_counters(directory, *, budget=False, dynamic=False):
    # DynamicCounter adds eligible, reduced and skipped-needed instead of the fixed-cap histogram.
    suffix = 3 if dynamic else (5 * 2 * 4 if budget else 0)
    words = GUARD_AUDIT_WORDS + suffix
    # The coordinator toggles the flag between requests. Do not truncate an
    # existing file on restart or let multiple workers share the writer role.
    numpy = importlib.import_module("numpy")
    with (Path(directory) / "guard_counts.bin").open("x+b") as stream:
        stream.truncate(words * numpy.dtype(numpy.uint64).itemsize)
        return numpy.memmap(stream, mode="r+", dtype=numpy.uint64, shape=(words,))


NPU_BASE_SCALE_FORMATS = frozenset((0, 2))  # ACL_FORMAT_NCHW / ACL_FORMAT_ND, neither is padded.


def validate_native_update_config(config):
    mode = config.get("host_update_backend", "python")
    worker_cpu = config.get("host_sync_worker_cpu", -1)
    dma_cpu = config.get("host_sync_dma_cpu", -1)
    demand_cpu = config.get("host_sync_demand_cpu", -1)
    for cpu in (worker_cpu, dma_cpu, demand_cpu):
        if type(cpu) is not int or cpu < -1:
            raise ValueError("Host CPU IDs must be integers >= -1")
    if worker_cpu >= 0 and config.get("host_sync_backend") != "mte":
        raise ValueError("host_sync_worker_cpu requires MTE")
    if dma_cpu >= 0 and mode != "native_pipeline":
        raise ValueError("host_sync_dma_cpu requires native_pipeline")
    if dma_cpu >= 0 and dma_cpu == worker_cpu:
        raise ValueError("planner and DMA submitter require different CPUs")
    if mode not in ("python", "native", "native_full", "native_pipeline"):
        raise ValueError("host_update_backend must be python, native, native_full or native_pipeline")
    overlap = config.get("native_overlap_input_quant", False)
    if type(overlap) is not bool or (overlap and mode != "native"):
        raise ValueError("native_overlap_input_quant must be boolean and requires native")
    hits = config.get("native_overlap_hits", False)
    if type(hits) is not bool or (hits and (mode != "native" or overlap or config.get("native_reference_serial"))):
        raise ValueError("native_overlap_hits requires native without input overlap or reference mode")
    for key in ("native_hit_prepare_merge", "native_hit_early_prediction"):
        enabled = config.get(key, False)
        if type(enabled) is not bool or (enabled and not hits):
            raise ValueError(f"{key} must be boolean and requires native_overlap_hits")
    if config.get("native_hit_early_prediction") and (
        not config.get("expert_prefetch_enabled") or config.get("expert_predictor", "fate") != "fate"
    ):
        raise ValueError("native_hit_early_prediction requires FATE prefetch")
    parallel = config.get("native_parallel_demand", False)
    completed_fastpath = config.get("native_parallel_completed_fastpath", False)
    if type(completed_fastpath) is not bool or (completed_fastpath and (not parallel or mode != "native")):
        raise ValueError("native_parallel_completed_fastpath requires parallel native demand")
    reuse_plan = config.get("native_parallel_reuse_plan", False)
    if type(reuse_plan) is not bool or (reuse_plan and not completed_fastpath):
        raise ValueError("native_parallel_reuse_plan requires native_parallel_completed_fastpath")
    stage_copy = config.get("native_parallel_stage_copy", False)
    if type(stage_copy) is not bool or (stage_copy and not completed_fastpath):
        raise ValueError("native_parallel_stage_copy requires native_parallel_completed_fastpath")
    ordered = config.get("native_parallel_device_ordered", False)
    vote = config.get("native_parallel_vote_third", False)
    if type(ordered) is not bool or type(vote) is not bool:
        raise ValueError("native event and voting options must be boolean")
    if (ordered or vote) and (not completed_fastpath or stage_copy or (ordered and vote)):
        raise ValueError("select one parallel trial with the completed-prefetch fast path")
    if vote and (config.get("expert_prefetch_num") != 3 or config.get("expert_prefetch_tokens", 1) < 2):
        raise ValueError("third-candidate voting requires multi-row prediction and prefetch cap 3")
    router_scores = config.get("native_prefetch_router_scores", False)
    if type(router_scores) is not bool or (
        router_scores and (not completed_fastpath or config.get("expert_prefetch_tokens", 1) < 2)
    ):
        raise ValueError("native_prefetch_router_scores requires parallel native multi-row prediction")
    sum_scores = config.get("native_prefetch_sum_scores", False)
    if type(sum_scores) is not bool or (
        sum_scores
        and (
            not config.get("native_hit_early_prediction")
            or config.get("expert_prefetch_tokens", 1) < 2
            or router_scores
            or vote
        )
    ):
        raise ValueError("native_prefetch_sum_scores requires early multi-row FATE prediction without router or voting")
    if demand_cpu >= 0 and (not parallel or mode != "native"):
        raise ValueError("host_sync_demand_cpu requires parallel native demand")
    if demand_cpu >= 0 and demand_cpu == worker_cpu:
        raise ValueError("prefetch and demand workers require different CPUs")
    reference = config.get("native_reference_serial", False)
    completion = config.get("native_completion_mode", "stream_sync")
    if completion not in ("stream_sync", "stream_query") or (
        completion != "stream_sync" and (mode != "native" or reference)
    ):
        raise ValueError("native_completion_mode requires stream_sync or stream_query on non-reference native")
    if type(reference) is not bool or (reference and (mode != "native" or overlap or parallel)):
        raise ValueError("native_reference_serial requires native without parallel/input overlap")
    if type(parallel) is not bool:
        raise ValueError("native_parallel_demand must be boolean")
    if parallel and (
        mode != "native"
        or overlap
        or not config.get("expert_prefetch_enabled")
        or config.get("expert_predictor", "fate") != "fate"
    ):
        raise ValueError("native_parallel_demand requires native FATE prefetch without input-quant overlap")
    prefix4 = config.get("native_hit_prefix4", False)
    tail2 = config.get("native_hit_tail2", False)
    event_only = config.get("native_hit_event_only", False)
    window = config.get("native_hit_window", False)
    policies = (prefix4, tail2, config.get("native_hit_adaptive", False), event_only, window)
    if any(type(flag) is not bool for flag in policies) or sum(policies) > 1:
        raise ValueError(
            "native_hit_prefix4, tail2, adaptive, event_only and window must be mutually exclusive booleans"
        )
    if any(policies) and (
        not completed_fastpath
        or not hits
        or not config.get("native_hit_prepare_merge")
        or not config.get("native_hit_early_prediction")
        or config.get("expert_prefetch_num") != 2
        or config.get("expert_prefetch_tokens") != 3
        or config.get("native_prefetch_extra_layers")
        or any((reuse_plan, stage_copy, ordered, vote, router_scores, sum_scores))
        or completion != "stream_sync"
    ):
        raise ValueError(
            "native_hit_prefix4 and other split policies require the parallel2_multi_combo_hits configuration"
        )
    early_publish = config.get("native_hit_next_prefetch", False)
    if type(early_publish) is not bool or (
        early_publish
        and not (
            (tail2 or event_only or window) and parallel and config.get("host_sync_diagnose_prefetch_wait_at_join")
        )
    ):
        raise ValueError("native_hit_next_prefetch requires a supported parallel policy with deferred prefetch join")
    next_event = config.get("native_hit_next_event", False)
    if type(next_event) is not bool or (next_event and not early_publish):
        raise ValueError("native_hit_next_event requires native_hit_next_prefetch")
    prepare_tail = config.get("native_hit_prepare_tail", False)
    if not isinstance(prepare_tail, bool) or (prepare_tail and not (next_event and tail2)):
        raise ValueError("native_hit_prepare_tail requires native_hit_next_event")
    split_w13 = config.get("native_hit_w13", False)
    if not isinstance(split_w13, bool) or (split_w13 and (not next_event or not tail2 or prepare_tail)):
        raise ValueError("native_hit_w13 requires native_hit_next_event without native_hit_prepare_tail")
    guard = config.get("native_prefetch_guard", False)
    if not isinstance(guard, bool) or (
        guard and (not next_event or event_only or prepare_tail or config.get("expert_predictor", "fate") != "fate")
    ):
        raise ValueError("native_prefetch_guard requires tail2 or window with Event and the standard gate predictor")
    if (event_only or window) and not next_event:
        raise ValueError("event_only and window require native_hit_next_event")
    stage = config.get("native_hit_next_stage", "auto")
    if stage not in ("auto", "before_prefix", "after_first") or (
        stage != "auto" and not (guard and (tail2 or window) and not split_w13)
    ):
        raise ValueError("native_hit_next_stage overrides require guarded tail2 or window with Event")
    margin = config.get("native_guard_margin", False)
    width = config.get("native_guard_columns", PREFETCH_GUARD_COLUMNS)
    if type(width) is not int or width not in (PREFETCH_GUARD_COLUMNS, WIDE_GUARD_COLUMNS):
        raise ValueError("native_guard_columns must be 2 or 4")
    if width == WIDE_GUARD_COLUMNS and not margin:
        raise ValueError("four protection columns require guard ranking by margin")
    audit_dir = config.get("native_guard_audit_dir", "")
    if (
        type(margin) is not bool
        or not isinstance(audit_dir, str)
        or ((margin or audit_dir) and not (guard and tail2 and not split_w13 and stage == "auto"))
    ):
        raise ValueError("guard ranking requires native_prefetch_guard with unmodified tail2 and next Event")
    dynamic = config.get("native_guard_dynamic", False)
    if type(dynamic) is not bool or (dynamic and (not margin or width != PREFETCH_GUARD_COLUMNS)):
        raise ValueError("native_guard_dynamic requires margin ranking and two guards")
    extra = config.get("native_prefetch_extra_layers")
    fence = config.get("native_parallel_layer_fence", "off")
    if fence not in ("off", "full", "weights") or (
        fence != "off" and (not extra or not completed_fastpath or stage_copy or ordered or vote)
    ):
        raise ValueError("native_parallel_layer_fence needs extra layers and direct parallel fast path")
    if extra is not None:
        if (
            not isinstance(extra, list)
            or not extra
            or any(type(i) is not int or i < 0 for i in extra)
            or len(set(extra)) != len(extra)
        ):
            raise ValueError("native_prefetch_extra_layers requires unique nonnegative target indices")
        if (
            mode != "native"
            or reference
            or vote
            or not config.get("expert_prefetch_enabled")
            or config.get("expert_predictor", "fate") != "fate"
            or config.get("expert_prefetch_num") != 2
            or config.get("expert_prefetch_tokens", 1) < 2
        ):
            raise ValueError("layer-specific prefetch requires native multi-row FATE with base cap 2")
    if mode == "python":
        return
    required = {
        "host_sync_backend": "mte",
        "cache_policy_backend": "cpp",
        "cache_policy_enabled": True,
        "h2d_backend": "torch",
        "host_sync_load_stream": "ordinary",
    }
    if mode == "native_pipeline" and config.get("expert_predictor", "fate") != "fate":
        raise ValueError("native_pipeline requires FATE prediction")
    for name, value in required.items():
        if config.get(name, value if name in ("h2d_backend", "host_sync_load_stream") else None) != value:
            raise ValueError(f"native updates require {name}={value}")
    incompatible = (
        "enable_multi_card",
        "expert_substitution_enabled",
        "experts_pruning_enabled",
        "expert_trace_enabled",
        "moe_offload_debug",
        "expert_prefetch_wait_timing",
    )
    if any(config.get(key) for key in incompatible):
        raise ValueError(
            "native updates do not support multi-card, substitution/pruning or Python callback diagnostics"
        )
    if bool(config.get("callback_timing_port")) != bool(config.get("callback_mstx_enabled")):
        raise ValueError("native diagnostics require both control port and native MSTX ranges")
    for key, value in config.items():
        if (
            key.startswith("host_sync_diagnose_")
            and value
            and key
            not in (
                "host_sync_diagnose_prefetch_wait_at_join",
                "host_sync_diagnose_graph_dump_dir",
            )
        ):
            raise ValueError(f"native updates cannot combine {key}")
    if config.get("expert_prefetch_enabled") and not config.get("host_sync_diagnose_prefetch_wait_at_join"):
        raise ValueError("native prefetch requires the existing strict wait at consumer join")


def dense_span(shape, strides):
    """Return dense per-slot element count, rejecting holes and aliasing."""
    if len(shape) != len(strides):
        raise ValueError("scale shape/stride rank mismatch")
    expected = 1
    for size, stride in sorted(zip(shape, strides), key=lambda pair: pair[1]):
        if size < 1 or stride < 0:
            raise ValueError("empty/negative-stride scale slot")
        if size == 1:
            continue
        if stride != expected:
            raise ValueError("native scale slot must be dense and non-overlapping")
        expected *= size
    return expected


def allocate_scale_like(allocate, template):
    """Allocate one backing buffer and expose the final dense scale layout."""
    dense_span(template.shape, template.stride())
    buffer = allocate(tuple(template.shape), template.dtype)
    return buffer.as_strided(tuple(template.shape), tuple(template.stride()))


def same_scale_layout(source, destination):
    return tuple(source.shape) == tuple(destination.shape) and all(
        size == 1 or src_stride == dst_stride
        for size, src_stride, dst_stride in zip(destination.shape, source.stride(), destination.stride())
    )


def scale_copy_views(source, destination):
    """Use byte copies for matching dense layouts; retain Tensor copy semantics otherwise.

    Used during native eager/prefill only. Decode replay uses C++ ACL addresses.
    Storage offsets are essential: a prefill expert is a slice of a larger pool.
    """
    if source.dtype != destination.dtype or not same_scale_layout(source, destination):
        return source, destination
    try:
        elements = dense_span(source.shape, source.stride())
    except ValueError:
        return source, destination
    views = []
    for tensor in (source, destination):
        size = elements * tensor.element_size()
        start = tensor.storage_offset() * tensor.element_size()
        storage = tensor.untyped_storage()
        if start < 0 or start + size > storage.nbytes():
            raise ValueError("native scale copy exceeds storage")
        views.append(storage[start : start + size])
    return tuple(views)


def pack_scale(torch, source, destination):
    """Pack logical values into the exact dense physical order of an NPU slot."""
    dense_span(destination.shape, destination.stride())
    if source.device.type != "cpu" or source.numel() != destination.numel():
        raise ValueError("native scale source must be an equal-sized CPU tensor")
    packed = torch.empty_strided(
        tuple(destination.shape),
        tuple(destination.stride()),
        dtype=destination.dtype,
        device="cpu",
        pin_memory=True,
    )
    packed.copy_(source.reshape(destination.shape))
    return packed


def prepare_scale(torch, source, destination, *, require_reuse=False, pinned_source_check=None):
    """Reuse pinned physical bytes when safe; otherwise pack once at startup."""
    elements = dense_span(destination.shape, destination.stride())
    if source.device.type != "cpu" or source.numel() != elements:
        raise ValueError("native scale source must be an equal-sized CPU tensor")
    compatible = same_scale_layout(source, destination) or (source.is_contiguous() and destination.is_contiguous())
    pinned = source.is_pinned() or (pinned_source_check is not None and pinned_source_check(source))
    if source.dtype == destination.dtype and pinned and compatible:
        # data_ptr includes storage_offset. A source may be a view of a slab.
        nbytes = elements * source.element_size()
        offset = source.storage_offset() * source.element_size()
        if offset < 0 or offset + nbytes > source.untyped_storage().nbytes():
            raise ValueError("native scale source range exceeds storage")
        return source, True
    if require_reuse:
        raise ValueError("native MXFP scale was not loaded in final pinned layout; refusing a duplicate bank")
    return pack_scale(torch, source, destination), False


def tensor_layout(tensor):
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.untyped_storage().nbytes(),
    )


class NativeUpdateRuntime:
    def __init__(self, manager, expert_weight):
        # Optional imports: default paths require neither new extension APIs nor ACL.
        self.native = importlib.import_module("_vllm_ascend_lrc")
        self.torch = importlib.import_module("torch")
        self.npu = importlib.import_module("torch_npu")
        if not hasattr(self.native, "native_update_task"):
            raise RuntimeError("rebuild csrc/lrc_policy for native weight updates")
        self.manager = manager
        self.extra_layers = frozenset(getattr(manager.offload_config, "native_prefetch_extra_layers", None) or ())
        if self.extra_layers:
            if max(self.extra_layers) >= len(manager.moe_layers) or manager.topk <= manager.prefetch_topk:
                raise ValueError("layer-specific prefetch exceeds the model's layer count or routing top-k")
            print(f"[MOE-NATIVE] PREFETCH_EXTRA_LAYERS={sorted(self.extra_layers)}", flush=True)
        self.expert_weight = expert_weight
        self.owners = []
        self.tables = []
        self.full_submit = manager.offload_config.host_update_backend in ("native_full", "native_pipeline")
        self.pipeline = None
        self.parallel_demand = getattr(manager.offload_config, "native_parallel_demand", False)
        self.early_prediction = getattr(manager.offload_config, "native_hit_early_prediction", False)
        self.hit_prefix4 = getattr(manager.offload_config, "native_hit_prefix4", False)
        self.hit_tail2 = getattr(manager.offload_config, "native_hit_tail2", False)
        self.hit_event_only = getattr(manager.offload_config, "native_hit_event_only", False)
        self.hit_window = getattr(manager.offload_config, "native_hit_window", False)
        self.hit_next_stage = getattr(manager.offload_config, "native_hit_next_stage", "auto")
        self.hit_adaptive = getattr(manager.offload_config, "native_hit_adaptive", False)
        self.hit_w13 = getattr(manager.offload_config, "native_hit_w13", False)
        self.hit_prepare_tail = getattr(manager.offload_config, "native_hit_prepare_tail", False)
        self.hit_next_event = getattr(manager.offload_config, "native_hit_next_event", False)
        if self.hit_next_event and not hasattr(self.native, "link_native_next_prefetch"):
            raise RuntimeError("rebuild lrc_policy for next-layer copy events")
        self._reported_next_event = False
        self.guard_columns = (
            getattr(manager.offload_config, "native_guard_columns", PREFETCH_GUARD_COLUMNS)
            if getattr(manager.offload_config, "native_prefetch_guard", False)
            else 0
        )
        if self.guard_columns and not hasattr(self.native, "guarded_prefetch_task"):
            raise RuntimeError("rebuild lrc_policy for prefetch guard columns")
        self.guard_margin = getattr(manager.offload_config, "native_guard_margin", False)
        audit_dir = getattr(manager.offload_config, "native_guard_audit_dir", "")
        if (self.guard_margin or audit_dir) and not hasattr(self.native, "configure_guard_ranking"):
            raise RuntimeError("rebuild lrc_policy for guarded prefetch ranking")
        self.guard_dynamic = getattr(manager.offload_config, "native_guard_dynamic", False)
        self.guard_counts = (
            guard_counters(audit_dir, budget=self.guard_margin, dynamic=self.guard_dynamic) if audit_dir else None
        )
        self.route_audit = None
        if audit_dir and (Path(audit_dir) / "mtp_rows.enabled").is_file():
            from vllm_ascend.expert_offload.mtp_row_audit import MtpRowAudit

            self.route_audit = MtpRowAudit(audit_dir, gates=getattr(manager, "_gate_weights_npu", None))
        self.reported_guard_ranking = False
        self.completed_fastpath = getattr(manager.offload_config, "native_parallel_completed_fastpath", False)
        if self.completed_fastpath and not hasattr(
            getattr(self.native, "NativeParallelState", None), "completed_fastpath"
        ):
            raise RuntimeError("rebuild lrc_policy for completed-prefetch fast path")
        self.reuse_plan = getattr(manager.offload_config, "native_parallel_reuse_plan", False)
        self.stage_copy = getattr(manager.offload_config, "native_parallel_stage_copy", False)
        self.device_ordered = getattr(manager.offload_config, "native_parallel_device_ordered", False)
        self.layer_fence = getattr(manager.offload_config, "native_parallel_layer_fence", "off")
        if self.layer_fence != "off" and not hasattr(self.native.NativeParallelState, "scale_tail"):
            raise RuntimeError("rebuild lrc_policy for layer-specific copy ordering")
        self.vote_third = getattr(manager.offload_config, "native_parallel_vote_third", False)
        if (self.device_ordered or self.vote_third) and not hasattr(self.native.NativeParallelState, "vote_third"):
            raise RuntimeError("rebuild lrc_policy for parallel event and voting support")
        if self.stage_copy and not hasattr(self.native.NativeParallelState, "stage_demand_copy"):
            raise RuntimeError("rebuild lrc_policy for staged parallel submission")
        if self.reuse_plan and not hasattr(self.native.NativeParallelState, "reuse_plan"):
            raise RuntimeError("rebuild lrc_policy for parallel prefetch plan reuse")
        self.reference_serial = getattr(manager.offload_config, "native_reference_serial", False)
        self.completion_mode = getattr(manager.offload_config, "native_completion_mode", "stream_sync")
        if self.completion_mode != "stream_sync" and not hasattr(self.native.NativeTransfers, "completion_mode"):
            raise RuntimeError("rebuild lrc_policy for native stream completion query")
        if self.reference_serial and not hasattr(self.native, "native_reference_update_task"):
            raise RuntimeError("rebuild lrc_policy for original serial native reference")
        self.demand_tables = []
        self.descriptors = []
        self.prefill_tables = []
        self.prefill_targets = []
        self._reported_submit = set()
        if self.full_submit and not hasattr(self.native.NativeTransfers, "enqueue_all"):
            raise RuntimeError("rebuild csrc/lrc_policy for native_full submission")
        self.packed_bytes = 0
        self.reused_bytes = 0
        self.replaced_bytes = 0
        self.derived_bytes = 0
        self.targets = []
        self.profiler = None
        if manager.offload_config.callback_mstx_enabled:
            if not hasattr(self.native, "NativeRanges"):
                raise RuntimeError("rebuild csrc/lrc_policy for native profiling")
            self.profiler = self.native.NativeRanges()
        # Drain Torch submissions before switching this load stream to direct ACL
        # on graph replay. Eager warmups still synchronize their Torch copies.
        manager.load_stream.synchronize()
        self.stream = int(manager.load_stream.npu_stream)
        if manager.offload_config.host_update_backend == "native_pipeline":
            if not hasattr(self.native, "NativePipeline"):
                raise RuntimeError("rebuild lrc_policy for native_pipeline")
            dma_cpu = getattr(manager.offload_config, "host_sync_dma_cpu", -1)
            if dma_cpu >= 0:
                if not hasattr(self.native.NativePipeline, "worker_info"):
                    raise RuntimeError("rebuild lrc_policy for pipeline DMA affinity")
                self.pipeline = self.native.NativePipeline(manager.offload_config.host_sync_library, False, dma_cpu)
            else:
                self.pipeline = self.native.NativePipeline(manager.offload_config.host_sync_library, False)
        for layer_idx, layer in enumerate(manager.moe_layers):
            self.tables.append(self._prepare_layer(layer_idx, layer, expert_weight))
        print(
            f"[MOE-NATIVE] COMPLETION mode={self.completion_mode}; strict stream completion; "
            "timeout_ms=30000; applies to graph weight transfers only",
            flush=True,
        )
        if self.parallel_demand or self.early_prediction:
            # Next-layer D2H can run while the demand worker reads its inputs.
            # Only IDs and scores need separation. The mappings already have separate buffers.
            self.prefetch_ids = self.torch.empty_like(manager.topk_ids_h, pin_memory=True)
            self.prefetch_scores = self.torch.empty_like(manager.topk_weights_h, pin_memory=True)
            if self.guard_columns:
                # Hash routing still uses the original contiguous buffers.
                width = manager.topk + self.guard_columns
                if width > manager.num_total_experts:
                    raise ValueError("prefetch protection width exceeds expert count")
                shape = (manager.topk_ids_h.shape[0], width)
                self.guard_ids = self.torch.empty(shape, dtype=manager.topk_ids_h.dtype, device="cpu", pin_memory=True)
                self.guard_scores = self.torch.empty(
                    shape, dtype=manager.topk_weights_h.dtype, device="cpu", pin_memory=True
                )
        if self.parallel_demand:
            if not hasattr(self.native, "link_native_parallel_tasks"):
                raise RuntimeError("rebuild lrc_policy for parallel demand")
            self.demand_stream = self.torch.npu.Stream()
            self.demand_stream.synchronize()
            pointer = int(self.demand_stream.npu_stream)
            self.demand_tables = [table.fork_stream(pointer) for table in self.tables]
            print(
                "[MOE-NATIVE] PARALLEL_DEMAND ready; independent workers/streams; reserved in-flight slots", flush=True
            )
            print(f"[MOE-NATIVE] COMPLETED_PREFETCH_FASTPATH={self.completed_fastpath}", flush=True)
            if self.reuse_plan or manager.prefetch_tokens > 1:
                print(
                    f"[MOE-NATIVE] PARALLEL_REUSE_PLAN={self.reuse_plan} PREDICTION_ROWS={manager.prefetch_tokens}",
                    flush=True,
                )
        elif getattr(manager, "prefetch_tokens", 1) > 1:
            print(f"[MOE-NATIVE] SERIAL_PREDICTION_ROWS={manager.prefetch_tokens}", flush=True)
        if self.full_submit:
            for layer_idx in range(len(self.tables)):
                self.prefill_tables.append(self._prepare_prefill_layer(layer_idx))
            graph_mode = "early-prediction-queued-DMA" if self.pipeline is not None else "existing-native"
            print(f"[MOE-NATIVE] FULL_SUBMIT ready; eager/prefill=registered-ACL; graph={graph_mode}", flush=True)
        print(
            f"[MOE-NATIVE] prepared layers={len(self.tables)} scale_buffer_bytes={self.packed_bytes} "
            f"scale_reused_bytes={self.reused_bytes} scale_replaced_bytes={self.replaced_bytes} "
            f"scale_derived_bytes={self.derived_bytes} scale_duplicate_bytes=0; "
            "graph callbacks=GIL-free; "
            f"eager/prefill={'registered-ACL' if self.full_submit else 'shared-scale-storage'}; "
            "Python callback timers disabled",
            flush=True,
        )
        if self.reference_serial:
            print(
                "[MOE-NATIVE] REFERENCE_SERIAL active; original shared-scale task; expert evidence disabled", flush=True
            )
        print(
            "[MOE-NATIVE] SCALE_MEMORY "
            + json.dumps(
                {
                    "policy": "shared_final_layout_v1",
                    "layers": len(self.tables),
                    "duplicate_bytes": 0,
                    "reused_bytes": self.reused_bytes,
                    "replaced_bytes": self.replaced_bytes,
                    "derived_bytes": self.derived_bytes,
                }
            ),
            flush=True,
        )

    def _prepare_layer(self, index, layer, expert_weight):
        m = self.manager
        experts = m.num_total_experts
        slots = m.num_device_experts_for_layer(index)
        sources = [[] for _ in range(experts)]
        destinations = [[] for _ in range(slots)]
        sizes = []
        targets = {}
        for name in ("w13", "w2"):
            size = getattr(m, f"{name}_expert_size_bytes")
            tensor = expert_weight(layer, f"{name}_weight")
            targets[f"{name}_weight"] = (tensor, tensor_layout(tensor))
            dst = tensor.data.untyped_storage()
            offset = tensor.storage_offset() * tensor.element_size()
            if offset + slots * size > dst.nbytes():
                raise ValueError("native weight destination too small")
            self.owners.append(dst)
            sizes.append(size)
            for slot in range(slots):
                destinations[slot].append(dst.data_ptr() + offset + slot * size)
            for eid in range(experts):
                src = m._expert_src_storage(index, eid, name)
                if src.nbytes() < size:
                    raise ValueError("native weight source too small")
                self.owners.append(src)
                sources[eid].append(src.data_ptr())
        for buffers in (m.scale_cpu_buffers, m.offset_cpu_buffers, m.scale_bias_cpu_buffers):
            for name, layers in buffers.items():
                target = getattr(layer, name, None)
                if target is None or index >= len(layers):
                    continue
                local_ids = [m._shard_local(eid) for eid in range(experts)]
                if local_ids != list(range(experts)) or len(layers[index]) != experts:
                    raise ValueError("native updates require all experts in local CPU buffers")
                # This is the canonical manager list, also used by eager/prefill.
                # If another quantization needs conversion, replace one source
                # at a time instead of retaining a second expert-scale bank.
                cpu_sources = layers[index]
                targets[name] = (target, tensor_layout(target))
                self._add_scale(
                    target, cpu_sources, sources, destinations, sizes, require_reuse=target.dtype == self.torch.uint8
                )
        if hasattr(layer, "w13_weight_scale_fp32"):
            # Match the old runtime .to(float32) on the logical scale values.
            cpu_sources = [
                m.scale_cpu_buffers["w13_weight_scale"][index][m._shard_local(eid)].to(layer.w13_weight_scale.dtype)
                for eid in range(experts)
            ]
            self._add_scale(layer.w13_weight_scale_fp32, cpu_sources, sources, destinations, sizes, derived=True)
            targets["w13_weight_scale_fp32"] = (layer.w13_weight_scale_fp32, tensor_layout(layer.w13_weight_scale_fp32))
        if getattr(self, "hit_w13", False) is True and tuple(targets) != (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            raise ValueError("early W13 requires W13, W2 and their scales in descriptor order")
        self.targets.append(targets)
        self.descriptors.append((sources, sizes, list(targets)))
        extra = (self.completion_mode,) if self.completion_mode != "stream_sync" else ()
        table = self.native.NativeTransfers(sources, destinations, sizes, self.stream, "", False, *extra)
        if self.profiler is not None:
            table.set_profiler(self.profiler)
        return table

    def _prepare_prefill_layer(self, index):
        """Register pool destinations once; reuse the decode source bank exactly."""
        m = self.manager
        pools = {
            "w13_weight": "_prefill_w13",
            "w2_weight": "_prefill_w2",
            "w13_weight_scale": "_prefill_w13_scale",
            "w2_weight_scale": "_prefill_w2_scale",
            "w13_weight_offset": "_prefill_w13_offset",
            "w2_weight_offset": "_prefill_w2_offset",
            "w13_scale_bias": "_prefill_w13_scale_bias",
            "w2_scale_bias": "_prefill_w2_scale_bias",
            "w13_weight_scale_fp32": "_prefill_w13_scale_fp32",
        }
        if not getattr(m, "_prefill_w13", []):
            self.prefill_targets.append({})
            return None
        pool_slot = index % m.num_device_layers
        sources, sizes, names = self.descriptors[index]
        destinations = [[] for _ in sources]
        targets = {}
        for name, size in zip(names, sizes):
            tensor = getattr(m, pools[name])[pool_slot]
            reference = self.targets[index][name][0]
            if tensor.shape[0] != len(sources) or tensor.dtype != reference.dtype:
                raise ValueError(f"native_full prefill shape/dtype mismatch: {name}")
            pool_format = self.npu.get_npu_format(tensor)
            reference_format = self.npu.get_npu_format(reference)
            storage = tensor.untyped_storage()
            start = tensor.storage_offset() * tensor.element_size()
            if name in ("w13_weight", "w2_weight"):
                # NZ uses physical bytes; logical tensor strides are not a byte map.
                if pool_format != reference_format:
                    raise ValueError(
                        f"native_full prefill format mismatch: {name}; decode={reference_format}, prefill={pool_format}"
                    )
                if tuple(tensor.shape[1:]) != tuple(reference.shape[1:]):
                    raise ValueError(f"native_full prefill weight shape mismatch: {name}")
                stride = size
            else:
                # Decode scales may retain ND on a reshaped allocation, while
                # empty_strided allocates the 4-D prefill pool as NCHW. These
                # base formats use the same bytes ONLY with the shape, dense
                # strides, slot spacing and storage checks below satisfied.
                if pool_format not in NPU_BASE_SCALE_FORMATS or reference_format not in NPU_BASE_SCALE_FORMATS:
                    raise ValueError(
                        f"native_full prefill scale format unsupported: {name}; "
                        f"decode={reference_format}, prefill={pool_format}; require base NCHW/ND"
                    )
                if not same_scale_layout(reference[0], tensor[0]):
                    raise ValueError(f"native_full prefill scale layout mismatch: {name}")
                if dense_span(tensor.shape[1:], tensor.stride()[1:]) * tensor.element_size() != size:
                    raise ValueError(f"native_full prefill scale size mismatch: {name}")
                stride = tensor.stride(0) * tensor.element_size()
            if stride < size or start < 0 or start + (len(sources) - 1) * stride + size > storage.nbytes():
                raise ValueError(f"native_full prefill destination outside storage: {name}")
            if index == 0 and pool_format != reference_format:
                print(
                    f"[MOE-NATIVE] PREFILL_SCALE_LAYOUT {name}; decode_format={reference_format}; "
                    f"prefill_format={pool_format}; bytes_per_expert={size}; layout_checks=PASS",
                    flush=True,
                )
            targets[name] = (pools[name], pool_slot, tensor, tensor_layout(tensor))
            self.owners.extend((tensor, storage))
            for eid, row in enumerate(destinations):
                row.append(storage.data_ptr() + start + eid * stride)
        self.prefill_targets.append(targets)
        return self.native.NativeTransfers(sources, destinations, sizes, self.stream, "", False)

    def enqueue_eager(self, layer_idx, loads):
        """Only submission moves to C++; caller keeps its existing synchronization."""
        self._validate_decode_targets(layer_idx, self.manager.moe_layers[layer_idx])
        self.tables[layer_idx].enqueue(loads)
        self._report_submit("eager")

    def enqueue_prefill(self, layer_idx):
        table = self.prefill_tables[layer_idx]
        if table is None:
            raise RuntimeError("native_full prefill pool was not registered")
        for attr, slot, original, layout in self.prefill_targets[layer_idx].values():
            current = getattr(self.manager, attr)[slot]
            if current is not original or tensor_layout(current) != layout:
                raise RuntimeError("native prefill destination changed after registration; restart")
        table.enqueue_all()
        self._report_submit("prefill")

    def _report_submit(self, kind):
        if kind not in self._reported_submit:
            self._reported_submit.add(kind)
            print(f"[MOE-NATIVE] FULL_SUBMIT executed={kind}; no per-expert Python/Tensor submission", flush=True)

    def _add_scale(self, target, cpu_sources, sources, destinations, sizes, *, require_reuse=False, derived=False):
        if self.npu.get_npu_format(target) not in NPU_BASE_SCALE_FORMATS:
            raise ValueError("native scales require base NCHW/ND storage; packed device formats are unsupported")
        if target.shape[0] < len(destinations):
            raise ValueError("native scale destination has too few slots")
        template = target[0]
        elements = dense_span(template.shape, template.stride())
        size = elements * template.element_size()
        if target.stride(0) < elements:
            raise ValueError("native scale expert slots overlap")
        storage_end = target.untyped_storage().data_ptr() + target.untyped_storage().nbytes()
        for slot, row in enumerate(destinations):
            dst = target[slot]
            if dst.data_ptr() + size > storage_end:
                raise ValueError("native scale write exceeds destination storage")
            row.append(dst.data_ptr())
        sizes.append(size)
        self.owners.append(target)
        transport = getattr(getattr(self, "manager", None), "h2d_transport", None)
        pinned_source_check = getattr(transport, "owns_pinned_source", None)
        for eid, src in enumerate(cpu_sources):
            packed, reused = prepare_scale(
                self.torch, src, template, require_reuse=require_reuse, pinned_source_check=pinned_source_check
            )
            cpu_sources[eid] = packed
            self.owners.append(packed)
            if derived:
                # A separate fp32 value is required by this quantization, not a
                # second physical-layout copy of the same scale representation.
                self.derived_bytes += size
                self.packed_bytes += size
            elif reused:
                self.reused_bytes += size
            else:
                self.replaced_bytes += size
            sources[eid].append(packed.data_ptr())

    def _validate_decode_targets(self, index, layer):
        if not 0 <= index < len(self.tables):
            raise ValueError("native layer was not prepared at finalization; cannot capture unregistered buffers")
        if layer is not self.manager.moe_layers[index]:
            raise ValueError("native layer identity mismatch")
        for name, (original, layout) in self.targets[index].items():
            current = self.expert_weight(layer, name) if name in ("w13_weight", "w2_weight") else getattr(layer, name)
            if current is not original or tensor_layout(current) != layout:
                raise RuntimeError("native destination changed after registration; restart with rebuilt descriptors")

    def task(self, args):
        if len(args) not in (6, 9) or (len(args) == 9 and (args[6] or args[8] is not None)):
            raise ValueError("unsupported native callback arguments")
        ids, mapping, layer, index, scores, prefetch = args[:6]
        self._validate_decode_targets(index, layer)
        for tensor in (ids, scores):
            if tensor is not None and (tensor.device.type != "cpu" or not tensor.is_pinned()):
                raise ValueError("native request buffers must be pinned CPU tensors")
        factory = (
            self.native.native_reference_update_task
            if getattr(self, "reference_serial", False)
            else self.native.native_update_task
        )
        extra = ()
        if prefetch and getattr(self, "guard_columns", 0) and ids.shape[1] != self.manager.topk:
            if ids.shape[1] != self.manager.topk + self.guard_columns or scores is None:
                raise ValueError("invalid guarded prefetch descriptor")
            factory = self.native.guarded_prefetch_task
            extra = (self.guard_columns,)
        task = factory(
            self.manager.cache_policy._native,
            self.demand_tables[index]
            if getattr(self, "parallel_demand", False) and not prefetch
            else self.tables[index],
            index,
            ids.numpy(),
            scores.numpy() if scores is not None else None,
            mapping,
            prefetch,
            # The task index identifies the destination layer. Freeze its cap at capture time.
            self.manager.prefetch_topk + int(prefetch and index in self.extra_layers),
            # Keep manager, staging tensors, source and destination storage alive
            # until Session.close() retires the registered capsules with the GIL.
            (self, ids, scores, mapping),
            *extra,
        )

        if not prefetch and getattr(self, "route_audit", None) is not None:
            self.native.configure_demand_audit(task, self.route_audit.arena)
        if extra and (getattr(self, "guard_margin", False) or getattr(self, "guard_counts", None) is not None):
            dynamic = getattr(self, "guard_dynamic", False)
            if dynamic:
                self.native.configure_guard_ranking(task, self.guard_margin, self.guard_counts, True)
            else:
                self.native.configure_guard_ranking(task, self.guard_margin, self.guard_counts)
            if not self.reported_guard_ranking:
                print(f"[MOE-NATIVE] GUARD_MARGIN={self.guard_margin}", flush=True)
                print(f"[MOE-NATIVE] GUARD_COLUMNS={self.guard_columns}", flush=True)
                if dynamic:
                    print("[MOE-NATIVE] GUARD_DYNAMIC=True", flush=True)
                self.reported_guard_ranking = True
        return task

    def update_parallel(self, index, ids, scores, device_mapping, *, before_weight_wait=None):
        """Capture demand publication at routing readiness, before prefetch join.

        The prefetch stream still waits behind the compute gate to avoid polling
        monopolizing device resources. Hit-first computation additionally needs
        the post-prefetch mapping before the final demand mapping arrives.
        """
        manager = self.manager
        stream = self.torch.npu.current_stream()
        prefetch = manager._host_dispatcher
        demand = manager._parallel_demand_dispatcher
        paired_task = None
        record = prefetch.deferred_prefetch.get(index)
        if record is not None:
            token = record[0]
            slot = prefetch.deferred_waits[token][1]
            paired_task = prefetch.native_tasks[slot]
        done = prefetch.finish_prefetch_at_join(stream, index, parallel_demand=before_weight_wait is None)
        if (done is None) != (paired_task is None):
            raise RuntimeError("parallel demand lost its prefetch dependency")
        with manager._prefetch_state_lock:
            if index in manager._prefetch_layer_npu_event:
                raise RuntimeError("unexpected eager prefetch in parallel graph capture")
        rows = ids.shape[0]
        ids_host = manager.topk_ids_h[:rows]
        ids_host.copy_(ids, non_blocking=True)
        scores_host = None
        if scores is not None and manager.offload_config.cache_router_weight != 0:
            scores_host = manager.topk_weights_h[:rows]
            scores_host.copy_(scores.to(dtype=self.torch.float32), non_blocking=True)
        # Paired demand overwrites every entry from this replay's prefetch
        # snapshot under the pair mutex. Unpaired layers still need the D2H.
        # Never read device_mapping concurrently with the prefetch H2D.
        if paired_task is None or (before_weight_wait is None and not getattr(self, "reuse_plan", False)):
            manager.log2phy_h.copy_(device_mapping, non_blocking=True)
        args = (ids_host, manager.log2phy_np, manager.moe_layers[index], index, scores_host, False)
        demand.parallel_prefetch_task = paired_task
        if before_weight_wait is None:
            demand.launch(stream, None, args)
            if done is not None:
                stream.wait_event(done)
        else:
            window = paired_task is not None and getattr(self, "hit_window", False)
            prefix = paired_task is not None and (
                window
                or getattr(self, "hit_prefix4", False)
                or getattr(self, "hit_tail2", False)
                or getattr(self, "hit_adaptive", False)
            )
            ordered = paired_task is not None and getattr(self, "hit_next_event", False)
            stage = getattr(self, "hit_next_stage", "auto")
            publish_first = prefix and (window if stage == "auto" else stage == "before_prefix")
            demand_slot = demand.next_slot if prefix or ordered else None

            def compute_hits(*, wait_w13=None, wait_w2=None):
                # Publish demand first. Only the GMM reads prefetched weights.
                if done is not None:
                    stream.wait_event(done)
                if prefix and not publish_first:
                    demand.wait_hit_prefix(stream, demand_slot, device_mapping)
                if ordered:
                    next_slot = prefetch.next_slot
                if ordered and stage != "auto" and not self._reported_next_event:
                    print(f"[MOE-NATIVE] HIT_NEXT_STAGE={stage}", flush=True)
                if publish_first:
                    before_weight_wait(wait_prefix=lambda: demand.wait_hit_prefix(stream, demand_slot, device_mapping))
                elif wait_w13 is not None:
                    before_weight_wait(wait_w13=wait_w13, wait_w2=wait_w2)
                    if not self._reported_next_event:
                        print("[MOE-NATIVE] HIT_W13_CAPTURED", flush=True)
                elif ordered and getattr(self, "hit_prepare_tail", False):
                    before_weight_wait(prepare_tail=True)
                    if not self._reported_next_event:
                        print("[MOE-NATIVE] HIT_PREPARE_TAIL_CAPTURED", flush=True)
                else:
                    before_weight_wait()
                if ordered and prefetch.next_slot != next_slot:
                    # Both native capsules are installed during capture, before any replay.
                    # A skipped prediction or the last layer has no edge to retire.
                    pending = prefetch.deferred_prefetch.get(index + 1)
                    if (
                        prefetch.next_slot != next_slot + 1
                        or pending is None
                        or prefetch.deferred_waits[pending[0]][1] != next_slot
                    ):
                        raise RuntimeError("unexpected next-layer prefetch capture slot")
                    self.native.link_native_next_prefetch(
                        demand.native_tasks[demand_slot], prefetch.native_tasks[next_slot]
                    )
                    if not self._reported_next_event:
                        print("[MOE-NATIVE] HIT_NEXT_EVENT_CAPTURED", flush=True)
                        self._reported_next_event = True

            if prefix and getattr(self, "hit_w13", False) is True:
                demand.launch(stream, None, args, before_wait=compute_hits, split_w13=True)
            else:
                demand.launch(stream, None, args, before_wait=compute_hits)
        device_mapping.copy_(manager.log2phy_h, non_blocking=True)
