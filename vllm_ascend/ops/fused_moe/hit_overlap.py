# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape hit/miss routing for native single-card graph decode."""

from dataclasses import replace

import torch

# Match NativeHitPrefix::kPendingBase. Only the private prefix map uses
# these negative values. The committed map retains -1 for absent experts.
_PENDING_BASE = -2


def split_expert_compute(
    inputs,
    *,
    update,
    after_wait,
    map_ids,
    run_stage,
    prepare_merge=False,
    before_wait_tail=None,
    dispatch_tail=None,
    compute_tail=None,
):
    """Run resident rows between demand publication and wait, then gather in original top-k order.

    Native demand planning protects every requested resident slot. The CPU sees
    the complete request, including hits, and remains the sole cache owner.
    With tail preparation, the early snapshot gives both ready and reserved
    slots. Without it, gather missing slots only after final map writeback.
    """
    routing = inputs.routing
    slots = routing.num_local_experts
    if (
        slots <= 0
        or routing.log2phy is None
        or routing.expert_map is not None
        or routing.apply_router_weight_on_input
        or inputs.dynamic_eplb
        or inputs.lora_context is not None
    ):
        raise ValueError("hit overlap requires single-card physical routing without LoRA, EPLB or input weighting")

    hit_stage = []

    def compute_hits(*, prepare_tail=False, wait_w13=None, wait_w2=None, wait_prefix=None):
        if wait_prefix is not None:
            if before_wait_tail is None or prepare_tail or wait_w13 is not None or wait_w2 is not None:
                raise RuntimeError("window scheduling needs next-layer prediction and one prefix wait")
            # The previous prefetch joined before this hook. Prediction uses only
            # the input and next layer's gate. Don't read the stage map yet.
            before_wait_tail()
            wait_prefix()
        if (wait_w13 is None) != (wait_w2 is None) or (prepare_tail and wait_w13 is not None):
            raise RuntimeError("expected a single pair of projection waits")
        if (prepare_tail or wait_w13 is not None) and (
            not prepare_merge or dispatch_tail is None or compute_tail is None
        ):
            raise RuntimeError("tail preparation requires split dispatch and early merge")
        if prepare_merge:
            ids = inputs.topk_ids
            valid = (ids >= 0) & (ids < routing.log2phy.numel())
            address = ids.clamp(min=0, max=routing.log2phy.numel() - 1).long()
            physical = routing.log2phy[address]
            hit = valid & (physical >= 0)
            old = torch.where(hit, physical, slots)
        else:
            old = map_ids(inputs.topk_ids, routing.log2phy, slots)
            hit = old < slots
        # Missing routes sort last, into a dispatch-only bucket with no weight.
        resident, first, first_event = run_stage(old)
        prepared = None
        if prepare_merge:
            # Restore resident rows while H2D runs. Dummy rows can contain NaNs.
            # Keep static shapes even when all or none of the routes hit.
            idx = first.combine_metadata.expanded_row_idx.reshape(-1).abs()
            if resident.size(0) != hit.numel():
                raise RuntimeError("hit overlap needs fixed-size AllGather dispatch")
            resident = torch.where(hit.reshape(-1, 1), torch.index_select(resident, 0, idx.long()), 0)
            identity = torch.arange(hit.numel(), device=idx.device, dtype=idx.dtype)
            prepared = (address, valid & ~hit, identity)
        if before_wait_tail is not None and wait_prefix is None:
            before_wait_tail()
        tail = None
        if wait_w13 is not None:
            wait_w13()
        if prepare_tail or wait_w13 is not None:
            # The slots are fixed by this replay's demand plan. Only permute
            # activations and row indices here, after publishing the next layer.
            pending = valid & (physical <= _PENDING_BASE)
            dispatch = dispatch_tail(torch.where(pending, _PENDING_BASE - physical, slots))
            indices = dispatch.combine_metadata.expanded_row_idx.reshape(-1).abs().long()
            result = compute_tail(dispatch, wait_w2=wait_w2) if wait_w2 is not None else None
            tail = (dispatch, indices, pending, result)
        hit_stage.append((hit, (resident, first, first_event), prepared, tail))

    update(before_weight_wait=compute_hits)
    if len(hit_stage) != 1:
        raise RuntimeError("expected exactly one resident computation before demand wait")
    hit, (resident, first, _), prepared, tail = hit_stage[0]
    if after_wait is not None:
        after_wait()
    if prepared is not None:
        address, needs_load, identity = prepared
        if tail is None:
            final = routing.log2phy[address]
            use_miss = needs_load & (final >= 0)
            missing, second, event = run_stage(torch.where(use_miss, final, slots))
            idx = second.combine_metadata.expanded_row_idx.reshape(-1).abs().long()
        else:
            dispatch, idx, use_miss, result = tail
            # update() has now waited for all weights and written the final map.
            missing, second, event = compute_tail(dispatch) if result is None else result
        if missing.size(0) != hit.numel():
            raise RuntimeError("hit overlap needs fixed-size AllGather dispatch")
        ordered = torch.where(use_miss.reshape(-1, 1), torch.index_select(missing, 0, idx), resident)
        metadata = replace(second.combine_metadata, expanded_row_idx=identity)
        return ordered, metadata, first.group_list + second.group_list, event

    final = map_ids(inputs.topk_ids, routing.log2phy, slots)
    missing, second, event = run_stage(torch.where(hit, slots, final))

    # Each expanded_row_idx maps original (token,k) to sorted row. Select
    # only computed rows; never multiply uninitialized padding by zero.
    routes = hit.numel()
    if resident.size(0) != routes or missing.size(0) != routes:
        raise RuntimeError("hit overlap needs fixed-size AllGather dispatch")
    first_idx = first.combine_metadata.expanded_row_idx.reshape(-1).abs()
    second_idx = second.combine_metadata.expanded_row_idx.reshape(-1).abs()
    indices = torch.where(hit.reshape(-1), first_idx, second_idx + routes)
    ordered = torch.index_select(torch.cat((resident, missing)), 0, indices.long())
    ordered = torch.where((final < slots).reshape(-1, 1), ordered, 0)
    # A single unpermute performs the same weighted reduction as the baseline.
    identity = torch.arange(routes, device=indices.device, dtype=indices.dtype)
    metadata = replace(second.combine_metadata, expanded_row_idx=identity)
    return ordered, metadata, first.group_list + second.group_list, event
