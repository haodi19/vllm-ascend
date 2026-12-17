# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape hit/miss routing for native single-card graph decode."""

from dataclasses import replace

import torch


def split_expert_compute(inputs, *, update, after_wait, map_ids, run_stage):
    """Run resident rows between demand publication and wait, then gather in original top-k order.

    Native demand planning protects every requested resident slot. The CPU sees
    the complete request, including hits, and remains the sole cache owner.
    The two gathers of log2phy must be captured on opposite sides of writeback.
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

    def compute_hits():
        old = map_ids(inputs.topk_ids, routing.log2phy, slots)
        # Missing routes sort last, into a dispatch-only bucket with no weight.
        hit_stage.append((old < slots, run_stage(old)))

    update(before_weight_wait=compute_hits)
    if len(hit_stage) != 1:
        raise RuntimeError("expected exactly one resident computation before demand wait")
    hit, (resident, first, _) = hit_stage[0]
    if after_wait is not None:
        after_wait()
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
