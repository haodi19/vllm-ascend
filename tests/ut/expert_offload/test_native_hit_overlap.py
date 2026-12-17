# SPDX-License-Identifier: Apache-2.0
"""Run actual split dispatch orchestration with a CPU reference dispatcher and MLP."""

import ast
import importlib.util
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

OPS = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/fused_moe"
spec = importlib.util.spec_from_file_location("hit_overlap", OPS / "hit_overlap.py")
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)


@dataclass(frozen=True)
class Routing:
    log2phy: torch.Tensor
    num_local_experts: int
    expert_map: object = None
    apply_router_weight_on_input: bool = False


@dataclass(frozen=True)
class Metadata:
    expanded_row_idx: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class Dispatch:
    group_list: torch.Tensor
    combine_metadata: Metadata
    hidden_states: torch.Tensor
    group_list_type: int = 1


@dataclass(frozen=True)
class Inputs:
    topk_ids: torch.Tensor
    routing: Routing
    dynamic_eplb: bool = False
    lora_context: object = None
    swiglu_limit: float = 0
    swiglu_alpha: float = 1
    swiglu_beta: float = 0


def methods():
    # Compile the two production functions without importing the Ascend runtime.
    tree = ast.parse((OPS / "moe_comm_method.py").read_text(encoding="utf-8"))
    nodes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name in ("_map_logical_ids_to_phy", "fused_experts_hit_first")
    ]
    stream = SimpleNamespace(record_event=lambda: None)
    scope = dict(
        torch=SimpleNamespace(npu=SimpleNamespace(current_stream=lambda: stream), where=torch.where),
        split_expert_compute=split.split_expert_compute,
        replace=replace,
        build_token_dispatch_input=lambda fused_experts_input, topk_ids: replace(
            fused_experts_input, topk_ids=topk_ids
        ),
        build_mlp_compute_input=lambda **args: args["token_dispatch_output"],
        FusedExpertsResult=SimpleNamespace,
        logger=SimpleNamespace(info_once=lambda message: None),
    )
    exec(compile(ast.Module(nodes, type_ignores=[]), "moe_comm_method.py", "exec"), scope)
    return scope["fused_experts_hit_first"]


@pytest.mark.parametrize(
    "initial",
    [
        [2, 0, 1, -1, -1, -1],
        [-1, -1, -1, 0, 1, 2],
        [2, -1, 1, 0, -1, -1],
    ],
)
def test_split_capture(initial):
    mapping = torch.tensor(initial)
    ids = torch.tensor([[1, 2, 0], [2, 1, 1]])
    weights = torch.tensor([[0.1, 0.2, 0.7], [0.25, 0.125, 0.625]])
    x = torch.tensor([[3.0, 7.0], [2.0, 4.0]])
    inputs = Inputs(
        topk_ids=ids,
        routing=Routing(mapping, 3),
        dynamic_eplb=False,
        lora_context=None,
        swiglu_limit=0,
        swiglu_alpha=1,
        swiglu_beta=0,
    )
    log = []
    seen = []

    def update(*, before_weight_wait):
        log.append("publish")
        before_weight_wait()
        log.append("wait")
        mapping.copy_(torch.tensor([2, 0, 1, -1, -1, -1]))

    def dispatch(*, token_dispatch_input):
        active = token_dispatch_input.topk_ids.flatten()
        assert token_dispatch_input.routing.num_local_experts == 4
        order = torch.argsort(active, stable=True)
        return Dispatch(torch.bincount(active, minlength=4), Metadata(order.argsort().int(), weights), x[order // 3])

    def mlp(out):
        log.append("gmm")
        assert len(out.group_list) == 3
        slots = torch.arange(3).repeat_interleave(out.group_list)
        owners = torch.stack([(mapping == i).nonzero()[0, 0] for i in range(3)])
        selected = owners[slots]
        assert (selected < 3).all()
        seen.extend(selected.tolist())
        result = torch.full_like(out.hidden_states, torch.nan)
        result[: len(slots)] = out.hidden_states[: len(slots)] * (selected[:, None] + 1)
        return result, None

    def combine(hidden_states, combine_metadata):
        log.append("combine")
        assert torch.equal(combine_metadata.expanded_row_idx, torch.arange(6))
        return (hidden_states.view(2, 3, 2) * combine_metadata.topk_weights[:, :, None]).sum(1)

    comm = SimpleNamespace(
        use_fusion_ops=True,
        _apply_mlp=mlp,
        token_dispatcher=SimpleNamespace(token_dispatch=dispatch, token_combine=combine),
    )
    out = methods()(comm, fused_experts_input=inputs, update=update, after_wait=lambda: log.append("prefetch"))
    expected = (x[:, None, :] * (ids[:, :, None] + 1) * weights[:, :, None]).sum(1)
    assert torch.equal(out.routed_out, expected)
    assert sorted(seen) == sorted(ids.flatten().tolist())
    assert torch.equal(out.expert_tokens, torch.tensor([3, 2, 1]))
    assert log == ["publish", "gmm", "wait", "prefetch", "gmm", "combine"]


def test_missing_hook_and_incompatible_mapping_fail():
    inputs = Inputs(torch.tensor([[0]]), Routing(torch.tensor([0]), 1))
    args = dict(update=lambda **kwargs: None, after_wait=None, map_ids=None, run_stage=None)
    with pytest.raises(RuntimeError, match="exactly one"):
        split.split_expert_compute(inputs, **args)
    with pytest.raises(ValueError, match="single-card"):
        split.split_expert_compute(replace(inputs, dynamic_eplb=True), **args)
