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


def methods(split_mlp=None):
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
        unified_apply_mlp=split_mlp,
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
@pytest.mark.parametrize(
    "prepare_merge,prepare_tail,early",
    [
        (merge, tail, early)
        for merge, tail in ((False, False), (True, False), (True, True), (True, "w13"))
        for early in (False, True)
    ]
    + [(True, False, "window")],
)
def test_split_capture(initial, prepare_merge, prepare_tail, early):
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
        if early == "window":
            before_weight_wait(wait_prefix=lambda: log.append("prefix"))
        elif prepare_tail:
            pending = mapping[:3] < 0
            mapping[:3][pending] = -2 - torch.tensor([2, 0, 1])[pending]
            if prepare_tail == "w13":

                def complete():
                    log.append("wait")
                    mapping.copy_(torch.tensor([2, 0, 1, -1, -1, -1]))

                before_weight_wait(wait_w13=lambda: log.append("w13"), wait_w2=complete)
                return
            before_weight_wait(prepare_tail=True)
        else:
            before_weight_wait()
        log.append("wait")
        mapping.copy_(torch.tensor([2, 0, 1, -1, -1, -1]))

    def dispatch(*, token_dispatch_input):
        log.append("dispatch")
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

    def split_mlp(*, mlp_compute_input, before_down):
        log.append("gate")
        before_down()
        return mlp(mlp_compute_input)

    out = methods(split_mlp)(
        comm,
        fused_experts_input=inputs,
        update=update,
        after_wait=lambda: log.append("prefetch"),
        prepare_merge=prepare_merge,
        before_wait_tail=(lambda: log.append("prediction")) if early else None,
    )
    expected = (x[:, None, :] * (ids[:, :, None] + 1) * weights[:, :, None]).sum(1)
    assert torch.equal(out.routed_out, expected)
    assert sorted(seen) == sorted(ids.flatten().tolist())
    assert torch.equal(out.expert_tokens, torch.tensor([3, 2, 1]))
    prefix = ["publish", "dispatch", "gmm"] + (["prediction"] if early else [])
    if early == "window":
        prefix = ["publish", "prediction", "prefix", "dispatch", "gmm"]
    tail = ["dispatch", "wait", "prefetch"] if prepare_tail else ["wait", "prefetch", "dispatch"]
    if prepare_tail == "w13":
        assert log == prefix + ["w13", "dispatch", "gate", "wait", "gmm", "prefetch", "combine"]
    else:
        assert log == prefix + tail + ["gmm", "combine"]


@pytest.mark.parametrize("prepare_merge", [True, False])
def test_padded_ids_are_never_routed_to_real_slots(prepare_merge):
    inputs = Inputs(torch.tensor([[0, -1, 1, 20, 2]]), Routing(torch.tensor([1, -1, -1]), 2))
    seen = []

    def update(*, before_weight_wait):
        before_weight_wait()
        inputs.routing.log2phy[1] = 0

    def stage(ids):
        seen.append(ids.tolist())
        order = ids.flatten().argsort(stable=True)
        values = torch.tensor([[10.0 if len(seen) == 1 else 20.0], *[[torch.nan]] * 4])
        metadata = Metadata(order.argsort().int(), torch.ones(5))
        return values, Dispatch(torch.bincount(ids.flatten())[:2], metadata, values), None

    mapper = methods().__globals__["_map_logical_ids_to_phy"]
    result, _, _, _ = split.split_expert_compute(
        inputs, update=update, after_wait=None, map_ids=mapper, run_stage=stage, prepare_merge=prepare_merge
    )
    assert seen == [[[1, 2, 2, 2, 2]], [[2, 2, 0, 2, 2]]]
    assert result.flatten().tolist() == [10, 0, 20, 0, 0]


@pytest.mark.parametrize("parallel", [False, True])
def test_early_prediction_isolated_until_publication(parallel):
    source = OPS.parents[1] / "expert_offload/expert_offload_manager.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"hit_prefetch_hooks", "trigger_next_layer_prefetch", "_stage_predicted_topk"}
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = dict(
        torch=torch,
        _EXTRA_CTX=SimpleNamespace(capturing=True),
        logger=SimpleNamespace(info_once=lambda msg: None),
    )
    exec(compile(ast.Module(nodes, type_ignores=[]), str(source), "exec"), scope)
    log = []
    native = SimpleNamespace(
        early_prediction=True,
        parallel_demand=parallel,
        pipeline=None,
        prefetch_ids=torch.zeros(1, 2, dtype=torch.int32),
        prefetch_scores=torch.zeros(1, 2),
    )
    mapping = torch.full((3,), -1)
    layer = object()
    next_layer = SimpleNamespace(index=1, log2phy=torch.tensor([1, 0, -1]))
    manager = SimpleNamespace(
        _native_update=native,
        _skip_prefill=False,
        enable_multi_card=False,
        expert_predictor=None,
        offload_config=SimpleNamespace(
            native_hit_early_prediction=True,
            expert_prefetch_enabled=True,
            host_sync_diagnose_prefetch_wait_at_join=True,
        ),
        _host_dispatcher=SimpleNamespace(assert_prefetch_join_complete=lambda: log.append("joined")),
        topk_ids_h=torch.full_like(native.prefetch_ids, 7),
        topk_weights_h=torch.full_like(native.prefetch_scores, 8),
        _prefetch_log2phy_h=mapping,
        _prefetch_log2phy_np=mapping.numpy(),
        moe_layers=[layer, next_layer],
        predict_next_layer_experts_npu=lambda idx, x: (torch.tensor([[0.25, 0.75]]), torch.tensor([[2, 1]])),
        _publish_staged_prefetch=log.append,
    )
    for name in names:
        setattr(manager, name, scope[name].__get__(manager))
    prepare, publish = manager.hit_prefetch_hooks(layer, None)
    with pytest.raises(RuntimeError, match="missing staged"):
        publish()
    prepare()
    assert log == ["joined"]
    assert manager.topk_ids_h.tolist() == [[7, 7]]
    assert manager.topk_weights_h.tolist() == [[8, 8]]
    with pytest.raises(RuntimeError, match="duplicate"):
        prepare()
    publish()
    ids, scores, staged, _, target, index, _ = log[-1]
    assert ids.tolist() == [[2, 1]] and scores.tolist() == [[0.25, 0.75]]
    assert torch.equal(staged, next_layer.log2phy) and target is next_layer and index == 1
    prepare, publish = manager.hit_prefetch_hooks(next_layer, None)
    prepare()
    publish()
    assert len(log) == 3 and log[-1] == "joined"
    if parallel:
        manager.offload_config.native_hit_next_prefetch = True
        manager._host_dispatcher.deferred_prefetch = {}
        with pytest.raises(RuntimeError, match="parallel tail2"):
            manager.hit_prefetch_hooks(layer, None)
        native.hit_tail2 = True
        current = SimpleNamespace(index=0, log2phy=torch.tensor([1, 0, -1]))
        manager.moe_layers[0] = current
        # The unpaired first layer retains its post-wait publication.
        prepare, publish = manager.hit_prefetch_hooks(current, None)
        assert publish is not None
        manager._host_dispatcher.deferred_prefetch[0] = object()
        prepare, publish = manager.hit_prefetch_hooks(current, None)
        manager._host_dispatcher.deferred_prefetch.clear()
        assert publish is None
        prepare()
        assert log[-2] == "joined" and log[-1][4] is next_layer
        assert manager.topk_ids_h.tolist() == [[7, 7]]
        assert manager.topk_weights_h.tolist() == [[8, 8]]
        manager.topk = 2
        native.guard_columns = 1
        native.guard_ids = torch.empty(1, 3, dtype=torch.int32)
        native.guard_scores = torch.empty(1, 3)
        manager.predict_next_layer_experts_npu = lambda idx, x: (
            torch.tensor([[0.5, 0.25, 0.125]]),
            torch.tensor([[2, 1, 0]]),
        )
        extended = manager._stage_predicted_topk(0, None)
        assert extended[0].tolist() == [[2, 1, 0]]
        assert extended[1].tolist() == [[0.5, 0.25, 0.125]]
        assert native.prefetch_ids.tolist() == [[2, 1]]
        assert manager.topk_ids_h.tolist() == [[7, 7]]
        manager._host_dispatcher.deferred_prefetch[1] = object()
        prepare, publish = manager.hit_prefetch_hooks(next_layer, None)
        assert publish is None
        prepare()
        assert log[-1] == "joined"
        manager._host_dispatcher.deferred_prefetch = {0: object()}
        next_layer.log2phy = current.log2phy
        prepare, _ = manager.hit_prefetch_hooks(current, None)
        with pytest.raises(RuntimeError, match="aliases"):
            prepare()
    native.early_prediction = False
    with pytest.raises(RuntimeError, match="separate staging"):
        manager.hit_prefetch_hooks(layer, None)


def test_missing_hook_and_incompatible_mapping_fail():
    inputs = Inputs(torch.tensor([[0]]), Routing(torch.tensor([0]), 1))
    args = dict(update=lambda **kwargs: None, after_wait=None, map_ids=None, run_stage=None)
    with pytest.raises(RuntimeError, match="exactly one"):
        split.split_expert_compute(inputs, **args)
    with pytest.raises(ValueError, match="single-card"):
        split.split_expert_compute(replace(inputs, dynamic_eplb=True), **args)
