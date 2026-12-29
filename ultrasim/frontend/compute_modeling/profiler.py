# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The op-call profiler behind `ultrasim calibrate --type gpu`: each op call a simulation priced
and the tables do not hold (`UnprofiledOpCallRecorder`) replayed on seeded tensors on the
given cards of the host (`build_op_call_replay`), one worker process a card, and merged into one run
of the GPU's table, `operators/<gpu>/<run id>/`, under its key template (`build_key_templates`,
`merge_profiled_rows`).

A call is measured kernel-only (3 warmup calls, then 5 calls each in a profiler scope: the GPU
kernels launched inside it, their count the same on every call or the call refused; the L2 flushed
before each timed call of an attention op or a TE permutation launch, whose replay holds one
argument set (`is_l2_flushed`), other calls on argument sets rotated past twice the L2; median),
and, where a simulation reads it from a CUDA graph's replay, graph-replay. No mode times the host's
issue: a step prices it by the host-issue law (`serving.vllm.step.issue_bound_ms`). Every call is
one gpu's GPU kernels: no collective is timed or modelled here."""

from __future__ import annotations

import bisect
import collections
import contextlib
import dataclasses
import fractions
import itertools
import json
import math
import multiprocessing
import os
import queue
import statistics
import tempfile
import time
import traceback
from pathlib import Path

from ultrasim.frontend.compute_modeling.pricing import GRAPH_MODE
from ultrasim.frontend.host_cards import select_cards
from ultrasim.paths import data_dir

VLLM_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "logprobs": 0,
    "logprobs_mode": "processed_logprobs",
}
CONFIGS = data_dir() / "models"
WARMUP_CALLS = 3
TIMED_CALLS = 5
CHUNK_POINTS = 64
PRIME_KERNELS = 8
BLOCK_TOKENS = 16
SEED = 0
# the most kernels a graph held that never crashed `cuGraphLaunch` under torch.profiler's CUPTI
# tracing: the crash follows a graph's kernels, not its calls
GRAPH_MAX_KERNELS = 2048
# where the caching allocator starts a block (`_rotated_launch`)
ALLOCATOR_ALIGNMENT_BYTES = 512


def hf_config(model: str) -> dict:
    """A model: a config.json path, or a name under data/models."""
    path = Path(model)
    if not path.exists():
        path = CONFIGS / f"{model}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _local_slots(spec: dict) -> int:
    """The routing slots (tokens × topk) that land on the rank's experts under uniform routing."""
    return round(spec["tokens"] * spec["topk"] * spec["local_experts"] / spec["global_experts"])


def expert_loads(slots: int, k: int, tokens: int) -> list[int]:
    """The k hit experts' loads, `slots` in all, as a uniform draw spreads them: one hit expert's
    load is Binomial(slots, 1/k) given at least one, and its quantiles at Blom's positions (j − 3/8)
    / (k + 1/4), j = 1..k, stand for the sorted loads' expectations. An expert holds at most one
    slot of a token; the rounding residual is settled on the largest loads.
    """
    if k == 1:
        return [slots]
    mean = slots / k
    deviation = math.sqrt(slots * (1 / k) * (1 - 1 / k))
    low = max(1, math.floor(mean - 12 * deviation))
    high = min(slots, math.ceil(mean + 12 * deviation))
    log_hit = math.log(1 / k)
    log_miss = math.log1p(-1 / k)
    masses = []
    for load in range(low, high + 1):
        log_choose = math.lgamma(slots + 1) - math.lgamma(load + 1) - math.lgamma(slots - load + 1)
        masses.append(math.exp(log_choose + load * log_hit + (slots - load) * log_miss))
    total = sum(masses)
    loads = []
    below = 0.0
    index = 0
    for j in range(1, k + 1):
        position = (j - 0.375) / (k + 0.25) * total
        while below + masses[index] < position and index < len(masses) - 1:
            below += masses[index]
            index += 1
        loads.append(min(tokens, low + index))
    residual = slots - sum(loads)
    step = 1 if residual > 0 else -1
    index = k - 1
    while residual != 0:
        if 1 <= loads[index] + step <= tokens:
            loads[index] += step
            residual -= step
        index = (index - 1) % k
    return loads


def moe_routing(spec: dict):
    """A fused_moe point's top-k ids (tokens × topk, int32), built so that exactly `experts_hit`
    local experts are hit: the local slots dealt to local experts 0..k−1 at `expert_loads`, each
    expert's slots striped over the tokens in turn; the other slots to the non-local experts in
    turn; a token's ids distinct. A `balanced` point takes its routing's ids
    (`balanced_expert_ids`)."""
    import torch

    from ultrasim.frontend.serving.vllm.ops import balanced_expert_ids

    tokens, topk, local, total = (
        spec["tokens"],
        spec["topk"],
        spec["local_experts"],
        spec["global_experts"],
    )
    if spec.get("routing") == "balanced":
        return torch.tensor(balanced_expert_ids(tokens, total, topk), dtype=torch.long)
    experts_hit = spec["experts_hit"]
    local_slots = max(experts_hit, _local_slots(spec))
    loads = expert_loads(local_slots, experts_hit, tokens)
    by_slot = [expert for expert, load in enumerate(loads) for _ in range(load)]
    rows = [[] for _ in range(tokens)]
    for slot, expert in enumerate(by_slot):
        rows[slot % tokens].append(expert)
    other_dealt = 0
    for row in rows:
        for _ in range(topk - len(row)):
            row.append(local + other_dealt % (total - local))
            other_dealt += 1
    # torch.long, as the uniform routing simulator draws them: the align and the sort launch their
    # <long> kernels
    return torch.tensor(rows, dtype=torch.long)


def _make_fused_moe(spec: dict):
    # The `moe_forward` call the trace records, its routing draw aside (a harness cost): the
    # model's own FusedMoE layer, whose quant method's kernel launches the align, experts and
    # finalize in situ. The routing kernels sit outside the layer in situ; the ids are built,
    # not drawn, so the row is one hit count. A monolithic kernel (MXFP4 on vLLM's Triton
    # backend) routes inside itself: it is timed as vLLM's MoE runner calls it, its quant config
    # built first, on router logits whose top-k is the built ids, with vLLM's uniform draw (which
    # would replace them) off.
    import torch
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))
    layer = _moe_layer(spec)[0]
    expert_inputs = _randn(spec["tokens"], spec["hidden"])
    ids = moe_routing(spec).cuda()
    if layer.quant_method.is_monolithic:
        layer.ensure_moe_quant_config_init()
        router_logits = (
            torch.zeros((spec["tokens"], spec["global_experts"]), dtype=torch.bfloat16)
            .cuda()
            .scatter_(1, ids, 1.0)
        )

        def monolithic():
            drawn = os.environ.pop("VLLM_MOE_ROUTING_SIMULATION_STRATEGY", None)
            try:
                return layer.quant_method.apply_monolithic(
                    layer=layer, x=expert_inputs, router_logits=router_logits
                )
            finally:
                if drawn is not None:
                    os.environ["VLLM_MOE_ROUTING_SIMULATION_STRATEGY"] = drawn

        return monolithic
    weights = torch.full(
        (spec["tokens"], spec["topk"]), 1 / spec["topk"], dtype=torch.float32
    ).cuda()
    return lambda: layer.quant_method.apply(
        layer=layer,
        x=expert_inputs,
        topk_weights=weights,
        topk_ids=ids,
        shared_experts_input=None,
    )


def _make_copy(spec: dict):
    # One elementwise kernel reading and writing tokens x hidden, as the engines' casts,
    # gathers and strided copies are; torch runs a same-dtype copy_ whose tensors are
    # contiguous (one row always is) as a memcpy, which is no kernel.
    import torch

    tokens, hidden = spec["tokens"], spec["hidden"]
    sets = _cold_buffers([(tokens, hidden), (tokens, hidden)])

    def copy():
        source, target = next(sets)
        return torch.mul(source, 1, out=target)

    return copy


def _make_moe_routing_draw(spec: dict):
    """vLLM's forced-routing draw on router logits of the spec's tokens and experts, as a launch
    that sets `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` runs it once a MoE layer."""
    import torch
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
        RoutingSimulator,
    )

    logits = _randn(spec["tokens"], spec["experts"], dtype=torch.bfloat16)
    return lambda: RoutingSimulator.simulate_routing(
        hidden_states=logits,
        router_logits=logits,
        strategy_name="uniform_random",
        top_k=spec["topk"],
    )


def _make_kv_cache_update(spec: dict):
    # the kernel `vllm::unified_kv_cache_update` launches: the step's new keys and values into
    # their slots
    import torch
    from vllm import _custom_ops

    tokens, kv_heads, head_dim = spec["tokens"], spec["kv_heads"], spec["head_dim"]
    blocks = -(-tokens // BLOCK_TOKENS)
    key_cache = torch.empty(
        blocks, BLOCK_TOKENS, kv_heads, head_dim, dtype=_cache_dtype(spec), device="cuda"
    )
    value_cache = torch.empty_like(key_cache)
    key, value = _randn(tokens, kv_heads, head_dim), _randn(tokens, kv_heads, head_dim)
    slot_mapping = torch.arange(tokens, device="cuda")
    scale = torch.ones((), dtype=torch.float32, device="cuda")
    return lambda: _custom_ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", scale, scale
    )


def _make_mla_kv_cache_update(spec: dict):
    # the kernel `vllm::unified_mla_kv_cache_update` launches: each new token's latent and
    # rotary key into its slot
    import torch
    from vllm import _custom_ops

    tokens, latent, rope = spec["tokens"], spec["kv_lora_rank"], spec["qk_rope_head_dim"]
    blocks = -(-tokens // BLOCK_TOKENS)
    kv_cache = torch.empty(
        blocks, BLOCK_TOKENS, latent + rope, dtype=_cache_dtype(spec), device="cuda"
    )
    kv_c, k_pe = _randn(tokens, latent), _randn(tokens, rope)
    slot_mapping = torch.arange(tokens, device="cuda")
    scale = torch.ones((), dtype=torch.float32, device="cuda")
    return lambda: _custom_ops.concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slot_mapping, "auto", scale
    )


def _replay_strides(shape: list, stride: list | None, scaled_shape: list) -> list:
    """The strides a replayed tensor of `scaled_shape` takes: its recorded ones, recomputed when
    they lay the recorded `shape` out densely in some order of its axes (contiguous, transposed);
    contiguous when none was recorded."""
    if stride is None:
        stride = [math.prod(shape[axis + 1 :]) for axis in range(len(shape))]
    order = sorted(range(len(shape)), key=lambda axis: (-stride[axis], axis))
    dense, expected = True, 1
    for axis in reversed(order):
        if shape[axis] > 1 and stride[axis] != expected:
            dense = False
        expected *= shape[axis]
    if not dense or shape == scaled_shape:
        return list(stride)
    found, expected = [0] * len(shape), 1
    for axis in reversed(order):
        found[axis] = expected
        expected *= scaled_shape[axis]
    return found


def _index_bounds(schema, positional: list, keywords: dict) -> dict:
    """{argument name or (name, position): the extent its integer values index} of an aten call:
    an `index`/`indices` tensor along `dim` of its `self`, `input` or `weight` (dim 0 without a
    `dim`), each tensor of an `indices` list along its own position's axis."""
    named = dict(zip((argument.name for argument in schema.arguments), positional))
    named.update(keywords)
    base = next(
        (named[name] for name in ("self", "input", "weight") if isinstance(named.get(name), dict)),
        None,
    )
    if base is None or "shape" not in base:
        return {}
    extents = base["shape"]
    bounds = {}
    for name in ("index", "indices"):
        value = named.get(name)
        if isinstance(value, list):
            for position, each in enumerate(value):
                if isinstance(each, dict) and position < len(extents):
                    bounds[name, position] = extents[position]
        elif isinstance(value, dict) and extents:
            dim = named.get("dim", 0)
            bounds[name] = extents[dim if isinstance(dim, int) else 0]
    return bounds


def _replayed_tensor(encoded: dict, rows, generator, bound):
    """A seeded tensor of a recorded one (`pricing.get_op_call_key`'s tensor): its leading extent
    `rows` scaled (rows a (recorded, replayed) pair, or None), at its strides; floating values
    normal, booleans fair, integers below `bound` (2 when it indexes nothing)."""
    import torch

    dtype = getattr(torch, encoded["dtype"])
    shape = list(encoded["shape"])
    scaled = [rows[1], *shape[1:]] if rows is not None and shape and shape[0] == rows[0] else shape
    stride = _replay_strides(shape, encoded["stride"], scaled)
    elements = (
        0
        if any(extent == 0 for extent in scaled)
        else 1 + sum((extent - 1) * step for extent, step in zip(scaled, stride))
    )
    if dtype.is_floating_point or dtype.is_complex:
        flat = torch.randn(elements, generator=generator, device="cuda").to(dtype)
    elif dtype == torch.bool:
        flat = torch.randint(0, 2, (elements,), generator=generator, device="cuda").bool()
    else:
        high = max(int(bound or 2), 1)
        flat = torch.randint(0, high, (elements,), generator=generator, device="cuda").to(dtype)
    return torch.as_strided(flat, scaled, stride)


# The most argument sets a replay rotates over: a set of under 2 × L2 / REPLAY_SETS bytes is read
# warm, a few cache lines a call, against the thousands of views its full rotation would take.
REPLAY_SETS = 65536


def _pooled_sets(first: tuple) -> tuple[list, int]:
    """`first`'s argument set and its copies, `_cold_sets` of them up to REPLAY_SETS: each tensor's
    storage repeated in one pool a tensor, each set its views at the next copy, as `_cold_views`
    lays out a maker's buffers, since a set of separate tensors would take as many allocations;
    with one set's bytes. A set past twice the L2 is the only set, and is `first` itself."""
    import torch
    from torch.utils._pytree import tree_flatten, tree_unflatten

    leaves, layout = tree_flatten(first)
    tensors = [index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
    bases = [
        leaves[index]._base if leaves[index]._base is not None else leaves[index]
        for index in tensors
    ]
    set_bytes = sum(base.untyped_storage().nbytes() for base in bases)
    count = min(_cold_sets(max(set_bytes, 1)), REPLAY_SETS)
    if count == 1:
        return [first], set_bytes
    pools = [base.reshape(-1).repeat(count) for base in bases]
    sets = []
    for copy in range(count):
        found = list(leaves)
        for index, base, pool in zip(tensors, bases, pools):
            leaf = leaves[index]
            found[index] = torch.as_strided(
                pool, leaf.shape, leaf.stride(), copy * base.numel() + leaf.storage_offset()
            )
        sets.append(tree_unflatten(found, layout))
    return sets, set_bytes


def _randn(*size, dtype=None, **kwargs):
    import torch

    return torch.randn(*size, dtype=dtype or torch.bfloat16, device="cuda", **kwargs)


def _by_parameter(function, **values):
    """`function` called with the entries of `values` its signature names: TE's permutation wrappers
    gained the fp8 padding arguments between 2.12.0.dev0 and the release."""
    import inspect

    names = inspect.signature(function).parameters
    return function(**{name: value for name, value in values.items() if name in names})


def _routing_map(tokens: int, experts: int, topk: int):
    """Uniform routing: token t takes experts (t + j) mod experts."""
    import torch

    ids = (
        torch.arange(tokens, device="cuda")[:, None] + torch.arange(topk, device="cuda")[None, :]
    ) % experts
    return torch.zeros(tokens, experts, dtype=torch.bool, device="cuda").scatter_(1, ids, True)


def _row_id_map_launch(spec: dict):
    """The arguments of `make_row_id_map`'s three launches (TE 2.12 `pytorch/triton/permutation.py`)
    at (tokens, experts): the routing map, the row-id map, the pass-1 workspace, the block size and
    the grids.
    """
    import torch
    import triton

    tokens, experts = spec["tokens"], spec["experts"]
    routing_map = _routing_map(tokens, experts, spec["topk"])
    row_id_map = torch.empty((tokens, experts * 2 + 1), dtype=torch.int32, device="cuda")
    block = 1024
    grid = (experts, triton.cdiv(tokens, block))
    workspace = torch.empty(grid, dtype=torch.int32, device="cuda")
    return routing_map, row_id_map, workspace, block, grid


def _make_moe_row_id_map_1(spec: dict):
    """TE's triton `_row_id_map_pass_1_kernel` (`transformer_engine.common.triton.permutation`) at
    (tokens, experts, hidden), `make_row_id_map`'s first launch."""
    from transformer_engine.common.triton.permutation import _row_id_map_pass_1_kernel

    routing_map, row_id_map, workspace, block, grid = _row_id_map_launch(spec)
    return lambda: _row_id_map_pass_1_kernel[grid](
        routing_map,
        spec["tokens"],
        routing_map.stride(0),
        routing_map.stride(1),
        row_id_map.stride(0),
        row_id_map.stride(1),
        row_id_map,
        workspace,
        block,
    )


def _make_moe_row_id_map_2(spec: dict):
    """TE's triton `_row_id_map_pass_2_kernel` at (tokens, experts, hidden), `make_row_id_map`'s
    second launch."""
    import triton
    from transformer_engine.common.triton.permutation import (
        _row_id_map_pass_1_kernel,
        _row_id_map_pass_2_kernel,
    )

    routing_map, row_id_map, workspace, block, grid = _row_id_map_launch(spec)
    tokens = spec["tokens"]
    _row_id_map_pass_1_kernel[grid](
        routing_map,
        tokens,
        routing_map.stride(0),
        routing_map.stride(1),
        row_id_map.stride(0),
        row_id_map.stride(1),
        row_id_map,
        workspace,
        block,
    )
    width = triton.next_power_of_2(spec["experts"] * triton.cdiv(tokens, block))
    return lambda: _row_id_map_pass_2_kernel[grid](
        row_id_map, workspace, tokens, row_id_map.stride(0), row_id_map.stride(1), width, block
    )


def _make_moe_row_id_map_3(spec: dict):
    """TE's triton `_row_id_map_pass_3_kernel` at (tokens, experts, hidden), `make_row_id_map`'s
    third launch."""
    import triton
    from transformer_engine.common.triton.permutation import _row_id_map_pass_3_kernel
    from transformer_engine.pytorch.triton.permutation import make_row_id_map

    tokens, experts = spec["tokens"], spec["experts"]
    row_id_map = make_row_id_map(_routing_map(tokens, experts, spec["topk"]), tokens, experts)
    return lambda: _row_id_map_pass_3_kernel[(tokens,)](
        row_id_map,
        row_id_map.stride(0),
        row_id_map.stride(1),
        experts,
        triton.next_power_of_2(experts),
    )


def _make_moe_permute(spec: dict):
    """TE's triton `_permute_kernel` at (tokens, experts, hidden) through its one-launch wrapper
    `permute_with_mask_map`, the probabilities permuted with the rows as the dispatcher's forward
    does.
    """
    import torch
    from transformer_engine.pytorch.triton.permutation import make_row_id_map, permute_with_mask_map

    tokens, experts, hidden, topk = spec["tokens"], spec["experts"], spec["hidden"], spec["topk"]
    row_id_map = make_row_id_map(_routing_map(tokens, experts, topk), tokens, experts)
    inputs = _randn(tokens, hidden)
    probs = torch.rand(tokens, experts, dtype=torch.bfloat16, device="cuda")
    return lambda: _by_parameter(
        permute_with_mask_map,
        inp=inputs,
        row_id_map=row_id_map,
        probs=probs,
        scale=None,
        pad_offsets=None,
        num_tokens=tokens,
        num_experts=experts,
        num_out_tokens=tokens * topk,
        hidden_size=hidden,
        scale_hidden_dim=0,
    )


def _make_moe_unpermute(spec: dict):
    """TE's triton `_unpermute_kernel` at (tokens, experts, hidden) through
    `unpermute_with_mask_map`: the permuted rows (tokens × top-k) merged back onto the tokens with
    the probabilities."""
    import torch
    from transformer_engine.pytorch.triton.permutation import (
        make_row_id_map,
        unpermute_with_mask_map,
    )

    tokens, experts, hidden, topk = spec["tokens"], spec["experts"], spec["hidden"], spec["topk"]
    row_id_map = make_row_id_map(_routing_map(tokens, experts, topk), tokens, experts)
    permuted = _randn(tokens * topk, hidden)
    merging = torch.rand(tokens, experts, dtype=torch.bfloat16, device="cuda")
    return lambda: _by_parameter(
        unpermute_with_mask_map,
        inp=permuted,
        row_id_map=row_id_map,
        merging_probs=merging,
        permuted_probs=None,
        pad_offsets=None,
        num_tokens=tokens,
        num_experts=experts,
        hidden_size=hidden,
    )


def _make_moe_chunk_sort_map(spec: dict):
    """TE's triton `_make_chunk_sort_map_kernel` at (tokens, experts, hidden) through
    `make_chunk_sort_map`: the `tokens` sorted rows over `experts` chunks."""
    import torch
    from transformer_engine.pytorch.triton.permutation import make_chunk_sort_map

    splits, rows = spec["experts"], spec["tokens"]
    sizes = torch.full((splits,), rows // splits, dtype=torch.int64, device="cuda")
    sizes[-1] += rows - int(sizes.sum())
    torch.manual_seed(SEED)
    order = torch.randperm(splits, device="cuda")
    return lambda: make_chunk_sort_map(sizes, order, rows, splits)


def _make_moe_sort_chunks(spec: dict):
    """TE's triton `_sort_chunks_by_map_kernel` at (tokens, experts, hidden) through
    `sort_chunks_by_map`, the probabilities sorted with the rows as the dispatcher's forward
    does."""
    import torch
    from transformer_engine.pytorch.triton.permutation import sort_chunks_by_map

    rows, hidden = spec["tokens"], spec["hidden"]
    torch.manual_seed(SEED)
    row_id_map = torch.randperm(rows, device="cuda").to(torch.int32)

    def sort_chunks(inputs, probs):
        return sort_chunks_by_map(inputs, row_id_map, probs, rows, hidden, True)

    return _rotated_launch(sort_chunks, [(rows, hidden), (rows,)], 2 * rows * hidden)


def _captured_launch(kernel: str, call, chosen=lambda arguments: True) -> tuple:
    """The first launch of the triton `kernel` that `call` makes, `chosen` by its arguments: (the
    runner, its launcher, the arguments, the keywords, `grid` among them)."""
    from triton.runtime import autotuner, jit

    captured = []
    originals = {}

    def capturing(original):
        def run(self, *arguments, **keywords):
            function = self
            while hasattr(function, "fn"):
                function = function.fn
            if not captured and function.__name__ == kernel and chosen(arguments):
                captured.append((original, self, arguments, keywords))
            return original(self, *arguments, **keywords)

        return run

    owners = [
        owner
        for owner in (jit.JITFunction, autotuner.Autotuner, getattr(autotuner, "Heuristics", None))
        if owner
    ]
    for owner in owners:
        originals[owner] = owner.run
        owner.run = capturing(owner.run)
    try:
        call()
    finally:
        for owner, original in originals.items():
            owner.run = original
    return captured[0]


def _rejection_launch(target: str, spec: dict) -> tuple:
    """vLLM's `RejectionSampler.forward` as the trace calls it (`step.TracedModel.traced`):
    `make_dummy` drafts, `max_spec_len` a decode for draft_tokens / max_spec_len decodes (where the
    spec has no `max_spec_len`, the draft tokens spread over the requests) and the rest of the
    requests without drafts, bf16 logits over the bonus and draft rows, the sampling metadata at
    temperature 0 for the greedy kernel and 1.0 for the random path's three; the launch of the
    kernel `target` captured (`_captured_launch`)."""
    import torch
    from vllm.v1.sample.rejection_sampler import RejectionSampler
    from vllm.v1.sample.sampler import Sampler
    from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

    from ultrasim.frontend.serving.vllm.step import sampling_metadata

    kernel = target.rpartition(".")[2]
    draft_tokens, requests = spec["draft_tokens"], spec["requests"]
    per_decode = spec.get("max_spec_len") or -(-draft_tokens // requests)
    decodes, rest = divmod(draft_tokens, per_decode)
    drafts = [[0] * per_decode] * decodes + ([[0] * rest] if rest else [])
    drafts += [[]] * (requests - len(drafts))
    metadata = SpecDecodeMetadata.make_dummy(drafts, torch.device("cuda"))
    # the logits' width where the class reads no vocabulary row: only the sampler's own work around
    # the launch spans it
    vocab = spec.get("vocab", 1024)
    torch.manual_seed(SEED)
    logits = torch.randn(requests + draft_tokens, vocab, dtype=torch.bfloat16, device="cuda")
    temperature = 0.0 if kernel == "rejection_greedy_sample_kernel" else 1.0
    sampling = sampling_metadata(requests, {**VLLM_SAMPLING, "temperature": temperature}, vocab)
    sampler = RejectionSampler(Sampler(VLLM_SAMPLING["logprobs_mode"]))
    return _captured_launch(kernel, lambda: sampler(metadata, None, logits, sampling))


def _cold_sets(set_bytes: int) -> int:
    """How many buffer sets of `set_bytes` a call rotates over so its next set has left the L2: at
    least twice the L2 in all, as a real execution's optimizer copies each touch a distinct
    tensor."""
    import torch

    return 1 + 2 * torch.cuda.get_device_properties(0).L2_cache_size // set_bytes


def _cold_buffers(sizes: list[tuple]):
    """bf16 buffer sets of `sizes`, cycled (`_cold_views`)."""
    return itertools.cycle(_cold_views(sizes))


def _rotated_launch(launch, sizes: list[tuple], output_bytes: int):
    """`launch` on the next of the bf16 buffer sets of `sizes` (`_cold_views`, each tensor at an
    allocator block's start, since cuBLAS picks its kernel by its operands' alignment), for a call
    that allocates its output of `output_bytes`: the outputs of its last calls held, as many as its
    sets or as fill twice the L2 alone, so the caching allocator hands a call an output block its
    calls have not written within twice the L2, as an elementwise call's rotated `out=` sets."""
    views = _cold_views(sizes, ALLOCATOR_ALIGNMENT_BYTES)
    sets = itertools.cycle(views)
    held = collections.deque(maxlen=min(len(views), _cold_sets(output_bytes)))

    def call():
        output = launch(*next(sets))
        held.append(output)
        return output

    return call


def _cold_views(sizes: list[tuple], alignment_bytes: int = 2) -> list:
    """bf16 buffer sets of `sizes`, as many as `_cold_sets` gives: views into one pool, since a
    small set would otherwise take thousands of allocations, each view starting at a multiple of
    `alignment_bytes`."""
    import torch

    alignment_elements = alignment_bytes // 2
    numels = [math.prod(size) for size in sizes]
    spans = [-(-numel // alignment_elements) * alignment_elements for numel in numels]
    set_numel = sum(spans)
    sets = _cold_sets(set_numel * 2)
    pool = torch.randn(sets * set_numel, dtype=torch.bfloat16, device="cuda")
    views = []
    for index in range(sets):
        start = index * set_numel
        set_views = []
        for size, numel, span in zip(sizes, numels, spans):
            set_views.append(pool[start : start + numel].view(size))
            start += span
        views.append(set_views)
    return views


_caches: dict = {}


def _cache_dtype(spec: dict):
    """The spec's KV cache dtype, which the sweep's calls run at the model's dtype (`kv_cache_dtype`
    auto): a quantized cache is no call this maker builds."""
    import torch

    if spec["kv_dtype"] not in ("bfloat16", "float16"):
        raise ValueError(
            f"kv_dtype {spec['kv_dtype']}: the sweep builds a cache at the model's dtype only"
        )
    return getattr(torch, spec["kv_dtype"])


def _paged_cache(blocks: int, kv_heads: int, head_dim: int, dtype):
    """One worker's paged KV cache for `kv_heads` of `head_dim` at `dtype`, its keys then its values
    (vLLM's FlashAttention layout), grown to `blocks`: every call reads a prefix, so a chunk of
    calls holds one cache, not one each."""
    import torch

    key = (kv_heads, head_dim, dtype)
    held = _caches.get(key)
    if held is None or held.shape[1] < blocks:
        _caches.pop(key, None)
        torch.cuda.empty_cache()
        held = _caches[key] = torch.empty(
            2, blocks, BLOCK_TOKENS, kv_heads, head_dim, dtype=dtype, device="cuda"
        )
    return held


def _paged_batch(query_lens: list, seq_lens: list, block_tokens: int) -> dict:
    """A step's sequences in a paged cache, every sequence on consecutive blocks of its own: its
    tokens and blocks, query start offsets, KV lengths and computed tokens a sequence (CPU, int32),
    the block table and each new token's slot (GPU), and the longest query and sequence."""
    import torch

    query_lens = torch.tensor(query_lens)
    seq_lens = torch.tensor(seq_lens)
    blocks = (seq_lens + block_tokens - 1) // block_tokens
    first = torch.cumsum(blocks, 0) - blocks
    columns = torch.arange(int(blocks.max()))
    block_table = torch.where(
        columns[None, :] < blocks[:, None], first[:, None] + columns[None, :], 0
    )
    # Consecutive blocks: the slot of position p of sequence i is first[i] * block + p.
    query_starts = torch.cumsum(query_lens, 0) - query_lens
    tokens = int(query_lens.sum())
    owner = torch.repeat_interleave(torch.arange(len(query_lens)), query_lens)
    position = seq_lens[owner] - query_lens[owner] + (torch.arange(tokens) - query_starts[owner])
    return {
        "tokens": tokens,
        "blocks": int(blocks.sum()),
        "query_start_loc": torch.cat([query_starts, torch.tensor([tokens])]).to(torch.int32),
        "seq_lens": seq_lens.to(torch.int32),
        "computed": (seq_lens - query_lens).to(torch.int32),
        "block_table": block_table.to(torch.int32).cuda(),
        "slot_mapping": (first[owner] * block_tokens + position).cuda(),
        "max_query": int(query_lens.max()),
        "max_seq": int(seq_lens.max()),
    }


ATTENTION_DIMS = ("heads", "kv_heads", "head_dim", "kv_dtype", "window", "sinks")


def _attention_layer(config, spec: dict):
    """vLLM's own Attention at the spec's heads, head size, sliding window and sinks under the
    model's VllmConfig, and its backend's metadata builder: (layer name, layer, builder, whether
    the builder captures full CUDA graphs), built once a dims tuple. The backend, and under
    FLASH_ATTN the FlashAttention version, are those vLLM selects on this GPU."""
    import torch
    from vllm.model_executor.layers.attention import Attention

    dims = tuple(spec[name] for name in ATTENTION_DIMS)
    if dims in _attention:
        return _attention[dims]
    heads, kv_heads, head_dim, _, window, sinks = dims
    name = f"model.layers.{len(_attention)}.self_attn.attention_sweep"
    dtype = _cache_dtype(spec)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        learned = {"sinks": torch.randn(heads, dtype=dtype, device="cuda")} if sinks else {}
        layer = Attention(
            num_heads=heads,
            head_size=head_dim,
            scale=head_dim**-0.5,
            num_kv_heads=kv_heads,
            cache_config=config.cache_config,
            per_layer_sliding_window=window or None,
            prefix=name,
            **learned,
        )
    finally:
        torch.set_default_dtype(default_dtype)
    kv_spec = layer.get_kv_cache_spec(config)
    built = (kv_spec.block_size, getattr(kv_spec, "sliding_window", None) or 0, kv_spec.dtype)
    if built != (BLOCK_TOKENS, window, dtype):
        raise ValueError(
            f"attention {dict(zip(ATTENTION_DIMS, dims))}: the model's layer builds a KV spec of "
            f"(block size, sliding window, dtype) {built}"
        )
    builder = layer.attn_backend.get_builder_cls()(kv_spec, [name], config, torch.device("cuda"))
    # the builder reads its heads off the config, which is at tensor parallel 1: a sharded layer's
    # heads are its own (FA3's scheduler metadata is sized by them)
    sized = (("num_heads_q", heads), ("num_heads_kv", kv_heads), ("headdim", head_dim))
    for attribute, value in sized:
        if hasattr(builder, attribute):
            setattr(builder, attribute, value)
    print(
        f"ATTENTION {dict(zip(ATTENTION_DIMS, dims))} backend {layer.attn_backend.get_name()} "
        f"impl {type(layer.impl).__name__} flash_attention_version "
        f"{getattr(layer.impl, 'vllm_flash_attn_version', None)}",
        flush=True,
    )
    captures_full_graphs = bool(getattr(builder, "use_full_cuda_graph", False))
    _attention[dims] = name, layer, builder, captures_full_graphs
    return _attention[dims]


def _build_attention_replay(spec: dict, query_lens: list, seq_lens: list):
    """vLLM's step attention call (`unified_attention_with_output`) over requests of `query_lens`
    new tokens after `seq_lens` KV tokens each, at the spec's dims and split bound."""
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backend import CommonAttentionMetadata

    config = _mla_config()
    name, layer, builder, captures_full_graphs = _attention_layer(config, spec)
    batch = _paged_batch(query_lens, seq_lens, BLOCK_TOKENS)
    tokens = batch["tokens"]
    heads, kv_heads, head_dim = spec["heads"], spec["kv_heads"], spec["head_dim"]
    dtype = _cache_dtype(spec)
    splits = spec.get("max_splits", 0)
    if splits and captures_full_graphs:
        # the graph's split bound is the spec's, and the call is inside the graph at any size
        builder.use_full_cuda_graph = True
        builder.max_num_splits = splits if builder.max_num_splits else 0
        builder.max_cudagraph_size = max(builder.max_cudagraph_size or 0, tokens)
    elif hasattr(builder, "use_full_cuda_graph"):
        builder.use_full_cuda_graph = False
    fields = {
        "query_start_loc": batch["query_start_loc"].cuda(),
        "query_start_loc_cpu": batch["query_start_loc"],
        "seq_lens": batch["seq_lens"].cuda(),
        "seq_lens_cpu": batch["seq_lens"],
        "_seq_lens_cpu": batch["seq_lens"],
        "num_computed_tokens_cpu": batch["computed"],
        "_num_computed_tokens_cpu": batch["computed"],
        "num_reqs": len(query_lens),
        "num_actual_tokens": tokens,
        "max_query_len": batch["max_query"],
        "max_seq_len": batch["max_seq"],
        "block_table_tensor": batch["block_table"],
        "slot_mapping": batch["slot_mapping"],
        "causal": True,
    }
    accepted = {field.name for field in dataclasses.fields(CommonAttentionMetadata)}
    common = CommonAttentionMetadata(
        **{key: value for key, value in fields.items() if key in accepted}
    )
    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)
    cache = _paged_cache(batch["blocks"], kv_heads, head_dim, dtype)[:, : batch["blocks"]]
    expected = layer.attn_backend.get_kv_cache_shape(
        batch["blocks"], BLOCK_TOKENS, kv_heads, head_dim
    )
    if tuple(cache.shape) != tuple(expected):
        raise ValueError(
            f"backend {layer.attn_backend.get_name()}: a KV cache of shape {tuple(expected)} is "
            f"no layout this maker builds"
        )
    query = torch.randn(tokens, heads, head_dim, dtype=dtype, device="cuda")
    key = torch.randn(tokens, kv_heads, head_dim, dtype=dtype, device="cuda")
    value = torch.randn_like(key)
    out = torch.empty_like(query)
    # The runner opens one forward context a step around every layer: it stays open across the
    # spec's calls.
    _mla["stack"].close()
    _mla["stack"].enter_context(
        set_forward_context(
            {name: metadata}, config, num_tokens=tokens, slot_mapping={name: batch["slot_mapping"]}
        )
    )
    attention = torch.ops.vllm.unified_attention_with_output

    def step_attention():
        # each call reads the cache it was built on, as each layer of a step reads its own
        layer.kv_cache = [cache]
        attention(query, key, value, out, name)

    return step_attention


# A worker's vLLM state: the model and the scheduler limits it was started with
# (`_run_op_call_worker`), the model's vLLM config once built, an MLA layer a dims tuple, and the
# forward context of the latest spec, open while its calls run.
_mla: dict = {}
_moe: dict = {}
_attention: dict = {}
MLA_DIMS = ("heads", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")


def _one_rank_group() -> None:
    """vLLM's parallel state over a one-rank process group: VocabParallelEmbedding, MLAAttention and
    its kv_b_proj read the tensor-parallel rank and size."""
    import socket

    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    if model_parallel_is_initialized():
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    initialize_model_parallel(1, 1)


def _mla_config():
    """The model's VllmConfig at tensor parallel 1 under the worker's scheduler limits, entered
    over a one-rank process group (`_one_rank_group`)."""
    from vllm.config import set_current_vllm_config
    from vllm.usage.usage_lib import UsageContext

    from ultrasim.frontend.serving.vllm.scheduler import launch_engine_args

    if "config" in _mla:
        return _mla["config"]
    directory = Path(tempfile.mkdtemp(prefix="mla-config-"))
    path = directory / "config.json"
    path.write_text(json.dumps(_mla["model"]), encoding="utf-8")
    scheduler_limits = _mla["scheduler_limits"]
    engine_args = dataclasses.replace(
        launch_engine_args(
            path, directory / "model", tensor_parallel_size=1, enable_expert_parallel=False
        ),
        max_model_len=scheduler_limits["max_context_tokens"],
        max_num_batched_tokens=scheduler_limits["max_batched_tokens"],
        max_num_seqs=scheduler_limits["max_request_count"],
        distributed_executor_backend="uni",
    )
    config = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
    # Held: a context manager dropped here would be collected at once and restore the config before
    # it.
    _mla["current"] = set_current_vllm_config(config)
    _mla["current"].__enter__()
    _one_rank_group()
    _mla["config"] = config
    _mla["stack"] = contextlib.ExitStack()
    return config


def _mla_layer(config, spec: dict):
    """vLLM's MLAAttention at the spec's dims, a random kv_b_proj loaded through
    process_weights_after_loading, and its backend's metadata builder: (layer name, layer, builder),
    built once a dims tuple."""
    import torch
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    dims = tuple(spec[name] for name in MLA_DIMS)
    if dims in _mla:
        return _mla[dims]
    heads, rank, nope, rope, value_dim = dims
    name = f"model.layers.{sum(isinstance(key, tuple) for key in _mla)}.self_attn.attn"
    dtype = config.model_config.dtype
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("cuda"):
            kv_b_proj = ColumnParallelLinear(
                rank,
                heads * (nope + value_dim),
                bias=False,
                quant_config=None,
                prefix=f"{name.rsplit('.', 1)[0]}.kv_b_proj",
            )
            torch.nn.init.normal_(kv_b_proj.weight, std=0.02)
            layer = MLAAttention(
                num_heads=heads,
                scale=(nope + rope) ** -0.5,
                qk_nope_head_dim=nope,
                qk_rope_head_dim=rope,
                v_head_dim=value_dim,
                q_lora_rank=config.model_config.hf_text_config.q_lora_rank,
                kv_lora_rank=rank,
                kv_b_proj=kv_b_proj,
                cache_config=config.cache_config,
                quant_config=None,
                prefix=name,
            )
        layer.process_weights_after_loading(dtype)
    finally:
        torch.set_default_dtype(default_dtype)
    kv_spec = layer.get_kv_cache_spec(config)
    built = str(kv_spec.dtype).removeprefix("torch.")
    if built != spec["kv_dtype"]:
        raise ValueError(
            f"kv_dtype {spec['kv_dtype']}: the model's MLA layer builds a {built} cache"
        )
    builder = layer.attn_backend.get_builder_cls()(kv_spec, [name], config, torch.device("cuda"))
    # the builder reads its heads off the config, which is at tensor parallel 1: a sharded layer's
    # heads are its own (FA3's scheduler metadata is sized by them)
    builder.num_heads = heads
    print(
        f"MLA {dict(zip(MLA_DIMS, dims))} backend {layer.attn_backend.get_name()} impl "
        f"{type(layer.impl).__name__} "
        f"fp8_prefill {getattr(layer.impl, '_use_fa_fp8_prefill', None)} block_size "
        f"{config.cache_config.block_size} "
        f"reorder_batch_threshold {getattr(builder, 'reorder_batch_threshold', None)}",
        flush=True,
    )
    _mla[dims] = name, layer, builder
    return _mla[dims]


def _moe_layer(spec: dict):
    """vLLM's FusedMoE at the spec's experts, top-k, sizes, activation and expert biases under the
    model's VllmConfig (`_mla_config`), quantized by the config's method when the spec names it,
    random weights loaded through its quant method; an expert-parallel spec (local < global experts)
    built as vLLM's EP launch builds it, at tensor parallel global / local with expert parallel on,
    rank 0's experts local. Built once a layer; returns it and the device bytes its build
    allocated."""
    import torch
    from vllm.model_executor.layers.fused_moe import FusedMoE

    config = _mla_config()
    quant_config = None
    if spec["quant"] != "unquantized":
        quant_config = config.quant_config
        built = quant_config.get_name() if quant_config is not None else "unquantized"
        if built != spec["quant"]:
            raise ValueError(
                f"quant {spec['quant']}: the model's vLLM config quantizes with {built}"
            )
    key = tuple(
        spec[name]
        for name in (
            "local_experts",
            "global_experts",
            "topk",
            "hidden",
            "intermediate",
            "activation",
            "quant",
            "bias",
        )
    )
    if key in _moe:
        return _moe[key]
    before = torch.cuda.memory_allocated()
    expert_parallel = spec["global_experts"] // spec["local_experts"]
    parallel = config.parallel_config
    held = parallel.enable_expert_parallel
    parallel.enable_expert_parallel = expert_parallel > 1
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(config.model_config.dtype)
    try:
        with torch.device("cuda"):
            layer = FusedMoE(
                num_experts=spec["global_experts"],
                top_k=spec["topk"],
                hidden_size=spec["hidden"],
                intermediate_size=spec["intermediate"],
                renormalize=True,
                quant_config=quant_config,
                tp_size=expert_parallel,
                prefix=f"model.layers.{len(_moe)}.mlp.experts",
                activation=spec["activation"],
                has_bias=bool(spec["bias"]),
            )
        for parameter in layer.parameters():
            if parameter.dtype.is_floating_point:
                torch.nn.init.normal_(parameter, std=0.02)
            else:
                # packed MXFP4 pairs and e8m0 scales: bytes 118..127 hold finite scales 2^-9..2^0
                parameter.data.random_(118, 128)
        layer.quant_method.process_weights_after_loading(layer)
    finally:
        torch.set_default_dtype(default_dtype)
        parallel.enable_expert_parallel = held
    key_names = ("local", "global", "topk", "hidden", "intermediate", "activation", "quant", "bias")
    print(
        f"MOE "
        f"{dict(zip(key_names, key))} "
        f"method {type(layer.quant_method).__name__} local experts {layer.local_num_experts}",
        flush=True,
    )
    _moe[key] = layer, torch.cuda.memory_allocated() - before
    return _moe[key]


def _build_mla_replay(spec: dict, query_lens: list, seq_lens: list):
    """vLLM's MLAAttention over requests of `query_lens` new tokens after `seq_lens` KV tokens
    each, at the spec's dims."""
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.v1.attention.backend import CommonAttentionMetadata

    config = _mla_config()
    name, layer, builder = _mla_layer(config, spec)
    order = sorted(range(len(query_lens)), key=query_lens.__getitem__)
    block_tokens = config.cache_config.block_size
    batch = _paged_batch([query_lens[i] for i in order], [seq_lens[i] for i in order], block_tokens)
    tokens = batch["tokens"]
    fields = {
        "query_start_loc": batch["query_start_loc"].cuda(),
        "query_start_loc_cpu": batch["query_start_loc"],
        "seq_lens": batch["seq_lens"].cuda(),
        "seq_lens_cpu": batch["seq_lens"],
        "_seq_lens_cpu": batch["seq_lens"],
        "num_computed_tokens_cpu": batch["computed"],
        "_num_computed_tokens_cpu": batch["computed"],
        "num_reqs": len(query_lens),
        "num_actual_tokens": tokens,
        "max_query_len": batch["max_query"],
        "max_seq_len": batch["max_seq"],
        "block_table_tensor": batch["block_table"],
        "slot_mapping": batch["slot_mapping"],
        "causal": True,
    }
    accepted = {field.name for field in dataclasses.fields(CommonAttentionMetadata)}
    common = CommonAttentionMetadata(
        **{key: value for key, value in fields.items() if key in accepted}
    )
    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)
    shape = layer.attn_backend.get_kv_cache_shape(batch["blocks"], block_tokens, 1, layer.head_size)
    held = _caches.get("mla")
    if held is None or held.shape[0] < shape[0]:
        _caches.pop("mla", None)
        torch.cuda.empty_cache()
        held = _caches["mla"] = torch.zeros(shape, dtype=config.model_config.dtype, device="cuda")
    layer.kv_cache = [held[: shape[0]]]
    dtype = config.model_config.dtype
    heads, rank = spec["heads"], spec["kv_lora_rank"]
    rope, value_dim = spec["qk_rope_head_dim"], spec["v_head_dim"]
    query = torch.randn(tokens, heads, spec["qk_nope_head_dim"] + rope, dtype=dtype, device="cuda")
    kv_c_normed = torch.randn(tokens, rank, dtype=dtype, device="cuda")
    k_pe = torch.randn(tokens, 1, rope, dtype=dtype, device="cuda")
    output_shape = (tokens, heads * value_dim)
    # The runner opens one forward context a step around every layer: it stays open across the
    # spec's calls.
    _mla["stack"].close()
    _mla["stack"].enter_context(
        set_forward_context(
            {name: metadata}, config, num_tokens=tokens, slot_mapping={name: batch["slot_mapping"]}
        )
    )
    return lambda: layer(query, kv_c_normed, k_pe, output_shape=output_shape)


ALLOCATOR_BLOCK_BYTES = 512


def _get_output_storages(output) -> dict:
    """{weak reference: bytes the allocator holds} of the GPU storages in `output`, each once: a
    storage's bytes rounded up to the allocator's block."""
    import torch
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._pytree import tree_leaves

    storages = [
        leaf.untyped_storage()
        for leaf in tree_leaves(output)
        if isinstance(leaf, torch.Tensor) and leaf.is_cuda
    ]
    return {
        StorageWeakRef(storage): math.ceil(storage.nbytes() / ALLOCATOR_BLOCK_BYTES)
        * ALLOCATOR_BLOCK_BYTES
        for storage in storages
    }


def kernel_only_ms(label: str, calls: list, is_l2_flushed: bool) -> tuple[list, list[int]]:
    """The calls under one profiler session, each timed call in its own scope (device events
    only: kernels, memcpys and memsets, a graph's kernel nodes in situ), the L2 flushed before each
    timed call when `is_l2_flushed`; `label` names the calls in a refusal. Returns each call's
    timed calls, each its kernels as (name, µs, CTAs, start µs), and each call's scratch bytes:
    the most of its timed calls' peak PyTorch allocation less the allocation before the call and
    less the outputs it allocated. An output the call wrote in place is none of these: its storage
    is the last call's too, and is live before the call. The counters are read outside the timed
    scopes."""
    import torch

    flush = None
    if is_l2_flushed:
        flush = torch.empty(
            2 * torch.cuda.get_device_properties(0).L2_cache_size, dtype=torch.uint8, device="cuda"
        )
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profiler:
        # CUPTI can drop the first kernel records of a fresh session: prime it.
        prime = torch.zeros(1, device="cuda")
        for _ in range(PRIME_KERNELS):
            prime += 1
        torch.cuda.synchronize()
        scratch_bytes = []
        for index, call in enumerate(calls):
            for _ in range(WARMUP_CALLS):
                output = call()
            torch.cuda.synchronize()
            most_bytes = 0
            for _ in range(TIMED_CALLS):
                if flush is not None:
                    flush.zero_()
                    torch.cuda.synchronize()
                last_storages = _get_output_storages(output)
                del output
                live_storages = {each for each in last_storages if not each.expired()}
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                with torch.profiler.record_function(f"point_{index}"):
                    output = call()
                grown_bytes = torch.cuda.max_memory_allocated() - before
                output_bytes = sum(
                    size
                    for storage, size in _get_output_storages(output).items()
                    if storage not in live_storages
                )
                most_bytes = max(most_bytes, grown_bytes - output_bytes)
            del output
            scratch_bytes.append(most_bytes)
            torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as scratch:
        trace = Path(scratch) / "trace.json"
        profiler.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    samples = _launched_per_scope(events)
    results = []
    for index in range(len(calls)):
        timed = samples[index]
        if (
            len(timed) != TIMED_CALLS
            or min(sum(us for _, us, _, _ in kernels) for kernels in timed) <= 0
        ):
            raise RuntimeError(
                f"{label} call {index}: kernel samples {timed}, expected {TIMED_CALLS} above "
                f"zero"
            )
        results.append(timed)
    return results, scratch_bytes


def _launched_per_scope(events: list) -> dict:
    """{call index: [each timed call's kernels as (name, µs, CTAs, start µs)]} of a chrome trace's
    events: each kernel, memcpy and memset whose launch falls in a call's `point_<index>` scope."""
    scopes = sorted(
        (event["ts"], event["ts"] + event["dur"], int(event["name"].removeprefix("point_")))
        for event in events
        if event.get("cat") == "user_annotation" and event.get("name", "").startswith("point_")
    )
    # a graph launch is one correlation id over all its nodes
    kernels = collections.defaultdict(list)
    for event in events:
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels[event["args"]["correlation"]].append(event)
    starts = [scope[0] for scope in scopes]
    launched = [[] for _ in scopes]
    for event in events:
        correlation = event.get("args", {}).get("correlation")
        if event.get("cat") not in ("cuda_runtime", "cuda_driver") or correlation not in kernels:
            continue
        position = bisect.bisect_right(starts, event["ts"]) - 1
        if position >= 0 and event["ts"] <= scopes[position][1]:
            for kernel in sorted(kernels[correlation], key=lambda kernel: kernel["ts"]):
                # a memcpy or a memset has no grid
                grid = math.prod(kernel["args"].get("grid", ()))
                launched[position].append((kernel["name"], kernel["dur"], grid, kernel["ts"]))
    samples = collections.defaultdict(list)
    for scope, timed in zip(scopes, launched):
        samples[scope[2]].append(timed)
    return samples


def _busy_us(kernels: list) -> float:
    """The µs at least one of a call's kernels runs: the union of their intervals, so kernels TE
    runs on parallel streams count their overlap once; on one stream it is their sum."""
    busy_us = 0.0
    end_us = -math.inf
    for start_us, us in sorted((start_us, us) for _, us, _, start_us in kernels):
        finish_us = start_us + us
        if finish_us > end_us:
            busy_us += finish_us - max(start_us, end_us)
            end_us = finish_us
    return busy_us


def graph_calls(set_bytes: int, l2_bytes: int) -> int:
    """How many calls one graph replays: buffer sets of `set_bytes` rotated past twice the L2
    (`_cold_sets`), at least two, since the first call after the graph's launch is not timed
    (`graph_call_ms`)."""
    return max(2, 1 + 2 * l2_bytes // set_bytes)


def graph_chunks(calls: list, call_kernel_count: int) -> list:
    """`calls` in order, `call_kernel_count` kernels each, cut into graphs of at most
    `GRAPH_MAX_KERNELS` kernels (at least one call) each."""
    size = max(1, GRAPH_MAX_KERNELS // call_kernel_count)
    return [calls[start : start + size] for start in range(0, len(calls), size)]


def graph_call_ms(replays: list, calls: int) -> tuple[float, int] | str:
    """A graph-replayed call's (ms, kernels a call) from `kernel_only_ms`'s timed replays of `calls`
    calls: each replay's kernels after the first call's over the calls after it, the median over the
    replays; or the refusal when the replays launched different kernel counts or a count the calls
    do not divide."""
    counts = collections.Counter(len(kernels) for kernels in replays)
    count, replayed = counts.most_common(1)[0]
    # a replay of many thousand kernels can lose a record
    if replayed <= len(replays) // 2 or count % calls:
        return f"its replays launched {sorted(counts)} kernels over {calls} calls"
    replays = [kernels for kernels in replays if len(kernels) == count]
    per_call = count // calls
    # In the real step no operator is the first kernel after a graph launch; the replay's start
    # lands on the first call.
    values = [sum(us for _, us, _, _ in kernels[per_call:]) / (calls - 1) for kernels in replays]
    return statistics.median(values) / 1e3, per_call


def _release_paged_caches() -> None:
    """Let the paged KV caches `_paged_cache` holds go (the MLA latent cache stays)."""
    for key in [key for key in _caches if key != "mla"]:
        del _caches[key]


def measure_captured_graph_ms(
    calls: list, call_kernel_count: int, label: str, is_l2_flushed: bool
) -> tuple[float, int] | str:
    """`calls` of `call_kernel_count` kernels each captured in graphs of at most `GRAPH_MAX_KERNELS`
    kernels (`graph_chunks`), the graphs replayed in turn as one replay (`graph_call_ms`)."""
    import torch

    for call in calls:
        call()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for call in calls:
            call()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graphs = []
    for chunk in graph_chunks(calls, call_kernel_count):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for call in chunk:
                call()
        graphs.append(graph)

    def replay():
        for graph in graphs:
            graph.replay()
            # In a torch.profiler scope, tens of thousands of graph kernels queued behind one
            # another fail the launch under CUPTI (unspecified launch failure, or a segfault in
            # cudaGraphLaunch); the sync leaves a call's kernels unchanged
            torch.cuda.synchronize()

    replays = kernel_only_ms(label, [replay], is_l2_flushed)[0][0]
    # the next point starts from a fresh worker's state: under CUPTI a later point's replay fails
    # (unspecified launch failure) while earlier points' graph pools stay reserved
    for graph in graphs:
        graph.reset()
    graphs.clear()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return graph_call_ms(replays, len(calls))


@dataclasses.dataclass(frozen=True)
class UnprofiledOpCall:
    """A call a simulation prices that its profiling table does not hold: its op directory, its
    key at the step, the step's tokens and requests, its flops and the bytes its tensors hold, the
    modes the simulation reads it in, and its key template, the key its row is written under
    (`build_key_templates`)."""

    op_directory: str
    key: str
    tokens: int
    request_count: int
    flops: int
    moved_bytes: int
    modes: frozenset
    key_template: str


class UnprofiledOpCallRecorder:
    """Stands for a simulation's `OpCallPricer`: reads each call it prices off `table`, and keeps
    each the table does not hold (`list_unprofiled_op_calls`), what a calibration profiles. A call
    it keeps is priced at `unprofiled_ms`, a time no simulation reports."""

    unprofiled_ms = 1e-3

    def __init__(self, table) -> None:
        self.table = table
        # (op directory, key, tokens, requests) of each call priced, the table's or not → (flops,
        # bytes, the modes the table lacks it in)
        self.read_to_flops_bytes_and_modes: dict[tuple, tuple[int, int, set]] = {}

    def price(self, directory, key, tokens, request_count, flops, moved_bytes, mode):
        found = self.read_to_flops_bytes_and_modes.setdefault(
            (directory, key, tokens, request_count), (round(flops), round(moved_bytes), set())
        )
        price = self.table.find_price(directory, key, tokens, request_count, mode)
        if price is not None:
            return price
        found[2].add(mode)
        return self.unprofiled_ms, 1, "unprofiled"

    def price_calls(self, directory, mode, calls):
        """`price` of each call of `calls`, as `OpCallPricer.price_calls` reads them."""
        return [self.price(directory, *call, mode) for call in calls]

    def price_excess(self, directory, mode, call, base_call):
        """(ms, label) of `call` less `base_call`, as `OpCallPricer.price_excess` reads them: each
        kept when the table lacks it."""
        (ms, _, label), (base_ms, _, _) = self.price_calls(directory, mode, [call, base_call])
        return ms - base_ms, label

    def list_unprofiled_op_calls(self) -> list[UnprofiledOpCall]:
        """The calls priced in a mode the table lacks them in, each under the key template fitted
        over every call priced (`build_key_templates`), the table's too: the calls of one shape the
        table holds at some steps and not at others still form one line."""
        read_to_template = build_key_templates(list(self.read_to_flops_bytes_and_modes))
        return [
            UnprofiledOpCall(*read, flops, moved, frozenset(modes), read_to_template[read])
            for read, (flops, moved, modes) in sorted(self.read_to_flops_bytes_and_modes.items())
            if modes
        ]


def _fit_affine_size(values: list[int], steps: list[tuple[int, int]]) -> str | None:
    """The size of a key template that reads `values` at `steps` (tokens, requests): `"$T"` or an
    integer line in T (`"$(4 * T + 8)"`), else one in R; None when neither holds."""
    for symbol, axis in (("T", 0), ("R", 1)):
        points = sorted({(step[axis], value) for step, value in zip(steps, values)})
        if len({x for x, _ in points}) != len(points) or len(points) < 2:
            continue
        (x0, y0), (x1, y1) = points[0], points[-1]
        slope = fractions.Fraction(y1 - y0, x1 - x0)
        intercept = y0 - slope * x0
        if slope.denominator != 1 or intercept.denominator != 1:
            continue
        if any(slope * x + intercept != y for x, y in points):
            continue
        slope, intercept = int(slope), int(intercept)
        if (slope, intercept) == (1, 0):
            return f"${symbol}"
        term = symbol if slope == 1 else f"{slope} * {symbol}"
        if intercept == 0:
            return f"$({term})"
        return f"$({term} {'+' if intercept > 0 else '-'} {abs(intercept)})"
    return None


def _is_size(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _fit_key_part(parts: list, steps: list[tuple[int, int]]):
    """The key template part that reads `parts` (one a step) at `steps`: a part every step holds
    as is, a size an affine expression (`_fit_affine_size`), a list part by part; None when a size
    fits no line."""
    first = parts[0]
    if all(part == first for part in parts):
        return first
    if isinstance(first, list):
        if any(not isinstance(part, list) or len(part) != len(first) for part in parts):
            return None
        fitted = [_fit_key_part(list(column), steps) for column in zip(*parts)]
        if any(found is None for found in fitted):
            return None
        return fitted
    if all(_is_size(part) for part in parts):
        return _fit_affine_size(parts, steps)
    return None


def _mask_sizes(part):
    """A parsed key with each size 0: the shape the keys of one call share across steps."""
    if isinstance(part, list):
        return [_mask_sizes(each) for each in part]
    return 0 if _is_size(part) else part


def _list_sizes(part) -> list:
    if isinstance(part, list):
        return [size for each in part for size in _list_sizes(each)]
    return [part] if _is_size(part) else []


def _is_attention_key(parts: list) -> bool:
    return any(isinstance(part, list) and part[:1] == ["attention_batch"] for part in parts[3:])


def _is_on_token_line(chain: list[str], steps: list[tuple[int, int]], key: str) -> bool:
    """Whether `key`, at the step after `chain`'s, holds each size on the line in the tokens through
    that size in the chain's first and last keys (`steps` the chain's steps and `key`'s)."""
    first_tokens, last_tokens, tokens = steps[0][0], steps[len(chain) - 1][0], steps[len(chain)][0]
    first, last = _list_sizes(json.loads(chain[0])), _list_sizes(json.loads(chain[-1]))
    sizes = _list_sizes(json.loads(key))
    if first_tokens == last_tokens or not len(first) == len(last) == len(sizes):
        return False
    return all(
        (size - start) * (last_tokens - first_tokens) == (end - start) * (tokens - first_tokens)
        for start, end, size in zip(first, last, sizes)
    )


def _pair_keys(step_to_keys: dict[tuple, set]) -> list[list[str]]:
    """The keys of one call shape at each step (as many at each), paired into one list a call
    across the steps: each key of the first step with the unpaired key of each later step that holds
    most of its sizes in place (a weight's extents; a size equal to the first step's tokens or
    requests is the step's, not compared), ties to the one that continues its line in the tokens
    (`_is_on_token_line`: two lines that cross change rank by size), then to the one at its rank by
    size."""
    steps = sorted(step_to_keys)
    ranked = [
        sorted(step_to_keys[step], key=lambda key: _list_sizes(json.loads(key))) for step in steps
    ]
    chains = [[key] for key in ranked[0]]
    for keys in ranked[1:]:
        index_to_unpaired_key = dict(enumerate(keys))
        for rank, chain in enumerate(chains):
            anchor = _list_sizes(json.loads(chain[0]))
            position = min(
                index_to_unpaired_key,
                key=lambda index: (
                    -sum(
                        left == right
                        for left, right in zip(
                            anchor, _list_sizes(json.loads(index_to_unpaired_key[index]))
                        )
                        if left not in steps[0]
                    ),
                    not _is_on_token_line(chain, steps, index_to_unpaired_key[index]),
                    abs(index - rank),
                ),
            )
            chain.append(index_to_unpaired_key.pop(position))
    return chains


def build_key_templates(reads: list[tuple[str, str, int, int]]) -> dict[tuple, str]:
    """Each read's key template, the key its table row is written under, each read (op directory,
    key, tokens, requests) a call priced at its step: the calls of one op directory and one key
    shape (`_mask_sizes`) at two or more steps, as many at each step, are paired across the steps
    (`_pair_keys`) and each pair's keys fitted affine in the step (`_fit_key_part`); an attention
    call (its batch fixes its step), a call alone at its shape and a call whose sizes fit no line
    keep their key, read at their step alone."""
    shape_to_step_to_keys: dict[tuple, dict[tuple, set]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    for op_directory, key, tokens, request_count in reads:
        parts = json.loads(key)
        if _is_attention_key(parts):
            continue
        shape = (op_directory, json.dumps(_mask_sizes(parts)))
        shape_to_step_to_keys[shape][tokens, request_count].add(key)
    templates = {}
    for (op_directory, _), step_to_keys in shape_to_step_to_keys.items():
        if len(step_to_keys) < 2 or len({len(keys) for keys in step_to_keys.values()}) != 1:
            continue
        steps = sorted(step_to_keys)
        for paired in _pair_keys(step_to_keys):
            fitted = _fit_key_part([json.loads(key) for key in paired], steps)
            if fitted is None:
                continue
            template = json.dumps(fitted, separators=(",", ":"))
            for step, key in zip(steps, paired):
                templates[op_directory, key, step] = template
    return {read: templates.get((read[0], read[1], (read[2], read[3])), read[1]) for read in reads}


# The profiled points an attention op holds a layer and mode: what its efficiency model learns from;
# every other batch the simulation reads is estimated
ATTENTION_SAMPLE_POINT_COUNT = 300


def _get_attention_layer_key(key: str) -> str:
    """The layer part of an attention call's key: the batches of one layer share it."""
    layer = next(part for part in json.loads(key)[3:] if part[:1] == ["layer"])
    return json.dumps(layer)


def select_op_calls_to_profile(unprofiled: list[UnprofiledOpCall], table) -> list[UnprofiledOpCall]:
    """The calls of `unprofiled` a calibration profiles: every token-level call, and of an attention
    op's calls (a distribution call, its key holding its batch) as many as bring its layer's points
    in each mode in `table` to `ATTENTION_SAMPLE_POINT_COUNT`, evenly spaced over them by step."""
    profiled = [call for call in unprofiled if not _is_attention_key(json.loads(call.key))]
    group_to_calls = collections.defaultdict(list)
    for call in unprofiled:
        if _is_attention_key(json.loads(call.key)):
            for mode in call.modes:
                group = (call.op_directory, _get_attention_layer_key(call.key), mode)
                group_to_calls[group].append(call)
    group_to_held_count = collections.Counter()
    for op_directory in {group[0] for group in group_to_calls}:
        for point in table.op_directory_to_calls.get(op_directory, ()):
            for mode in point.mode_to_ms_and_kernel_count:
                group_to_held_count[
                    op_directory, _get_attention_layer_key(point.key_template), mode
                ] += 1
    call_to_modes = collections.defaultdict(set)
    for group, calls in group_to_calls.items():
        lacking = ATTENTION_SAMPLE_POINT_COUNT - group_to_held_count[group]
        if lacking <= 0:
            continue
        calls = sorted(calls, key=lambda call: (call.tokens, call.request_count, call.key))
        count = min(lacking, len(calls))
        for index in range(count):
            call_to_modes[calls[index * len(calls) // count]].add(group[2])
    profiled += [
        dataclasses.replace(call, modes=frozenset(modes)) for call, modes in call_to_modes.items()
    ]
    return profiled


def _get_named_parts(parts: list) -> dict:
    """{name: value} of a key's keyword arguments, its layer's features and its attention batch."""
    named = dict(parts[2])
    for part in parts[3:]:
        if isinstance(part, list) and part[:1] in (["layer"], ["attention_batch"]):
            named.update(dict(part[1]))
    return named


def _split_evenly(total: int, count: int) -> list[int]:
    """`total` over `count` parts as equal as they divide."""
    base, extra = divmod(total, count)
    return [base + 1] * extra + [base] * (count - extra)


def build_mla_replay_batch(call: UnprofiledOpCall) -> tuple[list[int], list[int]]:
    """(query lengths, KV lengths) an MLA call's replay runs over, from its key's batch sums at its
    `tokens` new tokens: a decode-only batch's (`is_decode_only`) requests are its decodes, at their
    query tokens over KV as even as the sum divides; another batch's prefill chunks take the tokens
    its decodes leave and their contexts the KV, each as even, beside its decodes."""
    named = _get_named_parts(json.loads(call.key))
    query = named["decode_query_tokens"]
    if named["is_decode_only"]:
        request_count = named["requests"]
        return [query] * request_count, _split_evenly(named["kv_sum"], request_count)
    decodes, prefills = named["decodes"], named["requests"]
    chunk_tokens = call.tokens - decodes * query
    chunks = _split_evenly(chunk_tokens, prefills)
    contexts = _split_evenly(named["kv_sum"] - chunk_tokens, prefills)
    decode_kv = _split_evenly(named["decode_kv_sum"], decodes) if decodes else []
    return (
        chunks + [query] * decodes,
        [chunk + context for chunk, context in zip(chunks, contexts)] + decode_kv,
    )


def _get_tensor_shape(named: dict, name: str) -> list[int]:
    return named[name][2]


def _build_attention_op_call_replay(call: UnprofiledOpCall):
    named = _get_named_parts(json.loads(call.key))
    sequences = named["sequences"]
    return _build_attention_replay(named, [q for q, _ in sequences], [kv for _, kv in sequences])


def _build_mla_op_call_replay(call: UnprofiledOpCall):
    named = _get_named_parts(json.loads(call.key))
    query_lens, seq_lens = build_mla_replay_batch(call)
    return _build_mla_replay(named, query_lens, seq_lens)


def _build_kv_cache_update_op_call_replay(call: UnprofiledOpCall):
    named = _get_named_parts(json.loads(call.key))
    tokens, kv_heads, head_dim = _get_tensor_shape(named, "key")
    return _make_kv_cache_update(
        {
            "tokens": tokens,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "kv_dtype": named["kv_dtype"],
        }
    )


def _build_mla_kv_cache_update_op_call_replay(call: UnprofiledOpCall):
    named = _get_named_parts(json.loads(call.key))
    tokens, latent = _get_tensor_shape(named, "kv_c_normed")
    return _make_mla_kv_cache_update(
        {
            "tokens": tokens,
            "kv_lora_rank": latent,
            "qk_rope_head_dim": _get_tensor_shape(named, "k_pe")[-1],
            "kv_dtype": named["kv_dtype"],
        }
    )


def build_moe_replay_spec(call: UnprofiledOpCall) -> dict:
    """The spec a fused MoE call is replayed at (`_make_fused_moe`): its key's layer at its hidden
    states' tokens, hitting the local experts its key names (`experts_hit`, a hot expert-parallel
    rank's call, routed by `moe_routing` to hit exactly that many), else its routing's own count,
    as the simulation prices it."""
    from ultrasim.frontend.serving.vllm.ops import balanced_experts_hit, expected_experts_hit

    named = _get_named_parts(json.loads(call.key))
    tokens = _get_tensor_shape(named, "hidden_states")[0]
    if "experts_hit" in named:
        # a hot rank's count departs from its routing's, so its ids are built to that count
        return {**named, "tokens": tokens, "routing": "uniform"}
    hits = balanced_experts_hit if named["routing"] == "balanced" else expected_experts_hit
    experts_hit = hits(tokens, named["local_experts"], named["global_experts"], named["topk"])
    return {**named, "tokens": tokens, "experts_hit": experts_hit}


def _build_moe_op_call_replay(call: UnprofiledOpCall):
    return _make_fused_moe(build_moe_replay_spec(call))


def _build_routing_draw_op_call_replay(call: UnprofiledOpCall):
    return _make_moe_routing_draw(dict(json.loads(call.key)[1:]))


def _build_rejection_op_call_replay(call: UnprofiledOpCall):
    """One of the rejection sampler's triton launches, as vLLM's sampler makes it at the key's
    draft tokens (the length of the draft or output ids the kernel reads), requests (its grid's
    programs), longest draft and vocabulary (`_rejection_launch`), replayed alone."""
    named = _get_named_parts(json.loads(call.key))
    drafts = next(
        named[name]
        for name in ("draft_token_ids_ptr", "output_token_ids_ptr", "output_ptr")
        if name in named
    )
    grid = named["grid"]
    spec = {"draft_tokens": drafts[2][0], "requests": grid[0]}
    if "max_spec_len" in named or len(grid) > 1:
        spec["max_spec_len"] = named.get("max_spec_len", grid[-1])
    if "vocab_size" in named:
        spec["vocab"] = named["vocab_size"]
    original, launcher, arguments, keywords = _rejection_launch(call.op_directory, spec)
    return lambda: original(launcher, *arguments, **keywords)


def _build_fused_kernel_op_call_replay(call: UnprofiledOpCall):
    """A fused Inductor kernel as a bf16 copy of its boundary bytes, one element read and one
    written, at the widest elementwise width (4096 bf16 elements a row)."""
    boundary_bytes = dict(json.loads(call.key)[1:])["boundary_bytes"]
    return _make_copy({"tokens": max(1, math.ceil(boundary_bytes / 4 / 4096)), "hidden": 4096})


def _build_aten_argument(value, argument, generator, bound=None):
    """A key's recorded argument rebuilt on the gpu by its schema `argument`: a tensor
    `_replayed_tensor`, a device argument the gpu, a dtype, layout or memory format by name, a
    list part by part."""
    import torch

    if isinstance(value, list) and value[:1] == ["tensor"]:
        _, dtype, shape, stride = value
        encoded = {"dtype": dtype, "shape": shape, "stride": stride}
        return _replayed_tensor(encoded, None, generator, bound)
    if isinstance(value, list) and value[:1] == ["object"]:
        raise ValueError(f"argument {argument.name}: an object argument {value} is not replayed")
    if isinstance(value, list):
        return [_build_aten_argument(each, argument, generator, bound) for each in value]
    if isinstance(value, str) and "Device" in str(argument.type):
        return torch.device("cuda")
    named = getattr(torch, value, None) if isinstance(value, str) else None
    if isinstance(named, (torch.dtype, torch.layout, torch.memory_format)):
        return named
    return value


# The index writes whose 0-dim `values` a step passes as a Python scalar, which torch wraps in a CPU
# tensor: under one boolean mask torch fills it by one masked-fill GPU kernel, and a value on the
# GPU would take its nonzero-and-scatter path instead.
_INDEX_WRITES = ("index_put_", "index_put")


def _get_recorded_packet(name: str):
    """The dispatcher op a trace records as aten's `name`: aten's, else the op torch's FSDP
    registers under that name in its own namespace (`fsdp::chunk_cat`), which the trace records
    without it."""
    import torch
    import torch.distributed.fsdp  # registers the `fsdp` ops

    packet = getattr(torch.ops.aten, name, None)
    return getattr(torch.ops.fsdp, name) if packet is None else packet


def _build_rotated_replay(function, first: tuple):
    """A call of `function` on the next of the argument sets of `first`, its (positional, keywords),
    rotated past twice the L2 (`_pooled_sets`), the outputs of its last calls held past twice the
    L2, so each call reads its inputs and writes its output as the step does, from memory. The
    replay carries `set_bytes`, one argument set's bytes, which a graph sizes its calls by
    (`build_op_call_graph_calls`)."""
    import torch
    from torch.utils._pytree import tree_leaves

    pooled, set_bytes = _pooled_sets(first)
    sets = itertools.cycle(pooled)
    held = []

    def replay():
        arguments, named = next(sets)
        output = function(*arguments, **named)
        if not held:
            output_bytes = sum(
                leaf.nbytes for leaf in tree_leaves(output) if isinstance(leaf, torch.Tensor)
            )
            held.append(
                collections.deque(maxlen=min(_cold_sets(max(output_bytes, 1)), REPLAY_SETS))
            )
        held[0].append(output)
        return output

    replay.set_bytes = set_bytes
    return replay


def _build_aten_op_call_replay(call: UnprofiledOpCall):
    """The aten call a key records (`[overload, positional, keywords]`) on seeded tensors of its
    dtypes, shapes and strides, its integer indices valid for the axis each indexes
    (`_index_bounds`), an index write's 0-dim value on the CPU as the step passes it
    (`_INDEX_WRITES`); its calls rotate over argument sets and hold their outputs past twice the L2
    (`_build_rotated_replay`)."""
    import torch

    parts = json.loads(call.key)
    packet, _, overload = parts[0].partition(".")
    positional, keywords = parts[1], dict(parts[2])
    function = getattr(_get_recorded_packet(packet), overload or "default")
    # torch's FSDP calls `split_with_sizes_copy` with `out` tensors through an op of its own of
    # the same name; aten's `out` overload is the one that takes them.
    if "out" in keywords and all(argument.name != "out" for argument in function._schema.arguments):
        function = _get_recorded_packet(packet).out
    name_to_schema_argument = {argument.name: argument for argument in function._schema.arguments}
    names = list(name_to_schema_argument)

    def encoded(value):
        if isinstance(value, list) and value[:1] == ["tensor"]:
            return {"shape": value[2]}
        if isinstance(value, list):
            return [encoded(each) for each in value]
        return value

    bounds = _index_bounds(
        function._schema,
        [encoded(value) for value in positional],
        {name: encoded(value) for name, value in keywords.items()},
    )
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)

    def argument(name, value):
        schema_argument = name_to_schema_argument[name]
        if isinstance(value, list) and any((name, index) in bounds for index in range(len(value))):
            return [
                _build_aten_argument(each, schema_argument, generator, bounds.get((name, position)))
                for position, each in enumerate(value)
            ]
        built = _build_aten_argument(value, schema_argument, generator, bounds.get(name))
        if packet in _INDEX_WRITES and name == "values" and built.dim() == 0:
            return built.cpu()
        return built

    first = (
        [argument(name, value) for name, value in zip(names, positional)],
        {name: argument(name, value) for name, value in keywords.items()},
    )
    return _build_rotated_replay(function, first)


def _build_recorded_argument(value, generator):
    """A library op's recorded key argument rebuilt on the gpu: a floating tensor seeded at its
    dtype, shape and strides, an integer one zeros (a flag, an offset, a workspace); a framework
    enum by its type's name and its own in TE's module (`transformer_engine_torch`); a dtype by
    name; a list part by part."""
    import torch

    if isinstance(value, list) and value[:1] == ["tensor"]:
        _, dtype, shape, stride = value
        if getattr(torch, dtype).is_floating_point:
            encoded = {"dtype": dtype, "shape": shape, "stride": stride}
            return _replayed_tensor(encoded, None, generator, None)
        tensor = torch.zeros(
            (
                1 + sum((extent - 1) * step for extent, step in zip(shape, stride))
                if all(shape)
                else 0
            ),
            dtype=getattr(torch, dtype),
            device="cuda",
        )
        return torch.as_strided(tensor, shape, stride)
    if isinstance(value, list) and value[:1] == ["object"]:
        import transformer_engine_torch

        _, type_name, name = value
        return getattr(getattr(transformer_engine_torch, type_name), name)
    if isinstance(value, list):
        return [_build_recorded_argument(each, generator) for each in value]
    named = getattr(torch, value, None) if isinstance(value, str) else None
    if isinstance(named, torch.dtype):
        return named
    return value


def _build_packed_offsets(sequences) -> tuple[list[int], list[int]]:
    """The query and KV offsets (`cu_seqlens`) of a packed attention call's `sequences`, each row's
    (query, KV) lengths."""
    return (
        [0, *itertools.accumulate(query for query, _ in sequences)],
        [0, *itertools.accumulate(kv for _, kv in sequences)],
    )


def _find_replay_library(op_directory: str) -> str | None:
    """The library whose import loads the registered op of `op_directory`, for an op replayed on its
    recorded arguments (`OP_NAMESPACE_TO_LIBRARY`); None for any other op."""
    from ultrasim.frontend.compute_modeling.op_registry import find_op_name_in_directory
    from ultrasim.frontend.training.megatron.ops import OP_NAMESPACE_TO_LIBRARY

    if find_op_name_in_directory(op_directory) is None:
        return None
    return OP_NAMESPACE_TO_LIBRARY.get(op_directory.partition(".")[0])


def _build_recorded_call_replay(call: UnprofiledOpCall):
    """A call of TE's or apex's pybind functions or flash-attention's custom ops on its key's
    arguments rebuilt (`_build_recorded_argument`), after the import that loads it
    (`_find_replay_library`); a packed attention call's `cu_seqlens` (its 1-D int32 tensors, the
    query's and the KV's in turn) hold its key's rows (`_build_packed_offsets`). Its calls rotate
    over argument sets and hold their outputs past twice the L2 (`_build_rotated_replay`)."""
    import importlib

    import torch

    from ultrasim.frontend.compute_modeling.op_registry import find_op_name_in_directory
    from ultrasim.frontend.training.megatron.ops import ATTENTION_OP_NAMES

    importlib.import_module(_find_replay_library(call.op_directory))
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)
    parts = json.loads(call.key)
    positional = [_build_recorded_argument(value, generator) for value in parts[1]]
    keywords = {name: _build_recorded_argument(value, generator) for name, value in parts[2]}
    name = find_op_name_in_directory(call.op_directory)
    if name in ATTENTION_OP_NAMES:
        tensors = [
            each for each in [*positional, *keywords.values()] if isinstance(each, torch.Tensor)
        ]
        offsets = [
            each
            for each in tensors
            if each.dtype == torch.int32 and each.dim() == 1 and each.numel() > 1
        ]
        if offsets:
            query_offsets, kv_offsets = _build_packed_offsets(_get_named_parts(parts)["sequences"])
            for index, each in enumerate(offsets):
                each.copy_(torch.tensor((query_offsets, kv_offsets)[index % 2], dtype=each.dtype))
    if "::" in name:
        namespace, _, op = name.partition("::")
        function = getattr(getattr(torch.ops, namespace), op).default
    else:
        path, _, attribute = name.rpartition(".")
        function = getattr(importlib.import_module(path), attribute)
    return _build_rotated_replay(function, (positional, keywords))


# The experts a token is routed to where a TE permutation launch's key does not give it: the
# routing map's density, which moves only its data
_UNRECORDED_TOPK = 8


def _build_permutation_op_call_replay(call: UnprofiledOpCall):
    """A TE permutation triton launch (recorded by its kernel's parameter names) through the
    profiler's maker of that kernel at its key's tokens, experts and hidden size, and its top-k
    where its rows give it (the permute's output rows over its input's), else
    `_UNRECORDED_TOPK`."""
    named = dict(json.loads(call.key)[2])

    def shape(name: str) -> list[int]:
        return named[name][2]

    kernel = call.op_directory.rpartition(".")[2]
    spec = {"hidden": 0, "topk": _UNRECORDED_TOPK}
    if kernel == "_row_id_map_pass_1_kernel":
        spec["tokens"], spec["experts"] = shape("routing_map_ptr")
    elif kernel in ("_row_id_map_pass_2_kernel", "_row_id_map_pass_3_kernel"):
        tokens, width = shape("row_id_map_ptr")
        spec |= {"tokens": tokens, "experts": (width - 1) // 2}
    elif kernel == "_permute_kernel":
        tokens, hidden = shape("input_ptr")
        topk = shape("output_ptr")[0] // tokens
        spec |= {"tokens": tokens, "hidden": hidden, "experts": named["num_experts"], "topk": topk}
    elif kernel == "_unpermute_kernel":
        rows, hidden = shape("input_ptr")
        tokens = shape("output_ptr")[0]
        spec |= {"tokens": tokens, "hidden": hidden, "experts": named["num_experts"]}
        spec["topk"] = rows // tokens
    elif kernel == "_make_chunk_sort_map_kernel":
        spec |= {"tokens": shape("dst_rows_ptr")[0], "experts": shape("split_sizes_ptr")[0]}
    else:
        tokens, hidden = shape("input_ptr")
        spec |= {"tokens": tokens, "hidden": hidden, "experts": 0}
    spec["topk"] = max(1, min(spec["topk"], spec["experts"] or spec["topk"]))
    kernel_to_maker = {
        "_row_id_map_pass_1_kernel": _make_moe_row_id_map_1,
        "_row_id_map_pass_2_kernel": _make_moe_row_id_map_2,
        "_row_id_map_pass_3_kernel": _make_moe_row_id_map_3,
        "_permute_kernel": _make_moe_permute,
        "_unpermute_kernel": _make_moe_unpermute,
        "_make_chunk_sort_map_kernel": _make_moe_chunk_sort_map,
        "_sort_chunks_by_map_kernel": _make_moe_sort_chunks,
    }
    return kernel_to_maker[kernel](spec)


# The replay of each op directory whose call is not an aten op's
_OP_DIRECTORY_TO_REPLAY = {
    "vllm.unified_attention_with_output": _build_attention_op_call_replay,
    "vllm.unified_mla_attention_with_output": _build_mla_op_call_replay,
    "vllm.unified_kv_cache_update": _build_kv_cache_update_op_call_replay,
    "vllm.unified_mla_kv_cache_update": _build_mla_kv_cache_update_op_call_replay,
    "vllm.moe_forward": _build_moe_op_call_replay,
    "vllm.moe_forward_shared": _build_moe_op_call_replay,
    "inductor_fused_kernel": _build_fused_kernel_op_call_replay,
    (
        "vllm.model_executor.layers.fused_moe.router.routing_simulator_router.RoutingSimulator"
        ".simulate_routing"
    ): _build_routing_draw_op_call_replay,
}
_ATTENTION_OP_DIRECTORIES = (
    "vllm.unified_attention_with_output",
    "vllm.unified_mla_attention_with_output",
)


def is_l2_flushed(op_directory: str) -> bool:
    """Whether the L2 is flushed before each timed call of `op_directory`, so each repetition reads
    its inputs as the step does, from memory: an attention op's replay reads one paged KV cache, and
    a TE permutation launch's one set of buffers. An aten call, a library op's call on its recorded
    arguments and a fused group's copy rotate their argument sets past twice the L2 instead: a
    call after the flush finds the L2 full of the flush's written lines, which no step leaves."""
    from ultrasim.frontend.training.megatron.ops import PERMUTATION_LAUNCH_OPS

    return op_directory in _ATTENTION_OP_DIRECTORIES or op_directory in PERMUTATION_LAUNCH_OPS


def build_op_call_replay(call: UnprofiledOpCall):
    """A zero-argument call running `call`'s kernels on this gpu: its op directory's replay
    (`_OP_DIRECTORY_TO_REPLAY`), a rejection sampler launch's (`_build_rejection_op_call_replay`), a
    TE permutation launch's (`_build_permutation_op_call_replay`), a library op's on its
    recorded arguments (`_build_recorded_call_replay`), else an aten op's
    (`_build_aten_op_call_replay`)."""
    from ultrasim.frontend.serving.vllm.ops import REJECTION_LAUNCH_OPS
    from ultrasim.frontend.training.megatron.ops import PERMUTATION_LAUNCH_OPS

    replay = _OP_DIRECTORY_TO_REPLAY.get(call.op_directory)
    if replay is not None:
        return replay(call)
    if call.op_directory in REJECTION_LAUNCH_OPS:
        return _build_rejection_op_call_replay(call)
    if call.op_directory in PERMUTATION_LAUNCH_OPS:
        return _build_permutation_op_call_replay(call)
    if _find_replay_library(call.op_directory) is not None:
        return _build_recorded_call_replay(call)
    if call.op_directory.startswith("aten."):
        return _build_aten_op_call_replay(call)
    raise ValueError(f"{call.op_directory}: no replay profiles this op's calls")


def build_op_call_graph_calls(call: UnprofiledOpCall) -> list:
    """The calls `measure_captured_graph_ms` captures for `call`: `graph_calls` of them, each on the
    next buffer set (a fused kernel's copy, an aten call and a library op's call on their own
    rotated sets, sized by one set; an MLA call on its own latent cache; any other call built again
    on its own buffers and paged KV caches)."""
    import torch

    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    if call.op_directory == "inductor_fused_kernel":
        boundary_bytes = dict(json.loads(call.key)[1:])["boundary_bytes"]
        set_bytes = 2 * 2 * 4096 * max(1, math.ceil(boundary_bytes / 4 / 4096))
        return [build_op_call_replay(call)] * graph_calls(set_bytes, l2_bytes)
    if call.op_directory == "vllm.unified_mla_attention_with_output":
        replay = build_op_call_replay(call)
        layer = _mla_layer(_mla_config(), _get_named_parts(json.loads(call.key)))[1]
        first = layer.kv_cache[0]
        caches = [
            first,
            *(torch.zeros_like(first) for _ in range(graph_calls(first.nbytes, l2_bytes) - 1)),
        ]

        def on_cache(cache):
            def bound():
                layer.kv_cache = [cache]
                replay()

            return bound

        return [on_cache(cache) for cache in caches]
    if call.op_directory.startswith("aten.") and call.op_directory not in _OP_DIRECTORY_TO_REPLAY:
        replay = _build_aten_op_call_replay(call)
        return [replay] * graph_calls(max(replay.set_bytes, 1), l2_bytes)
    if (
        call.op_directory not in _OP_DIRECTORY_TO_REPLAY
        and _find_replay_library(call.op_directory) is not None
    ):
        replay = _build_recorded_call_replay(call)
        return [replay] * graph_calls(max(replay.set_bytes, 1), l2_bytes)
    layer_bytes = 0
    if call.op_directory in ("vllm.moe_forward", "vllm.moe_forward_shared"):
        named = _get_named_parts(json.loads(call.key))
        layer_bytes = _moe_layer(named)[1]
    _release_paged_caches()
    before = torch.cuda.memory_allocated()
    calls = [build_op_call_replay(call)]
    set_bytes = layer_bytes + max(torch.cuda.memory_allocated() - before, 1)
    for _ in range(graph_calls(set_bytes, l2_bytes) - 1):
        _release_paged_caches()
        calls.append(build_op_call_replay(call))
    return calls


def measure_op_call(
    call: UnprofiledOpCall,
    key_template: str,
    is_graph_replay: bool = False,
    call_kernel_count: int = 1,
) -> dict:
    """`call` measured on this gpu: in `kernel_only`, or with `graph` in `graph_replay`, a call of
    `call_kernel_count` kernels (its `kernel_only` point's): {"row": its profiled row under
    `key_template`}, or {"refused": ...} when its timed calls launched different kernel counts."""
    row = {
        "key": key_template,
        "tokens": call.tokens,
        "request_count": call.request_count,
        "flops": call.flops,
        "moved_bytes": call.moved_bytes,
    }
    is_flushed = is_l2_flushed(call.op_directory)
    if is_graph_replay:
        read = measure_captured_graph_ms(
            build_op_call_graph_calls(call), call_kernel_count, call.op_directory, is_flushed
        )
        if isinstance(read, str):
            return {"refused": read}
        ms, kernels = read
        return {"row": {**row, f"{GRAPH_MODE}_ms": ms, f"{GRAPH_MODE}_kernel_count": kernels}}
    replay = build_op_call_replay(call)
    (timed,), (scratch_bytes,) = kernel_only_ms(call.op_directory, [replay], is_flushed)
    counts = {len(kernels) for kernels in timed}
    if len(counts) > 1:
        return {"refused": "its timed calls launched different kernel counts"}
    count = counts.pop()
    return {
        "row": {
            **row,
            "kernel_only_ms": statistics.median(_busy_us(kernels) for kernels in timed) / 1e3,
            "kernel_only_kernel_count": count,
            "scratch_bytes": scratch_bytes,
        }
    }


def get_scheduler_limits(vllm_config) -> dict:
    """The scheduler limits of `vllm_config` that a replay process builds vLLM's layers under
    (`configure_replays`)."""
    scheduler = vllm_config.scheduler_config
    return {
        "max_context_tokens": vllm_config.model_config.max_model_len,
        "max_batched_tokens": scheduler.max_num_batched_tokens,
        "max_request_count": scheduler.max_num_seqs,
    }


def configure_replays(model: dict, scheduler_limits: dict) -> None:
    """This process's replays (`build_op_call_replay`): vLLM's layers built under `model`'s config
    at `scheduler_limits` (`get_scheduler_limits`), its MoE routing uniform, as every reference real
    execution routes."""
    os.environ["VLLM_MOE_ROUTING_SIMULATION_STRATEGY"] = "uniform_random"
    _mla.update(model=model, scheduler_limits=scheduler_limits)


def _run_op_call_worker(
    card_index: int,
    tasks,
    results,
    model: dict,
    scheduler_limits: dict,
    retry: dict | None = None,
) -> None:
    """A worker on the host's card `card_index`: each task of `tasks` measured
    (`measure_op_call`) and put on `results`, `retry` first; its replays configured by
    `configure_replays`."""
    select_cards([card_index])
    configure_replays(model, scheduler_limits)
    import torch

    print(f"WORKER card {card_index} DEVICE {torch.cuda.get_device_name()}", flush=True)
    for task in itertools.chain([retry] if retry else [], iter(tasks.get, None)):
        try:
            result = measure_op_call(
                task["call"], task["key_template"], task["is_graph_replay"], task["kernels"]
            )
        except Exception as error:
            traceback.print_exc()
            result = {"error": f"{type(error).__name__}: {error}"[:300]}
            if "CUDA error" in str(error):
                results.put((task, {**result, "context_lost": card_index}))
                return
        results.put((task, result))


def _start_op_call_worker(
    context, card_index: int, tasks, results, model, scheduler_limits, retry=None
):
    process = context.Process(
        target=_run_op_call_worker,
        args=(card_index, tasks, results, model, scheduler_limits, retry),
    )
    process.start()
    return process


def _measure_op_call_tasks(
    tasks_to_run: list[dict], model: dict, scheduler_limits: dict, card_indices: list[int]
) -> tuple[list, int]:
    """`tasks_to_run` measured by one worker process a card of `card_indices`
    (`_run_op_call_worker`): (the rows that landed, how many tasks failed, were refused or were
    lost)."""
    context = multiprocessing.get_context("spawn")
    tasks, results = context.Queue(), context.Queue()
    for task in tasks_to_run:
        tasks.put(task)
    for _ in card_indices:
        tasks.put(None)
    processes = [
        _start_op_call_worker(context, card_index, tasks, results, model, scheduler_limits)
        for card_index in card_indices
    ]
    rows = _collect_op_call_rows(
        context, tasks, results, processes, len(tasks_to_run), (model, scheduler_limits)
    )
    for process in processes:
        process.join()
    return rows, len(tasks_to_run) - len(rows)


def _collect_op_call_rows(
    context, tasks, results, processes: list, total: int, worker_arguments: tuple
):
    """The (op directory, row) of each of `total` tasks that landed a row; a worker whose gpu
    context is lost respawned on its card (with `worker_arguments`, the model and the scheduler
    limits), its task retried once."""
    rows, retried, done = [], set(), 0
    started = time.perf_counter()
    while done < total:
        try:
            task, result = results.get(timeout=60)
        except queue.Empty:
            if not any(process.is_alive() for process in processes):
                break
            continue
        call = task["call"]
        if "context_lost" in result:
            retry = None if call in retried else task
            retried.add(call)
            card_index = result["context_lost"]
            print(f"RESPAWN card {card_index} {call.key[:300]}: {result['error']}", flush=True)
            processes.append(
                _start_op_call_worker(context, card_index, tasks, results, *worker_arguments, retry)
            )
            if retry:
                continue
        done += 1
        if "row" in result:
            rows.append((call.op_directory, result["row"]))
        else:
            reason = result.get("refused") or result.get("error")
            print(f"FAILED {call.op_directory} {call.key[:300]}: {reason}", flush=True)
        if done % CHUNK_POINTS == 0 or done == total:
            print(f"PROGRESS {done}/{total} wall_s {time.perf_counter() - started:.0f}", flush=True)
    return rows


def merge_profiled_rows(rows: list[tuple[str, dict]], run: Path) -> None:
    """Each (op directory, row) of `rows` into the run `run`: a row of a profiled call's key
    template and step joins its times to that call's, any other row is added."""
    from ultrasim.frontend.compute_modeling.pricing import (
        PROFILING_MODES,
        ProfiledOpCall,
        read_profiled_op_calls,
        write_profiled_op_calls,
    )

    directory_to_rows = collections.defaultdict(list)
    for op_directory, row in rows:
        directory_to_rows[op_directory].append(row)
    for op_directory, added in directory_to_rows.items():
        path = run / op_directory / "points.csv"
        step_to_call = {
            (call.key_template, call.tokens, call.request_count): call
            for call in (read_profiled_op_calls(path) if path.exists() else [])
        }
        for row in added:
            step = (row["key"], row["tokens"], row["request_count"])
            mode_to_ms_and_kernel_count = (
                dict(step_to_call[step].mode_to_ms_and_kernel_count) if step in step_to_call else {}
            )
            for mode in PROFILING_MODES:
                if f"{mode}_ms" in row:
                    mode_to_ms_and_kernel_count[mode] = (
                        row[f"{mode}_ms"],
                        row[f"{mode}_kernel_count"],
                    )
            step_to_call[step] = ProfiledOpCall(
                row["key"],
                row["tokens"],
                row["request_count"],
                row["flops"],
                row["moved_bytes"],
                mode_to_ms_and_kernel_count,
                row.get(
                    "scratch_bytes",
                    step_to_call[step].scratch_bytes if step in step_to_call else None,
                ),
            )
        write_profiled_op_calls(path, step_to_call.values())


def measure_op_calls(
    calls: list[UnprofiledOpCall],
    runs: tuple[Path, ...],
    model: dict,
    scheduler_limits: dict,
    card_indices: list[int],
) -> int:
    """`calls` measured on the host's cards `card_indices` and merged into the run `runs[0]`,
    each under its key template (`UnprofiledOpCall.key_template`); the other runs, which with it are
    the profiling table, are only read: first in `kernel_only` each call read in another mode than
    `graph_replay`, then in `graph_replay` each call read there, an op directory's graphs in
    workers of their own, each at its `kernel_only` point's kernels; `model` and
    `scheduler_limits` (`get_scheduler_limits`) the config and the limits vLLM's layers are built
    under. Returns how many measurements failed or were refused."""
    from ultrasim.frontend.compute_modeling.pricing import ProfilingTable

    eager = [
        {"call": call, "key_template": call.key_template, "is_graph_replay": False, "kernels": 1}
        for call in calls
        if call.modes - {GRAPH_MODE}
    ]
    failed_count = 0
    if eager:
        rows, failed_count = _measure_op_call_tasks(eager, model, scheduler_limits, card_indices)
        merge_profiled_rows(rows, runs[0])
    table = ProfilingTable.from_run_directories(runs)
    directory_to_graphs = collections.defaultdict(list)
    for call in calls:
        if GRAPH_MODE not in call.modes:
            continue
        point = table.find_price(
            call.op_directory, call.key, call.tokens, call.request_count, "kernel_only"
        )
        kernels = point[1] if point is not None else 1
        directory_to_graphs[call.op_directory].append(
            {
                "call": call,
                "key_template": call.key_template,
                "is_graph_replay": True,
                "kernels": kernels,
            }
        )
    for _, graph_tasks in sorted(directory_to_graphs.items()):
        rows, failed = _measure_op_call_tasks(graph_tasks, model, scheduler_limits, card_indices)
        merge_profiled_rows(rows, runs[0])
        failed_count += failed
    return failed_count
