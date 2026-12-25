# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Every op call a serving simulation of one vLLM launch can read, priced on the launch's engine
(`price_reachable_op_calls`): what `ultrasim calibrate --type gpu` profiles, with an
`UnprofiledOpCallRecorder` for the engine's pricer.

A simulation prices a step at its shape (`VllmEngine.timing`) and its attention calls at the
batch's own work (`VllmEngine.predict_attention_cost`). The shapes reached here are a decode-only
step and a mixed step at each captured CUDA-graph size up to the launch's limit, then at token
counts geometric past the largest captured size; the attention calls of each step kind are priced
over batches whose decodes, KV lengths and prefill chunks span the launch's limits. A token-level
call between two of these token counts reads its token line; an attention call is priced by its
efficiency model, which learns from a sample of these batches.

No vLLM or torch import at module top."""

from __future__ import annotations

import bisect
import collections
import math

from ultrasim.frontend.serving.loop import BatchEntry

# The geometric factor of the token counts past the largest captured size, each a multiple of
# `EAGER_TOKEN_ALIGNMENT`.
EAGER_TOKENS_FACTOR = 1.25
EAGER_TOKEN_ALIGNMENT = 16
# The geometric factors of the attention batches' axes: the decodes, their mean KV length, a
# prefill's chunk and its context.
DECODES_FACTOR = 1.15
KV_FACTOR = 1.25
CHUNK_FACTOR = 2.0
CONTEXT_FACTOR = 2.0
# The longest KV length of a batch's decodes over their mean, below the launch's `max_num_seqs`.
MAX_OVER_MEAN_KV = (1.0, 1.25, 1.5, 2.0, 4.0, 8.0, 64.0)
# The longest chunk of a batch's prefills over their mean.
MAX_OVER_MEAN_CHUNK = (1.0, 2.0, 4.0)
# The KV length of each decode in a traced decode-only step; its attention is priced apart.
REFERENCE_KV_TOKENS = 1024


def build_geometric_series(low: int, high: int, factor: float) -> list[int]:
    """Integers from `low` to `high`, both included, each about `factor` times the one before."""
    if high < low:
        return []
    points = [low]
    while points[-1] < high:
        points.append(min(high, max(points[-1] + 1, math.ceil(points[-1] * factor))))
    return points


def _build_eager_points(first: int, last: int) -> list[int]:
    """`first`, `last` and, geometric between them, multiples of `EAGER_TOKEN_ALIGNMENT`."""
    aligned = {
        -(-count // EAGER_TOKEN_ALIGNMENT) * EAGER_TOKEN_ALIGNMENT
        for count in build_geometric_series(first, last, EAGER_TOKENS_FACTOR)
    }
    return sorted({first, last} | {count for count in aligned if first < count < last})


def build_decode_points(capture_sizes: list[int], query_tokens: int, max_tokens: int) -> list[int]:
    """The padded tokens a decode-only step reaches: every captured size up to the one that pads
    `max_tokens`, then multiples of `query_tokens` past the largest captured size."""
    sizes = sorted(capture_sizes)
    largest = sizes[-1] if sizes else 0
    points = [size for size in sizes if size % query_tokens == 0]
    if max_tokens <= largest:
        cut = sizes[bisect.bisect_left(sizes, max_tokens)]
        return [size for size in points if size <= cut]
    decodes = _build_eager_points(largest // query_tokens + 1, max_tokens // query_tokens)
    return points + [count * query_tokens for count in decodes]


def build_mixed_points(capture_sizes: list[int], budget: int) -> list[int]:
    """The padded tokens a mixed step reaches: every captured size up to the one that pads the
    budget, then geometric up to the budget."""
    sizes = sorted(capture_sizes)
    largest = sizes[-1] if sizes else 0
    if budget <= largest:
        cut = sizes[bisect.bisect_left(sizes, budget)]
        return [size for size in sizes if size <= cut]
    return sizes + _build_eager_points(largest + 1, budget)


def build_representative_kv(
    decodes: int, mean_kv: float, max_over_mean: float, query_tokens: int, limit: int
) -> tuple[int, ...]:
    """The decodes' KV lengths of one batch: one at the max (`mean_kv` × `max_over_mean`, within
    `limit` and the sum), the rest an even share of the remaining sum, each at least
    `query_tokens`."""
    kv_sum = max(round(decodes * mean_kv), decodes * query_tokens)
    kv_max = min(round(mean_kv * max_over_mean), limit, kv_sum - (decodes - 1) * query_tokens)
    kv_max = max(kv_max, math.ceil(kv_sum / decodes), query_tokens)
    others = decodes - 1
    if not others:
        return (kv_max,)
    share, extra = divmod(kv_sum - kv_max, others)
    return (kv_max,) + tuple(max(query_tokens, share + (index < extra)) for index in range(others))


def build_prefill_groups(
    max_step_tokens: int, max_request_count: int, max_chunk_tokens: int
) -> list[tuple[int, ...]]:
    """The prefill chunks a mixed step can hold, each group its chunk lengths: every request count
    over every mean chunk that fits `max_step_tokens`, its longest chunk over the mean each of
    `MAX_OVER_MEAN_CHUNK`."""
    request_counts = build_geometric_series(
        1, min(max_request_count, max_step_tokens), CHUNK_FACTOR
    )
    return sorted(
        {
            build_representative_kv(request_count, mean_tokens, ratio, 1, max_chunk_tokens)
            for request_count in request_counts
            for mean_tokens in build_geometric_series(
                1, min(max_chunk_tokens, max_step_tokens // request_count), CHUNK_FACTOR
            )
            for ratio in MAX_OVER_MEAN_CHUNK
        }
    )


def pair_decodes_with_prefills(
    decode_batches: list, prefill_groups: list, max_step_tokens: int, max_request_count: int
) -> list:
    """Each decode batch beside one prefill group, the groups taken in turn, skipping one that does
    not fit the tokens or the requests its decodes leave: every group meets decode batches of every
    size, and the batches stay as many as the decode batches."""
    batches = []
    group_index = 0
    for decodes in decode_batches:
        max_prefill_tokens = max_step_tokens - sum(query for query, _ in decodes)
        max_prefill_count = max_request_count - len(decodes)
        for _ in prefill_groups:
            chunks = prefill_groups[group_index % len(prefill_groups)]
            group_index += 1
            if sum(chunks) <= max_prefill_tokens and len(chunks) <= max_prefill_count:
                batches.append((list(decodes), [(chunk, 0) for chunk in chunks]))
                break
    return batches


def _list_attention_batches(engine, query_tokens: int, is_decode_only: bool) -> list:
    """The (decodes, prefills) batches a step kind's attention calls are priced at, each entry
    (query or chunk tokens, KV or context tokens): decode-only, every decodes count over every mean
    KV length and max over mean; mixed, those decodes beside the prefills that share their budget
    (`pair_decodes_with_prefills`), and one prefill chunk over every context."""
    scheduler = engine.vllm_config.scheduler_config
    max_num_seqs = scheduler.max_num_seqs
    budget = scheduler.max_num_batched_tokens
    max_model_len = engine.vllm_config.model_config.max_model_len
    max_decode_count = max_num_seqs if is_decode_only else max_num_seqs - 1
    decode_counts = build_geometric_series(1, max_decode_count, DECODES_FACTOR)
    mean_axis = build_geometric_series(query_tokens, max_model_len, KV_FACTOR)
    ratio_axis = sorted(
        {ratio for ratio in MAX_OVER_MEAN_KV if ratio < max_num_seqs} | {float(max_num_seqs)}
    )
    decode_batches = {
        tuple(
            (query_tokens, tokens)
            for tokens in build_representative_kv(count, mean, ratio, query_tokens, max_model_len)
        )
        for count in decode_counts
        for mean in mean_axis
        for ratio in ratio_axis
    }
    if is_decode_only:
        return [(list(decodes), []) for decodes in sorted(decode_batches)]
    prefill_groups = build_prefill_groups(budget, max_num_seqs, max_model_len)
    batches = pair_decodes_with_prefills(
        sorted(decode_batches), prefill_groups, budget, max_num_seqs
    )
    context_axis = [0, *build_geometric_series(1, max_model_len, CONTEXT_FACTOR)]
    batches += [
        ([], [(chunk, context)])
        for chunk in build_geometric_series(1, budget, CHUNK_FACTOR)
        for context in context_axis
    ]
    return batches


def price_reachable_op_calls(engine) -> None:
    """Prices on `engine`'s step pricer (`VllmEngine.step_pricer`) every op call a simulation of
    its launch can read (module docstring): each reached step's calls at its shape, its MoE excess
    at uniform routing and its routing draw, and each step kind's attention calls, of the first
    graph and first eager step of the kind, over its batches (`_list_attention_batches`). Needs
    vLLM and torch to trace; launches nothing."""
    from . import engine as vllm_engine
    from . import step as vllm_step

    vllm_config = engine.vllm_config
    scheduler = vllm_config.scheduler_config
    speculative = vllm_config.speculative_config
    query_tokens = 1 + (speculative.num_speculative_tokens if speculative is not None else 0)
    max_model_len = vllm_config.model_config.max_model_len
    max_decode_tokens = (
        min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens // query_tokens) * query_tokens
    )
    reference_kv = vllm_step.kv_bucket(
        min(REFERENCE_KV_TOKENS, max_model_len), vllm_engine.kv_bin_tokens
    )
    capture_sizes = sorted(engine.capture_sizes)
    steps = [
        vllm_step.StepShape(tokens, tokens // query_tokens, reference_kv, (), query_tokens)
        for tokens in build_decode_points(capture_sizes, query_tokens, max_decode_tokens)
    ]
    steps += [
        vllm_step.StepShape(tokens, 0, 0, ((tokens, 0),))
        for tokens in build_mixed_points(capture_sizes, scheduler.max_num_batched_tokens)
    ]
    kind_to_attention_calls = {}
    label_to_ms = collections.Counter()
    for step in steps:
        is_eager = step.eager(engine.capture_sizes)
        _, timed, _, _ = vllm_step.traced_rows(
            engine.trace(step),
            engine.step_pricer,
            step,
            is_eager,
            engine.parallelism,
            eager_kernel_gap_ns=engine.eager_kernel_gap_ns,
        )
        if engine.routing_draw is not None:
            engine.price_routing_draw(step, timed)
        if engine.parallelism.expert_parallel > 1:
            engine.price_moe_excess(step, timed, engine.parallelism.expert_parallel)
        kind_to_attention_calls.setdefault(
            (step.decode_only, is_eager),
            [call for call, _ in engine.attention_calls(step, timed)],
        )
    for (is_decode_only, _), calls in kind_to_attention_calls.items():
        for decodes, prefills in _list_attention_batches(engine, query_tokens, is_decode_only):
            batch = [
                *(
                    BatchEntry(index, "decode", q, kv_tokens=kv)
                    for index, (q, kv) in enumerate(decodes)
                ),
                *(
                    BatchEntry(len(decodes) + index, "prefill", chunk, kv_tokens=context)
                    for index, (chunk, context) in enumerate(prefills)
                ),
            ]
            engine.predict_attention_cost(calls, batch, label_to_ms)
