# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What UltraSim adds to vLLM's ops (`op_registry`).

A vLLM op that names its layer (`layer_name`) reads facts of the layer its tensors do not carry: its
class's `get_layer_features(layer, step_facts)` gives them, and they join the call's key. An
attention call's work is its requests' (query, KV) lengths (`build_attention_batch`), which the step
gives at use and which join its key too; attention and the fused MoE give their own flops and bytes
(`calculate_flops_and_bytes`), since their arguments do not hold the work, and a call whose tensors
are not what its kernel moves gives its own bytes. A class whose call's key holds its whole count
counts it from the key (`calculate_counts_at_key`), as the trace and a table read both do. No vLLM
import at module top: a class reads vLLM's objects only as the step hands them.
"""

from __future__ import annotations

from ultrasim.frontend.compute_modeling.op_registry import Op, register_op
from ultrasim.frontend.compute_modeling.pricing import (
    AttentionEfficiency,
    MlaAttentionEfficiency,
    get_key_part,
)

ELEMENT_BYTES = 2

# The bytes of an element of each dtype a key or a KV cache names, by its torch name: a cpu-only
# reader imports no torch
DTYPE_TO_ELEMENT_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2": 1,
    "float8_e5m2fnuz": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
    "float64": 8,
    "int64": 8,
}


def kv_dtype(kv_spec) -> str:
    """A KV spec's cache dtype by its torch name (`bfloat16`)."""
    return str(kv_spec.dtype).removeprefix("torch.")


def window_start(q: int, kv: int, window: int) -> int:
    """The first key a sliding request of `q` queries over `kv` keys reads: its first query's
    position less `window` − 1."""
    return max(0, kv - q - (window - 1))


def windowed_reads(sequences, window: int) -> tuple[int, int]:
    """A sliding layer's attention call as its (causal pairs, KV read): each query reads its last
    `window` keys, itself included, and each sequence its keys from its window start."""
    pairs = 0
    kv_read = 0
    for q, kv in sequences:
        first = kv - q + 1
        last_short = min(kv, window - 1)
        if last_short >= first:
            pairs += (first + last_short) * (last_short - first + 1) // 2
        pairs += max(0, kv - max(first, window) + 1) * window
        kv_read += kv - window_start(q, kv, window)
    return pairs, kv_read


def count_causal_pairs(sequences) -> int:
    """The (query, key) pairs a head computes over `sequences` [(q, kv)]: each request's q queries
    are its last q positions, each reading the keys up to itself."""
    return sum(q * kv - q * (q - 1) // 2 for q, kv in sequences)


@register_op("vllm::unified_attention_with_output")
class UnifiedAttention(Op):
    """vLLM's attention over a paged KV cache (FlashAttention): its heads and head size off its
    layer and the layer's KV spec, its sliding window (0: full) and whether it has sinks; its work
    the step's requests' (query, KV) lengths."""

    efficiency_model = AttentionEfficiency

    @staticmethod
    def get_layer_features(layer, step_facts) -> dict:
        kv_spec = step_facts["kv_cache_specs"][layer.layer_name]
        return {
            "heads": layer.num_heads,
            "kv_heads": layer.num_kv_heads,
            "head_dim": kv_spec.head_size,
            "kv_dtype": kv_dtype(kv_spec),
            "window": kv_spec.sliding_window or 0,
            "sinks": int(layer.has_sink),
        }

    @staticmethod
    def build_attention_batch(decodes, prefills, decode_query_tokens: int, max_splits: int) -> dict:
        """The step's requests as (query, KV) lengths, decodes first as vLLM batches its running
        requests: `decodes` each (query tokens, KV length with them), `prefills` each (new tokens,
        context before them); `max_splits` the split bound the call launches at (vLLM's full
        CUDA graph's, else 0)."""
        sequences = [list(decode) for decode in decodes]
        sequences += [[tokens, context + tokens] for tokens, context in prefills]
        return {"max_splits": max_splits, "sequences": sequences}

    @staticmethod
    def calculate_flops_and_bytes(
        layer_features: dict, attention_batch: dict
    ) -> tuple[float, float]:
        """Its causal pairs a head at 4 flops a pair a head dim (QKᵀ and PV), its KV read once a KV
        head at the cache's dtype, and each request's queries and outputs; a sliding layer's the
        pairs and KV its window reads."""
        sequences = attention_batch["sequences"]
        if layer_features["window"]:
            pairs, kv_read = windowed_reads(sequences, layer_features["window"])
        else:
            pairs, kv_read = count_causal_pairs(sequences), sum(kv for _, kv in sequences)
        head_dim = layer_features["head_dim"]
        flops = 4 * layer_features["heads"] * head_dim * pairs
        cache_bytes = DTYPE_TO_ELEMENT_BYTES[layer_features["kv_dtype"]]
        kv_bytes = kv_read * layer_features["kv_heads"] * head_dim * 2 * cache_bytes
        query_bytes = len(sequences) * layer_features["heads"] * head_dim * 2 * ELEMENT_BYTES
        return flops, kv_bytes + query_bytes

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float]:
        return UnifiedAttention.calculate_flops_and_bytes(
            get_key_part(key, "layer"), get_key_part(key, "attention_batch")
        )


@register_op("vllm::unified_mla_attention_with_output")
class UnifiedMlaAttention(Op):
    """vLLM's multi-head latent attention: its heads and latent sizes off its layer; its work the
    step's decodes over the latent cache and its prefill chunks over the expanded heads, as sums."""

    efficiency_model = MlaAttentionEfficiency

    @staticmethod
    def get_layer_features(layer, step_facts) -> dict:
        kv_spec = step_facts["kv_cache_specs"][layer.layer_name]
        return {
            "heads": layer.num_heads,
            "kv_lora_rank": layer.kv_lora_rank,
            "qk_nope_head_dim": layer.qk_nope_head_dim,
            "qk_rope_head_dim": layer.qk_rope_head_dim,
            "v_head_dim": layer.v_head_dim,
            "kv_dtype": kv_dtype(kv_spec),
        }

    @staticmethod
    def build_attention_batch(decodes, prefills, decode_query_tokens: int, max_splits: int) -> dict:
        """The step's requests as sums, its form named (`is_decode_only`): a decode-only step's
        causal pairs (`s1c`), KV and requests, its decodes' fields 0; a step with prefill chunks
        those of its chunks, and its decodes' KV and count apart. FlashMLA takes no split bound."""
        if not prefills:
            q = decode_query_tokens
            return {
                "is_decode_only": True,
                "decode_query_tokens": q,
                "s1c": sum(q * kv - q * (q - 1) // 2 for _, kv in decodes),
                "kv_sum": sum(kv for _, kv in decodes),
                "requests": len(decodes),
                "decode_kv_sum": 0,
                "decodes": 0,
            }
        return {
            "is_decode_only": False,
            "decode_query_tokens": decode_query_tokens,
            "s1c": sum(tokens * (context + tokens / 2) for tokens, context in prefills),
            "kv_sum": sum(context + tokens for tokens, context in prefills),
            "requests": len(prefills),
            "decode_kv_sum": sum(kv for _, kv in decodes),
            "decodes": len(decodes),
        }

    @staticmethod
    def calculate_flops_and_bytes(
        layer_features: dict, attention_batch: dict
    ) -> tuple[float, float]:
        """A decode reads the latent cache at its dtype, 2 · latent + rope flops a pair a head; a
        prefill chunk the expanded heads, nope + rope + value flops a pair a head."""
        latent, rope = layer_features["kv_lora_rank"], layer_features["qk_rope_head_dim"]
        heads = layer_features["heads"]
        cache_bytes = DTYPE_TO_ELEMENT_BYTES[layer_features["kv_dtype"]]
        batch = attention_batch

        def calculate_latent_reads(pairs, kv_sum, requests):
            flops = 2 * heads * pairs * (2 * latent + rope)
            cache_read_bytes = kv_sum * (latent + rope) * cache_bytes
            return flops, cache_read_bytes + requests * heads * (2 * latent + rope) * ELEMENT_BYTES

        if batch["is_decode_only"]:
            return calculate_latent_reads(batch["s1c"], batch["kv_sum"], batch["requests"])
        width = layer_features["qk_nope_head_dim"] + rope + layer_features["v_head_dim"]
        flops = 2 * heads * batch["s1c"] * width
        moved = batch["kv_sum"] * heads * width * ELEMENT_BYTES
        decode_pairs = batch["decode_kv_sum"] * batch["decode_query_tokens"]
        decode_flops, decode_moved = calculate_latent_reads(
            decode_pairs, batch["decode_kv_sum"], batch["decodes"]
        )
        return flops + decode_flops, moved + decode_moved

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float]:
        return UnifiedMlaAttention.calculate_flops_and_bytes(
            get_key_part(key, "layer"), get_key_part(key, "attention_batch")
        )


# The bytes of one slot a new token is written to (vLLM's int64 slot mapping)
SLOT_BYTES = 8


def count_key_tensor_elements(value) -> int:
    """The elements of a key's tensor (`("tensor", dtype, shape, strides)`)."""
    elements = 1
    for size in value[2]:
        elements *= size
    return elements


def get_key_tensor_bytes(value) -> int:
    """The bytes of a key's tensor (`("tensor", dtype, shape, strides)`) at its dtype."""
    return count_key_tensor_elements(value) * DTYPE_TO_ELEMENT_BYTES[value[1]]


def calculate_cache_write_bytes(written: list, cache_dtype: str) -> int:
    """The bytes of a KV update writing the key tensors `written` (their rows the new tokens) into a
    cache of `cache_dtype`: each read at its own dtype and written at the cache's, which quantizes
    it on the way in, and each new token's slot read."""
    read_bytes = sum(get_key_tensor_bytes(value) for value in written)
    elements = sum(count_key_tensor_elements(value) for value in written)
    written_bytes = elements * DTYPE_TO_ELEMENT_BYTES[cache_dtype]
    return read_bytes + written_bytes + written[0][2][0] * SLOT_BYTES


@register_op("vllm::unified_kv_cache_update")
class KvCacheUpdate(Op):
    """The new tokens' keys and values written into the paged cache, at its layer's KV dtype. Its
    bytes are its own: the cache it writes is no argument of the call."""

    @staticmethod
    def get_layer_features(layer, step_facts) -> dict:
        return {"kv_dtype": kv_dtype(step_facts["kv_cache_specs"][layer.layer_name])}

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float]:
        """No flops; its keys and values read at their dtype and written into the cache at its KV
        dtype (`calculate_cache_write_bytes`)."""
        keywords = dict(key[2])
        return 0, calculate_cache_write_bytes(
            [keywords["key"], keywords["value"]], get_key_part(key, "layer")["kv_dtype"]
        )


@register_op("vllm::unified_mla_kv_cache_update")
class MlaKvCacheUpdate(Op):
    """An MLA layer's latent and rotary key written into its cache, at its layer's KV dtype. Its
    bytes are its own: the cache it writes is no argument of the call."""

    @staticmethod
    def get_layer_features(layer, step_facts) -> dict:
        return {"kv_dtype": kv_dtype(step_facts["kv_cache_specs"][layer.layer_name])}

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float]:
        """No flops; its latent and rotary key read at their dtype and written into the cache at its
        KV dtype (`calculate_cache_write_bytes`)."""
        keywords = dict(key[2])
        return 0, calculate_cache_write_bytes(
            [keywords["kv_c_normed"], keywords["k_pe"]], get_key_part(key, "layer")["kv_dtype"]
        )


def expected_experts_hit(tokens: int, local_experts: int, global_experts: int, topk: int) -> int:
    """The distinct local experts a fused MoE call hits, expected under uniform routing as vLLM's
    `uniform_random` draws it (every slot of a token independent): local · (1 − (1 − 1 /
    global)^(tokens · topk)), to the nearest count."""
    missed = (1 - 1 / global_experts) ** (tokens * topk)
    return max(1, round(local_experts * (1 - missed)))


def balanced_expert_ids(tokens: int, global_experts: int, topk: int) -> list[list[int]]:
    """Each token's top-k experts under `balanced` routing (`Serving.expert_routing`): token t takes
    (t mod S) + j·S, j < k, S = global / k, so a token's experts are distinct and every expert gets
    tokens / S of them; the rank that measures holds experts 0..local − 1."""
    stride = global_experts // topk
    return [[token % stride + j * stride for j in range(topk)] for token in range(tokens)]


def balanced_experts_hit(tokens: int, local_experts: int, global_experts: int, topk: int) -> int:
    """The distinct local experts (0..local − 1) a fused MoE call hits under `balanced` routing
    (`balanced_expert_ids`)."""
    stride = global_experts // topk
    hit = 0
    for slot in range(topk):
        width = min(stride, local_experts - slot * stride)
        if width > 0:
            hit = hit + min(tokens, width)
    return max(1, hit)


# A quantisation's weight bytes an element: MXFP4 packs two values a byte beside one E8M0 scale byte
# a 32-value block. A quantisation not listed counts bf16 weights.
QUANT_TO_WEIGHT_ELEMENT_BYTES = {"mxfp4": 0.5 + 1 / 32}
# A quantisation's expert bias bytes an element: vLLM's Triton MXFP4 MoE converts them to fp32.
QUANT_TO_BIAS_ELEMENT_BYTES = {"mxfp4": 4}


@register_op("vllm::moe_forward", "vllm::moe_forward_shared")
class FusedMoe(Op):
    """vLLM's FusedMoE routed experts: its experts, top-k, sizes and kernel-picking facts off its
    layer, and the launch's expert routing (`Serving.expert_routing`)."""

    @staticmethod
    def get_layer_features(layer, step_facts) -> dict:
        quant = layer.quant_config.get_name() if layer.quant_config is not None else "unquantized"
        return {
            "local_experts": layer.local_num_experts,
            "global_experts": layer.global_num_experts,
            "topk": layer.top_k,
            "hidden": layer.hidden_size,
            "intermediate": layer.intermediate_size_per_partition,
            "activation": layer.activation.value,
            "quant": quant,
            "bias": int(layer.moe_config.has_bias),
            "routing": step_facts["expert_routing"],
        }

    @staticmethod
    def calculate_experts_hit(layer_features: dict, tokens: int) -> int:
        """The distinct local experts a call routing `tokens` tokens hits at its launch's
        routing."""
        features = layer_features
        hits = balanced_experts_hit if features["routing"] == "balanced" else expected_experts_hit
        return hits(tokens, features["local_experts"], features["global_experts"], features["topk"])

    @staticmethod
    def get_call_key_at(key: tuple, tokens: int, experts_hit: int) -> tuple:
        """The key (`get_op_call_key` with its layer part) of the same call routing `tokens` tokens
        and hitting `experts_hit` local experts: each token-leading tensor argument (hidden states,
        router logits, shared experts' input) with `tokens` rows, its strides kept; its layer part
        names `experts_hit` where it departs from the routing's own count
        (`calculate_experts_hit`), so a call reading more weights never reads the profiled time of
        one reading fewer."""
        name, positional, keywords, *rest = key

        def get_value_at_tokens(value):
            if isinstance(value, tuple) and value[:1] == ("tensor",):
                kind, dtype, shape, stride = value
                return (kind, dtype, (tokens, *shape[1:]), stride)
            return value

        keywords = tuple((argument, get_value_at_tokens(value)) for argument, value in keywords)
        parts = dict(rest)
        layer_features = dict(parts["layer"])
        if experts_hit != FusedMoe.calculate_experts_hit(layer_features, tokens):
            layer_features["experts_hit"] = experts_hit
            parts["layer"] = tuple(sorted(layer_features.items()))
        return (name, positional, keywords, *parts.items())

    @staticmethod
    def calculate_flops_and_bytes(
        layer_features: dict, tokens: int, experts_hit: int
    ) -> tuple[float, float]:
        """The local experts' share of `tokens` routed tokens through gate-up (hidden → 2 ·
        intermediate) and down; the weights read are the `experts_hit` experts' (vLLM's kernel skips
        the blocks of an expert no token routes to) at their quantisation's bytes an element, and so
        are the biases of a layer that has them."""
        features = layer_features
        routed = tokens * features["topk"] * features["local_experts"] / features["global_experts"]
        hidden, intermediate = features["hidden"], features["intermediate"]
        flops = 2 * routed * hidden * 3 * intermediate
        weights = experts_hit * 3 * hidden * intermediate
        weights *= QUANT_TO_WEIGHT_ELEMENT_BYTES.get(features["quant"], ELEMENT_BYTES)
        biases = experts_hit * features["bias"] * (2 * intermediate + hidden)
        biases *= QUANT_TO_BIAS_ELEMENT_BYTES.get(features["quant"], ELEMENT_BYTES)
        activations = routed * (2 * hidden + 3 * intermediate) * ELEMENT_BYTES
        return flops, weights + biases + activations

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float]:
        """`calculate_flops_and_bytes` at its hidden states' rows and the experts its layer part
        names, else its routing's own count (`get_call_key_at`)."""
        layer_features = get_key_part(key, "layer")
        tokens = dict(key[2])["hidden_states"][2][0]
        experts_hit = layer_features.get(
            "experts_hit", FusedMoe.calculate_experts_hit(layer_features, tokens)
        )
        return FusedMoe.calculate_flops_and_bytes(layer_features, tokens, experts_hit)


# vLLM's forced-routing draw (`RoutingSimulator.simulate_routing`), once a MoE layer a step on a
# launch that sets `VLLM_MOE_ROUTING_SIMULATION_STRATEGY`: a harness call the trace never records,
# keyed by the layer's routed tokens, its global experts and its top-k.
ROUTING_DRAW_OP = (
    "vllm.model_executor.layers.fused_moe.router.routing_simulator_router.RoutingSimulator"
    ".simulate_routing"
)


def get_routing_draw_key(tokens: int, experts: int, topk: int) -> tuple:
    """The key of one routing draw over `tokens` tokens of `experts` experts, top-`topk`."""
    return (ROUTING_DRAW_OP, ("tokens", tokens), ("experts", experts), ("topk", topk))


def calculate_routing_draw_bytes(tokens: int, topk: int) -> int:
    """The bytes one routing draw moves: the drawn ids and their weights, written once."""
    return 2 * tokens * topk * ELEMENT_BYTES


@register_op(
    "_C::rms_norm",
    "_C::fused_add_rms_norm",
    "_C::rotary_embedding",
    "_C::silu_and_mul",
)
class InPlaceOpFake(Op):
    """The fake of an enabled CustomOp's kernel call (`forward_cuda`): a dispatcher op that writes
    into its arguments and returns nothing, which vLLM ships no fake for."""

    @staticmethod
    def fake_outputs(*arguments, **keywords):
        return None


@register_op("vllm::flashinfer_rotary_embedding")
class FlashinferRotary(Op):
    """FlashInfer's rotary embedding, a custom op vLLM ships a fake for: registered so that a trace
    keeps its arguments by name."""


_rejection_sampler = "vllm.v1.sample.rejection_sampler"
REJECTION_LAUNCH_OPS = (
    f"{_rejection_sampler}.rejection_greedy_sample_kernel",
    f"{_rejection_sampler}.rejection_random_sample_kernel",
    f"{_rejection_sampler}.expand_kernel",
    f"{_rejection_sampler}.sample_recovered_tokens_kernel",
)
# The arguments the random rejection sampler reads or writes once a draft token, and once a request
_REJECTION_DRAFT_TOKEN_ARGUMENTS = (
    "draft_token_ids_ptr",
    "draft_probs_ptr",
    "target_probs_ptr",
    "uniform_probs_ptr",
    "recovered_token_ids_ptr",
    "output_token_ids_ptr",
)
_REJECTION_REQUEST_ARGUMENTS = (
    "cu_num_draft_tokens_ptr",
    "is_greedy_ptr",
    "bonus_token_ids_ptr",
    "output_token_ids_ptr",
)


@register_op(f"{_rejection_sampler}.rejection_random_sample_kernel")
class RejectionRandomSample(Op):
    """vLLM's random rejection sampling launch, its bytes its own: each program walks its request's
    draft tokens and reads one element of each draft token's probability rows, never a row."""

    @staticmethod
    def calculate_moved_bytes(**launch) -> int:
        """One element of each of its draft-token arguments a draft token (the draft probabilities
        only when the drafter gives them) and one of each of its request arguments a request, the
        output ids written among them."""
        draft_tokens, requests = launch["draft_token_ids_ptr"].shape[0], launch["grid"][0]
        token_bytes = sum(
            launch[name].dtype.itemsize
            for name in _REJECTION_DRAFT_TOKEN_ARGUMENTS
            if launch[name] is not None
        )
        request_bytes = sum(launch[name].dtype.itemsize for name in _REJECTION_REQUEST_ARGUMENTS)
        return draft_tokens * token_bytes + requests * request_bytes
