# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The hottest expert-parallel rank of each MoE layer's routed loads, and the fused MoE call that
rank runs: the experts it hits under the launch's routing, the weights of each expert it hits at
their quantisation's bytes, keyed apart from the traced call when it hits more."""

import pytest

from ultrasim.frontend.compute_modeling.pricing import format_op_call_key
from ultrasim.frontend.serving.vllm.engine import hot_loads
from ultrasim.frontend.serving.vllm.ops import FusedMoe

pytestmark = pytest.mark.cpu_only

# 4 of 16 experts on the rank, top-2, hidden 8, intermediate 4, bf16 and no bias
LAYER = {
    "local_experts": 4,
    "global_experts": 16,
    "topk": 2,
    "hidden": 8,
    "intermediate": 4,
    "activation": "silu",
    "quant": "unquantized",
    "bias": 0,
    "routing": "uniform",
}


def build_moe_key(tokens: int) -> tuple:
    hidden_states = ("tensor", "bfloat16", (tokens, 8), (8, 1))
    return (
        "moe_forward.default",
        (),
        (("hidden_states", hidden_states), ("layer_name", "layers.0.mlp.experts")),
        ("layer", tuple(sorted(LAYER.items()))),
    )


def test_moe_hot_loads_pick_hottest_rank():
    assert hot_loads(((1, 1, 6, 0), (2, 2, 2, 2)), ep=2, experts=4) == ((0.75, 1), (0.5, 2))
    assert hot_loads(None, ep=2, experts=4) is None


def test_fused_moe_bytes_read_weights_of_each_expert_hit():
    # 8 tokens · top-2 · 4 / 16 = 4 routed rows: 2 · 4 · 8 · 3 · 4 = 768 flops; activations
    # 4 · (2 · 8 + 3 · 4) · 2 = 224 bytes; an expert's gate-up and down 3 · 8 · 4 · 2 = 192 bytes
    assert FusedMoe.calculate_flops_and_bytes(LAYER, 8, 2) == (768, 224 + 2 * 192)
    assert FusedMoe.calculate_flops_and_bytes(LAYER, 8, 4) == (768, 224 + 4 * 192)


def test_hot_call_hitting_more_experts_is_keyed_apart():
    traced = build_moe_key(8)
    # uniform routing of 16 slots over 16 experts hits round(4 · (1 − (15/16)^16)) = 3 local ones
    assert FusedMoe.calculate_experts_hit(LAYER, 8) == 3
    assert format_op_call_key(FusedMoe.get_call_key_at(traced, 8, 3)) == format_op_call_key(traced)

    hot = FusedMoe.get_call_key_at(traced, 8, 4)
    assert dict(dict(hot[3:])["layer"]) == {**LAYER, "experts_hit": 4}
    assert hot[:3] == traced[:3]

    more_tokens = FusedMoe.get_call_key_at(traced, 16, FusedMoe.calculate_experts_hit(LAYER, 16))
    assert dict(more_tokens[2])["hidden_states"][2] == (16, 8)
    assert dict(more_tokens[3:])["layer"] == dict(traced[3:])["layer"]


def test_balanced_routing_hits_the_experts_its_stride_assigns():
    # token t takes experts t mod 8 and 8 + t mod 8 of 16; the rank holds experts 0 to 3, so its
    # 8 tokens hit all four of them, where uniform random routing is expected to hit 3
    balanced = {**LAYER, "routing": "balanced"}
    assert FusedMoe.calculate_experts_hit(balanced, 8) == 4
    assert FusedMoe.calculate_experts_hit(LAYER, 8) == 3
    # tokens 0 and 1 take experts 0 and 1 of the rank, and 8 and 9 of another
    assert FusedMoe.calculate_experts_hit(balanced, 2) == 2
    assert FusedMoe.calculate_experts_hit(balanced, 1) == 1


def test_balanced_routing_hits_the_second_slot_experts_the_rank_holds():
    # 8 experts, top-2: token t takes experts t mod 4 and 4 + t mod 4; the rank holds experts 0 to
    # 5, so tokens 0 to 3 hit 0 to 3 by their first slot and 4 and 5 by their second
    layer = {**LAYER, "local_experts": 6, "global_experts": 8, "routing": "balanced"}
    assert FusedMoe.calculate_experts_hit(layer, 4) == 6
    # token 0 takes experts 0 and 4
    assert FusedMoe.calculate_experts_hit(layer, 1) == 2


def test_balanced_routing_count_is_priced_and_keyed_as_the_traced_call():
    layer = {**LAYER, "routing": "balanced"}
    traced = build_moe_key(8)
    traced = (*traced[:3], ("layer", tuple(sorted(layer.items()))))

    # 4 routed rows: 768 flops; activations 224 bytes; the 4 experts hit read 4 · 192 bytes
    assert FusedMoe.calculate_counts_at_key(traced) == (768, 224 + 4 * 192)
    # the routing's own count is not named in the key; a hotter rank's is
    assert FusedMoe.get_call_key_at(traced, 8, 4) == traced
    hot = FusedMoe.get_call_key_at(traced, 8, 5)
    assert dict(dict(hot[3:])["layer"])["experts_hit"] == 5


def test_mxfp4_weights_count_a_byte_per_two_values_and_a_scale_per_block():
    # 2 experts hit: 2 · 3 · 8 · 4 = 192 weights at 0.5 + 1/32 = 17/32 bytes each, 102 bytes,
    # beside the 224 bytes of activations (4 routed rows · (2 · 8 + 3 · 4) · 2)
    mxfp4 = {**LAYER, "quant": "mxfp4"}
    assert FusedMoe.calculate_flops_and_bytes(mxfp4, 8, 2) == (768, 224 + 102)
    # a quantisation not listed counts bf16 weights: 192 · 2 bytes
    assert FusedMoe.calculate_flops_and_bytes({**LAYER, "quant": "fp8"}, 8, 2) == (768, 224 + 384)


def test_mxfp4_biases_count_four_bytes_a_value():
    # 2 experts hit, each biased over 2 · 4 + 8 = 16 values: 32 values, 128 bytes at fp32 (bf16: 64)
    with_bias = {**LAYER, "bias": 1}
    mxfp4 = {**with_bias, "quant": "mxfp4"}
    assert FusedMoe.calculate_flops_and_bytes(mxfp4, 8, 2) == (768, 224 + 102 + 128)
    assert FusedMoe.calculate_flops_and_bytes(with_bias, 8, 2) == (768, 224 + 384 + 64)
