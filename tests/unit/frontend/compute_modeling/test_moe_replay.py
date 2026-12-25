# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A fused MoE call is replayed at the local experts its key hits: the key's `experts_hit` where it
names one (a hot expert-parallel rank's call), else its routing's own count. The routing ids are a
torch tensor, so the module is no `cpu_only` one."""

import json

from ultrasim.frontend.compute_modeling.profiler import (
    UnprofiledOpCall,
    build_moe_replay_spec,
    moe_routing,
)

# 8 of 64 experts local, top 8 of them a token
_LAYER = {
    "local_experts": 8,
    "global_experts": 64,
    "topk": 8,
    "hidden": 64,
    "intermediate": 128,
    "activation": "silu",
    "quant": "unquantized",
    "bias": 0,
    "routing": "uniform",
}


def _build_moe_call(layer: dict) -> UnprofiledOpCall:
    """A fused MoE call routing 16 tokens over `layer`."""
    hidden_states = ["tensor", "bfloat16", [16, 64], [64, 1]]
    key = json.dumps(
        [
            "moe_forward.default",
            [],
            [["hidden_states", hidden_states]],
            ["layer", sorted(layer.items())],
        ]
    )
    return UnprofiledOpCall("vllm.moe_forward", key, 16, 1, 0, 0, frozenset({"graph_replay"}), key)


def _count_local_experts_hit(call: UnprofiledOpCall) -> int:
    ids = moe_routing(build_moe_replay_spec(call)).tolist()
    return len({expert for row in ids for expert in row if expert < _LAYER["local_experts"]})


def test_moe_replay_hits_routing_count():
    # uniform routing of 16 × 8 slots over 64 experts: 8 × (1 − (63 / 64)^128) = 6.93, so 7 hit
    assert _count_local_experts_hit(_build_moe_call(_LAYER)) == 7


def test_moe_replay_hits_hot_key_count():
    # a hot rank's call hits all 8 of its local experts, which its key names
    assert _count_local_experts_hit(_build_moe_call({**_LAYER, "experts_hit": 8})) == 8
