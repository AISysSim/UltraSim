# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What a vLLM model's trace runs besides its registered ops (`ops`): its compiled
regions and the harness calls a reference real execution makes."""

from __future__ import annotations

# No compiled region: the sampler's rank count (`torch.compile`) is inside the whole
# `Sampler.forward` its row times.
regions = ()
# The forced-routing draw every reference real execution runs
# (`VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`): a harness cost, read out of the
# reference, never a row.
harness = (
    "vllm.model_executor.layers.fused_moe.router.routing_simulator_router.RoutingSimulator.simulate_routing",
)
