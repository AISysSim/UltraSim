# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What a Megatron model's trace runs besides its registered ops (`ops`): its compiled regions."""

from __future__ import annotations

_fusions = "megatron.core.fusions"
# Megatron's `jit_fuser` (`torch.compile`) functions: traced eagerly, every aten operator inside
# tagged with the region (`tracing.compiled_regions`); one region call is one fused kernel launch of
# the real execution, priced by Inductor's rule (`inductor.fused_groups`)
# (megatron-core 0.16.1). A dense model's SwiGLU (`bias_activation_fusion`: `SwiGLUFunction`, its
# `bias_swiglu` twin under a bias) and the native fused cross entropy (`cross_entropy_loss_fusion`,
# Megatron-Bridge's default: `fused_vocab_parallel_cross_entropy`) run here too: unlisted, the
# trace priced each of their aten ops as an eager kernel (Llama-3.2-1B DP8:
# about 10 ms a micro-batch where the real step runs under 2 ms of Inductor kernels).
regions = (
    f"{_fusions}.fused_bias_swiglu.swiglu",
    f"{_fusions}.fused_bias_swiglu.swiglu_back",
    f"{_fusions}.fused_bias_swiglu.bias_swiglu",
    f"{_fusions}.fused_bias_swiglu.bias_swiglu_back",
    f"{_fusions}.fused_bias_swiglu.weighted_swiglu",
    f"{_fusions}.fused_bias_swiglu.weighted_swiglu_back",
    f"{_fusions}.fused_bias_dropout.bias_dropout_add_fused_train",
    f"{_fusions}.fused_cross_entropy.calculate_logits_max",
    f"{_fusions}.fused_cross_entropy.calculate_predicted_logits",
    f"{_fusions}.fused_cross_entropy.calculate_cross_entropy_loss",
    f"{_fusions}.fused_cross_entropy.calculate_gradients",
)
# The regions `torch.compile` gives one buffer their Python bodies do not hold: it turns an indexed
# write into the region's first argument (`VocabParallelCrossEntropy`, tensor_parallel/
# cross_entropy.py) into a new tensor of that argument's shape and dtype, copied back into it.
buffered_regions = (
    f"{_fusions}.fused_cross_entropy.calculate_predicted_logits",
    f"{_fusions}.fused_cross_entropy.calculate_gradients",
)
