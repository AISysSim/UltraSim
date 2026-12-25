# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A Hugging Face `config.json` as Megatron's model: Megatron-Bridge's provider on the trace's fixed
needs."""

from __future__ import annotations

import functools
import json

# Megatron's TransformerConfig flags the trace carries as configured: the fusion flags and the
# recompute fields (the trace runs Megatron's checkpoint as configured).
fusion_flags = (
    "apply_rope_fusion",
    "masked_softmax_fusion",
    "bias_activation_fusion",
    "bias_dropout_fusion",
    "gradient_accumulation_fusion",
    "persist_layer_norm",
    "moe_grouped_gemm",
    "moe_permute_fusion",
)
recompute_fields = ("recompute_granularity", "recompute_method", "recompute_num_layers")
# The fields `_provider` sets itself, never an option's: the trace's fixed needs (the operator
# tables are bf16, the step is packed THD on flash attention) and the parallel sizes.
provider_fields = (
    "params_dtype",
    "fp16",
    "bf16",
    "attention_backend",
    "variable_seq_lengths",
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "expert_model_parallel_size",
    "expert_tensor_parallel_size",
    "virtual_pipeline_model_parallel_size",
    "context_parallel_size",
)
# Megatron-Bridge 0.3.1 (the venv's) carries no bridge for GLM-4.7-Flash: the real launch registers
# DeepSeek-V3's under its architecture, and verl's export uses the same mapping.
bridge_stand_ins = {"Glm4MoeLiteForCausalLM": "DeepseekV3ForCausalLM"}


@functools.cache
def _register_stand_ins() -> None:
    """The launch's patch: GLM-4.7-Flash on DeepSeek-V3's bridge, with Megatron-Bridge 0.6.2's
    GLM-4.7-Flash router settings."""
    from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
    from megatron.bridge.models.deepseek.deepseek_v3_bridge import DeepSeekV3Bridge
    from megatron.bridge.models.mla_provider import MLAModelProvider
    from megatron.core.models.gpt.gpt_model import GPTModel

    @MegatronModelBridge.register_bridge(
        source="Glm4MoeLiteForCausalLM",
        target=GPTModel,
        provider=MLAModelProvider,
        model_type="glm4_moe_lite",
    )
    class Glm47FlashBridge(DeepSeekV3Bridge):
        def provider_bridge(self, hf_pretrained):
            provider = super().provider_bridge(hf_pretrained)
            provider.moe_router_score_function = "sigmoid"
            provider.moe_router_bias_update_rate = 0
            provider.moe_aux_loss_coeff = 0.001
            provider.seq_length = 8192
            return provider


@functools.lru_cache
def _provider(model_text: str, parallelism_text: str):
    import torch
    import transformers
    from megatron.bridge import AutoBridge
    from megatron.core.transformer.enums import AttnBackend

    model = json.loads(model_text)
    parallelism = json.loads(parallelism_text) or {}
    _register_stand_ins()
    hf_config = transformers.AutoConfig.for_model(**model["config"])
    provider = AutoBridge.from_hf_config(hf_config).to_megatron_provider(load_weights=False)
    # Megatron-Bridge 0.3.1 reads `rope_theta` as a config attribute, which transformers 5 moves
    # into `rope_parameters`; it then keeps megatron-core's 10,000 (GLM-4.5-Air's is 1,000,000)
    theta = rope_theta(model["config"])
    if theta is not None:
        provider.rotary_base = theta
    # the step trains the model's main layers only: a bridge maps `num_nextn_predict_layers` to
    # Megatron's multi-token prediction layers, which neither the trace nor the launch trains
    provider.mtp_num_layers = None
    # megatron-core refuses variable sequence lengths on its default allgather dispatcher
    # (TransformerConfig __post_init__), so the dispatcher is alltoall unless an override names
    # another
    fixed = {
        "params_dtype": torch.bfloat16,
        "fp16": False,
        "bf16": True,
        "attention_backend": AttnBackend.flash,
        "variable_seq_lengths": True,
        "moe_token_dispatcher_type": "alltoall",
        "tensor_model_parallel_size": parallelism.get("tensor_parallel", 1),
        "pipeline_model_parallel_size": parallelism.get("pipeline_parallel", 1),
        "expert_model_parallel_size": parallelism.get("expert_parallel", 1),
        "expert_tensor_parallel_size": parallelism.get("expert_tensor_parallel", 1),
        "virtual_pipeline_model_parallel_size": None,
        "context_parallel_size": 1,
    }
    # the trace's construction: Megatron allocates on the CUDA device and runs no initialisation
    construction = {
        "pipeline_dtype": torch.bfloat16,
        "use_cpu_initialization": False,
        "perform_initialization": False,
    }
    for name, value in {**fixed, **model.get("overrides", {}), **construction}.items():
        setattr(provider, name, value)
    provider.finalize()
    return provider


def rope_theta(config: dict) -> float | None:
    """The Hugging Face config's RoPE base: `rope_theta`, or transformers 5's
    `rope_parameters.rope_theta`; None where it names neither."""
    if config.get("rope_theta") is not None:
        return config["rope_theta"]
    return (config.get("rope_parameters") or {}).get("rope_theta")


def megatron_provider(model: dict, parallelism: dict | None = None):
    """Megatron's provider for `model` (`config`, the Hugging Face config; `overrides`,
    TransformerConfig fields of JSON values): Megatron-Bridge's
    `from_hf_config(...).to_megatron_provider(load_weights=False)` (the launch's stand-in bridges
    registered first), the trace's fixed needs and `parallelism`'s sizes (`provider_fields`), the
    overrides and `finalize()`; cached on the JSON text. A model no bridge carries is refused with
    the Bridge's own error."""
    return _provider(json.dumps(model, sort_keys=True), json.dumps(parallelism, sort_keys=True))


def megatron_overrides(options: dict) -> dict:
    """The model's `overrides` from a `training` section's Megatron `options`: each set one that is
    a TransformerConfig field, the provider's own (`provider_fields`) left out; any other name is
    skipped."""
    import dataclasses

    from megatron.core.transformer.transformer_config import TransformerConfig

    transformer_fields = {field.name for field in dataclasses.fields(TransformerConfig)}
    overrides = {}
    for name, value in options.items():
        if value is None or name not in transformer_fields or name in provider_fields:
            continue
        overrides[name] = value
    return overrides


def moe_layer_count(model: dict) -> int:
    """The Hugging Face config's MoE layers, as its provider lays them out (`moe_layer_freq`: a list
    a layer, or every n-th layer)."""
    provider = megatron_provider({"config": model})
    if not provider.num_moe_experts:
        return 0
    frequency = provider.moe_layer_freq
    if isinstance(frequency, list):
        return sum(frequency)
    return len(range(0, provider.num_layers, frequency))
