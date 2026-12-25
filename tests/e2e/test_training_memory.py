# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The memory a training simulation traces: Megatron's compiled loss regions against the same
regions run on the GPU, and what a rank of a tiny Megatron model holds at its peak."""

import json
from pathlib import Path

import pytest
import torch
from megatron.core.fusions import fused_cross_entropy

from tests.builders import tiny_hf_config
from ultrasim.frontend import tracing
from ultrasim.frontend.training.batch import equal_rows
from ultrasim.frontend.training.megatron import fused_operators
from ultrasim.frontend.training.megatron.engine import MegatronEngine
from ultrasim.frontend.training.megatron.step import megatron_record

MiB = 2**20


def build_region_arguments(region: str) -> tuple:
    """`region`'s arguments on the GPU, as Megatron's cross entropy passes them: 64 MiB of fp32
    logits, 256 tokens over a vocabulary of 65,536."""
    tokens, vocabulary = 256, 65536
    logits = torch.zeros((tokens, 1, vocabulary), device="cuda")
    target = torch.zeros((tokens, 1), dtype=torch.int64, device="cuda")
    if region == "calculate_predicted_logits":
        return logits, target, torch.zeros((tokens, 1), device="cuda"), 0, vocabulary
    loss_gradient = torch.ones((tokens, 1), device="cuda")
    return logits, loss_gradient, target.bool(), target.view(-1)


class RegionCall(torch.nn.Module):
    """A module that calls `region`, since the trace counts what a module's forward makes."""

    def __init__(self, region: str) -> None:
        super().__init__()
        self.region = region

    def forward(self, *arguments):
        return getattr(fused_cross_entropy, self.region)(*arguments)


@pytest.mark.parametrize(
    ("region", "peak_mib"),
    [
        # the buffer; its other outputs are a few kB
        pytest.param("calculate_predicted_logits", 64, id="predicted logits"),
        # the buffer and the bf16 gradient
        pytest.param("calculate_gradients", 96, id="gradients"),
    ],
)
@torch.no_grad()
def test_compiled_region_peak_matches_gpu(region, peak_mib):
    call = RegionCall(region)
    base_bytes = torch.cuda.memory_allocated()
    arguments = build_region_arguments(region)
    # a trace earlier in this process makes `torch.compile` run the region eagerly from then on
    torch.compiler.reset()
    call(*arguments)  # compiles
    torch.cuda.reset_peak_memory_stats()
    argument_bytes = torch.cuda.memory_allocated() - base_bytes
    call(*arguments)
    real_bytes = torch.cuda.max_memory_allocated() - base_bytes - argument_bytes

    with (
        tracing.record(world_size=1, device="cuda") as recording,
        tracing.compiled_regions(fused_operators.regions, fused_operators.buffered_regions),
    ):
        call(*build_region_arguments(region))
    traced_bytes = recording.peak_memory.total_bytes - argument_bytes

    assert real_bytes == pytest.approx(peak_mib * MiB, rel=0.01)
    assert traced_bytes == pytest.approx(real_bytes, rel=0.01)


def record_tiny_step(
    tmp_path,
    *,
    vocabulary=65536,
    tokens=256,
    pipeline_parallel=1,
    micro_batches=2,
    train=True,
    **engine,
):
    """What a rank holds at its peak in a training step, or without `train` a forward pass, of a
    tiny llama of 64 hidden units."""
    config = json.loads((tiny_hf_config(tmp_path, "llama") / "config.json").read_text())
    parallelism = {
        "world_size": pipeline_parallel,
        "tensor_parallel": 1,
        "pipeline_parallel": pipeline_parallel,
        "expert_parallel": 1,
        "expert_tensor_parallel": 1,
    }
    model = {"config": {**config, "vocab_size": vocabulary}, "overrides": {}}
    offload_fraction = engine.pop("offload_fraction", 0.0)
    engine = MegatronEngine(
        model,
        parallelism,
        train,
        "kernel_only",
        Path(),
        1,
        offload_fraction,
        "train",
        megatron_record,
        **engine,
    )
    return engine.record_memory(equal_rows(1, tokens), micro_batches).peak_memory.holder_to_bytes


def test_training_peak_grows_with_vocabulary(tmp_path):
    hidden_size, tokens, vocabulary = 64, 256, 65536
    small = record_tiny_step(tmp_path, vocabulary=vocabulary)
    large = record_tiny_step(tmp_path, vocabulary=2 * vocabulary)

    # the embedding and the output layer
    elements = 2 * hidden_size * vocabulary
    # in the loss: the bf16 logits, their fp32 copy and the compiled region's buffer
    loss_bytes = (2 + 4 + 4) * tokens * vocabulary
    # the output layer's bf16 dummy weight gradient, which the first micro-batch leaves beside DDP's
    # gradient buffer
    dummy_gradient_bytes = 2 * hidden_size * vocabulary
    assert large["parameters"] - small["parameters"] == 2 * elements
    assert large["gradients"] - small["gradients"] == 2 * elements + dummy_gradient_bytes
    # the fp32 master copy and Adam's two fp32 moments
    assert large["optimizer_state"] - small["optimizer_state"] == 12 * elements
    assert large["activations"] - small["activations"] == loss_bytes


def test_offloaded_optimizer_leaves_the_gpu_no_state(tmp_path):
    held = record_tiny_step(tmp_path)
    offloaded = record_tiny_step(tmp_path, offload_fraction=1.0, is_optimizer_precision_aware=True)
    assert held["optimizer_state"] > 0
    assert "optimizer_state" not in offloaded
    assert offloaded["parameters"] == held["parameters"]


def test_pipeline_stage_holds_the_micro_batches_in_flight(tmp_path):
    # a third micro-batch starts once the first has ended
    one, two, many = (
        record_tiny_step(
            tmp_path, vocabulary=512, tokens=4096, pipeline_parallel=2, micro_batches=count
        )["activations"]
        for count in (1, 2, 8)
    )
    assert one < two == many


def test_forward_pass_leaves_out_the_model_build(tmp_path):
    """A log-prob pass runs on a model an update built; the build holds the weights twice."""
    update = record_tiny_step(tmp_path)
    forward = record_tiny_step(tmp_path, train=False)
    assert forward["parameters"] == update["parameters"]
    assert "optimizer_state" not in forward
