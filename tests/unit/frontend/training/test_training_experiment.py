# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The training experiment's option defaults, busiest server, task result and Megatron's chain."""

import dataclasses

import pytest

from tests import builders
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.training.batch import Batch, equal_rows
from ultrasim.frontend.training.experiment import (
    busiest_server_ranks,
    mini_batch_chain,
    option,
    task_result,
)
from ultrasim.frontend.training.megatron.engine import MegatronEngine

pytestmark = pytest.mark.cpu_only


def test_training_option_default_and_declared():
    declared = dataclasses.make_dataclass(
        "MegatronFields", [("micro_batch_size", int, 1), ("x", int, 7)]
    )
    fields = {field.name: field for field in dataclasses.fields(declared)}

    with pytest.raises(ValueError):
        option({}, "micro_batch_size", fields)
    assert option({"micro_batch_size": 2}, "micro_batch_size", fields) == 2
    assert option({}, "x", fields) == 7


def test_busiest_server_ranks_two_servers(tmp_path):
    config = builders.sim_config_file(tmp_path, 16, server_count=2)

    assert busiest_server_ranks(config, 12) == 8
    assert busiest_server_ranks(config, 4) == 4


def test_task_result_uses_launch_counts():
    report = {
        "sim_calls": (builders.sim_call(uses=7), builders.sim_call(finish_ns=2_000, uses=7)),
        "engine_launches": ((1, 0.001), (5, 0.002)),
        "pricer": None,
        "micro_batch_label_to_ms": {"measured": 6.0, "fallback_efficiency": 1.5},
        "mini_batch_label_to_ms": {"measured": 0.5},
    }

    result = task_result(report, (), None, 2)

    assert [call.uses for call in result.sim_calls] == [1, 5]
    assert [call.finish_ns for call in result.sim_calls] == [1_000, 2_000]
    # the micro-batches' priced ms as the report weighs them, each mini-batch scope once a
    # mini-batch
    assert result.label_to_ms == {"measured": 7.0, "fallback_efficiency": 1.5}


# two mini-batches of two micro-batches, one 16-token row each
chain_batch = Batch(equal_rows(1, 16), (2, 2), 1)
# a training firing's report: four micro-batch launches of 2 us each, a gradient buffer of 1,024
# elements, and its mini-batch parts' launches, the gradient zeroing's 3 us, the gradient sync's
# 5 us and the optimizer step's 7 us
chain_report = {
    "parameters": {"expert": 0, "dense": 1_000, "gradient_elements": 1_024},
    "engine_launches": ((4, 2e-6),),
    "mini_batch": {
        "gradient_zeroing": {"finish_ns": 3_000},
        "gradient_sync": {"finish_ns": 5_000},
        "optimizer_step": {"finish_ns": 7_000},
    },
}


def report_without(part: str) -> dict:
    """`chain_report` with the mini-batch part `part` not recorded."""
    return {
        **chain_report,
        "mini_batch": {
            name: launch for name, launch in chain_report["mini_batch"].items() if name != part
        },
    }


def record_nothing(*_):
    """The engine's record step; the chain never traces."""


def create_chain_engine(tmp_path, **parallelism) -> MegatronEngine:
    """A training engine of four ranks at data parallel 4, two optimizer steps, its optimizer on
    the GPU, at `parallelism`'s extra settings; it only traces."""
    return MegatronEngine(
        {"config": {}},
        {
            "world_size": 4,
            "tensor_parallel": 1,
            "pipeline_parallel": 1,
            "expert_parallel": 1,
            "expert_tensor_parallel": 1,
            **parallelism,
        },
        True,
        "kernel_only",
        builders.sim_config_file(tmp_path, 4),
        2,
        0.0,
        "train",
        record_nothing,
    )


def create_chain_profile(tmp_path) -> HostProfile:
    """A host profile whose Megatron launch costs 1 ns a byte."""
    return HostProfile(
        *builders.host_tables(
            tmp_path,
            [("launch", "megatron", "byte", 1)],
            cuda_rows=[("copy", "d2h_pinned", "byte", 1, "measured")],
        )
    )


def test_mini_batch_chain_launches_each_part_once_a_mini_batch(tmp_path):
    phases = mini_batch_chain(
        chain_report, create_chain_engine(tmp_path), chain_batch, create_chain_profile(tmp_path)
    )

    # prepare issues 1,024 bf16 elements of buckets a mini-batch, 2 mini-batches at 1 ns a byte
    assert {phase.name: phase.seconds for phase in phases} == pytest.approx(
        {
            "gradient_zeroing": 6e-6,
            "prepare": 4_096e-9,
            "forward_backward": 8e-6,
            "gradient_sync": 10e-6,
            "gpu_optimizer_step": 14e-6,
        }
    )


def test_mini_batch_chain_issues_no_bucket_under_overlap_grad_reduce(tmp_path):
    engine = create_chain_engine(tmp_path, overlap_grad_reduce=True)

    phases = mini_batch_chain(chain_report, engine, chain_batch, create_chain_profile(tmp_path))

    # the closing micro-batch's launches issue the buckets with their own host time
    assert "prepare" not in {phase.name for phase in phases}


@pytest.mark.parametrize("part", ["gradient_zeroing", "gradient_sync", "optimizer_step"])
def test_mini_batch_chain_rejects_missing_part(tmp_path, part):
    engine = create_chain_engine(tmp_path)

    with pytest.raises(KeyError, match=part):
        mini_batch_chain(report_without(part), engine, chain_batch, create_chain_profile(tmp_path))


def test_mini_batch_chain_forward_only_needs_no_parts(tmp_path):
    engine = dataclasses.replace(create_chain_engine(tmp_path), train=False)
    report = {**chain_report, "mini_batch": {}}

    phases = mini_batch_chain(report, engine, chain_batch, create_chain_profile(tmp_path))

    # four micro-batch launches of 2 us each, no mini-batch
    assert {phase.name: phase.seconds for phase in phases} == pytest.approx(
        {"forward_backward": 8e-6}
    )


def test_mini_batch_chain_host_step_keeps_gpu_part(tmp_path):
    host_stepped = dataclasses.replace(
        create_chain_engine(tmp_path), optimizer_offload_fraction=1.0
    )

    phases = mini_batch_chain(
        chain_report, host_stepped, chain_batch, create_chain_profile(tmp_path)
    )

    # the host steps the whole shard; the gradient norm and the parameter all-gather stay on the
    # GPU: 2 mini-batches x 7 us
    assert {phase.name: phase.seconds for phase in phases}["gpu_optimizer_step"] == pytest.approx(
        14e-6
    )
