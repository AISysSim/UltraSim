# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`build_megatron_parallelism` builds each caller's parallelism dictionary: the training
experiment's and the host-span drivers'. The dictionaries are the trace key's input, so each
equals a hand-written literal, key for key."""

import pytest

from ultrasim.frontend.training.megatron.engine import build_megatron_parallelism

pytestmark = pytest.mark.cpu_only


def test_training_experiment_arguments():
    built = build_megatron_parallelism(
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        expert_parallel_size=4,
        expert_tensor_parallel_size=1,
        world_size=16,
    )
    assert built == {
        "world_size": 16,
        "tensor_parallel": 2,
        "expert_parallel": 4,
        "expert_tensor_parallel": 1,
        "pipeline_parallel": 2,
    }


def test_host_span_driver_arguments():
    built = build_megatron_parallelism(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        expert_tensor_parallel_size=2,
    )
    assert built == {
        "tensor_parallel": 2,
        "pipeline_parallel": 1,
        "expert_parallel": 1,
        "expert_tensor_parallel": 2,
    }


def test_overlap_grad_reduce_keys_only_where_on():
    sizes = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "expert_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "world_size": 2,
    }
    keys = {
        "world_size": 2,
        "tensor_parallel": 1,
        "expert_parallel": 1,
        "expert_tensor_parallel": 1,
        "pipeline_parallel": 1,
    }

    assert build_megatron_parallelism(**sizes, overlap_grad_reduce=False) == keys
    assert build_megatron_parallelism(**sizes, overlap_grad_reduce=True) == {
        **keys,
        "overlap_grad_reduce": True,
    }
    assert build_megatron_parallelism(
        **sizes, overlap_grad_reduce=True, gradient_bucket_element_count=4096
    ) == {**keys, "overlap_grad_reduce": True, "gradient_bucket_element_count": 4096}
