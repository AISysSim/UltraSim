# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The recorder on a toy model under `FakeTensorMode`: its direction marks and module names."""

import torch
import torch.distributed as dist

from tests.builders import toy_layer_model
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing

hidden_size = 8


def test_recording_marks_backward_operations():
    with torch.device("meta"):
        model = toy_layer_model(hidden_size)
    with tracing.record(world_size=2, model=model) as recording:
        loss = model(torch.randn(4, hidden_size)).sum()
        forward_count = len(recording.operations)
        for parameter in model.parameters():
            parameter.register_post_accumulate_grad_hook(
                lambda tensor: dist.all_reduce(tensor.grad)
            )
        loss.backward()
    flags = [operation.backward for operation in recording.operations]
    assert flags == [False] * forward_count + [True] * (len(flags) - forward_count)
    all_reduces = [
        operation
        for operation in recording.operations[forward_count:]
        if operation.collective is not None
    ]
    assert all(operation.collective == CollectiveKind.ALL_REDUCE for operation in all_reduces)
    assert sorted(operation.bytes for operation in all_reduces) == sorted(
        [hidden_size * 4] * 2 + [hidden_size * hidden_size * 4] * 2
    )


def test_recording_names_innermost_module():
    with torch.device("meta"):
        model = toy_layer_model(hidden_size)
    with tracing.record(world_size=1, model=model) as recording:
        activations = torch.randn(4, hidden_size)
        activations * 2
        model(activations)
    assert [(operation.name, operation.module) for operation in recording.operations] == [
        ("addmm.default", "Sequential.0.linear"),
        ("addmm.default", "Sequential.1.linear"),
    ]
