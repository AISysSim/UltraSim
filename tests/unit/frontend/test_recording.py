# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The recorder on a toy model under `FakeTensorMode`: its direction marks, module names and
returned shapes."""

import torch
import torch.distributed as dist

from tests.builders import toy_layer_model
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing

hidden_size = 8


class Calling(torch.nn.Module):
    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, *tensors):
        return self.call(*tensors)


def record_output_shapes(module, *input_shapes):
    """Each operation `module` records on inputs of `input_shapes`, as (name, output shapes)."""
    with tracing.record(world_size=1, model=module) as recording:
        module(*(torch.randn(shape) for shape in input_shapes))
    return [(operation.name, operation.output_shapes) for operation in recording.operations]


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


def test_output_shapes_state_returned_tensor():
    linear = torch.nn.Linear(64, 32, device="meta")
    assert record_output_shapes(linear, (16, 64)) == [("addmm.default", ((16, 32),))]


def test_output_shapes_state_each_returned_tensor():
    module = Calling(lambda activations: torch.max(activations, dim=1))
    assert record_output_shapes(module, (16, 32)) == [("max.dim", ((16,), (16,)))]


def test_output_shapes_state_out_argument():
    module = Calling(lambda left, right, target: torch.add(left, right, out=target))
    recorded = record_output_shapes(module, (16, 32), (16, 32), (16, 32))
    assert recorded == [("add.out", ((16, 32),))]


def test_output_shapes_state_in_place_target():
    module = Calling(lambda target: target.add_(1))
    assert record_output_shapes(module, (16, 32)) == [("add_.Tensor", ((16, 32),))]


def test_output_shapes_empty_for_collective():
    module = Calling(dist.all_reduce)
    with tracing.record(world_size=2, model=module) as recording:
        module(torch.randn(16, 32))
    [launch] = [operation for operation in recording.operations if operation.collective is not None]
    assert (launch.collective, launch.output_shapes) == (CollectiveKind.ALL_REDUCE, ())
