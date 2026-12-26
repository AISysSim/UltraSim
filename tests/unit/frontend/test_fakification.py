# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A trace records each kernel a fake tensor cannot run as one call and restores it after: an
extension module's function by its op class, a Triton kernel with none, a registered custom op whose
output is empty."""

import binascii
import sys
import types

import pytest
import torch
import triton
import triton.language as language

from ultrasim.frontend import tracing
from ultrasim.frontend.compute_modeling import op_registry
from ultrasim.frontend.compute_modeling.op_registry import Op
from ultrasim.frontend.fakification import MissingOpError, UnregisteredOpError

EXTENSION = "ultrasim_test_extension"


class DoubledRows(Op):
    @staticmethod
    def calculate_flops(tensor):
        return 3 * tensor.numel()

    @staticmethod
    def fake_outputs(tensor):
        return torch.empty(2 * tensor.shape[0], tensor.shape[1])


@pytest.fixture
def extension(monkeypatch):
    """A loaded extension module of two C functions, the first registered."""
    module = types.ModuleType(EXTENSION)
    module.double_rows, module.unregistered = binascii.crc32, binascii.crc_hqx
    monkeypatch.setitem(sys.modules, EXTENSION, module)
    op_registry.get_op_class("aten::mm")
    monkeypatch.setitem(op_registry._name_to_op_class, f"{EXTENSION}.double_rows", DoubledRows)
    return module


class Calling(torch.nn.Module):
    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, activations):
        return self.call(activations)


def record_non_aten_calls(call):
    with tracing.record(world_size=1) as recording:
        Calling(call)(torch.randn(4, 8))
    return [operation for operation in recording.operations if operation.op_name]


def test_extension_function_recorded_with_fake_outputs(extension):
    shapes = []

    def call(activations):
        shapes.append(tuple(extension.double_rows(activations).shape))
        return activations

    [operation] = record_non_aten_calls(call)
    assert (operation.op_name, operation.flops, shapes) == (
        f"{EXTENSION}.double_rows",
        3 * 32,
        [(8, 8)],
    )
    assert extension.double_rows is binascii.crc32


def test_extension_function_states_output_shapes(extension):
    [operation] = record_non_aten_calls(lambda activations: extension.double_rows(activations))
    assert operation.output_shapes == ((8, 8),)


def test_extension_function_rejects_unregistered(extension):
    with pytest.raises(UnregisteredOpError, match=f"{EXTENSION}.unregistered"):
        record_non_aten_calls(lambda activations: extension.unregistered(activations))
    assert extension.unregistered is binascii.crc_hqx


def test_trace_rejects_missing_registered_function(extension):
    del extension.double_rows
    with pytest.raises(MissingOpError, match=f"{EXTENSION}.double_rows"):
        record_non_aten_calls(lambda activations: activations)


@triton.jit
def copy_scaled(source, target, count, block: language.constexpr):
    offsets = language.arange(0, block)
    mask = offsets < count
    language.store(target + offsets, language.load(source + offsets, mask=mask) * 2, mask=mask)


def test_triton_kernel_recorded_without_registration():
    def call(activations):
        copied = torch.empty_like(activations)
        copy_scaled[(1,)](activations, copied, activations.numel(), block=32)
        return copied

    [launch] = record_non_aten_calls(call)
    positional, keywords = launch.arguments
    assert (launch.op_name, positional) == (f"{__name__}.copy_scaled", ())
    assert {"source", "target", "count", "block", "grid"} <= set(keywords)
    assert (keywords["count"], keywords["block"], tuple(keywords["grid"])) == (32, 32, (1,))
    assert launch.output_shapes == ()


@torch.library.custom_op("ultrasim_test::kv_write", mutates_args=())
def kv_write(key: torch.Tensor) -> torch.Tensor:
    return torch.empty(0)


@kv_write.register_fake
def _(key):
    return torch.empty(0)


def test_registered_custom_op_recorded_with_empty_output(monkeypatch):
    op_registry.get_op_class("aten::mm")
    monkeypatch.setitem(op_registry._name_to_op_class, "ultrasim_test::kv_write", Op)
    [operation] = record_non_aten_calls(lambda key: torch.ops.ultrasim_test.kv_write(key))
    assert (operation.op_name, operation.module) == ("ultrasim_test::kv_write", "Calling")
    assert set(operation.arguments[1]) == {"key"}
