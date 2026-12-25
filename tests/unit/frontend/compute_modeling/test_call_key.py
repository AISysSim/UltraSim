# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A recorded call's key: its overload and its arguments, each tensor its dtype, shape, strides."""

import torch

from ultrasim.frontend import tracing
from ultrasim.frontend.compute_modeling.pricing import format_op_call_key, get_op_call_key


class _Calls(torch.nn.Module):
    """Runs `calls` inside a module, where the recorder records."""

    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def forward(self, _):
        self.calls()


def _get_recorded_keys(calls, name: str) -> list[str]:
    with torch.device("meta"):
        model = _Calls(calls)
    with tracing.record(world_size=1, model=model) as recording:
        model(torch.randn(1))
    return [
        format_op_call_key(get_op_call_key(operation))
        for operation in recording.operations
        if operation.name.split(".")[0] == name
    ]


def test_key_holds_dtype_shape_strides():
    def calls():
        activation = torch.randn(3, 8, dtype=torch.bfloat16)
        weight = torch.randn(5, 8, dtype=torch.bfloat16)
        torch.mm(activation, weight.t())
        torch.mm(activation, weight.t().contiguous())

    assert _get_recorded_keys(calls, "mm") == [
        '["mm.default",[["tensor","bfloat16",[3,8],[8,1]],["tensor","bfloat16",[8,5],[1,8]]],[]]',
        '["mm.default",[["tensor","bfloat16",[3,8],[8,1]],["tensor","bfloat16",[8,5],[5,1]]],[]]',
    ]
