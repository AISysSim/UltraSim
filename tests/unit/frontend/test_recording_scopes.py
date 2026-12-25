# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A recording's scopes: operations outside any module, and host synchronizations."""

import torch
import torch.distributed as dist

from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing


def test_scope_records_own_recording():
    with tracing.record(world_size=4) as block:
        pair = dist.new_group([0, 1])
        activations = torch.randn(8, 16)
        with tracing.scope("step") as step:
            dist.all_gather_into_tensor(torch.empty(16, 16), activations, group=pair)
            dist.reduce_scatter_tensor(torch.empty(4, 16), activations, group=pair)
    assert block.operations == []
    collectives = [operation for operation in step.operations if operation.collective is not None]
    assert [
        (operation.collective, operation.bytes, operation.group_ranks, operation.module)
        for operation in collectives
    ] == [
        (CollectiveKind.ALL_GATHER, 2 * 8 * 16 * 4, (0, 1), "step"),
        (CollectiveKind.REDUCE_SCATTER, 8 * 16 * 4, (0, 1), "step"),
    ]


def test_synchronize_records_host_sync():
    with tracing.record(world_size=1, device="cpu") as block:
        with tracing.scope("step") as step:
            torch.cuda.synchronize()
            # `current_stream()` would open the CUDA driver; the recorder replaces the
            # class's method
            torch.cuda.Stream.synchronize(None)
    assert block.operations == []
    assert [(operation.name, operation.host_sync) for operation in step.operations] == [
        ("device_synchronize", True),
        ("stream_synchronize", True),
    ]
