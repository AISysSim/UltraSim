# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A caller waits the collective launches of a recorded block that no read waits."""

import torch
import torch.distributed as dist

from ultrasim.frontend import tracing


def test_pending_launches_wait_where_asked():
    with tracing.record(world_size=2):
        buffer = torch.randn(3, 4)
        first, second, _ = buffer.unbind(0)
        with tracing.scope("step") as step:
            dist.all_reduce(first, async_op=True)
            dist.all_reduce(second, async_op=True)
            assert tracing.pending_launch_labels() == ("allreduce_#0", "allreduce_#1")
            tracing.wait_pending_launches()
            assert tracing.pending_launch_labels() == ()
            first + 1
    names = [operation.name.split(".")[0] for operation in step.operations]
    assert names == ["allreduce_", "allreduce_", "allreduce__wait", "allreduce__wait", "add"]
    assert [
        operation.waited_launch_id
        for operation in step.operations
        if operation.waited_launch_id is not None
    ] == [
        0,
        1,
    ]


def test_pending_launch_wait_skips_unrecorded_block():
    with tracing.record(world_size=2) as workload:
        activations = torch.randn(4, 4)
        with tracing.unrecorded():
            dist.all_reduce(activations, async_op=True)
            tracing.wait_pending_launches()
            assert tracing.pending_launch_labels() == ()
    assert workload.operations == []
