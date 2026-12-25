# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The fake process group records each collective with its whole buffer and its group."""

import pytest
import torch
import torch.distributed as dist

from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing


def all_reduce(activations, group):
    dist.all_reduce(activations, group=group)


def all_gather_into_tensor(activations, group):
    dist.all_gather_into_tensor(torch.empty(4 * 32, 64), activations, group=group)


def reduce_scatter_tensor(activations, group):
    dist.reduce_scatter_tensor(torch.empty(8, 64), activations, group=group)


def all_to_all_single(activations, group):
    dist.all_to_all_single(torch.empty(32, 64), activations, group=group)


def broadcast(activations, group):
    dist.broadcast(activations, src=0, group=group)


@pytest.mark.parametrize(
    ("issue", "kind", "buffer_bytes"),
    [
        pytest.param(all_reduce, CollectiveKind.ALL_REDUCE, 32 * 64 * 4, id="all_reduce"),
        pytest.param(
            all_gather_into_tensor, CollectiveKind.ALL_GATHER, 4 * 32 * 64 * 4, id="all_gather"
        ),
        pytest.param(
            reduce_scatter_tensor, CollectiveKind.REDUCE_SCATTER, 32 * 64 * 4, id="reduce_scatter"
        ),
        pytest.param(all_to_all_single, CollectiveKind.ALL_TO_ALL, 32 * 64 * 4, id="all_to_all"),
        pytest.param(broadcast, CollectiveKind.BROADCAST, 32 * 64 * 4, id="broadcast"),
    ],
)
def test_collective_bytes_cover_buffer(issue, kind, buffer_bytes):
    with tracing.record(world_size=4) as workload:
        activations = torch.randn(32, 64)
        pair = dist.new_group([0, 1])
        with tracing.scope("step") as step:
            issue(activations, pair)
            issue(activations, None)
    assert workload.operations == []
    collectives = [operation for operation in step.operations if operation.collective is not None]
    assert [
        (operation.collective, operation.bytes, operation.group_ranks) for operation in collectives
    ] == [(kind, buffer_bytes, (0, 1)), (kind, buffer_bytes, (0, 1, 2, 3))]


def test_async_collective_waits_at_first_read():
    with tracing.record(world_size=2) as workload:
        activations = torch.randn(4, 4)
        other = torch.randn(4, 4)
        with tracing.scope("step") as step:
            dist.all_reduce(activations, async_op=True)
            other * 2
            activations + 1
            dist.all_reduce(other, async_op=False)
    assert workload.operations == []
    names = [operation.name.split(".")[0] for operation in step.operations]
    assert names == ["allreduce_", "mul", "allreduce__wait", "add", "allreduce_", "allreduce__wait"]
    assert step.operations[2].waited_launch_id == 0
    assert step.operations[5].waited_launch_id == 4


def test_async_collectives_on_views_wait_apart():
    with tracing.record(world_size=2):
        buffer = torch.randn(3, 4)
        first, second, _ = buffer.unbind(0)
        with tracing.scope("step") as step:
            dist.all_reduce(first, async_op=True)
            dist.all_reduce(second, async_op=True)
            first + 1
            second + 1
    names = [operation.name.split(".")[0] for operation in step.operations]
    assert names == ["allreduce_", "allreduce_", "allreduce__wait", "add", "allreduce__wait", "add"]
    assert [
        operation.waited_launch_id
        for operation in step.operations
        if operation.waited_launch_id is not None
    ] == [
        0,
        1,
    ]


def test_async_collective_skips_disjoint_view_read():
    with tracing.record(world_size=2):
        buffer = torch.randn(3, 4)
        first, _, third = buffer.unbind(0)
        with tracing.scope("step") as step:
            dist.all_reduce(first, async_op=True)
            third + 1
    names = [operation.name.split(".")[0] for operation in step.operations]
    assert names == ["allreduce_", "add", "allreduce__wait"]


def test_async_collective_strided_view_waits_span():
    with tracing.record(world_size=2):
        buffer = torch.randn(16)
        # the column at index 1 of a 4 x 4 matrix: elements 1, 5, 9, 13, bytes 4 to 56
        column = buffer.as_strided((4,), (4,), 1)
        # element 10, inside the column's span but none of its elements
        between = buffer.as_strided((1,), (1,), 10)
        with tracing.scope("step") as step:
            dist.all_reduce(column, async_op=True)
            between + 1
    names = [operation.name.split(".")[0] for operation in step.operations]
    assert names == ["allreduce_", "allreduce__wait", "add"]
