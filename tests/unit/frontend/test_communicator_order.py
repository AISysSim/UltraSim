# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A communicator runs its collectives in the order they were launched: a launch whose communicator
still has an earlier launch in flight starts when that launch ends, and the compute beside them
does not wait."""

import numpy as np
import pytest
import torch
import torch.distributed as dist

from tests.builders import mesh_config
from ultrasim.engine.flow.engine import FlowEngine
from ultrasim.engine.lowering.op_graph import read_op_graph
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.engine.lowering.program_types import OperationKind
from ultrasim.frontend import tracing

WORLD_SIZE = 4
SHORT_MATMUL_NS = 20_000
# longer than the all-reduce, so the stream's wait for it comes long after it ends
LONG_MATMUL_NS = 5_000_000


def record_launches(*, is_same_communicator: bool, is_first_waited: bool = False):
    """Rank 0 launches the all-reduce of `first` over the ranks 0 and 1, runs a matmul, launches
    the all-reduce of `second` (over the same ranks, or over all four), runs another matmul, and
    then reads both. With `is_first_waited`, it reads `first` before the second launch."""
    with tracing.record(world_size=WORLD_SIZE):
        first, second = torch.randn(1 << 22), torch.randn(1 << 22)
        compute = torch.randn(64, 64)
        pair = dist.new_group([0, 1])
        with tracing.scope("step") as step:
            dist.all_reduce(first, group=pair, async_op=True)
            if is_first_waited:
                first + 1
            compute @ compute
            dist.all_reduce(second, group=pair if is_same_communicator else None, async_op=True)
            compute @ compute
            first + 1
            second + 1
    return step


def simulate(step, second_matmul_ns: int):
    """The step's rank 0 on the flow engine, its matmuls lasting `SHORT_MATMUL_NS` and
    `second_matmul_ns`: each collective's and compute operation's (start ns, finish ns) by the
    index of its operation, and the (kind, duration ns) of each operation the lowering made on
    rank 0 beyond its list."""
    matmul_ns = iter([SHORT_MATMUL_NS, second_matmul_ns])
    durations_ns = [
        next(matmul_ns) if operation.name.startswith("mm") else 0 for operation in step.operations
    ]
    op_graph = step.op_graph(
        [durations_ns] * WORLD_SIZE, [[0] * len(durations_ns)] * WORLD_SIZE, {}
    )
    program = SimProgram.compile(op_graph, mesh_config(WORLD_SIZE))
    timeline = FlowEngine().simulate(program)
    listed = read_op_graph(op_graph).operations(0)
    positions = {
        index: position
        for index, operation in enumerate(step.operations)
        for position, listed_operation in enumerate(listed)
        if listed_operation.name == f"{index}_{operation.name}"
    }
    spans = {
        index: span
        for index, position in positions.items()
        for span in [
            timeline.collective_times.get((0, position))
            or timeline.compute_times.get((0, position))
        ]
        if span
    }
    made = (np.asarray(program.op_ranks) == 0) & (np.asarray(program.op_positions) >= len(listed))
    made_operations = list(
        zip(
            np.asarray(program.op_kinds)[made].tolist(),
            np.asarray(program.op_duration_ns)[made].tolist(),
        )
    )
    return spans, made_operations


# operation indices of record_launches: the two launches and the two matmuls
FIRST_LAUNCH, FIRST_MATMUL, SECOND_LAUNCH, SECOND_MATMUL = 0, 1, 2, 3


@pytest.mark.parametrize("second_matmul_ns", [SHORT_MATMUL_NS, LONG_MATMUL_NS])
def test_second_launch_of_a_communicator_starts_at_the_first_ones_end(second_matmul_ns):
    spans, _ = simulate(record_launches(is_same_communicator=True), second_matmul_ns)

    assert spans[SECOND_LAUNCH][0] == spans[FIRST_LAUNCH][1] > spans[FIRST_MATMUL][1]
    # the first collective's output is ready when it ends, however long the stream computes on
    assert spans[FIRST_LAUNCH][1] < spans[SECOND_MATMUL][1] or second_matmul_ns == SHORT_MATMUL_NS


def test_compute_between_two_launches_of_a_communicator_does_not_wait():
    spans, _ = simulate(record_launches(is_same_communicator=True), LONG_MATMUL_NS)

    assert spans[FIRST_MATMUL] == (0, SHORT_MATMUL_NS)
    assert spans[SECOND_MATMUL] == (SHORT_MATMUL_NS, SHORT_MATMUL_NS + LONG_MATMUL_NS)


def test_launches_of_two_communicators_run_together():
    spans, _ = simulate(record_launches(is_same_communicator=False), LONG_MATMUL_NS)

    assert spans[SECOND_LAUNCH][0] == SHORT_MATMUL_NS


def test_launch_after_a_wait_adds_no_wait():
    _, chained = simulate(record_launches(is_same_communicator=True), SHORT_MATMUL_NS)
    _, waited = simulate(
        record_launches(is_same_communicator=True, is_first_waited=True), SHORT_MATMUL_NS
    )

    # the second launch waits for the first through a wait the lowering makes, which lasts nothing;
    # after the step's own wait on the first, it makes none
    assert chained == [(int(OperationKind.COLLECTIVE_WAIT), 0)]
    assert waited == []
