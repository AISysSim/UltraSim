# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.builders import (
    clos_dcqcn_config,
    compute_node,
    gpu_lane,
    read_chakra,
    receive_node,
    send_node,
)
from ultrasim.engine.lowering import OpGraphBuilder
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only


def _op_graph():
    """Rank 0 computes, sends to rank 2 (a leaf away on the Clos), waits for the send and computes
    again; rank 2 receives and computes; every operation on a lane of its own."""
    builder = OpGraphBuilder(4)
    message = builder.add_message(0, 2, 2_500)
    builder.add_compute(0, "first", gpu_lane(0), 100_000)
    builder.add_send(0, "send", gpu_lane(1), message, after=[0], launch_latency_ns=1_000)
    builder.add_wait(0, "send_wait", gpu_lane(3), [1], after=[1])
    builder.add_compute(0, "second", gpu_lane(2), 40_000, after=[2])
    builder.add_receive(2, "receive", gpu_lane(0), message)
    builder.add_compute(2, "after_receive", gpu_lane(1), 7_000, after=[0])
    return builder.build()


# The same workload as Chakra nodes, the sender's in id order; its durations in microseconds.
_sender = (
    compute_node(1, 100),
    send_node(2, 2, 2_500, ctrl_deps=(1,)),
    compute_node(3, 40, ctrl_deps=(2,)),
)
_receiver = (receive_node(1, 0, 2_500), compute_node(2, 7, ctrl_deps=(1,)))


def _durations(program):
    return {
        (int(rank), int(position)): int(duration_ns)
        for rank, position, duration_ns in zip(
            program.op_ranks, program.op_positions, program.op_duration_ns
        )
    }


def _routes(program):
    return [program.route(route) for route in range(2 * program.flow_count)]


def test_compile_repeats_equal():
    config = clos_dcqcn_config()
    op_graph = _op_graph()

    first = SimProgram.compile(op_graph, config)
    second = SimProgram.compile(op_graph, config)

    assert first.flow_count == 1
    assert first == second
    assert _routes(first) == _routes(second)
    assert _durations(first) == {
        (0, 0): 100_000,
        (0, 1): 0,
        (0, 2): 0,
        (0, 3): 40_000,
        (2, 0): 0,
        (2, 1): 7_000,
    }


def test_chakra_node_order_does_not_change_program(tmp_path):
    config = clos_dcqcn_config()

    in_order = SimProgram.compile(
        read_chakra(tmp_path / "in_order", [_sender, (), _receiver, ()]), config
    )
    reversed_order = SimProgram.compile(
        read_chakra(tmp_path / "reversed", [tuple(reversed(_sender)), (), _receiver, ()]), config
    )

    assert in_order == reversed_order
    assert _durations(in_order) == _durations(SimProgram.compile(_op_graph(), config))
    assert list(reversed_order.flows) == list(in_order.flows)
