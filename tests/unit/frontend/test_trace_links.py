# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A `Trace` links each wait to a launch by its id: its `OpGraph` refuses a wait whose id no
earlier launch holds and a launch id used twice."""

import pytest

from tests.common import op_graph_records, rank_operations
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing


def launch(launch_id: int) -> tracing.Operation:
    return tracing.Operation(
        name="all_reduce",
        collective=CollectiveKind.ALL_REDUCE,
        bytes=1 << 20,
        group_ranks=(0, 1),
        launch_id=launch_id,
    )


def wait(launch_id: int) -> tracing.Operation:
    return tracing.Operation(name="all_reduce_wait", waited_launch_id=launch_id)


def op_graph_of(operations: list[tracing.Operation]):
    no_ns = [[0] * len(operations)] * 2
    return tracing.Trace(2, operations).op_graph(no_ns, no_ns, {})


def test_trace_links_a_wait_to_its_launch():
    records = op_graph_records(op_graph_of([launch(7), wait(7)]))

    launch_operation, wait_operation = rank_operations(records, 0)
    assert launch_operation.collective == 0
    assert (list(wait_operation.wait.launches), list(wait_operation.after)) == ([0], [0])


def test_trace_rejects_unknown_launch_id():
    with pytest.raises(ValueError, match="waits launch id 3, which no earlier launch holds"):
        op_graph_of([launch(0), wait(3)])


def test_trace_rejects_a_wait_before_its_launch():
    with pytest.raises(ValueError, match="no earlier launch holds"):
        op_graph_of([wait(0), launch(0)])


def test_trace_rejects_repeated_launch_id():
    with pytest.raises(ValueError, match="launch id 0 of operation 1 .* is used twice"):
        op_graph_of([launch(0), launch(0), wait(0)])
