# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A recording spelled as an `OpGraph`, and carried through the real kernel."""

import pytest
import torch

from tests.builders import mesh_config, toy_layer_model
from tests.common import collective_groups, kernel_result, op_graph_records, rank_operations
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.frontend import tracing

hidden_size = 8


def record_toy(world_size, *, group=(0, 1)):
    """The two-layer toy, each layer a linear then an all-reduce over `group`, as rank 0 of
    `world_size`."""
    with torch.device("meta"):
        model = toy_layer_model(hidden_size, has_all_reduce=True, group=group)
    with tracing.record(world_size=world_size, model=model) as recording:
        model(torch.randn(4, hidden_size))
    return recording


def test_op_graph_holds_every_rank():
    recording = record_toy(4)
    # two linears, two all-reduces and their two waits
    durations_ns = [10, 20, 30, 40, 50, 60]
    op_graph = recording.op_graph([durations_ns] * 4, [[0] * 6] * 4, {})
    records = op_graph_records(op_graph)
    groups = collective_groups(records)
    assert op_graph.rank_count == 4
    for rank in range(4):
        operations = rank_operations(records, rank)
        compute = [
            operation for operation in operations if operation.WhichOneof("action") == "compute"
        ]
        launches = [
            operation for operation in operations if operation.WhichOneof("action") == "collective"
        ]
        assert [operation.compute.duration_ns for operation in compute] == [10, 40]
        expected_group = [0, 1] if rank < 2 else [2, 3]
        assert [groups[operation.collective] for operation in launches] == [expected_group] * 2
    with pytest.raises(ValueError):
        record_toy(3).op_graph([durations_ns] * 3, [[0] * 6] * 3, {})


def test_recorded_model_simulates():
    recording = record_toy(2)
    operation_count = len(recording.operations)
    op_graph = recording.op_graph([[5_000] * operation_count] * 2, [[0] * operation_count] * 2, {})
    program = SimProgram.compile(op_graph, mesh_config(2))
    timeline = kernel_result(program)
    # a failed kernel raises; none is left unsettled
    assert timeline.counters["transport_obligations"] == 0
    compute_operations = 2
    for rank in range(2):
        compute_ns = sum(
            finish - start
            for (rank_of_span, _), (start, finish) in timeline.compute_times.items()
            if rank_of_span == rank
        )
        assert compute_ns == 5_000 * compute_operations
    assert timeline.program_finish_ns > 5_000 * compute_operations


def test_collective_waits_for_slower_rank():
    recording = record_toy(2)
    names = [operation.name for operation in recording.operations]
    first_launch = next(
        index for index, operation in enumerate(recording.operations) if operation.launch_id
    )
    # one linear before the first all-reduce, 2 ms on rank 0 and 5 ms on rank 1; nothing after
    assert first_launch == 1
    rank_durations_ns = [[ns] + [0] * (len(names) - 1) for ns in (2_000_000, 5_000_000)]

    op_graph = recording.op_graph(rank_durations_ns, [[0] * len(names)] * 2, {})
    timeline = kernel_result(SimProgram.compile(op_graph, mesh_config(2)))

    assert timeline.compute_times[0, 0] == (0, 2_000_000)
    assert timeline.compute_times[1, 0] == (0, 5_000_000)
    # the all-reduce ends on rank 0 only after rank 1 joined it
    _, finish_ns = timeline.collective_times[0, 1]
    assert finish_ns > 5_000_000
