# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A SimAI workload file as an `OpGraph`, and the `simai` section that names one: its lanes, its
deferred waits and its groups; the section's refusals; `Traces.from_experiment` on it."""

import pytest

from tests.builders import mesh_machine
from ultrasim.engine import Traces
from ultrasim.engine.lowering.op_graph import read_op_graph
from ultrasim.engine.lowering.op_graph_schema import op_graph_pb2 as schema
from ultrasim.experiment import Experiment
from ultrasim.frontend.simai import build_op_graph, parse_workload

pytestmark = pytest.mark.cpu_only

# Four GPUs at tensor parallelism 2 and expert parallelism 2: the tensor-parallel groups are
# {0, 1} and {2, 3}, the expert-parallel and data-parallel groups {0, 2} and {1, 3}. Layer 0's
# three slots each move an all-reduce; layer 1's forward is an expert-parallel all-to-all, its
# input gradient is compute alone and its weight gradient a data-parallel all-gather.
_WORKLOAD = """\
HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: 2 ep: 2 pp: 1 all_gpus: 4
2
attention -1 100 ALLREDUCE 1000 200 ALLREDUCE 8192 300 ALLREDUCE 16384 0
moe -1 400 ALLTOALL_EP 65536 500 NONE 0 600 ALLGATHER 32768 0
"""


def _workload_path(tmp_path, text=_WORKLOAD):
    path = tmp_path / "workload.txt"
    path.write_text(text, encoding="utf-8")
    return path


def _simai_experiment(tmp_path, gpu_count=4, workload=None):
    return Experiment.from_dict(
        {
            "hardware": {"machine": mesh_machine(gpu_count)},
            "simai": {"workload": str(workload or _workload_path(tmp_path))},
        }
    )


def _header_groups(op_graph) -> list[tuple[int, ...]]:
    """The groups of the stream's first record, its header."""
    data = op_graph.stream.tobytes()
    length, shift, at = 0, 0, 0
    while True:
        byte = data[at]
        at += 1
        length |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            break
    header = schema.Record.FromString(data[at : at + length]).header
    return [tuple(group.ranks) for group in header.groups]


def _rows(rank_operations):
    """(name, action, lane kind, lane, after, waited positions) of each operation."""
    return [
        (
            operation.name,
            operation.action,
            operation.hardware_kind,
            operation.lane,
            list(operation.after),
            list(operation.launches),
        )
        for operation in rank_operations
    ]


def test_simai_graph_lanes_and_deferred_waits(tmp_path):
    op_graph = build_op_graph(parse_workload(_workload_path(tmp_path)))
    rank = read_op_graph(op_graph).operations(2)
    gpu = schema.HARDWARE_KIND_GPU

    assert op_graph.rank_count == 4
    assert _rows(rank) == [
        ("attention_0_forward", "compute", gpu, 0, [], []),
        ("attention_0_forward_comm", "collective", gpu, 1, [0], []),
        ("attention_0_forward_wait", "wait", gpu, 2, [1], [1]),
        ("moe_1_forward", "compute", gpu, 0, [2], []),
        ("moe_1_forward_comm", "collective", gpu, 1, [3], []),
        ("moe_1_forward_wait", "wait", gpu, 2, [4], [4]),
        ("moe_1_input_grad", "compute", gpu, 0, [5], []),
        ("moe_1_weight_grad", "compute", gpu, 0, [6], []),
        ("moe_1_weight_grad_comm", "collective", gpu, 3, [7], []),
        ("attention_0_input_grad", "compute", gpu, 0, [7], []),
        ("attention_0_input_grad_comm", "collective", gpu, 1, [9], []),
        ("attention_0_input_grad_wait", "wait", gpu, 2, [10], [10]),
        ("attention_0_weight_grad", "compute", gpu, 0, [11], []),
        ("attention_0_weight_grad_comm", "collective", gpu, 4, [12], []),
        ("moe_1_weight_grad_wait", "wait", gpu, 2, [8], [8]),
        ("attention_0_weight_grad_wait", "wait", gpu, 2, [13], [13]),
    ]
    assert [operation.duration_ns for operation in rank[::3][:3]] == [
        100,
        400,
        500,
    ]


def test_simai_graph_calls_span_groups(tmp_path):
    op_graph = build_op_graph(parse_workload(_workload_path(tmp_path)))
    graph = read_op_graph(op_graph)
    groups = _header_groups(op_graph)
    launched = [
        graph.collectives[operation.collective]
        for operation in graph.operations(2)
        if operation.action == "collective"
    ]

    assert [(call.kind, call.bytes, groups[call.group]) for call in launched] == [
        (schema.COLLECTIVE_KIND_ALL_REDUCE, 4096, (2, 3)),
        (schema.COLLECTIVE_KIND_ALL_TO_ALL, 65536, (0, 2)),
        (schema.COLLECTIVE_KIND_ALL_GATHER, 32768, (0, 2)),
        (schema.COLLECTIVE_KIND_ALL_REDUCE, 8192, (2, 3)),
        (schema.COLLECTIVE_KIND_ALL_REDUCE, 16384, (0, 2)),
    ]
    # One call a slot and group: two tensor-parallel groups for each of layer 0's forward and
    # input gradient, two expert-parallel and two data-parallel groups for each other slot.
    assert len(graph.collectives) == 10


def test_simai_section_round_trips(tmp_path):
    experiment = _simai_experiment(tmp_path)

    assert experiment.kind == "simai"
    assert Experiment.from_dict(experiment.to_dict()) == experiment
    with pytest.raises(ValueError, match="steps"):
        Experiment.from_dict(
            experiment.to_dict() | {"simai": {"workload": "workload.txt", "steps": 2}}
        )


def test_simai_rejects_missing_workload(tmp_path):
    experiment = _simai_experiment(tmp_path, workload=tmp_path / "absent.txt")

    with pytest.raises(ValueError, match="absent.txt"):
        Traces.from_experiment(experiment)


def test_simai_rejects_other_rank_count(tmp_path):
    experiment = _simai_experiment(tmp_path, gpu_count=2)

    with pytest.raises(ValueError, match="all_gpus 4.* 2 GPUs"):
        Traces.from_experiment(experiment)


def test_traces_from_simai_experiment(tmp_path):
    traces = Traces.from_experiment(_simai_experiment(tmp_path))
    expected = build_op_graph(parse_workload(_workload_path(tmp_path)))

    assert traces.workload.rank_count == 4
    assert traces.workload.stream.tobytes() == expected.stream.tobytes()
    assert traces.config.physical_topology.gpu_count == 4


def test_simai_rejects_header_without_gpus(tmp_path):
    workload = _workload_path(tmp_path, _WORKLOAD.replace(" all_gpus: 4", ""))
    experiment = _simai_experiment(tmp_path, workload=workload)

    with pytest.raises(ValueError, match="all_gpus"):
        Traces.from_experiment(experiment)
