# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A step's rows: each kernel waiting for the host's issue, every rank's operations in one
`OpGraph`, and the compute split at each collective."""

import pytest

from tests import builders
from tests.common import collective_groups, op_graph_records, rank_operations
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend.serving.loop import Parallelism
from ultrasim.frontend.serving.vllm.step import (
    Collective,
    Row,
    StepShape,
    build_op_graph,
    issue_bound_ms,
    traced_rows,
)

pytestmark = pytest.mark.cpu_only


def test_step_kernel_waits_host_issue():
    charges = issue_bound_ms([(0.02, 0.01), (0.02, 0.01), (0.001, 0.05), (0.001, 0.01)])

    assert charges == pytest.approx([0.03, 0.02, 0.05, 0.01])


def launched_groups(records, rank: int) -> list[list[int]]:
    """The ranks of each collective `rank` launches, in list order."""
    groups = collective_groups(records)
    return [
        groups[operation.collective]
        for operation in rank_operations(records, rank)
        if operation.WhichOneof("action") == "collective"
    ]


def compute_durations(records, rank: int) -> list[int]:
    return [
        operation.compute.duration_ns
        for operation in rank_operations(records, rank)
        if operation.WhichOneof("action") == "compute"
    ]


def test_step_op_graph_holds_every_rank():
    rows = [Row("o_proj", 1_000, CollectiveKind.ALL_REDUCE, 8_192), Row("tail", 500)]
    op_graph = build_op_graph(rows, Parallelism(8, 4, 4))
    records = op_graph_records(op_graph)

    assert op_graph.rank_count == 8
    assert [launched_groups(records, rank) for rank in range(8)] == [[[0, 1, 2, 3]]] * 4 + [
        [[4, 5, 6, 7]]
    ] * 4
    assert [compute_durations(records, rank) for rank in range(8)] == [[1_000, 500]] * 8
    unsharded = op_graph_records(build_op_graph(rows, Parallelism(8, 1, 1)))
    assert [launched_groups(unsharded, rank) for rank in range(8)] == [[]] * 8


def test_step_rows_split_at_collective():
    pricer = builders.build_measured_step_pricer(
        {"aten.mm": 1.0, "vllm.unified_attention_with_output": 2.0, "aten.mean": 0.5}
    )
    sequence = [
        builders.build_measured_op_call("aten.mm", "layer.qkv"),
        builders.build_measured_op_call("vllm.unified_attention_with_output", "layer.attn"),
        Collective(CollectiveKind.ALL_REDUCE, 8_192, "layer.o_proj"),
        builders.build_measured_op_call("aten.mean", "layer.norm"),
    ]
    rows, _, graph_kernels, _ = traced_rows(
        sequence, pricer, StepShape(8, 8, 64), False, Parallelism(2, 2, 1), eager_kernel_gap_ns=0.0
    )

    assert rows == [
        Row("o_proj", 3_000_000, CollectiveKind.ALL_REDUCE, 8_192, True),
        Row("tail", 500_000),
    ]
    assert graph_kernels == 3


def test_graph_prefill_waits_for_issue(tmp_path):
    from ultrasim.frontend.host_cost import HostProfile

    attention = "vllm.unified_attention_with_output"
    host = HostProfile(
        *builders.host_tables(tmp_path, [("launch", "vllm", f"{attention} call", 3_000_000)])
    )
    pricer = builders.build_measured_step_pricer(
        {"aten.mm": 1.0, attention: 2.0}, host_profile=host
    )
    sequence = [
        builders.build_measured_op_call("aten.mm", "layer.qkv"),
        builders.build_measured_op_call(attention, "layer.attn"),
    ]
    rows, _, graph_kernels, _ = traced_rows(
        sequence,
        pricer,
        StepShape(8, 0, 64, prefills=((8, 0),)),
        False,
        Parallelism(1, 1, 1),
        eager_kernel_gap_ns=0.0,
    )

    # the GEMM replays in the graph at no host cost; the attention, a splitting op the piecewise
    # graphs leave outside, starts when the host has issued it 3 ms after the synced start
    assert rows == [Row("tail", 5_000_000)]
    assert graph_kernels == 1
