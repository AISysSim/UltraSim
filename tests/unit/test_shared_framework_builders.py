# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The shared builders that need a framework (torch, pandas), each read by the product entry that
takes its output; on the CPU, in the full environment."""

import pytest
import torch

from tests import builders
from tests.common import op_graph_records, rank_operations
from ultrasim.frontend import tracing


@pytest.mark.parametrize(
    ("group", "collective_count"), [(None, 0), ((0, 1), 2)], ids=["plain", "all_reduce"]
)
def test_toy_layer_model_traces(group, collective_count):
    """Two blocks, each one linear and, with an all-reduce over the ranks (0, 1), one all-reduce
    of its 32 x 64 fp32 output: 8,192 bytes."""
    with torch.device("meta"):
        model = builders.toy_layer_model(64, has_all_reduce=group is not None, group=group)
    with tracing.record(world_size=2, model=model) as workload:
        model(torch.randn(32, 64))
    operation_count = len(workload.operations)
    records = op_graph_records(
        workload.op_graph([[1] * operation_count] * 2, [[0] * operation_count] * 2, {})
    )

    # one call a block's all-reduce, its ranks (0, 1) one group, launched by both
    collective_sizes = [
        record.collective.bytes for record in records if record.WhichOneof("entry") == "collective"
    ]
    assert collective_sizes == [8192] * collective_count
    for rank in (0, 1):
        launches = [
            operation.collective
            for operation in rank_operations(records, rank)
            if operation.WhichOneof("action") == "collective"
        ]
        assert launches == list(range(collective_count))
    assert {operation.module for operation in workload.operations if operation.module} >= {
        "Sequential.0.linear",
        "Sequential.1.linear",
    }
