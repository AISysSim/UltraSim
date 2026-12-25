# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Inductor's fusion rule: the bytes a fused group moves and where a run ends."""

import pytest

from tests import builders
from ultrasim.frontend.compute_modeling.inductor import boundary_bytes, extern_kernel, fused_runs

pytestmark = pytest.mark.cpu_only

# Each case: the calls in order as (op directory, is a reduction, output elements, group key, reads,
# writes). A group key is the group a call may join, `extern_kernel` for a call a group may span.
extern_reads_last_write = [
    ("aten.add", False, 32, "a", [(1, 0, 64)], [(10, 0, 64)]),
    ("aten.add", False, 32, "a", [(10, 0, 64)], [(11, 0, 64)]),
    ("aten.add", False, 32, "a", [(11, 0, 64)], [(12, 0, 64)]),
    ("aten.mm", False, 32, extern_kernel, [(12, 0, 64)], [(13, 0, 64)]),
]
group_key_changes = [
    ("aten.add", False, 32, "a", [(1, 0, 64)], [(10, 0, 64)]),
    ("aten.add", False, 32, "a", [(10, 0, 64)], [(11, 0, 64)]),
    ("aten.add", False, 32, "b", [(11, 0, 64)], [(12, 0, 64)]),
]
reduction_then_other_width = [
    ("aten.sum", True, 32, "a", [(1, 0, 64)], [(10, 0, 8)]),
    ("aten.add", False, 64, "a", [(10, 0, 8)], [(11, 0, 128)]),
]


def test_boundary_bytes_count_crossings():
    first = builders.build_inductor_op_call("aten.add", reads=[(1, 0, 100)], writes=[(2, 0, 100)])
    second = builders.build_inductor_op_call("aten.add", reads=[(2, 0, 100)], writes=[(3, 0, 60)])

    assert boundary_bytes([first, second], {3}) == 160


@pytest.mark.parametrize(
    "calls, kernel_count, extern_count",
    [
        pytest.param(extern_reads_last_write, 1, 1, id="extern_after_group"),
        pytest.param(group_key_changes, 2, 0, id="key_changes"),
        pytest.param(reduction_then_other_width, 2, 0, id="reduction_then_width"),
    ],
)
def test_fused_runs_split_at_boundaries(calls, kernel_count, extern_count):
    op_calls = [
        builders.build_inductor_op_call(
            directory,
            reads=reads,
            writes=writes,
            is_reduction=is_reduction,
            output_elements=elements,
        )
        for directory, is_reduction, elements, _, reads, writes in calls
    ]
    call_id_to_key = {id(op_call): call[3] for op_call, call in zip(op_calls, calls)}

    runs = fused_runs(op_calls, lambda op_call: call_id_to_key[id(op_call)])

    fused = [run for run in runs if run.is_compiled]
    assert len(fused) == kernel_count
    assert {run.op_directory for run in fused} == {"inductor_fused_kernel"}
    assert [run for run in runs if not run.is_compiled] == op_calls[len(op_calls) - extern_count :]
