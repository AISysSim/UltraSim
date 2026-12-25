# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The scratch bytes a replay measures: what a call allocates inside itself, whether it allocates
its output or writes it in place. The replay runs on the GPU, so the module is no `cpu_only` one."""

import json

from ultrasim.frontend.compute_modeling.profiler import UnprofiledOpCall, measure_op_call

_ROWS, _COLUMNS = 2048, 1376
_INPUT = ["tensor", "bfloat16", [_ROWS, _COLUMNS], [_COLUMNS, 1]]
_OUTPUT = ["tensor", "bfloat16", [_COLUMNS], [1]]


def _measure_scratch_bytes(directory: str, parts: list) -> int:
    key = json.dumps(parts)
    call = UnprofiledOpCall(directory, key, 0, 0, 0, 0, frozenset({"kernel_only"}), key)
    return measure_op_call(call, key)["row"]["scratch_bytes"]


def test_reduction_holds_the_same_scratch_when_it_writes_in_place():
    new_output = _measure_scratch_bytes("aten.sum", ["sum.dim_IntList", [_INPUT, [0]], []])
    in_place = _measure_scratch_bytes(
        "aten.sum", ["sum.IntList_out", [_INPUT, [0]], [["out", _OUTPUT]]]
    )

    # a bf16 sum over the rows accumulates in fp32, more than its input's bytes
    assert new_output > _ROWS * _COLUMNS * 2
    assert in_place == new_output


def test_matrix_product_holds_no_scratch():
    square = ["tensor", "bfloat16", [2048, 2048], [2048, 1]]

    assert _measure_scratch_bytes("aten.mm", ["mm.default", [square, square], []]) == 0
