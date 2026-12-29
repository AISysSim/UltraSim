# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The launch rows built from a measured Megatron step (`launch_rows.build_rows`): a row is the
median of its measured calls, and a framework row is what its clocked pass holds beyond every other
host charge of the pass's operations."""

import math

import torch

from tests.builders import host_tables
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.host_spans.launch_rows import build_rows
from ultrasim.frontend.tracing import Operation, TensorMetadata

WGRAD = "fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32"


def build_tensor(*shape: int, dtype=torch.bfloat16) -> TensorMetadata:
    stride = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    return TensorMetadata(shape, dtype, None, stride)


MATRIX = build_tensor(64, 64)


def build_aten_operation(name: str, positional: tuple, is_backward: bool = False) -> Operation:
    return Operation(name, backward=is_backward, arguments=(positional, {}))


def build_micro_batch() -> list[Operation]:
    """A forward of a matrix product and a multiply, and a backward of apex's weight-gradient GEMM
    and a multiply."""
    return [
        build_aten_operation("mm.default", (MATRIX, MATRIX)),
        build_aten_operation("mul.Tensor", (MATRIX, MATRIX)),
        Operation(
            WGRAD,
            backward=True,
            op_name=WGRAD,
            arguments=((MATRIX, MATRIX, build_tensor(64, 64, dtype=torch.float32)), {}),
        ),
        build_aten_operation("mul.Tensor", (MATRIX, MATRIX), is_backward=True),
    ]


def build_measurement(**changed) -> dict:
    measurement = {
        "seams": [{"kind": "row", "row": WGRAD, "call_count": 1, "call_ns": [20, 40, 30]}],
        "pass_to_call_ns": {"forward": [900, 1000, 1100], "backward": [600]},
        "operator_to_call_ns": {"aten::mm": [50, 70, 60], "aten::mul": [10, 14, 12]},
        "leaf_operator_to_call_ns": {"aten::mm": [50, 70, 60], "aten::mul": [10, 14, 12]},
        "autograd_start_ns": [200],
    }
    return {**measurement, **changed}


def build_host_profile(tmp_path) -> HostProfile:
    """A profile whose rows differ from every measured value, so a test tells which one it read."""
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("launch", "megatron", "autograd_pass_start call", 5000),
            ("launch", "megatron", "aten.mm call", 7000),
            ("launch", "megatron", "elementwise call", 8000),
        ],
        cuda_rows=[("sync", "item", "call", 10, "measured")],
    )
    return HostProfile(categories, cuda_terms)


def to_row_ns(rows: list[tuple]) -> dict[str, float]:
    assert all(row[:2] == ("launch", "megatron") for row in rows)
    return {unit: value for _, _, unit, value in rows}


def test_launch_rows_close_each_pass(tmp_path):
    rows, lines = build_rows(build_measurement(), build_micro_batch(), build_host_profile(tmp_path))

    # forward: 1000 less the product's 60 and the multiply's 12, over 2 operations; backward: 600
    # less autograd's start 200, the GEMM's 30 and the multiply's 12, over 2 operations
    assert to_row_ns(rows) == {
        f"{WGRAD} call": 30,
        "aten.mm call": 60,
        "elementwise call": 12,
        "autograd_pass_start call": 200,
        "framework_forward call": 464,
        "framework_backward call": 179,
    }
    assert lines == []


def test_launch_rows_leave_out_uncalled_row(tmp_path):
    measurement = build_measurement(operator_to_call_ns={"aten::mul": [10, 14, 12]})

    rows, lines = build_rows(measurement, build_micro_batch(), build_host_profile(tmp_path))

    row_to_ns = to_row_ns(rows)
    assert "aten.mm call" not in row_to_ns
    # the product keeps the profile's own row, 7000, which the forward pass of 1000 cannot hold
    assert "framework_forward call" not in row_to_ns
    assert "framework_backward call" not in row_to_ns
    assert [line.split(":")[0] for line in lines] == [
        "LEFT OUT launch row aten.mm",
        "LEFT OUT the framework rows",
    ]


def test_launch_rows_omit_framework_at_sync(tmp_path):
    operations = [*build_micro_batch(), Operation("item_sync", host_sync=True)]

    rows, lines = build_rows(build_measurement(), operations, build_host_profile(tmp_path))

    row_to_ns = to_row_ns(rows)
    assert row_to_ns["aten.mm call"] == 60
    assert not any(unit.startswith("framework_") for unit in row_to_ns)
    assert len(lines) == 1 and "1 host syncs" in lines[0]


def test_launch_rows_name_region_by_direction(tmp_path):
    seams = [
        {"kind": "forward_region", "row": "swiglu", "call_count": 1, "call_ns": [300]},
        # no row prices a backward call of this function
        {"kind": "backward_region", "row": "calculate_logits_max", "call_count": 1, "call_ns": [9]},
    ]

    rows, _ = build_rows(
        build_measurement(seams=seams), build_micro_batch(), build_host_profile(tmp_path)
    )

    row_to_ns = to_row_ns(rows)
    assert row_to_ns["swiglu call"] == 300
    assert "calculate_logits_max call" not in row_to_ns


def test_launch_rows_pool_calls_of_one_row(tmp_path):
    seams = [
        {"kind": "row", "row": WGRAD, "call_count": 1, "call_ns": [10, 20]},
        # a call charged twice gives half its time a charge
        {"kind": "row", "row": WGRAD, "call_count": 2, "call_ns": [60]},
    ]

    rows, _ = build_rows(
        build_measurement(seams=seams), build_micro_batch(), build_host_profile(tmp_path)
    )

    assert to_row_ns(rows)[f"{WGRAD} call"] == 20
