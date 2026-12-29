# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A training op call that launches a kernel reads a host launch row measured for what it prices:
an elementwise aten call the one row of an elementwise launch, a copy and any other call its own
op's row. A call the default calibration measured no launch of counts as unmeasured: no row holds
another op's measured value."""

import math

import pytest
import torch

from tests.builders import host_tables
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.operator_cost import cost
from ultrasim.frontend.tracing import ObjectMetadata, Operation, TensorMetadata
from ultrasim.machine_profile import get_default_calibration_directory


class PricedOpCalls:
    """A recording's pricer that prices every op call at 1 us, one kernel, measured."""

    def price(self, item, mode):
        return 1e-3, 1, "measured"


def build_tensor(*shape: int, dtype=torch.bfloat16, values=None) -> TensorMetadata:
    stride = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    return TensorMetadata(shape, dtype, values, stride)


def build_offsets(*lengths: int) -> TensorMetadata:
    """A packed call's real `cu_seqlens` over rows of `lengths`."""
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    return build_tensor(len(starts), dtype=torch.int32, values=tuple(starts))


# a `fused_attn_fwd`/`fused_attn_bwd` call over two packed rows: 32 query heads, 8 KV heads of 64
FUSED_ATTENTION_ARGUMENTS = (
    128,
    128,
    True,
    ObjectMetadata("NVTE_QKV_Layout", "NVTE_THD_THD_THD"),
    (-1, 0),
    build_offsets(64, 64),
    build_offsets(64, 64),
    build_tensor(128, 32, 64),
    build_tensor(128, 8, 64),
    build_tensor(128, 8, 64),
)
# a batched flash-attn 2 call: q, k, v of 2 sequences of 64 tokens
FLASH_ARGUMENTS = (
    build_tensor(2, 64, 32, 64),
    build_tensor(2, 64, 8, 64),
    build_tensor(2, 64, 8, 64),
)
MATRIX = build_tensor(64, 64)


def build_library_operation(target: str, positional: tuple, is_backward: bool) -> Operation:
    return Operation(
        target,
        backward=is_backward,
        op_name=target,
        arguments=(positional, {}),
    )


def build_aten_operation(name: str, positional: tuple) -> Operation:
    return Operation(name, arguments=(positional, {}))


@pytest.mark.parametrize(
    "operation",
    [
        build_aten_operation("mm.default", (MATRIX, MATRIX)),
        build_aten_operation("_softmax.default", (MATRIX, -1, False)),
        build_aten_operation("sum.dim_IntList", (MATRIX, [-1])),
        build_aten_operation("mul.Tensor", (MATRIX, MATRIX)),
        build_aten_operation("silu.default", (MATRIX,)),
        build_aten_operation(
            "where.self", (build_tensor(64, 64, dtype=torch.bool), MATRIX, MATRIX)
        ),
        build_aten_operation("rsqrt.default", (MATRIX,)),
    ],
    ids=lambda operation: operation.name,
)
def test_default_calibration_measures_launch(operation):
    calibration = get_default_calibration_directory()
    profile = HostProfile(
        calibration / "host_costs.csv", calibration / "operators" / "h20" / "cuda_terms.csv"
    )

    cost([operation], PricedOpCalls(), profile, "kernel_only")

    assert profile.unmeasured == set()


@pytest.mark.parametrize(
    "operation",
    [
        build_library_operation(
            "transformer_engine_torch.fused_attn_fwd", FUSED_ATTENTION_ARGUMENTS, False
        ),
        build_library_operation("flash_attn::_flash_attn_forward", FLASH_ARGUMENTS, False),
        build_library_operation(
            "fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32",
            (MATRIX, MATRIX, build_tensor(64, 64, dtype=torch.float32)),
            True,
        ),
        build_aten_operation("addmm.default", (MATRIX, MATRIX, MATRIX)),
        build_aten_operation("bmm.default", (build_tensor(2, 64, 64), build_tensor(2, 64, 64))),
        build_aten_operation("_log_softmax.default", (MATRIX, -1, False)),
        build_aten_operation("argmax.default", (MATRIX, -1)),
    ],
    ids=lambda operation: operation.name,
)
def test_default_calibration_counts_unmeasured_launch(operation):
    # no launch of these ops was measured, so each reads no other op's value
    calibration = get_default_calibration_directory()
    profile = HostProfile(
        calibration / "host_costs.csv", calibration / "operators" / "h20" / "cuda_terms.csv"
    )

    cost([operation], PricedOpCalls(), profile, "kernel_only")

    assert len(profile.unmeasured) == 1


def test_elementwise_call_reads_elementwise_row(tmp_path):
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("launch", "megatron", "elementwise call", 100),
            ("launch", "megatron", "aten.clone call", 300),
            ("launch", "megatron", "aten.mm call", 50),
        ],
    )
    profile = HostProfile(categories, cuda_terms)
    operations = [
        build_aten_operation("mul.Tensor", (MATRIX, MATRIX)),
        build_aten_operation("silu.default", (MATRIX,)),
        # a relayout copy: clone carries torch's pointwise tag, yet its layout decides its kernel
        Operation(
            "clone.default",
            arguments=((MATRIX,), {}),
            features=(("contiguous", 0), ("strided", 1)),
        ),
        build_aten_operation("mm.default", (MATRIX, MATRIX)),
    ]

    charged = cost(operations, PricedOpCalls(), profile, "kernel_only")

    assert charged.host_ns == (100, 100, 300, 50)
    assert profile.unmeasured == set()


def test_region_call_reads_own_row(tmp_path):
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("launch", "megatron", "swiglu call", 400),
            ("launch", "megatron", "aten.mm call", 50),
            ("launch", "megatron", "autograd_pass_start call", 7),
        ],
    )
    profile = HostProfile(categories, cuda_terms)
    operations = [
        Operation("mul.Tensor", arguments=((MATRIX, MATRIX), {}), fused="swiglu"),
        # a region the profile holds no row of: the highest launch row of an aten op, 50
        Operation(
            "mul.Tensor", arguments=((MATRIX, MATRIX), {}), fused="swiglu_back", backward=True
        ),
    ]

    charged = cost(operations, PricedOpCalls(), profile, "kernel_only")

    assert charged.host_ns == (400, 57)
    assert profile.unmeasured == {"host swiglu_back (backward)"}
