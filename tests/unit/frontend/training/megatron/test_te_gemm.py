# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A Transformer Engine GEMM's flops whatever layout its operands are recorded in, its bytes without
its cuBLAS workspace, a grouped GEMM priced at the MoE hot tokens, and the host row a GEMM's layout
issues at."""

import dataclasses
import math

import pytest
import torch

from tests.builders import host_tables
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.operator_cost import cost
from ultrasim.frontend.tracing import (
    ObjectMetadata,
    Operation,
    TensorMetadata,
    calculate_recorded_call_flops,
)


class PricedOpCalls:
    """A recording's pricer that prices every op call at 1 us, one kernel, and keeps each it
    priced."""

    def __init__(self) -> None:
        self.priced = []

    def price(self, item, mode):
        self.priced.append(item)
        return 1e-3, 1, "measured"


def build_te_operation(target: str, positional: tuple, is_backward: bool = False) -> Operation:
    """A recorded call of TE's pybind function `target`, in decoder layer 0's MLP."""
    return Operation(
        target,
        module="GPTModel.decoder.layers.0.mlp.experts",
        backward=is_backward,
        op_name=target,
        arguments=(positional, {}),
    )


def build_bf16_tensor(*shape: int) -> TensorMetadata:
    """A recorded contiguous bf16 tensor of `shape`."""
    stride = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    return TensorMetadata(shape, torch.bfloat16, stride=stride)


def test_grouped_gemm_uses_hot_tokens():
    # two experts' forward GEMM (TN): weights [32, 16], inputs [64, 16] each, outputs [64, 32]
    weights = [build_bf16_tensor(32, 16), build_bf16_tensor(32, 16)]
    inputs = [build_bf16_tensor(64, 16), build_bf16_tensor(64, 16)]
    outputs = [build_bf16_tensor(64, 32), build_bf16_tensor(64, 32)]
    gemm = build_te_operation(
        "transformer_engine_torch.te_general_grouped_gemm",
        (weights, True, inputs, False, outputs, None, [64, 64]),
    )
    pricer = PricedOpCalls()

    cost([gemm], pricer, None, "kernel_only", hot_tokens={0: {64: 96}})

    (priced,) = pricer.priced
    positional = priced.key[1]
    assert positional[6] == (96, 96)
    assert [tensor[2] for tensor in positional[2]] == [(96, 16), (96, 16)]
    assert [tensor[2] for tensor in positional[4]] == [(96, 32), (96, 32)]
    # each expert's 96 x 16 by 16 x 32 product
    assert priced.flops == 2 * (2 * 96 * 16 * 32)
    # read on its key's token line at 96 tokens an expert
    assert priced.tokens == 96


def test_grouped_gemm_prices_single_output():
    # the forward into one output of both experts' rows: [128, 32] at 64 tokens each
    weights = [build_bf16_tensor(32, 16), build_bf16_tensor(32, 16)]
    inputs = [build_bf16_tensor(64, 16), build_bf16_tensor(64, 16)]
    gemm = build_te_operation(
        "transformer_engine_torch.te_general_grouped_gemm",
        (weights, True, inputs, False, [build_bf16_tensor(128, 32)], None, [64, 64]),
    )
    pricer = PricedOpCalls()

    cost([gemm], pricer, None, "kernel_only", hot_tokens={0: {64: 96}})

    (priced,) = pricer.priced
    assert [tensor[2] for tensor in priced.key[1][4]] == [(192, 32)]


def test_uneven_grouped_gemm_prices_point():
    weights = [build_bf16_tensor(32, 16), build_bf16_tensor(32, 16)]
    inputs = [build_bf16_tensor(64, 16), build_bf16_tensor(48, 16)]
    gemm = build_te_operation(
        "transformer_engine_torch.te_general_grouped_gemm",
        (weights, True, inputs, False, [build_bf16_tensor(112, 32)], None, [64, 48]),
    )
    pricer = PricedOpCalls()

    cost([gemm], pricer, None, "kernel_only")

    (priced,) = pricer.priced
    assert priced.tokens == 0


def build_gemm_call(a, transa, b, transb) -> tuple:
    """The positional arguments TE's `general_gemm` passes `generic_gemm`: bf16 output, no bias,
    no GELU, and a cuBLAS workspace of 1 MiB."""
    dtype = ObjectMetadata("DType", "kBFloat16")
    workspace = TensorMetadata((1 << 20,), torch.uint8, stride=(1,))
    return (
        *(a, transa, b, transb, None, None, dtype, None, dtype, False, None, False),
        *(workspace, 1 << 20, False, False),
    )


def test_gemm_bytes_omit_workspace():
    # the forward (TN): weights [32, 16] and inputs [64, 16] read, the output [64, 32] written,
    # 2 bytes an element; the trace recorded the workspace's 1 MiB too
    weight, activation = build_bf16_tensor(32, 16), build_bf16_tensor(64, 16)
    gemm = dataclasses.replace(
        build_te_operation(
            "transformer_engine_torch.generic_gemm",
            build_gemm_call(weight, True, activation, False),
        ),
        bytes=2 * (32 * 16 + 64 * 16 + 64 * 32) + (1 << 20),
    )
    pricer = PricedOpCalls()

    cost([gemm], pricer, None, "kernel_only")

    (priced,) = pricer.priced
    assert priced.moved_bytes == 2 * (32 * 16 + 64 * 16 + 64 * 32)
    assert priced.flops == 2 * 64 * 32 * 16


def test_te_gemm_issue_follows_layout(tmp_path):
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("launch", "megatron", "transformer_engine_torch.generic_gemm call", 100),
            ("launch", "megatron", "transformer_engine_torch.generic_gemm_nn call", 60),
            ("launch", "megatron", "transformer_engine_torch.generic_gemm_nt call", 25),
            ("launch", "megatron", "autograd_pass_start call", 0),
        ],
    )
    weight, activation = build_bf16_tensor(32, 16), build_bf16_tensor(64, 16)
    gemms = [
        build_te_operation(
            "transformer_engine_torch.generic_gemm", (weight, True, activation, False)
        ),
        build_te_operation(
            "transformer_engine_torch.generic_gemm",
            (weight, False, build_bf16_tensor(64, 32), False),
            is_backward=True,
        ),
        build_te_operation(
            "transformer_engine_torch.generic_gemm",
            (activation, False, build_bf16_tensor(64, 32), True),
            is_backward=True,
        ),
    ]

    charged = cost(gemms, PricedOpCalls(), HostProfile(categories, cuda_terms), "kernel_only")

    assert charged.host_ns == (100, 60, 25)


@pytest.mark.parametrize(
    ("a_shape", "transa", "b_shape", "transb"),
    [
        ((32, 16), True, (64, 16), False),
        ((16, 32), False, (64, 16), False),
        ((16, 32), False, (16, 64), True),
        ((32, 16), True, (16, 64), True),
    ],
)
def test_te_gemm_flops_each_layout(a_shape, transa, b_shape, transb):
    # each layout holds one GEMM: B [m 64, k 16] times A [n 32, k 16] transposed
    recorded = ((build_bf16_tensor(*a_shape), transa, build_bf16_tensor(*b_shape), transb), {})

    flops = calculate_recorded_call_flops("transformer_engine_torch.generic_gemm", recorded)

    assert flops == 2 * 64 * 32 * 16


def test_te_grouped_gemm_sums_experts():
    # two experts' TN GEMMs: weights [32, 16] by 64 and 32 tokens of hidden 16
    weights = [build_bf16_tensor(32, 16), build_bf16_tensor(32, 16)]
    tokens = [build_bf16_tensor(64, 16), build_bf16_tensor(32, 16)]
    outputs = [build_bf16_tensor(64, 32), build_bf16_tensor(32, 32)]
    recorded = ((weights, True, tokens, False, outputs, None, [64, 32]), {})

    flops = calculate_recorded_call_flops(
        "transformer_engine_torch.te_general_grouped_gemm", recorded
    )

    assert flops == 2 * (64 + 32) * 32 * 16
