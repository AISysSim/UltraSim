# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A training attention call's key holds its rows' (query, KV) lengths, read from the call's real
`cu_seqlens`; its flops count each row."""

import math

import torch

from ultrasim.frontend.compute_modeling.pricing import format_op_call_key
from ultrasim.frontend.operator_cost import build_operation_op_calls
from ultrasim.frontend.tracing import (
    ObjectMetadata,
    Operation,
    TensorMetadata,
    calculate_recorded_call_flops,
)

FLASH_VARLEN = "flash_attn::_flash_attn_varlen_forward"
FLASH_VARLEN_BACKWARD = "flash_attn::_flash_attn_varlen_backward"
TE_FUSED = "transformer_engine_torch.fused_attn_fwd"
# the key part of 32 query heads over 8 KV heads of 64
LAYER_PART = '["layer",[["head_dim",64],["heads",32],["kv_heads",8],["sinks",0],["window",0]]]'


def build_tensor(*shape: int, dtype=torch.bfloat16, values=None) -> TensorMetadata:
    stride = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    return TensorMetadata(shape, dtype, values, stride)


def build_offsets(*lengths: int) -> TensorMetadata:
    """A packed call's real `cu_seqlens` over rows of `lengths`."""
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    return build_tensor(len(starts), dtype=torch.int32, values=tuple(starts))


def build_varlen_keywords(lengths: tuple[int, ...]) -> dict:
    """flash-attn 2's varlen forward over packed rows of `lengths`: 32 heads, 8 KV heads of 64."""
    tokens = sum(lengths)
    return {
        "q": build_tensor(tokens, 32, 64),
        "k": build_tensor(tokens, 8, 64),
        "v": build_tensor(tokens, 8, 64),
        "cu_seqlens_q": build_offsets(*lengths),
        "cu_seqlens_k": build_offsets(*lengths),
        "max_seqlen_q": max(lengths),
        "max_seqlen_k": max(lengths),
        "causal": True,
        "window_size_left": -1,
        "window_size_right": 0,
    }


def format_attention_key(target: str, positional: tuple, keywords: dict) -> str:
    """The key text of the one op call a recorded attention call makes."""
    operation = Operation(target, op_name=target, arguments=(positional, keywords))
    [call] = build_operation_op_calls([operation]).values()
    return format_op_call_key(call.key)


def test_attention_key_holds_row_lengths():
    key = format_attention_key(FLASH_VARLEN, (), build_varlen_keywords((100, 200, 30)))

    sequences = "[[100,100],[200,200],[30,30]]"
    assert key.endswith(
        f'{LAYER_PART},["attention_batch",[["max_splits",0],["sequences",{sequences}]]]]'
    )


def test_fused_key_holds_kv_lengths():
    layout = ObjectMetadata("NVTE_QKV_Layout", "NVTE_THD_THD_THD")
    positional = (
        128,
        256,
        True,
        layout,
        (127, 0),
        build_offsets(64, 128),
        build_offsets(128, 256),
        build_tensor(192, 32, 64),
        build_tensor(384, 8, 64),
        build_tensor(384, 8, 64),
    )

    key = format_attention_key(TE_FUSED, positional, {})

    layer = '["layer",[["head_dim",64],["heads",32],["kv_heads",8],["sinks",0],["window",128]]]'
    sequences = "[[64,128],[128,256]]"
    assert key.endswith(
        f'{layer},["attention_batch",[["max_splits",0],["sequences",{sequences}]]]]'
    )


def test_attention_flops_count_each_row():
    keywords = build_varlen_keywords((100, 200, 30))
    # 2 x 32 heads x (5,050 + 20,100 + 465 causal pairs) x the head sizes: 64 + 64 forward;
    # 3 x 64 + 2 x 64 backward
    assert calculate_recorded_call_flops(FLASH_VARLEN, ((), keywords)) == 2 * 32 * 25_615 * 128
    backward = {
        "dout": keywords["q"],
        "q": keywords["q"],
        "k": keywords["k"],
        "v": keywords["v"],
        "out": keywords["q"],
        "softmax_lse": build_tensor(32, 330, dtype=torch.float32),
        "dq": keywords["q"],
        "dk": keywords["k"],
        "dv": keywords["v"],
        "cu_seqlens_q": keywords["cu_seqlens_q"],
        "cu_seqlens_k": keywords["cu_seqlens_k"],
    }
    assert (
        calculate_recorded_call_flops(FLASH_VARLEN_BACKWARD, ((), backward))
        == 2 * 32 * 25_615 * 320
    )
