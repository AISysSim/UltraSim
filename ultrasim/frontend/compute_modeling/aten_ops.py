# SPDX-FileCopyrightText: Copyright PyTorch contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: BSD-3-Clause

"""The aten ops UltraSim adds flops to. The formulas are adapted from torch 2.10.0's
`utils/flop_counter.py` (BSD-3-Clause, Copyright PyTorch contributors), kept to the matmuls and the
scaled-dot-product attentions a trace reaches. Changed from torch's: an attention counts the
query-key pairs its causal mask keeps (torch's counts every pair), and its query may hold more heads
than its key (grouped-query attention); the CPU attention ops count as their GPU ones. Each `flops`
takes the call's arguments in its schema's order, defaults filled, and ignores those past the ones
it reads: an overload's `out_dtype`, `beta`, `alpha` and `out` change no work.
"""

from __future__ import annotations

from ultrasim.frontend.compute_modeling.op_registry import Op, register_op


def _calculate_matmul_flops(rows: int, inner: int, columns: int) -> int:
    """A [rows, inner] @ [inner, columns] product: a multiply and an add per term of each output
    element."""
    return 2 * rows * inner * columns


@register_op("aten::mm")
class Mm(Op):
    @staticmethod
    def calculate_flops(left, right, *rest) -> int:
        rows, inner = left.shape
        return _calculate_matmul_flops(rows, inner, right.shape[1])


@register_op("aten::addmm")
class Addmm(Op):
    @staticmethod
    def calculate_flops(bias, left, right, *rest) -> int:
        return Mm.calculate_flops(left, right)


@register_op("aten::bmm")
class Bmm(Op):
    @staticmethod
    def calculate_flops(left, right, *rest) -> int:
        batch, rows, inner = left.shape
        return batch * _calculate_matmul_flops(rows, inner, right.shape[2])


@register_op("aten::baddbmm")
class Baddbmm(Op):
    @staticmethod
    def calculate_flops(bias, left, right, *rest) -> int:
        return Bmm.calculate_flops(left, right)


def _count_attended_pairs(query_length: int, key_length: int, is_causal: bool) -> int:
    """The (query, key) pairs a [query_length, key_length] attention computes. Torch's causal mask
    is aligned top-left: query i attends keys 0..i."""
    if not is_causal:
        return query_length * key_length
    full = min(query_length, key_length)
    return full * (full + 1) // 2 + (query_length - full) * key_length


def _calculate_attention_forward_flops(query, key, value, is_causal: bool) -> int:
    """[batch, heads, length, head_dim] attention, a product a kept pair: QKᵀ along the query-key
    head dim, PV along the value head dim. The query's heads count (grouped-query attention)."""
    batch, heads, query_length, query_head_dim = query.shape
    pairs = _count_attended_pairs(query_length, key.shape[2], is_causal)
    return 2 * batch * heads * pairs * (query_head_dim + value.shape[3])


def _calculate_attention_backward_flops(query, key, value, is_causal: bool) -> int:
    """As the forward: QKᵀ recomputed, dQ and dK along the query-key head dim; dP and dV along the
    value head dim."""
    batch, heads, query_length, query_head_dim = query.shape
    pairs = _count_attended_pairs(query_length, key.shape[2], is_causal)
    return 2 * batch * heads * pairs * (3 * query_head_dim + 2 * value.shape[3])


@register_op("aten::_scaled_dot_product_flash_attention")
class SdpaFlash(Op):
    @staticmethod
    def calculate_flops(query, key, value, dropout_p=0.0, is_causal=False, *rest) -> int:
        return _calculate_attention_forward_flops(query, key, value, is_causal)


@register_op("aten::_scaled_dot_product_flash_attention_for_cpu")
class SdpaFlashCpu(Op):
    @staticmethod
    def calculate_flops(query, key, value, dropout_p=0.0, is_causal=False, *rest) -> int:
        return _calculate_attention_forward_flops(query, key, value, is_causal)


@register_op(
    "aten::_scaled_dot_product_efficient_attention", "aten::_scaled_dot_product_cudnn_attention"
)
class SdpaWithBias(Op):
    @staticmethod
    def calculate_flops(
        query, key, value, attn_bias, compute_log_sumexp, dropout_p=0.0, is_causal=False, *rest
    ) -> int:
        return _calculate_attention_forward_flops(query, key, value, is_causal)


@register_op("aten::_scaled_dot_product_flash_attention_backward")
class SdpaFlashBackward(Op):
    @staticmethod
    def calculate_flops(
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        *rest,
    ) -> int:
        return _calculate_attention_backward_flops(query, key, value, is_causal)


@register_op("aten::_scaled_dot_product_flash_attention_for_cpu_backward")
class SdpaFlashCpuBackward(Op):
    @staticmethod
    def calculate_flops(
        grad_out, query, key, value, out, logsumexp, dropout_p, is_causal, *rest
    ) -> int:
        return _calculate_attention_backward_flops(query, key, value, is_causal)


@register_op("aten::_scaled_dot_product_efficient_attention_backward")
class SdpaEfficientBackward(Op):
    @staticmethod
    def calculate_flops(
        grad_out,
        query,
        key,
        value,
        attn_bias,
        out,
        logsumexp,
        philox_seed,
        philox_offset,
        dropout_p,
        grad_input_mask,
        is_causal=False,
        *rest,
    ) -> int:
        return _calculate_attention_backward_flops(query, key, value, is_causal)


@register_op("aten::_scaled_dot_product_cudnn_attention_backward")
class SdpaCudnnBackward(Op):
    @staticmethod
    def calculate_flops(
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        philox_seed,
        philox_offset,
        attn_bias,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        *rest,
    ) -> int:
        return _calculate_attention_backward_flops(query, key, value, is_causal)
