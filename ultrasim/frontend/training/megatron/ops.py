# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What UltraSim adds to the kernels a Megatron model calls outside aten under the TE spec with
every launch flag on (TE 2.11, megatron-core 0.16.1) (`op_registry`): TE's pybind functions (its
GEMMs, norms, rope, cuDNN fused attention and multi-tensor optimizer kernels), TE's permutation
Triton kernels, apex's weight-gradient GEMMs and flash-attention 2's custom ops. A trace records
each as one call (`fakify`); a pybind function's outputs are its class's `fake_outputs`.

A class's `flops` reads the call as recorded (`tracing.call_arguments`): a tensor its
`TensorMetadata`, a framework object its `ObjectMetadata`, a real metadata tensor (a packed
micro-batch's `cu_seqlens`) its values; a pybind call positionally, as TE names few of its
arguments, a Triton kernel and a custom op by name. A class may set how its launch is charged
on the host (`get_host_issue`: its row, its calls and its tensors; `host_span_end`: the op whose
call ends the host call it opens) and a grouped GEMM its call at an MoE layer's hot tokens
(`get_call_at_hot_tokens`). No TE or Megatron import at module top.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from ultrasim.frontend.compute_modeling.op_registry import Op, register_op
from ultrasim.frontend.compute_modeling.pricing import (
    DTYPE_TO_ELEMENT_BYTES,
    AttentionEfficiency,
    get_key_tensor_bytes,
)

_TE = "transformer_engine_torch"
_permutation = "transformer_engine.common.triton.permutation"

# The bytes of an element of each TE `DType` a GEMM's key names as its output's
_TE_DTYPE_TO_ELEMENT_BYTES = {"kFloat32": 4, "kBFloat16": 2, "kFloat16": 2}

# `generic_gemm`'s cuBLAS workspace among its positional arguments, and the count of those TE's
# `general_gemm` passes: its operands, its output, its flags and its workspace
_GEMM_WORKSPACE_POSITION = 12
_GEMM_POSITIONAL_COUNT = 16


def _te_dtype(dtype, default):
    """A TE `DType` (or its recorded name) as a torch dtype; `default` for None."""
    import torch

    if dtype is None:
        return default
    return {"kFloat32": torch.float32, "kBFloat16": torch.bfloat16, "kFloat16": torch.float16}[
        dtype.name
    ]


def _type_name(value) -> str:
    """The name of `value`'s type, a recorded object's included."""
    from ultrasim.frontend.tracing import ObjectMetadata

    return value.type_name if isinstance(value, ObjectMetadata) else type(value).__name__


def _is_tensor(value) -> bool:
    """A tensor at trace time, or a recorded one's metadata."""
    import torch

    from ultrasim.frontend.tracing import TensorMetadata

    return isinstance(value, (torch.Tensor, TensorMetadata))


def _is_floating_point(tensor) -> bool:
    return tensor.dtype.is_floating_point


def get_gemm_dims(a, transa, b, transb) -> tuple[int, int, int]:
    """(m, n, k) of TE's `D = op(B) · op(A)`: m the rows of op(B), n the columns of op(A)."""
    return _get_gemm_dims_at_shapes(a.shape, transa, b.shape, transb)


def _get_gemm_dims_at_shapes(a_shape, transa, b_shape, transb) -> tuple[int, int, int]:
    a_rows = math.prod(a_shape[:-1])
    b_rows = math.prod(b_shape[:-1])
    n = a_rows if transa else a_shape[-1]
    m = b_shape[-1] if transb else b_rows
    k = b_rows if transb else b_shape[-1]
    return m, n, k


def _is_key_tensor(value) -> bool:
    """Whether a key part is a tensor (`("tensor", dtype, shape, strides)`)."""
    return isinstance(value, (list, tuple)) and len(value) == 4 and value[0] == "tensor"


def _calculate_gemm_moved_bytes(positional, keywords: dict) -> int:
    """The bytes a `generic_gemm` call of a key moves: every tensor it passes but its cuBLAS
    workspace, which the kernel does not read, and its outputs as `_gemm_outputs` gives them."""
    a, _, b, _, d, _, output_dtype, bias, _, gelu, gelu_in, grad = positional[:12]
    passed = [
        value
        for position, value in enumerate(positional)
        if position != _GEMM_WORKSPACE_POSITION and _is_key_tensor(value)
    ]
    extra = keywords.get("extra_output", positional[18] if len(positional) > 18 else None)
    passed += [value for value in keywords.values() if _is_key_tensor(value)]
    moved = sum(get_key_tensor_bytes(value) for value in passed)
    output_element_bytes = DTYPE_TO_ELEMENT_BYTES[a[1]]
    if output_dtype is not None:
        output_element_bytes = _TE_DTYPE_TO_ELEMENT_BYTES[output_dtype[2]]
    if d is not None:
        output_element_bytes = DTYPE_TO_ELEMENT_BYTES[d[1]]
        moved += get_key_tensor_bytes(d)
    else:
        m, n, _ = _get_gemm_dims_at_shapes(a[2], positional[1], b[2], positional[3])
        moved += m * n * output_element_bytes
    if grad and bias is not None:
        moved += b[2][-1] * output_element_bytes
    if gelu and gelu_in is not None:
        moved += get_key_tensor_bytes(gelu_in)
    if _is_key_tensor(extra):
        moved += get_key_tensor_bytes(extra)
    return moved


def _gemm_outputs(
    a,
    transa,
    b,
    transb,
    d,
    quantizer,
    output_dtype,
    bias,
    bias_type,
    gelu,
    gelu_in,
    grad,
    workspace,
    workspace_size,
    accumulate,
    use_split_accumulator,
    *rest,
    **kwargs,
):
    """`generic_gemm`'s outputs `[d, bias_grad, gelu_out, extra]`, `d` shaped as TE's
    `getGemmOutputShape`."""
    import torch

    shape = [b.shape[-1]] if transb else list(b.shape[:-1])
    shape.append(math.prod(a.shape[:-1]) if transa else a.shape[-1])
    if d is None:
        d = torch.empty(shape, dtype=_te_dtype(output_dtype, a.dtype), device=a.device)
    bias_grad = None
    if grad and bias is not None:
        # B's last dimension whatever the layout (gemm.cpp:182): the wgrad GEMM's `dy` columns, the
        # output features
        bias_grad = torch.empty(b.shape[-1], dtype=d.dtype, device=a.device)
    gelu_out = gelu_in if gelu else None
    extra = kwargs.get("extra_output", rest[2] if len(rest) > 2 else None)
    return [d, bias_grad, gelu_out, extra]


def get_layout_issue_row(directory: str, transa: bool, transb: bool) -> str:
    """A TE GEMM call's host issue row by its layout, each call one unit in either direction: TN,
    the forward's (and a recomputed forward's), its directory's; NN, the data gradient's, and NT,
    the weight gradient's, `<directory>_nn` and `<directory>_nt`."""
    layout = ("T" if transa else "N") + ("T" if transb else "N")
    return directory if layout == "TN" else f"{directory}_{layout.lower()}"


@register_op(f"{_TE}.generic_gemm")
class TeGemm(Op):
    """TE's GEMM: `D = op(B) · op(A)` at its operands' layouts."""

    @staticmethod
    def calculate_flops(a, transa, b, transb, *rest, **keywords) -> int:
        m, n, k = get_gemm_dims(a, transa, b, transb)
        return 2 * m * n * k

    fake_outputs = staticmethod(_gemm_outputs)

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float] | None:
        """Its flops at its operands' layouts, and its bytes without its cuBLAS workspace: the
        workspace is 33.5 MB that the kernel does not read, more than a small GEMM's operands.
        None for a key that holds less than the call TE makes."""
        positional = key[1]
        if len(positional) < _GEMM_POSITIONAL_COUNT:
            return None
        m, n, k = _get_gemm_dims_at_shapes(
            positional[0][2], positional[1], positional[2][2], positional[3]
        )
        return 2 * m * n * k, _calculate_gemm_moved_bytes(positional, dict(key[2]))

    @staticmethod
    def get_host_issue(
        directory: str, positional, keywords, is_backward: bool
    ) -> tuple[str, int, int]:
        """(row, calls, tensors) its launch is charged at: its layout's row once."""
        return get_layout_issue_row(directory, positional[1], positional[3]), 1, 0


@register_op(f"{_TE}.te_general_grouped_gemm")
class TeGroupedGemm(Op):
    """TE's grouped GEMM, one GEMM an expert: `D[i] = op(B[i]) · op(A[i])`. TE's GroupedLinear calls
    the forward (TN: A the weights, B the inputs), the data gradient (NN) and the weight gradient
    (NT: A the inputs, B the output gradients); each expert's rows are its `m_splits` entry."""

    @staticmethod
    def calculate_flops(a, transa, b, transb, d, d_type, m_splits, *rest, **keywords) -> int:
        return sum(
            2 * math.prod(get_gemm_dims(first_operand, transa, second_operand, transb))
            for first_operand, second_operand in zip(a, b, strict=True)
        )

    @staticmethod
    def fake_outputs(a, transa, b, transb, d, d_type, m_splits, bias, *rest):
        """It writes into the caller's `d` and returns `bias`."""
        return bias

    @staticmethod
    def get_host_issue(
        directory: str, positional, keywords, is_backward: bool
    ) -> tuple[str, int, int]:
        """(row, calls, tensors) its launch is charged at: its layout's row once an expert."""
        return get_layout_issue_row(directory, positional[1], positional[3]), len(positional[6]), 0

    @staticmethod
    def get_call_at_hot_tokens(
        positional, keywords, traced_to_hot_tokens: dict[int, int]
    ) -> tuple[tuple, int]:
        """The recorded call with each expert's tokens (`m_splits`) at its hot count, and the
        bytes that adds: the token rows of B and D in the forward and the data gradient (TN, NN),
        of A and B in the weight gradient (NT); a single output D holds every expert's rows."""
        import dataclasses

        transb, m_splits = positional[3], positional[6]
        hot_splits = [traced_to_hot_tokens[tokens] for tokens in m_splits]
        rewritten = list(positional)
        rewritten[6] = hot_splits
        added_bytes = 0
        for argument in (0, 2) if transb else (2, 4):
            tensors = list(positional[argument] or ())
            for index, tensor in enumerate(tensors):
                rows = sum(hot_splits) if len(tensors) == 1 < len(hot_splits) else hot_splits[index]
                if tensor is None or tensor.shape[0] == rows:
                    continue
                added = (rows - tensor.shape[0]) * math.prod(tensor.shape[1:])
                added_bytes += added * tensor.dtype.itemsize
                tensors[index] = dataclasses.replace(tensor, shape=(rows, *tensor.shape[1:]))
            if positional[argument] is not None:
                rewritten[argument] = tensors
        return (tuple(rewritten), keywords), added_bytes

    @staticmethod
    def get_line_tokens(positional, keywords) -> int:
        """The tokens an expert its key's token line is read at: every expert's `m_splits` entry
        when they are equal (one call profiled at a step of that many tokens an expert); 0, a
        point, otherwise."""
        m_splits = set(positional[6])
        return m_splits.pop() if len(m_splits) == 1 else 0


@register_op(f"{_TE}.rmsnorm_fwd")
class TeRmsnorm(Op):
    @staticmethod
    def fake_outputs(inp, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma):
        """`[out, None, rsigma]`: `out` the input's shape (the caller's `ln_out` when given),
        `rsigma` one float32 a row."""
        import torch

        out = ln_out
        if out is None:
            out = torch.empty(inp.shape, dtype=_te_dtype(otype, inp.dtype), device=inp.device)
        rows = inp.numel() // inp.shape[-1]
        return [out, None, torch.empty(rows, dtype=torch.float32, device=inp.device)]


@register_op(f"{_TE}.rmsnorm_bwd")
class TeRmsnormBackward(Op):
    @staticmethod
    def fake_outputs(dz, x, rsigma, gamma, sm_margin, zero_centered_gamma):
        """`[dx, dgamma]`, shaped as `x` and `gamma`."""
        import torch

        return [torch.empty_like(x), torch.empty_like(gamma)]


@register_op(f"{_TE}.fused_rope_forward", f"{_TE}.fused_rope_backward")
class TeRope(Op):
    @staticmethod
    def fake_outputs(inp, *rest):
        """One tensor shaped as `inp`, forward and backward alike."""
        import torch

        return torch.empty_like(inp)


# TE's MoE permutation Triton kernels, which a replay launches by its own rule
PERMUTATION_LAUNCH_OPS = tuple(
    f"{_permutation}.{kernel}"
    for kernel in (
        "_row_id_map_pass_1_kernel",
        "_row_id_map_pass_2_kernel",
        "_row_id_map_pass_3_kernel",
        "_permute_kernel",
        "_unpermute_kernel",
        "_make_chunk_sort_map_kernel",
        "_sort_chunks_by_map_kernel",
    )
)


@register_op(f"{_permutation}._row_id_map_pass_1_kernel")
class TeRowIdMapFirstPass(Op):
    """The first launch of TE's `moe_permute`, whose host call launches the row-id map's three
    passes and the permute: its row is the whole call's, which ends at the permute
    (`host_span_end`)."""

    host_span_end = f"{_permutation}._permute_kernel"


@register_op(f"{_permutation}._permute_kernel", f"{_permutation}._unpermute_kernel")
class TePermuteLaunch(Op):
    """TE's permute or unpermute launch: the backward of one runs the other's kernel inside its own
    host call, charged at `<directory>_backward`."""

    @staticmethod
    def get_host_issue(
        directory: str, positional, keywords, is_backward: bool
    ) -> tuple[str, int, int]:
        return (f"{directory}_backward" if is_backward else directory), 1, 0


_APEX_WGRAD = "fused_weight_gradient_mlp_cuda"


@register_op(f"{_APEX_WGRAD}.wgrad_gemm_accum_fp32", f"{_APEX_WGRAD}.wgrad_gemm_accum_fp16")
class AccumulatedWgradGemm(Op):
    """apex's weight-gradient GEMM under gradient_accumulation_fusion (Megatron's own linear layers,
    the output layer's): `main_grad += grad_outputᵀ · input`."""

    @staticmethod
    def calculate_flops(inp, grad_output, main_grad, **keywords) -> int:
        return 2 * math.prod(main_grad.shape) * (inp.numel() // inp.shape[-1])

    @staticmethod
    def fake_outputs(inp, grad_output, main_grad):
        """It adds into the caller's `main_grad` and returns nothing."""
        return None


def count_attended_pairs(lengths, window: int = 0) -> int:
    """The causal (query, key) pairs of packed rows of `lengths`, each query reading the keys up to
    itself, at most its last `window` (0: all)."""
    pairs = 0
    for length in lengths:
        if window and window < length:
            pairs += window * (window + 1) // 2 + (length - window) * window
        else:
            pairs += length * (length + 1) // 2
    return pairs


def _row_lengths(cu_seqlens) -> tuple[int, ...]:
    """Each packed row's length: the differences of a call's real `cu_seqlens` (its values
    recorded)."""
    offsets = cu_seqlens.values
    return tuple(end - start for start, end in zip(offsets, offsets[1:]))


def _get_packed_sequences(cu_seqlens_q, cu_seqlens_kv) -> tuple[tuple[int, int], ...]:
    """Each packed row's (query, KV) lengths, off a call's two real `cu_seqlens`."""
    return tuple(zip(_row_lengths(cu_seqlens_q), _row_lengths(cu_seqlens_kv), strict=True))


def _build_equal_rows(q, sequence_length: int) -> tuple[int, ...]:
    """A batched call's rows: its tokens in rows of `sequence_length`."""
    tokens = q.numel() // math.prod(q.shape[-2:])
    return (sequence_length,) * (tokens // sequence_length)


def _calculate_training_attention_flops(q, v, lengths, window: int, is_backward: bool) -> int:
    """Causal attention over packed rows of `lengths`: the forward's QKᵀ over q's head size and PV
    over v's; the backward recomputes QKᵀ and adds dQ and dK over q's head size, dV and dP over
    v's."""
    heads, head_dim = q.shape[-2:]
    v_head_dim = v.shape[-1]
    width = 3 * head_dim + 2 * v_head_dim if is_backward else head_dim + v_head_dim
    return 2 * heads * count_attended_pairs(lengths, window) * width


class AttentionCall(NamedTuple):
    """A varlen training attention call as recorded: its query, key and value tensors, its rows'
    (query, KV) lengths, and the keys a query reads at most (`window_tokens`, 0: all)."""

    query_tensor: object
    key_tensor: object
    value_tensor: object
    sequences: tuple[tuple[int, int], ...]
    window_tokens: int


class TrainingAttention(Op):
    """A training attention op over packed rows, forward or backward (`is_backward`): causal
    attention whose time depends on the rows' lengths, which the call's real `cu_seqlens` give. The
    op's `get_attention_call` reads them off its arguments. Its key holds them, in the parts a
    serving attention call's key ends with (`build_attention_parts`), and its efficiency model
    learns from its own points (`AttentionEfficiency`)."""

    efficiency_model = AttentionEfficiency
    is_backward: bool

    @staticmethod
    def get_attention_call(*arguments, **keywords) -> AttentionCall:
        raise NotImplementedError

    @classmethod
    def calculate_flops(cls, *arguments, **keywords) -> int:
        call = cls.get_attention_call(*arguments, **keywords)
        lengths = [query for query, _ in call.sequences]
        return _calculate_training_attention_flops(
            call.query_tensor, call.value_tensor, lengths, call.window_tokens, cls.is_backward
        )

    @classmethod
    def build_attention_parts(cls, *arguments, **keywords) -> tuple:
        """The parts a training attention call's key ends with, as a serving attention call's
        (`AttentionEfficiency`): its heads, head size and window, and its rows as (query, KV)
        lengths. No training attention op takes a split bound or counts sinks (`max_splits` 0 is
        the kernel's heuristic)."""
        call = cls.get_attention_call(*arguments, **keywords)
        layer = {
            "heads": call.query_tensor.shape[-2],
            "kv_heads": call.key_tensor.shape[-2],
            "head_dim": call.query_tensor.shape[-1],
            "window": call.window_tokens,
            "sinks": 0,
        }
        batch = {"max_splits": 0, "sequences": call.sequences}
        return (
            ("layer", tuple(sorted(layer.items()))),
            ("attention_batch", tuple(sorted(batch.items()))),
        )


def _get_fused_attention_tensors(arguments) -> tuple:
    """Of a `fused_attn_fwd`/`fused_attn_bwd` call: Q, K, V (its first three floating-point
    tensors), its layout (its `NVTE_QKV_Layout`) and its query and KV `cu_seqlens` (its first two
    int32 tensors; None in a batched layout)."""
    import torch

    tensors = [value for value in arguments if _is_tensor(value) and _is_floating_point(value)]
    layout = next(value for value in arguments if _type_name(value) == "NVTE_QKV_Layout")
    cu_seqlens = None
    if "THD" in layout.name:
        offsets = [value for value in arguments if _is_tensor(value) and value.dtype == torch.int32]
        cu_seqlens = (offsets[0], offsets[1])
    return tensors[0], tensors[1], tensors[2], layout, cu_seqlens


def _get_flash_window(window_size_left: int) -> int:
    """The keys a sliding flash-attention query reads, itself included (0: all): its
    `window_size_left` + 1 (TE passes Megatron's `window_size` through)."""
    return window_size_left + 1 if window_size_left >= 0 else 0


def _get_fused_attention_call(*arguments) -> AttentionCall:
    """The call a `fused_attn_fwd`/`fused_attn_bwd` call makes: its `cu_seqlens`' rows under a thd
    layout, else its tokens in rows of its `max_seqlen_q` over `max_seqlen_kv` keys (arguments 0
    and 1); its window the left bound of its `window_size`, the call's one pair of integers."""
    q, k, v, _, cu_seqlens = _get_fused_attention_tensors(arguments)
    window_size = next(
        value
        for value in arguments
        if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[0], int)
    )
    window = _get_flash_window(window_size[0])
    if cu_seqlens is not None:
        return AttentionCall(q, k, v, _get_packed_sequences(*cu_seqlens), window)
    sequences = tuple((rows, arguments[1]) for rows in _build_equal_rows(q, arguments[0]))
    return AttentionCall(q, k, v, sequences, window)


@register_op(f"{_TE}.fused_attn_fwd")
class TeFusedAttention(TrainingAttention):
    """TE's cuDNN fused attention forward, which TE selects on an H20 with no `NVTE_*` backend
    variable set."""

    is_backward = False
    get_attention_call = staticmethod(_get_fused_attention_call)

    @staticmethod
    def fake_outputs(max_seqlen_q, max_seqlen_kv, is_training, *rest):
        """`[O, softmax stats, rng_state]` in training, `[O]` otherwise (attention.cpp:261): O
        shaped as Q with V's head size in the nominal dtype (the call's first `torch.dtype`); the
        stats one float32 a query row and head — `[b, h, s, 1]` under a batched layout,
        `[t, h, 1]` under thd; the rng state two int64."""
        import torch

        q, _, v, layout, _ = _get_fused_attention_tensors(rest)
        dtype = next(value for value in rest if isinstance(value, torch.dtype))
        out = torch.empty((*q.shape[:-1], v.shape[-1]), dtype=dtype, device=q.device)
        if not is_training:
            return [out]
        heads = q.shape[-2]
        if "THD" in layout.name:
            stats_shape = (q.shape[0], heads, 1)
        elif layout.name.startswith("NVTE_SBH"):
            stats_shape = (q.shape[1], heads, q.shape[0], 1)
        else:
            stats_shape = (q.shape[0], heads, q.shape[1], 1)
        stats = torch.empty(stats_shape, dtype=torch.float32, device=q.device)
        return [out, stats, torch.empty(2, dtype=torch.int64, device=q.device)]


@register_op(f"{_TE}.fused_attn_bwd")
class TeFusedAttentionBackward(TrainingAttention):
    is_backward = True
    get_attention_call = staticmethod(_get_fused_attention_call)

    @staticmethod
    def fake_outputs(*arguments):
        """`[dQ, dK, dV]`, each shaped as its input in the gradient's dtype (`dqkv_type`, the
        `torch.dtype` after the nominal one)."""
        import torch

        q, k, v, _, _ = _get_fused_attention_tensors(arguments)
        nominal = next(
            index for index, value in enumerate(arguments) if isinstance(value, torch.dtype)
        )
        dtype = _te_dtype(arguments[nominal + 1], q.dtype)
        return [torch.empty_like(tensor, dtype=dtype) for tensor in (q, k, v)]


@register_op("flash_attn::_flash_attn_varlen_forward")
class FlashAttentionVarlen(TrainingAttention):
    """flash-attn 2's varlen forward, which TE selects on a packed micro-batch under the provider's
    `attention_backend` flash."""

    is_backward = False

    @staticmethod
    def get_attention_call(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *rest, **named
    ) -> AttentionCall:
        sequences = _get_packed_sequences(cu_seqlens_q, cu_seqlens_k)
        return AttentionCall(
            q, k, v, sequences, _get_flash_window(named.get("window_size_left", -1))
        )


@register_op("flash_attn::_flash_attn_varlen_backward")
class FlashAttentionVarlenBackward(TrainingAttention):
    is_backward = True

    @staticmethod
    def get_attention_call(
        dout, q, k, v, out, softmax_lse, dq, dk, dv, cu_seqlens_q, cu_seqlens_k, *rest, **named
    ) -> AttentionCall:
        sequences = _get_packed_sequences(cu_seqlens_q, cu_seqlens_k)
        return AttentionCall(
            q, k, v, sequences, _get_flash_window(named.get("window_size_left", -1))
        )


@register_op("flash_attn::_flash_attn_forward")
class FlashAttention(Op):
    """flash-attn 2's batched forward: q `[batch, sequence, heads, head size]`."""

    @staticmethod
    def calculate_flops(q, k, v, *rest, **named):
        window = _get_flash_window(named.get("window_size_left", -1))
        return _calculate_training_attention_flops(
            q, v, _build_equal_rows(q, q.shape[1]), window, False
        )


@register_op("flash_attn::_flash_attn_backward")
class FlashAttentionBackward(Op):
    @staticmethod
    def calculate_flops(dout, q, k, v, *rest, **named):
        window = _get_flash_window(named.get("window_size_left", -1))
        return _calculate_training_attention_flops(
            q, v, _build_equal_rows(q, q.shape[1]), window, True
        )


def _get_multi_tensor_issue(directory: str, positional, keywords, is_backward: bool):
    """(row, calls, tensors) a TE `multi_tensor_*` call `(chunk_size, noop_flag, tensor_lists,
    ...)` is charged at: its row once, and the tensor row for each tensor of its first list."""
    return directory, 1, len(positional[2][0])


@register_op(f"{_TE}.multi_tensor_adam")
class TeMultiTensorAdam(Op):
    """The distributed optimizer's step, TE FusedAdam's update of its lists in place."""

    get_host_issue = staticmethod(_get_multi_tensor_issue)

    @staticmethod
    def fake_outputs(*arguments):
        return None


@register_op(f"{_TE}.multi_tensor_adam_param_remainder")
class TeMultiTensorAdamParamRemainder(TeMultiTensorAdam):
    """`multi_tensor_adam` of the precision-aware optimizer, whose fp32 main parameter is the bf16
    parameter and an int16 remainder."""


@register_op(f"{_TE}.multi_tensor_l2norm")
class TeMultiTensorL2norm(Op):
    """The gradient norm before the clip."""

    get_host_issue = staticmethod(_get_multi_tensor_issue)

    @staticmethod
    def fake_outputs(chunk_size, noop_flag, tensor_lists, per_tensor=False, *rest):
        """`(norm, per-tensor norms)`: one float32, and one a tensor under `per_tensor` else none
        (l2norm.cpp)."""
        import torch

        device = tensor_lists[0][0].device
        per_tensor_norms = len(tensor_lists[0]) if per_tensor else 0
        return (
            torch.empty(1, dtype=torch.float32, device=device),
            torch.empty(per_tensor_norms, dtype=torch.float32, device=device),
        )


# The training attention ops, forward and backward
ATTENTION_OP_NAMES = (
    f"{_TE}.fused_attn_fwd",
    f"{_TE}.fused_attn_bwd",
    "flash_attn::_flash_attn_forward",
    "flash_attn::_flash_attn_backward",
    "flash_attn::_flash_attn_varlen_forward",
    "flash_attn::_flash_attn_varlen_backward",
)

# The library whose import loads an op that a replay calls on its recorded arguments, by the first
# part of the op's name: a replay in a process that never traced imports it first
OP_NAMESPACE_TO_LIBRARY = {
    _TE: "transformer_engine.pytorch",
    _APEX_WGRAD: _APEX_WGRAD,
    "flash_attn": "flash_attn",
}
