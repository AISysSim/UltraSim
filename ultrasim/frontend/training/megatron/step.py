# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Megatron's own training step behind the seam (`trace.megatron_micro_batch`'s `record`): a
micro-batch's rows packed into one THD sequence (`PackedSeqParams`), `GPTModel(..., labels=)` into
Megatron's vocab-parallel cross-entropy, under `get_forward_backward_func()`."""

from __future__ import annotations

import contextlib
import itertools

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from ultrasim.frontend import tracing
from ultrasim.frontend.training.megatron.trace import (
    _default_device,
    fake_model_calls,
    warm_finalize_model_gradients,
)


def _packed(rows) -> dict:
    """The model's inputs for `rows` packed into one sequence, real tensors on the model's device:
    zero token ids, each row's positions from 0, and the rows' offsets as `cu_seqlens` (padded twins
    equal)."""
    from megatron.core.packed_seq_params import PackedSeqParams

    device = torch.device("cuda", torch.cuda.current_device())
    lengths = [row.tokens for row in rows]
    tokens = sum(lengths)
    offsets = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)
    positions = torch.cat([torch.arange(length, device=device) for length in lengths])[None]
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        cu_seqlens_q_padded=offsets,
        cu_seqlens_kv_padded=offsets,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )
    token_ids = torch.zeros((1, tokens), dtype=torch.int64, device=device)
    return {
        "input_ids": token_ids,
        "position_ids": positions,
        "attention_mask": None,
        "labels": token_ids,
        "packed_seq_params": packed,
    }


def _step(forward, inputs: dict, train: bool, fake_mode, micro_batch_count: int = 1) -> None:
    """`micro_batch_count` micro-batches of `inputs` through Megatron's schedule, the loss the
    tokens' mean; the schedule's code runs with the fake mode off, the host the default device, the
    model's call and its backward under the fake mode."""
    from megatron.core.pipeline_parallel import get_forward_backward_func

    def forward_step(data, model):
        losses = model(**next(data))
        return losses, lambda output: (output.float().mean(), {})

    with contextlib.ExitStack() as stack:
        fake_model_calls(stack, forward, fake_mode)
        stack.enter_context(unset_fake_temporarily())
        stack.enter_context(_default_device(torch.device("cpu")))
        if not train:
            stack.enter_context(torch.no_grad())
        tokens = inputs["input_ids"].shape[1]
        get_forward_backward_func()(
            forward_step_func=forward_step,
            data_iterator=iter([inputs] * micro_batch_count),
            model=[forward],
            num_microbatches=micro_batch_count,
            seq_length=tokens,
            micro_batch_size=1,
            forward_only=not train,
        )


def megatron_record(
    stack,
    forward,
    provider,
    rows,
    train: bool,
    warm: bool,
    fake_mode,
    micro_batch_count: int = 1,
) -> None:
    """Megatron's step on `micro_batch_count` micro-batches of `rows`; with `warm` one unrecorded
    micro-batch first, so once-a-process work (`RotaryEmbedding.forward`'s lru_cache) is done before
    the recorded ones. Where the model overlaps its gradient reduces, the warm step ends with the
    step's own gradient finalize (`warm_finalize_model_gradients`) before it zeroes the buffers, so
    the recorded step is a micro-batch of a non-first batch."""
    with unset_fake_temporarily():
        inputs = _packed(rows)
    if warm:
        with tracing.unrecorded():
            _step(forward, inputs, train, fake_mode)
            if train:
                warm_finalize_model_gradients([forward])
                forward.zero_grad_buffer()
    _step(forward, inputs, train, fake_mode, micro_batch_count)
