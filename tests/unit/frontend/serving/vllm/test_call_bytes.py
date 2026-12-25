# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The bytes of a vLLM call whose recorded tensors are not what its kernel moves: a KV-cache update
writes a cache no argument holds, counted from its key, and the random rejection sampler reads one
probability of each draft token, never its vocabulary row."""

from typing import NamedTuple

import numpy as np
import pytest

from ultrasim.frontend.compute_modeling.op_registry import get_op_class

pytestmark = pytest.mark.cpu_only

REJECTION_RANDOM = "vllm.v1.sample.rejection_sampler.rejection_random_sample_kernel"


class RecordedTensor(NamedTuple):
    """A recorded tensor as a call's bytes read it (`tracing.TensorMetadata`'s shape and dtype),
    its dtype numpy's: a cpu-only test imports no torch."""

    shape: tuple
    dtype: np.dtype


def tensor(*shape, dtype: str) -> RecordedTensor:
    return RecordedTensor(shape, np.dtype(dtype))


def build_tensor_key(*shape, dtype: str) -> list:
    """A tensor as a parsed table key holds it: its dtype, shape and contiguous strides."""
    strides = []
    elements = 1
    for size in reversed(shape):
        strides.insert(0, elements)
        elements *= size
    return ["tensor", dtype, list(shape), strides]


def test_kv_update_counts_keys_and_values():
    key = [
        "unified_kv_cache_update.default",
        [],
        [
            ["key", build_tensor_key(4, 2, 8, dtype="float16")],
            ["value", build_tensor_key(4, 2, 8, dtype="float16")],
        ],
        ["layer", [["kv_dtype", "float16"]]],
    ]
    op = get_op_class("vllm::unified_kv_cache_update")
    # keys and values 2 · 4 · 2 · 8 · 2 = 256 bytes, read and written, and an int64 slot a token
    assert op.calculate_counts_at_key(key) == (0, 2 * 256 + 4 * 8)


def test_kv_update_writes_fp8_cache_bytes():
    key = [
        "unified_kv_cache_update.default",
        [],
        [
            ["key", build_tensor_key(4, 2, 8, dtype="bfloat16")],
            ["value", build_tensor_key(4, 2, 8, dtype="bfloat16")],
        ],
        ["layer", [["kv_dtype", "float8_e4m3fn"]]],
    ]
    op = get_op_class("vllm::unified_kv_cache_update")
    # keys and values 2 · 4 · 2 · 8 = 128 elements: read at bf16, 256 bytes, written into the fp8
    # cache, 128 bytes, and an int64 slot a token, 32 bytes
    assert op.calculate_counts_at_key(key) == (0, 256 + 128 + 32)


def test_mla_kv_update_writes_fp8_cache_bytes():
    key = [
        "unified_mla_kv_cache_update.default",
        [],
        [
            ["kv_c_normed", build_tensor_key(4, 512, dtype="bfloat16")],
            ["k_pe", build_tensor_key(4, 1, 64, dtype="bfloat16")],
            ["kv_cache_dtype", "fp8"],
            ["k_scale", build_tensor_key(dtype="float32")],
        ],
        ["layer", [["kv_dtype", "uint8"]]],
    ]
    op = get_op_class("vllm::unified_mla_kv_cache_update")
    # latent and rotary key 4 · (512 + 64) = 2304 elements: read at bf16, 4608 bytes, written into
    # the fp8 cache, 2304 bytes, and an int64 slot a token, 32 bytes
    assert op.calculate_counts_at_key(key) == (0, 4608 + 2304 + 32)


def test_mla_kv_update_counts_latent_and_rope():
    key = [
        "unified_mla_kv_cache_update.default",
        [],
        [
            ["kv_c_normed", build_tensor_key(4, 512, dtype="float16")],
            ["k_pe", build_tensor_key(4, 1, 64, dtype="float16")],
            ["kv_cache_dtype", "auto"],
            ["k_scale", build_tensor_key(dtype="float32")],
        ],
        ["layer", [["kv_dtype", "float16"]]],
    ]
    op = get_op_class("vllm::unified_mla_kv_cache_update")
    # latent 4 · 512 · 2 = 4096 and rotary key 4 · 64 · 2 = 512 bytes, read and written, and an
    # int64 slot a token
    assert op.calculate_counts_at_key(key) == (0, 2 * (4096 + 512) + 4 * 8)


@pytest.mark.parametrize("draft_probs, draft_prob_bytes", [(None, 0), ((6, 1000), 4)])
def test_random_rejection_reads_one_probability_a_draft_token(draft_probs, draft_prob_bytes):
    op = get_op_class(REJECTION_RANDOM)
    moved = op.calculate_moved_bytes(
        output_token_ids_ptr=tensor(2, 4, dtype="int32"),
        cu_num_draft_tokens_ptr=tensor(2, dtype="int32"),
        draft_token_ids_ptr=tensor(6, dtype="int32"),
        draft_probs_ptr=None if draft_probs is None else tensor(*draft_probs, dtype="float32"),
        target_probs_ptr=tensor(6, 1000, dtype="float32"),
        bonus_token_ids_ptr=tensor(2, 1, dtype="int32"),
        recovered_token_ids_ptr=tensor(6, dtype="int32"),
        uniform_probs_ptr=tensor(6, dtype="float64"),
        is_greedy_ptr=tensor(2, dtype="bool"),
        max_spec_len=3,
        vocab_size=1000,
        NO_DRAFT_PROBS=draft_probs is None,
        grid=(2,),
    )
    # a draft token: its id 4, target probability 4, uniform draw 8, recovered id 4 and output
    # id 4 bytes, and its draft probability 4 when the drafter gives them; a request: its draft
    # offset 4, greedy flag 1, bonus id 4 and bonus write 4
    assert moved == 6 * (24 + draft_prob_bytes) + 2 * 13


def test_attention_reads_fp8_cache_bytes():
    op = get_op_class("vllm::unified_attention_with_output")
    layer = {"heads": 2, "kv_heads": 1, "head_dim": 4, "window": 0, "sinks": 0}
    batch = op.build_attention_batch([(1, 10)], [], 1, 0)
    # 10 KV tokens of 1 KV head · 4 · (key, value) at one byte an element: 80 bytes; the query and
    # output, 2 heads · 4 · 2 at bf16: 32 bytes
    _, moved = op.calculate_flops_and_bytes({**layer, "kv_dtype": "float8_e4m3fn"}, batch)
    assert moved == 80 + 32
    _, moved = op.calculate_flops_and_bytes({**layer, "kv_dtype": "bfloat16"}, batch)
    assert moved == 160 + 32
