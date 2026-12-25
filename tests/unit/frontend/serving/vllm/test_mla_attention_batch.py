# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""An MLA attention call's work: one batch form, which names whether the step is decode-only, and
its flops and bytes over the latent cache (decodes) or the expanded heads (prefill chunks)."""

import pytest

from ultrasim.frontend.serving.vllm.ops import UnifiedMlaAttention

pytestmark = pytest.mark.cpu_only

LAYER = {
    "heads": 2,
    "kv_lora_rank": 4,
    "qk_nope_head_dim": 3,
    "qk_rope_head_dim": 2,
    "v_head_dim": 3,
    "kv_dtype": "bfloat16",
}


def test_decode_only_batch_reads_latent_cache():
    batch = UnifiedMlaAttention.build_attention_batch([(1, 10), (1, 6)], [], 1, 0)
    assert batch == {
        "is_decode_only": True,
        "decode_query_tokens": 1,
        "s1c": 16,
        "kv_sum": 16,
        "requests": 2,
        "decode_kv_sum": 0,
        "decodes": 0,
    }
    # 2 · 2 heads · 16 pairs · (2 · 4 + 2) = 640 flops; (16 KV · (4 + 2) + 2 requests · 2 heads ·
    # (2 · 4 + 2)) · 2 = 272 bytes
    assert UnifiedMlaAttention.calculate_flops_and_bytes(LAYER, batch) == (640, 272)


@pytest.mark.parametrize(
    "decodes, flops, moved",
    [
        # a chunk of 4 new tokens over 2: 4 · (2 + 2) = 16 pairs over width 3 + 2 + 3 = 8:
        # 2 · 2 · 16 · 8 = 512 flops, 6 KV · 2 · 8 · 2 = 192 bytes
        ([], 512, 192),
        # and a decode over 10: 2 · 2 · 10 · 10 = 400 flops, (10 · 6 + 2 · 10) · 2 = 160 bytes
        ([(1, 10)], 512 + 400, 192 + 160),
    ],
)
def test_batch_with_prefill_chunk_is_not_decode_only(decodes, flops, moved):
    batch = UnifiedMlaAttention.build_attention_batch(decodes, [(4, 2)], 1, 0)
    assert batch["is_decode_only"] is False
    decode_kv_sum = sum(kv for _, kv in decodes)
    assert (batch["decodes"], batch["decode_kv_sum"]) == (len(decodes), decode_kv_sum)
    assert UnifiedMlaAttention.calculate_flops_and_bytes(LAYER, batch) == (flops, moved)


def test_decode_reads_fp8_latent_cache_bytes():
    batch = UnifiedMlaAttention.build_attention_batch([(1, 10), (1, 6)], [], 1, 0)
    # the latent cache at one byte an element: 16 KV · (4 + 2) = 96 bytes, and 2 requests · 2
    # heads · (2 · 4 + 2) · 2 = 80 bytes of queries and outputs
    assert UnifiedMlaAttention.calculate_flops_and_bytes({**LAYER, "kv_dtype": "uint8"}, batch) == (
        640,
        96 + 80,
    )
