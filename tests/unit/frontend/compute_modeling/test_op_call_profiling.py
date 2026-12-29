# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What a calibration profiles: the calls a simulation reads that its table lacks, the key template
each profiled row is written under, and the rows merged into the table it reads."""

import json

import pytest

from ultrasim.frontend.compute_modeling.pricing import (
    ProfiledOpCall,
    ProfilingTable,
    write_profiled_op_calls,
)
from ultrasim.frontend.compute_modeling.profiler import (
    UnprofiledOpCall,
    UnprofiledOpCallRecorder,
    build_key_templates,
    build_mla_replay_batch,
    is_l2_flushed,
    merge_profiled_rows,
    select_op_calls_to_profile,
)

pytestmark = pytest.mark.cpu_only


def _build_mm_key(rows: int, width: int) -> str:
    return (
        f'["mm.default",[["tensor","bfloat16",[{rows},{width}],[{width},1]],'
        f'["tensor","bfloat16",[{width},512],[1,{width}]]],[]]'
    )


def _build_read(
    key: str, tokens: int, request_count: int, directory: str = "aten.mm"
) -> tuple[str, str, int, int]:
    """A call priced at a step, as `build_key_templates` reads it."""
    return directory, key, tokens, request_count


def _build_call(key: str, tokens: int, request_count: int) -> UnprofiledOpCall:
    return UnprofiledOpCall(
        "aten.mm", key, tokens, request_count, 0, 0, frozenset({"kernel_only"}), key
    )


def test_key_templates_fit_token_line():
    # two projections of one shape at three mixed steps (one request): each its own line in T
    reads = [
        _build_read(_build_mm_key(tokens, width), tokens, 1)
        for tokens in (64, 128, 256)
        for width in (2048, 8192)
    ]
    templates = build_key_templates(reads)
    assert {templates[read] for read in reads} == {
        '["mm.default",[["tensor","bfloat16",["$T",2048],[2048,1]],'
        '["tensor","bfloat16",[2048,512],[1,2048]]],[]]',
        '["mm.default",[["tensor","bfloat16",["$T",8192],[8192,1]],'
        '["tensor","bfloat16",[8192,512],[1,8192]]],[]]',
    }


def test_key_templates_fit_request_line():
    # a sampler call over the requests, at two decode steps (T = R) and two mixed steps (R = 1)
    steps = ((8, 8), (16, 16), (512, 1), (1024, 1))
    reads = [
        _build_read(_build_mm_key(request_count, 4096), tokens, request_count)
        for tokens, request_count in steps
    ]
    templates = build_key_templates(reads)
    assert {templates[read] for read in reads} == {
        '["mm.default",[["tensor","bfloat16",["$R",4096],[4096,1]],'
        '["tensor","bfloat16",[4096,512],[1,4096]]],[]]'
    }


def test_key_templates_keep_unfitted_keys():
    lone = _build_read(_build_mm_key(64, 2048), 64, 1)
    # rows not affine in the tokens: 64 at T 64, 100 at T 128, 400 at T 256
    curved = [
        _build_read(_build_mm_key(rows, 1024), tokens, 1)
        for rows, tokens in ((64, 64), (100, 128), (400, 256))
    ]
    attention = [
        _build_read(
            '["unified_attention_with_output.default",[],[],["layer",[["heads",2]]],'
            f'["attention_batch",[["max_splits",0],["sequences",[[1,{kv}]]]]]]',
            1,
            1,
            "vllm.unified_attention_with_output",
        )
        for kv in (100, 200, 300)
    ]
    templates = build_key_templates([lone, *curved, *attention])
    assert all(templates[read] == read[1] for read in [lone, *curved, *attention])


def test_merge_profiled_rows_joins_modes(tmp_path):
    # a library op's rows: a table read recounts an aten row's flops and bytes through torch
    gemm = "transformer_engine_torch.generic_gemm"
    template = _build_mm_key(1, 2048).replace("[1,2048],[2048,1]", '["$T",2048],[2048,1]')
    write_profiled_op_calls(
        tmp_path / gemm / "points.csv",
        [ProfiledOpCall(template, 64, 1, 10, 20, {"kernel_only": (0.5, 1)})],
    )
    graph_row = {
        "key": template,
        "tokens": 64,
        "request_count": 1,
        "flops": 10,
        "moved_bytes": 20,
        "graph_replay_ms": 0.4,
        "graph_replay_kernel_count": 1,
    }
    new_row = {**graph_row, "tokens": 128, "graph_replay_ms": 0.7, "graph_replay_kernel_count": 2}
    merge_profiled_rows([(gemm, graph_row), (gemm, new_row)], tmp_path)
    table = ProfilingTable.from_run_directories([tmp_path])
    key_at_64 = _build_mm_key(64, 2048)
    assert table.find_price(gemm, key_at_64, 64, 1, "kernel_only") == (0.5, 1, "measured")
    assert table.find_price(gemm, key_at_64, 64, 1, "graph_replay") == (0.4, 1, "measured")
    assert table.find_price(gemm, _build_mm_key(128, 2048), 128, 1, "graph_replay") == (
        0.7,
        2,
        "measured",
    )


def test_recorder_keeps_missing_calls():
    held = _build_mm_key(64, 2048)
    table = ProfilingTable(
        {"aten.mm": [ProfiledOpCall(held, 64, 1, 10, 20, {"kernel_only": (0.5, 1)})]}
    )
    recorder = UnprofiledOpCallRecorder(table)
    assert recorder.price("aten.mm", held, 64, 1, 10, 20, "kernel_only") == (0.5, 1, "measured")
    missing = _build_mm_key(128, 2048)
    for mode in ("kernel_only", "graph_replay"):
        recorder.price("aten.mm", missing, 128, 1, 10.4, 20.6, mode)
    recorder.price("aten.mm", held, 64, 1, 10, 20, "graph_replay")
    template = _build_mm_key(1, 2048).replace("[1,2048],[2048,1]", '["$T",2048],[2048,1]')
    assert set(recorder.list_unprofiled_op_calls()) == {
        UnprofiledOpCall("aten.mm", held, 64, 1, 10, 20, frozenset({"graph_replay"}), template),
        UnprofiledOpCall(
            "aten.mm", missing, 128, 1, 10, 21, frozenset({"kernel_only", "graph_replay"}), template
        ),
    }


def test_recorder_fits_templates_over_held_calls():
    # two projections at three steps; the table holds the narrow one at T 64 alone, so the calls it
    # lacks are one at T 64 and two at each later step: each still reads its line in T
    table = ProfilingTable(
        {
            "aten.mm": [
                ProfiledOpCall(_build_mm_key(64, 2048), 64, 1, 0, 0, {"kernel_only": (0.5, 1)})
            ]
        }
    )
    recorder = UnprofiledOpCallRecorder(table)
    for tokens in (64, 128, 256):
        for width in (2048, 8192):
            recorder.price("aten.mm", _build_mm_key(tokens, width), tokens, 1, 0, 0, "kernel_only")

    missing = recorder.list_unprofiled_op_calls()

    assert len(missing) == 5
    assert {call.key_template for call in missing} == {
        _build_mm_key(1, width).replace(f"[1,{width}],[{width},1]", f'["$T",{width}],[{width},1]')
        for width in (2048, 8192)
    }


def _build_attention_key(heads: int, kv: int) -> str:
    return (
        f'["unified_attention_with_output.default",[],[],["layer",[["heads",{heads}]]],'
        f'["attention_batch",[["max_splits",0],["sequences",[[1,{kv}]]]]]]'
    )


def test_profile_selection_samples_attention():
    attention = "vllm.unified_attention_with_output"
    # 298 points of the 2-head layer in graph replay: two more of its batches are profiled
    held = [
        ProfiledOpCall(_build_attention_key(2, kv), 1, 1, 0, 0, {"graph_replay": (0.1, 1)})
        for kv in range(1000, 1298)
    ]
    table = ProfilingTable({attention: held})

    def read(heads, kv, mode):
        key = _build_attention_key(heads, kv)
        return UnprofiledOpCall(attention, key, 1, 1, 0, 0, frozenset({mode}), key)

    two_heads = [read(2, kv, "graph_replay") for kv in range(2000, 2010)]
    four_heads = [read(4, kv, "kernel_only") for kv in range(5)]
    token_level = _build_call(_build_mm_key(64, 2048), 64, 1)
    profiled = select_op_calls_to_profile([*two_heads, *four_heads, token_level], table)
    assert token_level in profiled
    assert sum(call in two_heads for call in profiled) == 2
    assert all(call in profiled for call in four_heads)
    assert len(profiled) == 8


def test_key_templates_pair_by_weights():
    # a projection over the tokens and the sampler head over the requests, one weight width apart,
    # at three decode steps (T = R; at T = 1 both hold one row) and two mixed steps (R = 1, the
    # head ranks first by size)
    def key(rows: int, outputs: int) -> str:
        return (
            f'["mm.default",[["tensor","bfloat16",[{rows},2048],[2048,1]],'
            f'["tensor","bfloat16",[2048,{outputs}],[1,2048]]],[]]'
        )

    steps = ((1, 1), (8, 8), (16, 16), (512, 1), (1024, 1))
    reads = [
        _build_read(key(rows, outputs), tokens, request_count)
        for tokens, request_count in steps
        for rows, outputs in ((tokens, 2048), (request_count, 4096))
    ]
    templates = build_key_templates(reads)
    assert {templates[read] for read in reads} == {
        '["mm.default",[["tensor","bfloat16",["$T",2048],[2048,1]],'
        '["tensor","bfloat16",[2048,2048],[1,2048]]],[]]',
        '["mm.default",[["tensor","bfloat16",["$R",2048],[2048,1]],'
        '["tensor","bfloat16",[2048,4096],[1,2048]]],[]]',
    }


@pytest.mark.parametrize(
    "op_directory, is_flushed",
    [
        # replays of one argument set: a paged KV cache, a TE permutation launch's buffers
        ("vllm.unified_attention_with_output", True),
        ("transformer_engine.common.triton.permutation._permute_kernel", True),
        # replays that rotate their argument sets past twice the L2
        ("transformer_engine_torch.generic_gemm", False),
        ("transformer_engine_torch.multi_tensor_adam", False),
        ("flash_attn._flash_attn_varlen_backward", False),
        ("aten.mm", False),
        ("inductor_fused_kernel", False),
    ],
)
def test_one_set_replays_read_cold_l2(op_directory, is_flushed):
    assert is_l2_flushed(op_directory) == is_flushed


_MLA_LAYER = [
    ["heads", 16],
    ["kv_dtype", "bfloat16"],
    ["kv_lora_rank", 512],
    ["qk_nope_head_dim", 128],
    ["qk_rope_head_dim", 64],
    ["v_head_dim", 128],
]


def _build_mla_call(batch: dict, tokens: int) -> UnprofiledOpCall:
    """An MLA call of `tokens` new tokens over `batch`'s sums, its key as the serving step writes
    it: every field present, its form named by `is_decode_only`."""
    key = json.dumps(
        [
            "unified_mla_attention_with_output.default",
            [],
            [],
            ["layer", _MLA_LAYER],
            ["attention_batch", sorted(batch.items())],
        ]
    )
    directory = "vllm.unified_mla_attention_with_output"
    return UnprofiledOpCall(directory, key, tokens, 4, 0, 0, frozenset({"graph_replay"}), key)


def test_mla_replay_reads_decode_only_batch():
    # four decodes of two query tokens over 4001 KV tokens in all; a decode-only batch's decode
    # fields are 0
    batch = {
        "is_decode_only": True,
        "decode_query_tokens": 2,
        "s1c": 8000,
        "kv_sum": 4001,
        "requests": 4,
        "decode_kv_sum": 0,
        "decodes": 0,
    }

    query_lens, kv_lens = build_mla_replay_batch(_build_mla_call(batch, 8))

    assert (query_lens, kv_lens) == ([2, 2, 2, 2], [1001, 1000, 1000, 1000])


def test_mla_replay_reads_mixed_batch():
    # one chunk of 512 tokens after 512 context tokens, beside two decodes of one query token over
    # 2001 KV tokens in all: 514 new tokens
    batch = {
        "is_decode_only": False,
        "decode_query_tokens": 1,
        "s1c": 393216,
        "kv_sum": 1024,
        "requests": 1,
        "decode_kv_sum": 2001,
        "decodes": 2,
    }

    query_lens, kv_lens = build_mla_replay_batch(_build_mla_call(batch, 514))

    assert (query_lens, kv_lens) == ([512, 1, 1], [1024, 1001, 1000])


def test_key_templates_follow_crossing_lines():
    # two fused kernels whose bytes cross at T 1024 (8196 T and 8192 T + 4096): past it they rank
    # the other way by size, and each still reads its own line
    def key(moved_bytes: int) -> str:
        return f'["inductor_fused_kernel",["boundary_bytes",{moved_bytes}]]'

    reads = [
        _build_read(key(moved_bytes), tokens, 1, "inductor_fused_kernel")
        for tokens in (1, 2, 512, 2048)
        for moved_bytes in (8196 * tokens, 8192 * tokens + 4096)
    ]
    templates = build_key_templates(reads)
    assert {templates[read] for read in reads} == {
        '["inductor_fused_kernel",["boundary_bytes","$(8196 * T)"]]',
        '["inductor_fused_kernel",["boundary_bytes","$(8192 * T + 4096)"]]',
    }
