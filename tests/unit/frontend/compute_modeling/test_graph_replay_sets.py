# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A replay of an aten call or of a library op's recorded call reads a cold L2: its calls take
argument sets of one call's bytes each, enough of them to span twice the L2, as the step finds its
inputs."""

import torch

from ultrasim.frontend.compute_modeling import profiler
from ultrasim.frontend.compute_modeling.pricing import GRAPH_MODE

_CLONE = (
    '["clone.default",[["tensor","bfloat16",[16,4,37984],[37984,607744,1]]],'
    '[["memory_format","contiguous_format"]]]'
)
# the clone's one argument, strided over 1 + 15 × 37984 + 3 × 607744 + 37983 = 2,430,976 bf16
# elements: 4,861,952 bytes a set
_SET_BYTES = 4_861_952


def test_graph_replay_rotates_past_l2():
    call = profiler.UnprofiledOpCall(
        "aten.clone", _CLONE, 16, 16, 0, 0, frozenset({GRAPH_MODE}), _CLONE
    )
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size

    calls = profiler.build_op_call_graph_calls(call)

    # one set fits in the L2, so a graph of a few calls would read it warm
    assert _SET_BYTES < l2_bytes
    # the fewest calls whose sets together span past twice the L2
    assert (len(calls) - 1) * _SET_BYTES <= 2 * l2_bytes < len(calls) * _SET_BYTES


_GEMM = (
    '["transformer_engine_torch.generic_gemm",[["tensor","bfloat16",[2048,1024],[1024,1]],false,'
    '["tensor","bfloat16",[1024,2048],[2048,1]],false,null,null,["object","DType","kBFloat16"],'
    'null,["object","DType","kBFloat16"],false,null,true,["tensor","uint8",[33555456],[1]],'
    '33555456,false,true],[["comm_overlap",null],["comm_type",null],["extra_output",null],'
    '["bulk_overlap",false],["alpha",1.0],["beta",0.0]]]'
)
# the GEMM's two bf16 operands of 2048 × 1024 elements and its workspace
_GEMM_SET_BYTES = 2 * 2048 * 1024 * 2 + 33_555_456


def _build_gemm_call(mode: str) -> profiler.UnprofiledOpCall:
    return profiler.UnprofiledOpCall(
        "transformer_engine_torch.generic_gemm", _GEMM, 0, 0, 0, 0, frozenset({mode}), _GEMM
    )


def test_library_replay_holds_argument_sets_past_l2():
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    before_bytes = torch.cuda.memory_allocated()

    replay = profiler.build_op_call_replay(_build_gemm_call("kernel_only"))

    # one set fits in the L2, so a replay on one set would read it warm
    assert replay.set_bytes == _GEMM_SET_BYTES < l2_bytes
    assert torch.cuda.memory_allocated() - before_bytes > 2 * l2_bytes


def test_library_graph_replay_rotates_past_l2():
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size

    calls = profiler.build_op_call_graph_calls(_build_gemm_call(GRAPH_MODE))

    # the fewest calls whose sets together span past twice the L2, all on one replay's sets
    assert (len(calls) - 1) * _GEMM_SET_BYTES <= 2 * l2_bytes < len(calls) * _GEMM_SET_BYTES
    assert len(set(map(id, calls))) == 1
