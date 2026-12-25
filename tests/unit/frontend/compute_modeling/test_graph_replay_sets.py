# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A graph replay of an aten call reads a cold L2: the calls one graph captures take argument sets
of one call's bytes each, enough of them to span twice the L2, as the step finds its inputs."""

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
