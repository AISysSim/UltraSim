# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The shape a batch gives vLLM's step: tokens padded to a captured CUDA-graph size, the decodes'
KV length binned, and the captured sizes under speculation."""

import pytest

from tests import fakes
from ultrasim.frontend.serving.loop import BatchEntry
from ultrasim.frontend.serving.vllm.step import StepShape, capture_sizes, step_shape

pytestmark = pytest.mark.cpu_only

CAPTURE_SIZES = [1, 2, 4, 8, 16, 24, 32]


def decodes(count: int, *, tokens: int = 1) -> tuple[BatchEntry, ...]:
    return tuple(
        BatchEntry(index, "decode", tokens, kv_tokens=1700 + index) for index in range(count)
    )


def test_step_shape_pads_and_bins():
    assert step_shape(decodes(9), CAPTURE_SIZES, 64) == StepShape(16, 9, 1728)

    mixed = (*decodes(2), BatchEntry(9, "prefill", 30, samples=0, kv_tokens=100))
    assert step_shape(mixed, CAPTURE_SIZES, 64) == StepShape(32, 2, 1728, ((30, 100),))

    long_prefill = step_shape((BatchEntry(0, "prefill", 600),), CAPTURE_SIZES, 64)
    assert (long_prefill.tokens, long_prefill.eager(CAPTURE_SIZES)) == (600, True)

    sizes = capture_sizes(fakes.FakeVllmConfig(CAPTURE_SIZES, speculative_tokens=3))
    assert sizes == [4, 8, 16, 24, 32]
    drafting = (
        BatchEntry(0, "decode", 4, kv_tokens=1700),
        BatchEntry(1, "decode", 4, kv_tokens=1701),
        BatchEntry(2, "decode", 2, kv_tokens=1702),
    )
    assert step_shape(drafting, sizes, 64) == StepShape(16, 3, 1728, (), 4)
