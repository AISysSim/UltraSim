# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Accepted draft tokens spread over a request's verify steps."""

import pytest

from ultrasim.frontend.serving.vllm.scheduler import accepted_now

pytestmark = pytest.mark.cpu_only


def accepted_per_step(drafts: int, tokens: int, accepted: int) -> list[int]:
    """Each verify step's accepted drafts, until the request's tokens are all out."""
    tokens_left, accepted_left, steps = tokens, accepted, []
    while tokens_left > 0:
        count = accepted_now(drafts, tokens_left, accepted_left)
        steps.append(count)
        tokens_left -= 1 + count
        accepted_left -= count
    return steps


def test_speculation_spreads_accepted_tokens():
    spread = accepted_per_step(3, 21, 12)

    assert max(spread) <= 3
    assert sum(spread) == 12
    assert set(accepted_per_step(3, 21, 0)) == {0}
