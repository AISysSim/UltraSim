# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A graph-replayed call's time, read from the kernels its replays launched."""

import pytest

from tests import builders
from ultrasim.frontend.compute_modeling.profiler import graph_call_ms

pytestmark = pytest.mark.cpu_only


def test_graph_call_time_from_replays():
    replay = builders.kernel_replay([10, 10, 30, 50])
    short_replay = builders.kernel_replay([10, 10, 30])

    # The first call's kernels are not timed: the later call's 30 + 50 µs over 2 - 1 calls.
    assert graph_call_ms([replay, replay, replay], 2) == (0.08, 2)
    assert isinstance(graph_call_ms([short_replay] * 3, 2), str)
