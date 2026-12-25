# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The shared checks hold: the digest tells two timelines and two long arrays apart."""

import numpy as np
import pytest

from tests import builders, common
from ultrasim.engine.flow.engine import FlowEngine
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only


def test_digest_separates_timelines_and_long_runs():
    """Equal timelines give one digest and other ones another; a run differing in one element of
    2,000, which `repr` elides, gives another."""
    config = builders.mesh_config(2)
    timelines = [
        FlowEngine().simulate(SimProgram.compile(builders.compute_chain(durations_ns), config))
        for durations_ns in ([5_000, 7_000], [5_000, 7_000], [5_000, 8_000])
    ]
    run = np.zeros(2_000, dtype=np.int64)
    changed = run.copy()
    changed[1_000] = 1

    digests = [common.digest(timeline, common.settled_timeline_fields) for timeline in timelines]
    run_digests = [common.digest({"sections": {"fct_ns": r}}, ["fct_ns"]) for r in (run, changed)]

    assert digests[0] == digests[1] != digests[2]
    assert run_digests[0] != run_digests[1]
