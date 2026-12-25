# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What a simulation reports of rank 0."""

import pytest

from tests import builders, fakes
from ultrasim.engine.lowering import CollectiveKind, OpGraphBuilder
from ultrasim.engine.simulation.report import SimReport

pytestmark = pytest.mark.cpu_only


def test_sim_report_sums_rank_zero():
    builder = OpGraphBuilder(2)
    call = builder.add_collective(CollectiveKind.ALL_REDUCE, 4_096, (0, 1))
    for rank in range(2):
        builder.add_compute(rank, "0_first", builders.gpu_lane(0), 5_000)
        builder.add_compute(rank, "1_second", builders.gpu_lane(1), 7_000, after=[0])
        builder.add_compute(rank, "2_host", builders.HOST, 900)
        builder.add_launch(rank, "3_all_reduce", builders.gpu_lane(2), call, after=[1])
    timeline = fakes.FakeTimeline(1_000, collective_times={(0, 3): (100, 400), (1, 3): (100, 500)})

    report = SimReport.from_timeline(builder.build(), timeline)

    # the host's 900 ns is no GPU compute
    assert report.compute_ns == 12_000
    assert report.collectives == (
        {
            "position": 3,
            "name": "all_reduce",
            "bytes": 4_096,
            "start_ns": 100,
            "finish_ns": 400,
            "duration_ns": 300,
        },
    )
