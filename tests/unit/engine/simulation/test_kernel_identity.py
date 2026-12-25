# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One program settles to the same times whatever the launch answers with and however many blocks
its grid holds."""

from tests import builders
from tests.common import digest, kernel_result, settled_timeline_fields
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.engine.simulation.launch import run_kernel


def test_kernel_launches_give_equal_times():
    program = SimProgram.compile(
        builders.concurrent_sends([(0, 2), (1, 3)], 1 << 20, 1_000, 4),
        builders.clos_dcqcn_config(),
    )
    # Only a `debug` launch answers with each packet's round trip.
    time_fields = [name for name in settled_timeline_fields if name != "packet_rtt_ns"]

    debug, normal = (kernel_result(program, mode=mode) for mode in ("debug", "normal"))

    assert digest(debug, time_fields) == digest(normal, time_fields)


def test_kernel_digest_equals_across_grids():
    program = SimProgram.compile(
        builders.collective(CollectiveKind.ALL_REDUCE, 4, 1 << 20), builders.mesh_config(4)
    )
    sections = ("result.operations.finish_ns", "result.flows.fct_ns")

    results = [
        run_kernel(program, sections=sections, mode="normal", grid_blocks=grid_blocks)
        for grid_blocks in (None, 2)
    ]

    assert [result["failure"] for result in results] == [0, 0]
    assert digest(results[0], sections) == digest(results[1], sections)
