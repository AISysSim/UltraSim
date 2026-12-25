# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The fluid flow engine's times on small programs, against values worked out by hand."""

import pytest

from tests import builders
from ultrasim.engine.flow.engine import FlowEngine
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only


def test_flow_send_finishes_at_line_rate():
    config = builders.mesh_config(2, payload_mtu_bytes=1000, data_header_bytes=52)
    program = SimProgram.compile(builders.send_pair(2_500, 1_000), config)

    timeline = FlowEngine().simulate(program)

    # Three frames carry 2,500 B: (2,500 + 3 * 52) B * 8 / 100 Gb/s = 212.48 ns, plus 1,000 ns.
    assert timeline.flow_fct_ns[0] == 1212


def test_flow_corridor_splits_equally():
    # Ranks 0 and 1 sit under one leaf, ranks 2 and 3 under the other; both flows cross the
    # 100 Gb/s corridor, so each takes 50 Gb/s of it.
    program = SimProgram.compile(
        builders.concurrent_sends(((0, 2), (1, 3)), 4 << 20, 1_000, 4),
        builders.clos_dcqcn_config(payload_mtu_bytes=1000, data_header_bytes=52),
    )

    timeline = FlowEngine().simulate(program)

    # 4 MiB = 4,194 frames of 1,000 B and one of 304 B: 4,195 frames, each with a 52 B header.
    wire_bytes = 4 * 1024 * 1024 + 4_195 * 52
    seconds_ns = wire_bytes * 8 / 50e9 * 1e9
    wire_delays_ns = 4 * 1_000  # access, corridor, corridor, access
    # The last frame (304 + 52 B) is serialized again at each hop after the first: two 100 Gb/s
    # hops, then one 200 Gb/s hop.
    last_frame_ns = 356 * 8 / 100 * 2 + 356 * 8 / 200
    expected_ns = seconds_ns + wire_delays_ns + last_frame_ns
    assert timeline.flow_fct_ns[0] == pytest.approx(timeline.flow_fct_ns[1], abs=2)
    assert timeline.flow_fct_ns[0] == pytest.approx(expected_ns, rel=1e-3)


def test_flow_compute_chain_sums():
    program = SimProgram.compile(builders.compute_chain([5_000, 7_000]), builders.mesh_config(2))

    timeline = FlowEngine().simulate(program)

    for rank in (0, 1):
        assert timeline.compute_times[rank, 0] == (0, 5_000)
        assert timeline.compute_times[rank, 1] == (5_000, 12_000)
    assert timeline.program_finish_ns == 12_000
