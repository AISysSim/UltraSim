# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The kernel's network on small workloads: PFC pauses, a packet's round trip, declared latency
rows, a cross-server NIC route, a declared all-reduce row and a PCIe switch's ECN marks. A launch
that seals a failure or leaves an operation or a flow unsettled raises, so every passing launch had
`failure == 0`."""

import pytest

from tests import builders
from tests.common import assert_matches_flow, kernel_result
from ultrasim.engine.flow.engine import FlowEngine
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.lowering.program import SimProgram


def test_kernel_pfc_pauses_resume():
    timeline = kernel_result(builders.switch_pause_scenario(bandwidth="200Gbps"), mode="normal")

    assert timeline.counters["pfc_pauses"] > 0
    assert timeline.counters["pfc_resumes"] == timeline.counters["pfc_pauses"]


def test_kernel_rtt_within_wire_bounds():
    timeline = kernel_result(builders.ack_burst_program(), mode="debug")

    # A data packet crosses two 200 ns links and its ACK two more.
    assert timeline.packet_rtt_ns.size > 0
    assert timeline.packet_rtt_ns.min() >= 800


def test_kernel_latency_rows_shift_finish():
    kernel_finish_ns, flow_finish_ns = [], []
    for step_ns in (1_000, 3_000):
        program = SimProgram.compile(
            builders.collective(CollectiveKind.ALL_REDUCE, 2, 1 << 20),
            builders.mesh_config(2, ring_step_same_server_ns=[step_ns] * 3),
        )
        kernel_finish_ns.append(kernel_result(program).program_finish_ns)
        flow_finish_ns.append(FlowEngine().simulate(program).program_finish_ns)

    kernel_rise_ns = kernel_finish_ns[1] - kernel_finish_ns[0]
    assert kernel_rise_ns == pytest.approx(flow_finish_ns[1] - flow_finish_ns[0], rel=0.01)
    assert kernel_rise_ns >= 2_000


def test_kernel_cross_server_matches_flow():
    program = SimProgram.compile(
        builders.collective(CollectiveKind.ALL_GATHER, 8, 1 << 20, group=(1, 5)),
        builders.machine_config(builders.nic_machine()),
    )

    assert_matches_flow(program, 0.10)


def test_kernel_all_reduce_takes_row(tmp_path):
    program = builders.serve_grid_all_reduce(tmp_path, 2, 1 << 20, 30_000.0)

    assert kernel_result(program).program_finish_ns == pytest.approx(30_000, rel=0.02)


def test_kernel_pcie_switch_marks_nothing():
    marked = {}
    for switch_type in ("leaf_switch", "pcie_switch"):
        machine = builders.clos_machine()
        for node in machine["topology"]["nodes"]:
            if node["type"] != "gpu":
                node["type"] = switch_type
        program = SimProgram.compile(
            builders.collective(CollectiveKind.ALL_GATHER, 4, 1 << 24, group=(0, 2)),
            builders.machine_config(machine),
        )
        marked[switch_type] = kernel_result(program, mode="normal").counters["ce_marked"]

    # The 200 Gb/s access links fill the 100 Gb/s corridor's queue on either switch type.
    assert marked["leaf_switch"] > 0
    assert marked["pcie_switch"] == 0
