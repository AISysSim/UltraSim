# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The ns-3 scenario document: the operations that wait for a send's last packet to leave."""

import json

import pytest

from tests.builders import mesh_config
from ultrasim import _pybind_bindings
from ultrasim.engine.lowering.op_graph import HardwareKind, HardwareResource, OpGraphBuilder
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only

STREAM = HardwareResource(HardwareKind.GPU, 0)
RECEIVE_LANE = HardwareResource(HardwareKind.GPU, 1)


def _scenario(program) -> dict:
    """The document of `program`. The switch and marking settings are written as given and
    decide nothing of the operations and the flows."""
    document = _pybind_bindings.export_ns3(
        world_size=program.world_size,
        node_count=program.node_count,
        payload_mtu_bytes=program.payload_mtu_bytes,
        data_header_bytes=program.data_header_bytes,
        ack_wire_bytes=program.ack_wire_bytes,
        interframe_gap_ns=0,
        ack_high_priority=True,
        pfc_enabled=False,
        switch_buffer_bytes=0,
        switch_reserve_bytes=0,
        switch_resume_offset_bytes=0,
        pfc_threshold_shift=0,
        ecn_kmin_bytes=0,
        ecn_kmax_bytes=0,
        ecn_pmax_text=b"0.2",
        steps_ride_one_peer_connection=program.steps_ride_one_peer_connection,
        gpus_per_server=1,
        does_node_mark_ecn=program.does_node_mark_ecn,
        does_node_send_pfc=program.does_node_send_pfc,
        op_rank=program.op_ranks,
        op_duration_ns=program.op_duration_ns,
        successors=(program.successors.offsets, program.successors.indices),
        wait_targets=(program.wait_targets.offsets, program.wait_targets.indices),
        waiters=(program.waiters.offsets, program.waiters.indices),
        predecessor_counts=program.predecessor_counts,
        flow_columns=program.flows.columns,
        link_columns=program.directed_links.columns[[0, 1, 2, 3, 5]],
        node_device_kinds=program.node_device_kinds,
        nexthops=(program.nexthops.offsets, program.nexthops.indices),
        routes=(program.routes.offsets, program.routes.indices),
    )
    return json.loads(document)


def test_export_lists_send_waiters():
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 4096)
    builder.add_send(0, "send", STREAM, message)
    builder.add_compute(0, "next", STREAM, 100)
    builder.add_receive(1, "receive", RECEIVE_LANE, message)
    program = SimProgram.compile(builder.build(), mesh_config(2))

    scenario = _scenario(program)

    (flow,) = scenario["flows"]
    send = flow["release_operation"]
    (sent_wait,) = scenario["sent_waits"]
    assert sent_wait["sent_flow"] == flow["flow_id"]
    # The wait the lowering makes for the send's lane is what waits for the last packet, and
    # the next operation of the lane follows that wait.
    (waiting,) = sent_wait["waiting_operations"]
    assert waiting != send
    operations = {operation["operation_id"]: operation for operation in scenario["operations"]}
    assert operations[waiting]["rank"] == 0
    next_operations = [
        index for index, operation in operations.items() if operation["duration_ns"] == 100
    ]
    assert operations[waiting]["successors"] == next_operations


def test_export_without_send_lists_none():
    builder = OpGraphBuilder(2)
    for rank in range(2):
        builder.add_compute(rank, "kernel", STREAM, 100)
    program = SimProgram.compile(builder.build(), mesh_config(2))

    assert _scenario(program)["sent_waits"] == []
