# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""An `OpGraph` as the builder writes it and the lowering reads it: the decoder's refusals, the
lane rules (timed by the flow engine), and a round trip of every field of the schema."""

import numpy as np
import pytest

from tests.builders import mesh_config
from ultrasim.engine.flow.engine import FlowEngine
from ultrasim.engine.lowering.op_graph import (
    CollectiveKind,
    HardwareKind,
    HardwareResource,
    OpGraphBuilder,
    OpGraphBytes,
    read_op_graph,
)
from ultrasim.engine.lowering.op_graph_schema import op_graph_pb2 as schema
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.engine.lowering.program_types import OperationKind

pytestmark = pytest.mark.cpu_only

STREAM = HardwareResource(HardwareKind.GPU, 0)
SECOND_GPU_LANE = HardwareResource(HardwareKind.GPU, 1)
THIRD_GPU_LANE = HardwareResource(HardwareKind.GPU, 2)
HOST = HardwareResource(HardwareKind.CPU, 0)
SECOND_HOST_LANE = HardwareResource(HardwareKind.CPU, 1)
MIB = 1 << 20


def _timed(op_graph: OpGraphBytes):
    """The program of `op_graph` on a mesh of its ranks, and its flow engine timeline."""
    program = SimProgram.compile(op_graph, mesh_config(op_graph.rank_count))
    return program, FlowEngine().simulate(program)


def _framed(rank_count: int, records: list[bytes]) -> OpGraphBytes:
    """A stream of `rank_count` ranks from raw `Record` bytes, written without the builder."""
    parts = [schema.Record(header=schema.Header(rank_count=rank_count)).SerializeToString()]
    parts += records
    stream = b"".join(bytes([len(part)]) + part for part in parts)
    return OpGraphBytes(np.frombuffer(stream, dtype=np.uint8), rank_count)


def _operation_record(operation: schema.Operation, extra: bytes = b"") -> bytes:
    """A `Record` holding `operation`'s bytes and `extra` after them, as field 5 (`operation`)."""
    body = operation.SerializeToString() + extra
    return b"\x2a" + bytes([len(body)]) + body


def _rank_zero_holds(operation: schema.Operation, extra: bytes = b"") -> OpGraphBytes:
    """Two ranks: rank 0 holds `operation` and nothing else; rank 1 holds nothing."""
    marker = [schema.Record(rank_marker=rank).SerializeToString() for rank in range(2)]
    return _framed(2, [marker[0], _operation_record(operation, extra), marker[1]])


def _compute_operation(**fields) -> schema.Operation:
    return schema.Operation(compute=schema.Compute(duration_ns=10), **fields)


_GPU_RESOURCE = schema.HardwareResource(kind=schema.HARDWARE_KIND_GPU)


def _call_launched(launch_counts: tuple[int, ...], kind=CollectiveKind.ALL_REDUCE, **call):
    """One 1 MiB call over every rank, rank r launching it `launch_counts[r]` times."""
    builder = OpGraphBuilder(len(launch_counts))
    index = builder.add_collective(kind, MIB, range(len(launch_counts)), **call)
    for rank, count in enumerate(launch_counts):
        for _ in range(count):
            builder.add_launch(rank, "call", SECOND_GPU_LANE, index)
    return builder.build()


def _message_ends(send_count: int, receive_count: int) -> OpGraphBytes:
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 4096)
    for _ in range(send_count):
        builder.add_send(0, "send", STREAM, message)
    for _ in range(receive_count):
        builder.add_receive(1, "receive", STREAM, message)
    return builder.build()


def _one_compute_after(after: list[int]) -> OpGraphBytes:
    builder = OpGraphBuilder(2)
    builder.add_compute(0, "first", STREAM, 10, after=after)
    return builder.build()


def _launch_of_absent_call() -> OpGraphBytes:
    builder = OpGraphBuilder(2)
    builder.add_launch(0, "launch", SECOND_GPU_LANE, 3)
    return builder.build()


def _wait_of_compute() -> OpGraphBytes:
    builder = OpGraphBuilder(2)
    compute = builder.add_compute(0, "compute", STREAM, 10)
    builder.add_wait(0, "wait", SECOND_GPU_LANE, [compute])
    return builder.build()


@pytest.mark.parametrize(
    ("op_graph", "text"),
    [
        # field 15 as a varint, which `Operation` does not name
        pytest.param(
            _rank_zero_holds(
                _compute_operation(name="compute", hardware_resource=_GPU_RESOURCE), b"\x78\x01"
            ),
            "field 15",
            id="unknown field",
        ),
        pytest.param(
            _rank_zero_holds(schema.Operation(name="compute", hardware_resource=_GPU_RESOURCE)),
            "sets no action",
            id="unset action",
        ),
        pytest.param(
            _rank_zero_holds(_compute_operation(name="compute")),
            "has no hardware_resource",
            id="unset hardware resource",
        ),
        pytest.param(
            _rank_zero_holds(
                _compute_operation(name="compute", hardware_resource=schema.HardwareResource())
            ),
            "hardware_resource kind UNSPECIFIED",
            id="UNSPECIFIED hardware resource",
        ),
        pytest.param(
            _rank_zero_holds(_compute_operation(hardware_resource=_GPU_RESOURCE)),
            "empty name",
            id="empty name",
        ),
        pytest.param(_one_compute_after([0]), "not earlier", id="position not earlier"),
        pytest.param(_launch_of_absent_call(), "collective 3 of 0", id="index out of range"),
        pytest.param(_wait_of_compute(), "neither a collective nor a send", id="wait of a compute"),
        pytest.param(_call_launched((1, 0)), "not launched by rank 1", id="unlaunched call"),
        pytest.param(_call_launched((2, 1)), "a second time", id="call launched twice"),
        pytest.param(_message_ends(1, 0), "has no receive", id="message with no receive"),
        pytest.param(_message_ends(0, 1), "has no send", id="message with no send"),
        pytest.param(_message_ends(2, 1), "a second time", id="message sent twice"),
        pytest.param(
            _call_launched((1, 1), custom_input_copy_ns=0),
            "custom_input_copy_ns",
            id="input copy without vLLM all-reduce",
        ),
        pytest.param(
            _call_launched((1, 1), CollectiveKind.BROADCAST),
            "sets no root",
            id="broadcast with absent root",
        ),
        pytest.param(_call_launched((1, 1), root=0), "sets a root", id="all-reduce with root 0"),
    ],
)
def test_decoder_rejects_malformed_graph(op_graph, text):
    with pytest.raises(ValueError, match=text):
        SimProgram.compile(op_graph, mesh_config(op_graph.rank_count))


def test_broadcast_root_zero_is_a_root():
    # an absent root is refused (above); root 0 is a root, and a different one than root 1
    root_zero = SimProgram.compile(
        _call_launched((1, 1, 1), CollectiveKind.BROADCAST, root=0), mesh_config(3)
    )
    root_one = SimProgram.compile(
        _call_launched((1, 1, 1), CollectiveKind.BROADCAST, root=1), mesh_config(3)
    )

    assert root_zero.flows
    assert [flow.source_rank for flow in root_zero.flows] != [
        flow.source_rank for flow in root_one.flows
    ]


@pytest.mark.parametrize(
    ("launch_latency_ns", "expected_ns"),
    [pytest.param(None, "direct", id="absent"), pytest.param(0, 0, id="zero")],
)
def test_send_launch_latency_absent_differs_from_zero(launch_latency_ns, expected_ns):
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 4096)
    builder.add_send(0, "send", STREAM, message, launch_latency_ns=launch_latency_ns)
    builder.add_receive(1, "receive", STREAM, message)
    config = mesh_config(2)

    program = SimProgram.compile(builder.build(), config)

    # the mesh puts both ranks on one server, whose direct latency is the first row's
    direct_ns = config.direct_latency_same_server_ns[0]
    assert direct_ns > 0
    assert program.flows[0].launch_latency_ns == (direct_ns if expected_ns == "direct" else 0)


@pytest.mark.parametrize(
    ("second_lane", "second_start_ns"),
    [
        pytest.param(STREAM, 5_000, id="one GPU lane in list order"),
        pytest.param(SECOND_GPU_LANE, 0, id="two GPU lanes overlap"),
        pytest.param(HOST, 5_000, id="one CPU lane in list order"),
        pytest.param(SECOND_HOST_LANE, 0, id="two CPU lanes overlap"),
    ],
)
def test_lane_runs_one_operation_at_a_time(second_lane, second_start_ns):
    builder = OpGraphBuilder(2)
    for rank in range(2):
        first_lane = HOST if second_lane.kind == HardwareKind.CPU else STREAM
        # both are ready at 0: the shorter, listed second, still waits for its lane
        builder.add_compute(rank, "first", first_lane, 5_000)
        builder.add_compute(rank, "second", second_lane, 1_000)

    program, timeline = _timed(builder.build())

    kind = OperationKind.HOST if second_lane.kind == HardwareKind.CPU else OperationKind.COMPUTE
    assert int(program.op_kinds[1]) == int(kind)
    if kind == OperationKind.COMPUTE:
        assert timeline.compute_times[0, 1] == (second_start_ns, second_start_ns + 1_000)
    assert timeline.program_finish_ns == max(5_000, second_start_ns + 1_000)


@pytest.mark.parametrize("has_earlier_wait", [False, True], ids=["no wait", "earlier wait"])
def test_collective_holds_its_lane_until_finished(has_earlier_wait):
    builder = OpGraphBuilder(2)
    call = builder.add_collective(CollectiveKind.ALL_REDUCE, MIB, (0, 1))
    for rank in range(2):
        launch = builder.add_launch(rank, "all_reduce", SECOND_GPU_LANE, call)
        if has_earlier_wait:
            builder.add_wait(rank, "all_reduce_wait", STREAM, [launch])
        builder.add_compute(rank, "after_on_lane", SECOND_GPU_LANE, 100)

    program, timeline = _timed(builder.build())

    later = 2 if has_earlier_wait else 1
    _, ready_ns = timeline.collective_times[0, 0]
    assert ready_ns > 0
    assert timeline.compute_times[0, later] == (ready_ns, ready_ns + 100)
    # the earlier wait is the lane's: the lowering makes a wait only when the list holds none
    rank_zero_kinds = np.asarray(program.op_kinds)[np.asarray(program.op_ranks) == 0]
    assert list(rank_zero_kinds).count(int(OperationKind.COLLECTIVE_WAIT)) == 1


def test_receive_and_wait_hold_no_lane():
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 4096)
    call = builder.add_collective(CollectiveKind.ALL_REDUCE, MIB, (0, 1))
    builder.add_send(0, "send", SECOND_GPU_LANE, message, launch_latency_ns=10_000)
    builder.add_launch(0, "all_reduce", THIRD_GPU_LANE, call)
    receive = builder.add_receive(1, "receive", STREAM, message)
    launch = builder.add_launch(1, "all_reduce", SECOND_GPU_LANE, call)
    builder.add_wait(1, "all_reduce_wait", STREAM, [launch])
    builder.add_compute(1, "after_both", STREAM, 100)

    program, timeline = _timed(builder.build())

    # neither the receive, done at 10 us or later, nor the wait holds the stream
    assert receive == 0
    assert timeline.compute_times[1, 3] == (0, 100)
    assert timeline.collective_times[1, 1][1] > 100
    assert timeline.program_finish_ns >= 10_000


def _sent_ns(timeline, receive_position: int = 0) -> int:
    """When rank 0's message to rank 1 left rank 0's NIC: its receive's finish less the mesh's one
    1 us wire, the one hop between the two ranks."""
    return timeline.compute_times[1, receive_position][1] - 1_000


def test_send_holds_lane_until_sent():
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, MIB)
    builder.add_send(0, "send", SECOND_GPU_LANE, message, launch_latency_ns=10_000)
    builder.add_compute(0, "after_send", SECOND_GPU_LANE, 100)
    builder.add_receive(1, "receive", STREAM, message)

    program, timeline = _timed(builder.build())

    # 1 MiB at 100 Gb/s takes 83,886 ns or more on the wire, after the 10 us launch latency
    sent_ns = _sent_ns(timeline)
    assert sent_ns > 10_000 + 83_886
    assert timeline.compute_times[0, 1] == (sent_ns, sent_ns + 100)
    # the lane's next operation follows a wait of the send that the lowering made
    rank_zero_kinds = np.asarray(program.op_kinds)[np.asarray(program.op_ranks) == 0]
    assert list(rank_zero_kinds).count(int(OperationKind.COLLECTIVE_WAIT)) == 1


def _send_then_dependent(is_after_wait: bool) -> OpGraphBytes:
    """Rank 0: a 1 us compute, then a 1 MiB send to rank 1 on the same lane, a wait of the send on
    a lane of its own, then `dependent`, 100 ns on the stream, after the wait or the send."""
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, MIB)
    builder.add_compute(0, "before_send", SECOND_GPU_LANE, 1_000)
    send = builder.add_send(0, "send", SECOND_GPU_LANE, message, launch_latency_ns=0)
    wait = builder.add_wait(0, "send_wait", THIRD_GPU_LANE, [send])
    builder.add_compute(0, "dependent", STREAM, 100, after=[wait if is_after_wait else send])
    builder.add_receive(1, "receive", STREAM, message)
    return builder.build()


def test_after_send_starts_at_launch():
    _, timeline = _timed(_send_then_dependent(is_after_wait=False))

    # the send launches at 1 us, when its lane frees, and its message leaves later
    assert timeline.compute_times[0, 3] == (1_000, 1_100)
    assert _sent_ns(timeline) > 1_100


def test_wait_finishes_with_its_send():
    _, timeline = _timed(_send_then_dependent(is_after_wait=True))

    sent_ns = _sent_ns(timeline)
    assert sent_ns > 1_000 + 83_886
    assert timeline.compute_times[0, 3] == (sent_ns, sent_ns + 100)


def test_after_launch_starts_at_launch():
    builder = OpGraphBuilder(2)
    call = builder.add_collective(CollectiveKind.ALL_REDUCE, MIB, (0, 1))
    for rank in range(2):
        builder.add_compute(rank, "before_launch", SECOND_GPU_LANE, 1_000)
        launch = builder.add_launch(rank, "all_reduce", SECOND_GPU_LANE, call)
        builder.add_compute(rank, "after_launch", STREAM, 100, after=[launch])
        builder.add_wait(rank, "all_reduce_wait", HardwareResource(HardwareKind.GPU, 3), [launch])

    _, timeline = _timed(builder.build())

    # the launch is at 1 us, when its lane frees; the collective, read at its wait, is ready later
    assert timeline.compute_times[0, 2] == (1_000, 1_100)
    assert timeline.collective_times[0, 1][1] > 1_100


def test_wait_finishes_with_its_collectives():
    builder = OpGraphBuilder(2)
    small = builder.add_collective(CollectiveKind.ALL_REDUCE, MIB, (0, 1))
    large = builder.add_collective(CollectiveKind.ALL_REDUCE, 8 * MIB, (0, 1))
    for rank in range(2):
        first = builder.add_launch(rank, "small", SECOND_GPU_LANE, small)
        second = builder.add_launch(rank, "large", THIRD_GPU_LANE, large)
        wait = builder.add_wait(rank, "both_wait", STREAM, [first, second])
        builder.add_compute(rank, "after_wait", STREAM, 100, after=[wait])
        # the small call's own wait, on a lane of its own, is where its finish is read
        builder.add_wait(rank, "small_wait", HardwareResource(HardwareKind.GPU, 4), [first])

    _, timeline = _timed(builder.build())

    small_ready_ns = timeline.collective_times[0, 0][1]
    large_ready_ns = timeline.collective_times[0, 1][1]
    assert small_ready_ns < large_ready_ns
    assert timeline.compute_times[0, 3] == (large_ready_ns, large_ready_ns + 100)


def test_gpu_compute_after_host_sync_waits_for_sync():
    builder = OpGraphBuilder(2)
    for rank in range(2):
        kernel = builder.add_compute(rank, "kernel", STREAM, 1_000)
        sync = builder.add_compute(rank, "host_sync", HOST, 50, after=[kernel])
        builder.add_compute(rank, "after_sync", STREAM, 10, after=[sync])

    _, timeline = _timed(builder.build())

    assert timeline.compute_times[0, 2] == (1_050, 1_060)


def test_cpu_compute_after_gpu_compute_and_wait():
    builder = OpGraphBuilder(2)
    call = builder.add_collective(CollectiveKind.ALL_REDUCE, MIB, (0, 1))
    for rank in range(2):
        kernel = builder.add_compute(rank, "kernel", STREAM, 1_000)
        launch = builder.add_launch(rank, "all_reduce", SECOND_GPU_LANE, call)
        wait = builder.add_wait(rank, "all_reduce_wait", STREAM, [launch])
        builder.add_compute(rank, "host_after", HOST, 10, after=[kernel, wait])
        builder.add_compute(rank, "marker", HOST, 0)

    _, timeline = _timed(builder.build())

    ready_ns = timeline.collective_times[0, 1][1]
    assert ready_ns > 1_000
    assert timeline.rank_finish_ns[0] == ready_ns + 10


def test_round_trip_reads_every_field():
    builder = OpGraphBuilder(3)
    vllm = builder.add_collective(
        CollectiveKind.ALL_REDUCE, MIB, (0, 1), uses_vllm_all_reduce=True, custom_input_copy_ns=0
    )
    broadcast = builder.add_collective(CollectiveKind.BROADCAST, 2 * MIB, (2, 0, 1), root=0)
    all_to_all = builder.add_collective(
        CollectiveKind.ALL_TO_ALL, 6, (0, 1), split_bytes=(1, 2, 3, 4)
    )
    gather = builder.add_collective(CollectiveKind.ALL_GATHER, 3 * MIB, (1, 2))
    scatter = builder.add_collective(CollectiveKind.REDUCE_SCATTER, 4 * MIB, (1, 2))
    message = builder.add_message(2, 0, 512)
    issue = builder.add_compute(0, "issue", HOST, 7)
    kernel = builder.add_compute(0, "kernel", STREAM, 11, after=[issue])
    launches = [
        builder.add_launch(0, f"launch_{call}", HardwareResource(HardwareKind.GPU, 5 + call), call)
        for call in (vllm, broadcast, all_to_all)
    ]
    builder.add_wait(0, "wait", STREAM, launches, after=[kernel])
    builder.add_receive(0, "receive", SECOND_GPU_LANE, message, after=[issue])
    for rank in (1, 2):
        for call in (vllm, broadcast, all_to_all, gather, scatter):
            if rank == 2 and call in (vllm, all_to_all):
                continue
            builder.add_launch(rank, "launch", HardwareResource(HardwareKind.GPU, call), call)
    builder.add_send(2, "send", STREAM, message, after=[0, 1], launch_latency_ns=0)
    op_graph = builder.build()

    graph = read_op_graph(op_graph)
    rank_zero = graph.operations(0)
    rank_two = graph.operations(2)
    program = SimProgram.compile(op_graph, mesh_config(3))

    assert [
        (call.kind, call.bytes, call.group, call.root is not None, list(call.split_bytes))
        for call in graph.collectives
    ] == [
        (CollectiveKind.ALL_REDUCE, MIB, 0, False, []),
        (CollectiveKind.BROADCAST, 2 * MIB, 1, True, []),
        (CollectiveKind.ALL_TO_ALL, 6, 0, False, [1, 2, 3, 4]),
        (CollectiveKind.ALL_GATHER, 3 * MIB, 2, False, []),
        (CollectiveKind.REDUCE_SCATTER, 4 * MIB, 2, False, []),
    ]
    first = graph.collectives[0]
    assert (first.uses_vllm_all_reduce, first.custom_input_copy_ns is not None) == (True, True)
    assert graph.collectives[1].root == 0
    assert [
        (
            operation.name,
            operation.hardware_kind,
            operation.lane,
            list(operation.after),
            operation.action,
        )
        for operation in rank_zero
    ] == [
        ("issue", HardwareKind.CPU, 0, [], "compute"),
        ("kernel", HardwareKind.GPU, 0, [0], "compute"),
        ("launch_0", HardwareKind.GPU, 5, [], "collective"),
        ("launch_1", HardwareKind.GPU, 6, [], "collective"),
        ("launch_2", HardwareKind.GPU, 7, [], "collective"),
        ("wait", HardwareKind.GPU, 0, [1], "wait"),
        ("receive", HardwareKind.GPU, 1, [0], "receive"),
    ]
    assert list(rank_zero[5].launches) == [2, 3, 4]
    send = rank_two[-1]
    assert (send.action, send.message, send.launch_latency_ns) == ("send", 0, 0)
    # the decoder read the same graph: each listed operation's kind and duration by position
    ranks = np.asarray(program.op_ranks)
    positions = np.asarray(program.op_positions)
    kinds = np.asarray(program.op_kinds)
    durations = np.asarray(program.op_duration_ns)
    listed = (ranks == 0) & (positions < 7)
    assert sorted(zip(positions[listed].tolist(), kinds[listed].tolist())) == [
        (0, int(OperationKind.HOST)),
        (1, int(OperationKind.COMPUTE)),
        (2, int(OperationKind.ALL_REDUCE)),
        (3, int(OperationKind.BROADCAST)),
        (4, int(OperationKind.ALL_TO_ALL)),
        (5, int(OperationKind.COLLECTIVE_WAIT)),
        (6, int(OperationKind.COMPUTE)),
    ]
    assert sorted(durations[listed].tolist()) == [0, 0, 0, 0, 0, 7, 11]
    assert [flow.launch_latency_ns for flow in program.flows if flow.payload_bytes == 512] == [0]


def test_decoded_graph_sums_gpu_compute():
    builder = OpGraphBuilder(2)
    call = builder.add_collective(CollectiveKind.ALL_REDUCE, MIB, [0, 1])
    builder.add_compute(0, "kernel", STREAM, 300)
    builder.add_compute(0, "host", HOST, 50)
    builder.add_launch(0, "launch", SECOND_GPU_LANE, call)
    builder.add_compute(0, "kernel", STREAM, 700)
    builder.add_compute(1, "kernel", STREAM, 11)
    builder.add_launch(1, "launch", SECOND_GPU_LANE, call)
    graph = read_op_graph(builder.build())

    assert (graph.rank_count, graph.gpu_compute_ns(0), graph.gpu_compute_ns(1)) == (2, 1_000, 11)
    launch = graph.operations(0)[2]
    assert (launch.name, launch.duration_ns, graph.collectives[launch.collective].bytes) == (
        "launch",
        None,
        MIB,
    )
    with pytest.raises(IndexError):
        graph.operations(2)


def test_decoded_graph_refuses_bad_stream():
    stream = np.frombuffer(b"\x05\xff\xff", dtype=np.uint8)

    with pytest.raises(ValueError):
        read_op_graph(OpGraphBytes(stream, 1))
