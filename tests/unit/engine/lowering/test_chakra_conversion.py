# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The Chakra input: the files `<prefix>.<r>.et`, written and read back, and their conversion to
the `OpGraph` stream the lowering reads (`chakra_conversion.cc`): the trace read as ASTRA-sim reads
it, UltraSim's own rules, and the UltraSim attributes it refuses by name."""

import numpy as np
import pytest

from tests.builders import compute_node, mesh_config, read_chakra, receive_node, send_node
from tests.common import op_graph_records, rank_operations
from ultrasim.engine.lowering import chakra, read_corpus, write_corpus
from ultrasim.engine.lowering.chakra_schema import et_def_pb2 as et
from ultrasim.engine.lowering.op_graph_schema import op_graph_pb2 as op_graph
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only

CPU = op_graph.HARDWARE_KIND_CPU
GPU = op_graph.HARDWARE_KIND_GPU
THREAD_ROOT = "[pytorch|profiler|execution_trace|thread]"


def _records(tmp_path, rank_nodes) -> list:
    """The `Record` messages of the `OpGraph` stream that the Chakra files of `rank_nodes`, rank
    r's `rank_nodes[r]`, convert to."""
    return op_graph_records(read_chakra(tmp_path, rank_nodes))


def _entries(records, entry: str) -> list:
    return [getattr(record, entry) for record in records if record.WhichOneof("entry") == entry]


def _all_reduce(node_id: int, comm_size: int, *, pg_name=None, ctrl_deps=(), name=None):
    attributes = {"comm_type": et.ALL_REDUCE, "comm_size": comm_size}
    if pg_name is not None:
        attributes["pg_name"] = pg_name
    return chakra.node(
        node_id,
        name or f"all_reduce_{node_id}",
        et.COMM_COLL_NODE,
        attributes,
        ctrl_deps=ctrl_deps,
    )


def test_absent_cpu_op_runs_on_gpu(tmp_path):
    nodes = (
        compute_node(1, 3, is_cpu_op=True),
        compute_node(2, 5),
        compute_node(3, 7, is_cpu_op=False),
    )

    operations = rank_operations(_records(tmp_path, [nodes]), 0)

    assert [operation.hardware_resource.kind for operation in operations] == [CPU, GPU, GPU]


def test_compute_duration_reads_duration_micros(tmp_path):
    operations = rank_operations(_records(tmp_path, [(compute_node(1, 7),)]), 0)

    assert operations[0].compute.duration_ns == 7_000


def test_conversion_puts_nodes_on_resource_lanes(tmp_path):
    rank_nodes = [
        (
            compute_node(1, 1, is_cpu_op=True),
            compute_node(2, 1),
            _all_reduce(3, 4096),
            send_node(4, 1, 4096),
            receive_node(5, 1, 4096),
            receive_node(6, 1, 4096, tag=1),
        ),
        (
            _all_reduce(1, 4096),
            receive_node(2, 0, 4096),
            send_node(3, 0, 4096),
            send_node(4, 0, 4096, tag=1),
        ),
    ]

    operations = rank_operations(_records(tmp_path, rank_nodes), 0)

    assert [
        (operation.hardware_resource.kind, operation.hardware_resource.lane)
        for operation in operations
    ] == [(CPU, 0), (GPU, 0), (GPU, 1), (GPU, 2), (GPU, 1), (GPU, 3), (GPU, 4), (GPU, 5)]


def test_conversion_rejects_communication_on_cpu(tmp_path):
    collective = _all_reduce(1, 4096)
    collective.attr.append(chakra.attribute("is_cpu_op", True))

    with pytest.raises(ValueError, match="is_cpu_op true"):
        _records(tmp_path, [(collective,), (_all_reduce(1, 4096),)])


def test_collective_dependency_waits_for_finish(tmp_path):
    nodes = (_all_reduce(1, 4096), compute_node(2, 1, ctrl_deps=(1,)))

    launch, wait, compute = rank_operations(_records(tmp_path, [nodes, nodes]), 0)

    assert launch.WhichOneof("action") == "collective"
    assert (list(wait.wait.launches), list(wait.after)) == ([0], [0])
    assert (wait.hardware_resource.kind, wait.hardware_resource.lane) == (GPU, 2)
    assert list(compute.after) == [1]


def test_send_dependency_waits_for_finish(tmp_path):
    sender = (send_node(1, 1, 4096), compute_node(2, 1, ctrl_deps=(1,)))
    records = _records(tmp_path, [sender, (receive_node(1, 0, 4096),)])

    send, wait, compute = rank_operations(records, 0)

    assert send.WhichOneof("action") == "send"
    assert (send.hardware_resource.kind, send.hardware_resource.lane) == (GPU, 1)
    assert (list(wait.wait.launches), list(wait.after)) == ([0], [0])
    assert wait.name == "send_1:wait"
    assert list(compute.after) == [1]


def test_undepended_collective_takes_wait(tmp_path):
    nodes = (_all_reduce(1, 4096),)

    launch, wait = rank_operations(_records(tmp_path, [nodes, nodes]), 0)

    assert (list(wait.wait.launches), list(wait.after)) == ([0], [0])


def test_undepended_send_takes_wait(tmp_path):
    records = _records(tmp_path, [(send_node(1, 1, 4096),), (receive_node(1, 0, 4096),)])

    send, wait = rank_operations(records, 0)

    assert send.WhichOneof("action") == "send"
    assert (list(wait.wait.launches), list(wait.after)) == ([0], [0])


def test_control_and_data_dependencies_merge(tmp_path):
    nodes = (
        compute_node(1, 1),
        compute_node(2, 1),
        compute_node(3, 1, ctrl_deps=(1, 2), data_deps=(2,)),
    )

    operations = rank_operations(_records(tmp_path, [nodes]), 0)

    assert list(operations[2].after) == [0, 1]


def test_collectives_join_by_group_position(tmp_path):
    groups = chakra.process_group_node(0, {"1": (0, 1), "2": (1, 2)})
    rank_nodes = [
        (groups, _all_reduce(1, 100, pg_name="1")),
        (groups, _all_reduce(1, 200, pg_name="2"), _all_reduce(2, 100, pg_name="1")),
        (groups, _all_reduce(1, 200, pg_name="2")),
    ]
    records = _records(tmp_path, rank_nodes)
    header = records[0].header
    collectives = _entries(records, "collective")

    calls = [
        (
            collectives[operation.collective].bytes,
            list(header.groups[collectives[operation.collective].group].ranks),
        )
        for operation in rank_operations(records, 1)
        if operation.WhichOneof("action") == "collective"
    ]

    assert calls == [(200, [1, 2]), (100, [0, 1])]


def test_messages_join_by_tag_order(tmp_path):
    rank_nodes = [
        (send_node(1, 1, 100, tag=1), send_node(2, 1, 200, tag=0), send_node(3, 1, 300, tag=1)),
        (
            receive_node(1, 0, 200, tag=0),
            receive_node(2, 0, 100, tag=1),
            receive_node(3, 0, 300, tag=1),
        ),
    ]
    records = _records(tmp_path, rank_nodes)
    messages = _entries(records, "message")

    received = [messages[operation.receive].bytes for operation in rank_operations(records, 1)]

    assert received == [200, 100, 300]


def test_process_group_node_declares_groups(tmp_path):
    # The collective depends on the metadata node, which depends on the compute: the
    # collective follows the compute.
    groups = chakra.process_group_node(2, {"5": (0, 2)})
    groups.ctrl_deps.append(1)
    nodes = (compute_node(1, 1), groups, _all_reduce(3, 4096, pg_name="5", ctrl_deps=(2,)))
    records = _records(tmp_path, [nodes, (), nodes])

    compute, launch, wait = rank_operations(records, 2)

    assert [list(group.ranks) for group in records[0].header.groups] == [[0, 2]]
    assert list(launch.after) == [0]


def test_communication_duration_micros_is_dropped(tmp_path):
    collective = _all_reduce(1, 4096)
    send = send_node(2, 1, 4096)
    collective.duration_micros = send.duration_micros = 50

    operations = rank_operations(
        _records(tmp_path, [(collective, send), (_all_reduce(1, 4096), receive_node(2, 0, 4096))]),
        0,
    )

    assert [operation.WhichOneof("action") for operation in operations] == [
        "collective",
        "wait",
        "send",
        "wait",
    ]


def test_higher_id_dependency_orders_first(tmp_path):
    nodes = (
        compute_node(1, 1, ctrl_deps=(3,), name="one"),
        compute_node(2, 1, name="two"),
        compute_node(3, 1, name="three"),
    )

    operations = rank_operations(_records(tmp_path, [nodes]), 0)

    assert [operation.name for operation in operations] == ["two", "three", "one"]
    assert list(operations[2].after) == [1]


def test_thread_root_missing_parent_is_met(tmp_path):
    nodes = (
        compute_node(1, 0, is_cpu_op=True, ctrl_deps=(0,), name=THREAD_ROOT),
        compute_node(2, 1, ctrl_deps=(1,)),
    )

    root, compute = rank_operations(_records(tmp_path, [nodes]), 0)

    assert (list(root.after), list(compute.after)) == ([], [0])
    with pytest.raises(ValueError, match="unknown local node 0"):
        _records(
            tmp_path, [(compute_node(1, 0, is_cpu_op=True, ctrl_deps=(0,), name="other_root"),)]
        )


@pytest.mark.parametrize(
    ("rank_nodes", "message"),
    [
        pytest.param([(send_node(1, 1, 4096),), ()], "no receiving operation", id="send"),
        pytest.param([(), (receive_node(1, 0, 4096),)], "no sending operation", id="receive"),
    ],
)
def test_conversion_rejects_message_without_peer(tmp_path, rank_nodes, message):
    with pytest.raises(ValueError, match=message):
        _records(tmp_path, rank_nodes)


def test_conversion_rejects_cross_rank_cycle(tmp_path):
    # Each rank's communication lane runs its two collectives one at a time, in opposite orders,
    # and a collective finishes only once both ranks launch it.
    groups = chakra.process_group_node(0, {"1": (0, 1), "2": (0, 1)})
    first = _all_reduce(1, 4096, pg_name="1", name="first")
    second = _all_reduce(2, 4096, pg_name="2", name="second")
    swapped_second = _all_reduce(1, 4096, pg_name="2", name="second")
    swapped_first = _all_reduce(2, 4096, pg_name="1", name="first")

    with pytest.raises(ValueError, match=r"rank [01] position 2 '(first|second)' is on a cycle"):
        _records(tmp_path, [(groups, first, second), (groups, swapped_second, swapped_first)])


@pytest.mark.parametrize(
    "name",
    [
        "duration_ns",
        "sync_type",
        "host_ns",
        "collective_id",
        "launch_latency_ns",
        "realization",
        "route",
        "split_bytes",
        "steps_ride_one_peer_connection",
        "custom_input_copy_ns",
    ],
)
def test_conversion_rejects_ultrasim_attribute(tmp_path, name):
    node = compute_node(1, 1)
    node.attr.append(chakra.attribute(name, 1))

    with pytest.raises(ValueError, match=f"'{name}'"):
        _records(tmp_path, [(node,)])


def _durations(program):
    """Each operation's duration by (rank, position)."""
    return {
        (int(rank), int(position)): int(duration_ns)
        for rank, position, duration_ns in zip(
            program.op_ranks, program.op_positions, program.op_duration_ns
        )
    }


def _read_nodes(path) -> list:
    """The `Node` messages of one trace file, behind its `GlobalMetadata`."""
    data = path.read_bytes()
    messages, at = [], 0
    while at < len(data):
        length = data[at]
        assert length < 128
        messages.append(data[at + 1 : at + 1 + length])
        at += 1 + length
    return [et.Node.FromString(message) for message in messages[1:]]


def test_corpus_round_trip(tmp_path):
    rank_nodes = [
        (compute_node(1, 10), compute_node(2, 20, ctrl_deps=(1,))),
        (compute_node(1, 30),),
    ]
    prefix = tmp_path / "corpus" / "trace"

    write_corpus(rank_nodes, prefix)
    written = sorted(path.name for path in prefix.parent.glob("*.et"))
    corpus = read_corpus(prefix)

    assert written == ["trace.0.et", "trace.1.et"]
    assert [_read_nodes(prefix.parent / f"trace.{rank}.et") for rank in range(2)] == [
        list(nodes) for nodes in rank_nodes
    ]
    assert corpus.rank_count == 2
    assert _durations(SimProgram.compile(corpus, mesh_config(2))) == {
        (0, 0): 10_000,
        (0, 1): 20_000,
        (1, 0): 30_000,
    }


def test_corpus_file_name_gives_gpu(tmp_path):
    # twelve GPUs, so `trace.10.et` sorts before `trace.2.et` as text
    prefix = tmp_path / "corpus" / "trace"
    write_corpus([(compute_node(1, 10 + rank),) for rank in range(12)], prefix)

    program = SimProgram.compile(read_corpus(prefix), mesh_config(12))

    assert _durations(program) == {(rank, 0): (10 + rank) * 1_000 for rank in range(12)}


def test_corpus_rejects_gpu_with_no_file(tmp_path):
    for name in ("trace.0.et", "trace.2.et"):
        (tmp_path / name).write_bytes(b"")

    with pytest.raises(ValueError):
        read_corpus(tmp_path / "trace")


def _get_columns(program):
    return {
        name: np.asarray(getattr(program, name)).tolist()
        for name in ("op_ranks", "op_positions", "op_duration_ns", "op_kinds", "predecessor_counts")
    } | {"flows": program.flows}


def _build_chakra_message_node(node_id: int, node_type, peer_name: str, peer: int, tag: int):
    """One half of a message as a Chakra tool writes it: its peer and its tag as `int32_val`,
    and no source of a send or destination of a receive."""
    node = chakra.node(node_id, "message", node_type, {"comm_size": 4096})
    node.attr.append(et.AttributeProto(name=peer_name, int32_val=peer))
    node.attr.append(et.AttributeProto(name="comm_tag", int32_val=tag))
    return node


def test_chakra_messages_pair_by_peer_tag_and_order(tmp_path):
    sends = [
        _build_chakra_message_node(node_id, et.COMM_SEND_NODE, "comm_dst", 1, tag)
        for node_id, tag in ((1, 0), (2, 5), (3, 0))
    ]
    # the receiver takes the two messages of tag 0 in order, and the one of tag 5 first
    receives = [
        _build_chakra_message_node(node_id, et.COMM_RECV_NODE, "comm_src", 0, tag)
        for node_id, tag in ((1, 5), (2, 0), (3, 0))
    ]
    config = mesh_config(2)

    lowered = SimProgram.compile(read_chakra(tmp_path / "int32", [sends, receives]), config)

    int64_form = (
        [send_node(node_id, 1, 4096, tag=tag) for node_id, tag in ((1, 0), (2, 5), (3, 0))],
        [receive_node(node_id, 0, 4096, tag=tag) for node_id, tag in ((1, 5), (2, 0), (3, 0))],
    )
    expected = SimProgram.compile(read_chakra(tmp_path / "int64", int64_form), config)
    # a send takes the direct latency of its pair: a Chakra trace names no launch latency
    direct_latencies_ns = (
        config.direct_latency_same_server_ns[0],
        config.direct_latency_across_servers_ns[0],
    )
    assert lowered.flows[0].launch_latency_ns in direct_latencies_ns
    assert _get_columns(lowered) == _get_columns(expected)


def test_dependency_on_process_group_node_is_met(tmp_path):
    process_groups = chakra.process_group_node(5, {"1": (0, 1)})
    nodes = (process_groups, compute_node(6, 9, ctrl_deps=(5,)))

    program = SimProgram.compile(read_chakra(tmp_path, [nodes, nodes]), mesh_config(2))

    assert _durations(program) == {(0, 0): 9_000, (1, 0): 9_000}


def _build_send(**attributes):
    return chakra.node(1, "send", et.COMM_SEND_NODE, {"comm_size": 4096, **attributes})


def _build_receive(**attributes):
    return chakra.node(1, "receive", et.COMM_RECV_NODE, {"comm_size": 4096, **attributes})


def _build_collective(node_id: int, process_group: str):
    """An all-reduce as a Chakra tool writes it, on the process group `process_group`."""
    return _all_reduce(node_id, 4096, pg_name=process_group, name="all_reduce")


@pytest.mark.parametrize(
    ("rank_nodes", "text"),
    [
        pytest.param(
            [(_build_send(comm_dst=1),), (_build_receive(comm_src=0),)],
            "comm_tag",
            id="a message with no tag",
        ),
        pytest.param(
            [(_build_collective(1, "3"),)] * 2,
            "process group 3",
            id="a process group no node declares",
        ),
        pytest.param(
            [
                (chakra.process_group_node(0, {"1": (0, 1)}), _build_collective(1, "1")),
                (chakra.process_group_node(0, {"1": (1, 2)}), _build_collective(1, "1")),
                (),
            ],
            "declares process group 1",
            id="two traces that disagree on a process group",
        ),
        pytest.param(
            [(compute_node(1, 10, ctrl_deps=(9,)),), ()],
            "unknown local node 9",
            id="dependency on no node",
        ),
    ],
)
def test_chakra_input_rejects_malformed_nodes(tmp_path, rank_nodes, text):
    with pytest.raises(ValueError, match=text):
        _records(tmp_path, rank_nodes)


def test_oversized_group_rank_is_refused(tmp_path):
    groups = chakra.process_group_node(0, {"1": (0, 2**70)})

    with pytest.raises(ValueError):
        _records(tmp_path, [(groups, _all_reduce(1, 100, pg_name="1"))])


def test_deep_group_json_is_refused(tmp_path):
    groups = chakra.process_group_node(0, {"1": (0,)})
    nested = "[" * 100_000 + "]" * 100_000
    groups.inputs.values = str(['[{"pg_name": "1", "ranks": [0], "other": ' + nested + "}]"])

    with pytest.raises(ValueError):
        _records(tmp_path, [(groups, _all_reduce(1, 100, pg_name="1"))])


def test_oversized_block_length_is_refused(tmp_path):
    # A length of 2**63 - 1 bytes, which the file does not hold.
    (tmp_path / "trace.0.et").write_bytes(b"\xff" * 8 + b"\x7f")

    with pytest.raises(ValueError):
        read_corpus(tmp_path / "trace")
