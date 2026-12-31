# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The program's types: enums, constants, columns and declarations.

Nothing here depends on anything but leaves (`collective`, `device_protocol`,
`topology`, `workload`, `sim_timeline`), so the engines, the protocols
and the config can read it without closing a cycle back through
`program.py`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from enum import IntEnum

import numpy as np

from ultrasim.engine.simulation.sim_timeline import SemanticTrace


class OperationKind(IntEnum):
    COMPUTE = 1
    ALL_REDUCE = 2
    ALL_GATHER = 3
    REDUCE_SCATTER = 4
    COLLECTIVE_WAIT = 5
    ALL_TO_ALL = 6
    BROADCAST = 7
    HOST = 8


class TransitionKind(IntEnum):
    COMPUTE_STARTED = 1
    COMPUTE_COMPLETED = 2
    COMPUTE_RELEASED = 3
    PROGRAM_FINISHED = 4
    CANCELLED_EVENT_CONSUMED = 5
    COLLECTIVE_RELEASED = 6
    COLLECTIVE_STARTED = 7
    COLLECTIVE_COMPLETED = 8
    COLLECTIVE_OUTPUT_READY = 9
    COLLECTIVE_WAIT_RELEASED = 10
    COLLECTIVE_WAIT_STARTED = 11
    COLLECTIVE_WAIT_COMPLETED = 12


# Core transport, 100 through 117. Each protocol declares its own kinds in its own
# module and `protocols` assembles the enum from both; a congestion transition is
# never core, or a new protocol would edit this file.
CORE_TRANSPORT_TRANSITION_KINDS = {
    "FLOW_READY": 100,
    "INLINE_NIC_SERVICE": 101,
    "QP_SELECTED": 102,
    "PACKET_MATERIALIZED": 103,
    "ACK_DEQUEUED": 104,
    "TX_STARTED": 105,
    "PACKET_SEND_CALLBACK": 106,
    "TX_COMPLETED": 107,
    "LINK_ARRIVED": 108,
    "QUEUE_ENQUEUED": 109,
    "QUEUE_DEQUEUED": 110,
    "RECEIVER_PROGRESS": 111,
    "ACK_GENERATED": 112,
    "RECEIVER_FLOW_COMPLETED": 113,
    "ACK_PROGRESS": 114,
    "SENDER_ACK_COMPLETED": 115,
    "QP_LOOKUP_REMOVED": 116,
    "NIC_QP_REMOVED": 117,
}


PACKET_KIND_DATA = 1
PACKET_KIND_ACK = 2


def route_id(flow_index: int, kind: int) -> int:
    """A route belongs to a flow and a direction, never to a packet.

    Every data packet of a flow follows one path and every acknowledgement
    the reverse, so the table stays two rows per flow whatever the packet
    count.
    """
    return 2 * flow_index + (1 if kind == PACKET_KIND_ACK else 0)


class ProgramError(ValueError):
    """The workload cannot be admitted to the parallel runtime."""


@dataclass(frozen=True, slots=True)
class FlowDeclaration:
    """One immutable flow request owned by its source Endpoint entity.

    `release_operation` is the Operation entity whose completion makes the flow
    ready; `completion_operation` is the Operation entity that receiver readiness
    releases. Both use the compute slice's counting release, so a flow joins
    the dependency graph without a second release protocol. Either may be `-1`:
    a pipelined Ring step is made ready by the arrival that precedes it rather
    than by an operation, and it releases no receiving operation of its own.

    `successor_flow` is the next Ring step, made ready on this flow's
    destination Endpoint by receiver readiness alone, so a step never waits for
    the sender's cleanup. `output_operation` is the collective launch whose
    rank-local output this arrival completes, and `sent_operation` the launch on the
    source rank whose output also waits for this flow's last packet to leave the NIC, as
    SimAI holds a rank on its sends as well as its receives.

    `launch_latency_ns` is how long after its release the flow's bytes reach the
    wire: NCCL's software launch latency as SimAI's `entry.h` tables hold it, plus the
    memory-bus hop SimAI charges the flow on the host, which is longer on a step the
    collective reduces on (`ultrasim.engine.config.collective`).
    """

    source_rank: int
    destination_rank: int
    payload_bytes: int
    rate_bps: int
    release_operation: int
    completion_operation: int
    successor_flow: int = -1
    output_operation: int = -1
    launch_latency_ns: int = 0
    # The peer connection this step rides, as NCCL holds one per peer per channel; -1 where
    # the flow is not a ring step and rides none.
    peer_connection: int = -1
    sent_operation: int = -1


def _row_column(rows, name: str) -> np.ndarray:
    """One declaration field as an array, without materialising every row.

    A lowered program's flows and links are a `RowTable` over the library's own
    columns; a program written row by row in a test carries the rows themselves, and one
    field per row is what a single pass reads.
    """
    if isinstance(rows, RowTable):
        return rows.columns[_FIELD_INDEX[rows.row_type][name]]
    return np.fromiter((getattr(row, name) for row in rows), dtype=np.int64, count=len(rows))


def _are_columns_equal(one, other) -> bool:
    """Two of a program's fields, whichever of them arrived as an array."""
    if isinstance(one, np.ndarray) or isinstance(other, np.ndarray):
        return np.array_equal(one, other)
    return one == other


@dataclass(frozen=True, slots=True, eq=False)
class Csr:
    """Offsets and the indices they cut, which can only exist paired and well-formed.

    Six of these were twelve loose tuples joined by nothing but their names, and the four
    rules below were restated once per pair. Stating them here makes a malformed pair
    unconstructible instead of merely refused.
    """

    offsets: tuple[int, ...] | np.ndarray
    indices: tuple[int, ...] | np.ndarray

    def __post_init__(self) -> None:
        # No offsets at all is the empty table, which a compute-only program carries for
        # routes. One offset is a table with no rows; both close an empty index array.
        if len(self.offsets) == 0:
            if len(self.indices):
                raise ProgramError("CSR offsets do not close the index array")
            return
        if self.offsets[0] != 0:
            raise ProgramError("CSR offsets must start at zero")
        if self.offsets[-1] != len(self.indices):
            raise ProgramError("CSR offsets do not close the index array")
        if np.any(np.diff(np.asarray(self.offsets)) < 0):
            raise ProgramError("CSR offsets are not monotonic")

    def __eq__(self, other) -> bool:
        if not isinstance(other, Csr):
            return NotImplemented
        return _are_columns_equal(self.offsets, other.offsets) and _are_columns_equal(
            self.indices, other.indices
        )

    # A pair of arrays has no value hash, and the empty table is a field default, which
    # dataclasses admit only from something hashable.
    __hash__ = object.__hash__

    def __len__(self) -> int:
        return max(len(self.offsets) - 1, 0)

    def row(self, index: int) -> tuple[int, ...]:
        window = self.indices[self.offsets[index] : self.offsets[index + 1]]
        return tuple(window.tolist() if isinstance(window, np.ndarray) else window)


class RowTable:
    """Columns a reader still sees as the row type they were written as.

    A step's flows are a handful of int64 columns the library returns and the
    sim image build lays out; materialising one frozen dataclass each is too slow and too large,
    so a row is built only where something reads one.
    """

    __slots__ = ("row_type", "columns")

    def __init__(self, row_type, columns: np.ndarray) -> None:
        self.row_type = row_type
        self.columns = columns

    def __len__(self) -> int:
        return int(self.columns.shape[1])

    def __bool__(self) -> bool:
        return bool(self.columns.shape[1])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self.row_type(*fields) for fields in self.columns[:, index].T.tolist())
        return self.row_type(*self.columns[:, index].tolist())

    def __iter__(self):
        # One block at a time, so a simulation never holds the whole table as Python objects.
        total = len(self)
        for start in range(0, total, 65536):
            for row_values in self.columns[:, start : start + 65536].T.tolist():
                yield self.row_type(*row_values)

    def __eq__(self, other) -> bool:
        if isinstance(other, RowTable):
            return self.row_type is other.row_type and np.array_equal(self.columns, other.columns)
        if isinstance(other, (tuple, list)):
            return tuple(self) == tuple(other)
        return NotImplemented


@dataclass(frozen=True, slots=True)
class DirectedLinkDeclaration:
    """One directed serializer between two nodes, shared by every route on it.

    A node is a rank below `world_size` and a switch above it, so a link may
    touch a node no rank owns. Both ends of a wire are separate entities.
    """

    source_node: int
    destination_node: int
    bandwidth_bps: int
    wire_delay_ns: int
    interframe_gap_ns: int
    # The wire both directions serialize on, which the reference builds as one channel.
    # Carried from the topology for the same reason: pairing the two directions back up
    # from their node ids is a guess at a fact the declaration already states.
    physical_link_index: int


@dataclass(frozen=True, slots=True)
class SwitchMemoryDeclaration:
    """`SwitchMmu` as the scenario declares it, resolved per port.

    A switch that sends PFC meters what its ingress ports hold against a shared buffer, and pauses
    the neighbour feeding a port whose share is spent (`switch-mmu.cc:38-90`). Only
    `SwitchNode` sends the frame: `NVSwitchNode` keeps the same books and never reads them
    (`nvswitch-node.cc:99-100`), and `RdmaHw` keeps none.

    `headroom` and `pfc_a_shift` are per port and derived from that port's own rate and
    delay in `common.h:861-868`, so they are resolved here rather than declared. A link
    whose far end is not a switch that sends PFC carries -1 in both.
    """

    reserve_bytes: int
    resume_offset_bytes: int
    # `PauseHeader` (9) + `Ipv4Header` (20) + `PppHeader` (14), the frame `SendPfc` builds.
    pause_wire_bytes: int
    link_headroom_bytes: tuple[int, ...]
    link_threshold_shift: tuple[int, ...]
    # `buffer_size - total_hdrm - total_rsrv` per node: what `GetPfcThreshold` shifts after
    # subtracting the buffer already shared out.
    node_threshold_budget: tuple[int, ...]


_FIELD_INDEX = {
    row_type: {field.name: index for index, field in enumerate(fields(row_type))}
    for row_type in (FlowDeclaration, DirectedLinkDeclaration)
}


def canonical_trace_hash(trace: SemanticTrace) -> str:
    """The digest of the trace in its canonical order, which every column decides.

    `(time_ns, insert_uid, transition_ordinal)` leaves the rows of one event group that share a
    key in whatever order the arm wrote them, so a digest could move between two launches whose
    rows were one multiset. Every remaining column breaks the tie, so two rows an
    order can still separate are identical rows and the digest is the multiset's.
    """
    graph = np.empty(
        len(trace),
        dtype=[
            ("time_ns", "<u8"),
            ("insert_uid", "<u8"),
            ("transition_ordinal", "<u4"),
            ("transition_kind", "<u4"),
            ("entity_id", "<i8"),
            ("primary_id", "<i8"),
            ("value_before", "<i8"),
            ("value_after", "<i8"),
        ],
    )
    for name in trace.columns:
        graph[name] = getattr(trace, name)
    order = np.lexsort(tuple(getattr(trace, name) for name in reversed(trace.columns)))
    return hashlib.sha256(graph[order].tobytes()).hexdigest()
