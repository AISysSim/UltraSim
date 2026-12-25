# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The one Python writer of an `OpGraph` (`op_graph_schema/op_graph.proto`), and its reader.

A writer builds the messages and nothing more: whether a position is earlier, an index is in range
or a collective is launched once by every rank of its group is the decoder's to refuse
(`op_graph.cc`), so a check here would be a second copy of a rule that already has one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Sequence

import numpy as np

from .op_graph_schema import op_graph_pb2 as schema


class HardwareKind(IntEnum):
    """The kind of hardware a lane belongs to."""

    CPU = schema.HARDWARE_KIND_CPU
    GPU = schema.HARDWARE_KIND_GPU


class CollectiveKind(IntEnum):
    """What a collective call does."""

    ALL_REDUCE = schema.COLLECTIVE_KIND_ALL_REDUCE
    ALL_GATHER = schema.COLLECTIVE_KIND_ALL_GATHER
    REDUCE_SCATTER = schema.COLLECTIVE_KIND_REDUCE_SCATTER
    ALL_TO_ALL = schema.COLLECTIVE_KIND_ALL_TO_ALL
    BROADCAST = schema.COLLECTIVE_KIND_BROADCAST


@dataclass(frozen=True, slots=True)
class HardwareResource:
    """The lane an operation runs on: lane `lane` of the rank's `kind`. A lane runs one operation
    at a time, in list order."""

    kind: HardwareKind
    lane: int


@dataclass(frozen=True, slots=True, eq=False)
class OpGraphBytes:
    """One workload as the lowering reads it: the bytes of one `OpGraph` record stream, over
    `rank_count` ranks."""

    stream: np.ndarray
    rank_count: int


def _encode_varint(value: int) -> bytes:
    encoded = bytearray()
    while True:
        payload = value & 0x7F
        value >>= 7
        encoded.append(payload | (0x80 if value else 0))
        if not value:
            return bytes(encoded)


def _framed(record: schema.Record) -> bytes:
    body = record.SerializeToString()
    return _encode_varint(len(body)) + body


class OpGraphBuilder:
    """An `OpGraph` of `rank_count` ranks, built call by call.

    `add_collective` and `add_message` return the index an operation names its call or message
    by; each operation call appends to its rank's list and returns its position there, which a
    later operation's `after` and a wait's `launches` name. `build` writes the stream."""

    def __init__(self, rank_count: int) -> None:
        self._rank_count = rank_count
        self._group_to_index: dict[tuple[int, ...], int] = {}
        self._collectives: list[bytes] = []
        self._messages: list[bytes] = []
        self._rank_operations: list[list[bytes]] = [[] for _ in range(rank_count)]

    def add_collective(
        self,
        kind: CollectiveKind,
        payload_bytes: int,
        ranks: Sequence[int],
        *,
        root: int | None = None,
        split_bytes: Iterable[int] = (),
        uses_vllm_all_reduce: bool = False,
        custom_input_copy_ns: int | None = None,
    ) -> int:
        """One collective call over the process group `ranks` (in the group's own order): its
        index. `root` is a broadcast's root rank; `split_bytes` an all-to-all's row-major
        group x group bytes; `custom_input_copy_ns` the input copy of a call that uses vLLM's
        all-reduce. An option left out is unset in the message, which is not its zero."""
        group = tuple(ranks)
        group_index = self._group_to_index.setdefault(group, len(self._group_to_index))
        collective = schema.Collective(
            kind=kind,
            bytes=payload_bytes,
            group=group_index,
            split_bytes=tuple(split_bytes),
            uses_vllm_all_reduce=uses_vllm_all_reduce,
        )
        if root is not None:
            collective.root = root
        if custom_input_copy_ns is not None:
            collective.custom_input_copy_ns = custom_input_copy_ns
        self._collectives.append(_framed(schema.Record(collective=collective)))
        return len(self._collectives) - 1

    def add_message(self, source: int, destination: int, payload_bytes: int) -> int:
        """One point-to-point message of `payload_bytes` from rank `source` to rank
        `destination`: its index."""
        message = schema.Message(source=source, destination=destination, bytes=payload_bytes)
        self._messages.append(_framed(schema.Record(message=message)))
        return len(self._messages) - 1

    def add_compute(
        self,
        rank: int,
        name: str,
        resource: HardwareResource,
        duration_ns: int,
        after: Iterable[int] = (),
    ) -> int:
        """An operation that holds its lane for `duration_ns`: a GPU kernel on a `GPU` lane, a host
        cost or a host sync on a `CPU` lane."""
        return self._add(
            rank, name, resource, after, compute=schema.Compute(duration_ns=duration_ns)
        )

    def add_launch(
        self,
        rank: int,
        name: str,
        resource: HardwareResource,
        collective: int,
        after: Iterable[int] = (),
    ) -> int:
        """The launch of collective call `collective` on `rank`. It holds its lane until the call
        finishes, and a position of it in `after` means after the launch."""
        return self._add(rank, name, resource, after, collective=collective)

    def add_wait(
        self,
        rank: int,
        name: str,
        resource: HardwareResource,
        launches: Iterable[int],
        after: Iterable[int] = (),
    ) -> int:
        """An operation that finishes when the launches at positions `launches` have finished: a
        collective launch when its call finishes on the rank, a send when its message's last packet
        has left the source NIC. It holds no lane."""
        return self._add(rank, name, resource, after, wait=schema.Wait(launches=launches))

    def add_send(
        self,
        rank: int,
        name: str,
        resource: HardwareResource,
        message: int,
        after: Iterable[int] = (),
        launch_latency_ns: int | None = None,
    ) -> int:
        """The send of message `message`, with a launch latency of `launch_latency_ns` (None: the
        direct latency of the message's pair of ranks). It holds its lane until the message's last
        packet has left the source NIC, and a position of it in `after` means after the launch."""
        send = schema.Send(message=message)
        if launch_latency_ns is not None:
            send.launch_latency_ns = launch_latency_ns
        return self._add(rank, name, resource, after, send=send)

    def add_receive(
        self,
        rank: int,
        name: str,
        resource: HardwareResource,
        message: int,
        after: Iterable[int] = (),
    ) -> int:
        """The receive of message `message`; it holds no lane."""
        return self._add(rank, name, resource, after, receive=message)

    def _add(self, rank: int, name: str, resource: HardwareResource, after, **action) -> int:
        operation = schema.Operation(
            name=name,
            hardware_resource=schema.HardwareResource(kind=resource.kind, lane=resource.lane),
            after=after,
            **action,
        )
        operations = self._rank_operations[rank]
        operations.append(_framed(schema.Record(operation=operation)))
        return len(operations) - 1

    def build(self) -> OpGraphBytes:
        """The stream in the schema's record order: the header, the collective calls, the
        messages, then each rank's marker and its operations."""
        header = schema.Header(
            rank_count=self._rank_count,
            groups=[schema.RankGroup(ranks=group) for group in self._group_to_index],
        )
        parts = [_framed(schema.Record(header=header)), *self._collectives, *self._messages]
        for rank, operations in enumerate(self._rank_operations):
            parts.append(_framed(schema.Record(rank_marker=rank)))
            parts.extend(operations)
        stream = np.frombuffer(b"".join(parts), dtype=np.uint8)
        return OpGraphBytes(stream, self._rank_count)


def read_op_graph(op_graph: OpGraphBytes):
    """`op_graph` decoded: the `_pybind_bindings.OpGraph` the lowering's decoder reads from the
    stream, with `rank_count`, `groups`, `collectives`, `messages`, `operations(rank)` and
    `gpu_compute_ns(rank)`. It raises a `ValueError` for a stream the decoder refuses."""
    # Imported here: a tree with no extension built still imports this module, to build it.
    from ultrasim import _pybind_bindings

    return _pybind_bindings.OpGraph(op_graph.stream)
