# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Immutable result declarations for whole-graph simulation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import partial
from types import MappingProxyType
from typing import Hashable, Mapping, NamedTuple, Sequence

import numpy as np

_NO_FOLD = np.zeros(0, dtype=np.int64)
_FOLD_FIELDS = ("packet_rtt_ns", "flow_start_ns", "flow_finish_ns", "flow_fct_ns")


class TraceRecord(NamedTuple):
    """One canonical state transition committed by a semantic event."""

    time_ns: int
    insert_uid: int
    transition_ordinal: int
    transition_kind: int
    entity_id: int
    primary_id: int
    value_before: int
    value_after: int


_TRACE_FIELDS = TraceRecord._fields
_TRACE_DTYPES = {
    "time_ns": np.dtype("<u8"),
    "insert_uid": np.dtype("<u8"),
    "transition_ordinal": np.dtype("<u4"),
    "transition_kind": np.dtype("<u4"),
    "entity_id": np.dtype("<i8"),
    "primary_id": np.dtype("<i8"),
    "value_before": np.dtype("<i8"),
    "value_after": np.dtype("<i8"),
}


class SemanticTrace:
    """Immutable canonical semantic-trace columns."""

    __slots__ = (*_TRACE_FIELDS, "_storage")
    columns = _TRACE_FIELDS

    def __init__(
        self,
        *,
        time_ns: Sequence[int],
        insert_uid: Sequence[int],
        transition_ordinal: Sequence[int],
        transition_kind: Sequence[int],
        entity_id: Sequence[int],
        primary_id: Sequence[int],
        value_before: Sequence[int],
        value_after: Sequence[int],
    ) -> None:
        columns = locals()
        lengths = {len(columns[name]) for name in _TRACE_FIELDS}
        if len(lengths) != 1:
            raise ValueError("semantic trace columns must have equal lengths")
        storage = []
        for name in _TRACE_FIELDS:
            source = np.asarray(columns[name])
            if source.ndim != 1 or source.dtype.kind not in "iu":
                raise TypeError(f"semantic trace column {name} must contain integers")
            if name in ("time_ns", "insert_uid", "transition_ordinal", "transition_kind"):
                if source.size and np.any(source < 0):
                    raise ValueError(f"semantic trace column {name} must be non-negative")
            graph = np.asarray(source, dtype=_TRACE_DTYPES[name]).tobytes()
            column = np.frombuffer(graph, dtype=_TRACE_DTYPES[name])
            storage.append(graph)
            object.__setattr__(self, name, column)
        object.__setattr__(self, "_storage", tuple(storage))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("SemanticTrace is immutable")

    def __reduce__(self):
        """Pickled as the constructor's columns, since it refuses every attribute set."""
        return partial(SemanticTrace, **{name: getattr(self, name) for name in _TRACE_FIELDS}), ()

    def __len__(self) -> int:
        return len(self.time_ns)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SemanticTrace) and all(
            np.array_equal(getattr(self, name), getattr(other, name)) for name in _TRACE_FIELDS
        )

    def record(self, index: int) -> TraceRecord:
        return TraceRecord(*(int(getattr(self, name)[index]) for name in _TRACE_FIELDS))

    def __getitem__(self, index: int) -> TraceRecord:
        if not isinstance(index, int):
            raise TypeError("semantic trace indices must be integers")
        return self.record(index)


@dataclass(frozen=True, eq=False)
class SimTimeline:
    """The complete immutable result of one whole-graph simulation."""

    program_finish_ns: int
    sim_finish_ns: int
    rank_finish_ns: tuple[int, ...]
    counters: Mapping[str, int]
    trace: SemanticTrace
    trace_hash: str
    # The two fidelity metrics as the kernel folded them: one word a data packet, from its cut to
    # its acknowledgement's arrival, and one a flow, from readiness to retirement. -1 is a
    # packet or flow the simulation never closed, and the host reads the pair as runs, never row by
    # row. A backend with no kernel answers with none of either.
    packet_rtt_ns: np.ndarray = field(default_factory=lambda: _NO_FOLD)
    flow_start_ns: np.ndarray = field(default_factory=lambda: _NO_FOLD)
    flow_finish_ns: np.ndarray = field(default_factory=lambda: _NO_FOLD)
    flow_fct_ns: np.ndarray = field(default_factory=lambda: _NO_FOLD)
    collective_times: Mapping[Hashable, object] = field(default_factory=dict)
    compute_times: Mapping[Hashable, object] = field(default_factory=dict)
    backend: str = "msk"

    # Two of the fields are runs, so the dataclass's own field-by-field `==` would compare
    # them elementwise and raise on the truth of the result; `SemanticTrace` answers the same
    # way one field lower.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SimTimeline):
            return NotImplemented
        return all(
            (
                np.array_equal(getattr(self, name), getattr(other, name))
                if name in _FOLD_FIELDS
                else getattr(self, name) == getattr(other, name)
            )
            for name in (declared.name for declared in fields(self))
        )

    def __reduce__(self):
        """Pickled as the constructor's fields, each read-only mapping as a dict: a mapping proxy
        cannot be pickled."""
        return SimTimeline, tuple(
            dict(value) if isinstance(value, MappingProxyType) else value
            for value in (getattr(self, declared.name) for declared in fields(self))
        )

    @property
    def kernel_device_time_ns(self) -> int:
        """The speedup denominator, which only `simulation_kernel` can produce.

        A reference arm returns real finish instants and no kernel, so the read is refused
        here rather than at each caller.
        """
        # the flow engine (`ultrasim.engine.flow`) reports its host solve time here
        if self.backend not in ("msk", "flow"):
            raise ValueError(
                "kernel device time belongs to the msk backend; this timeline came from "
                f"{self.backend}"
            )
        return int(self.counters["kernel_device_time_ns"])

    def __post_init__(self) -> None:
        _require_non_negative_integer("program_finish_ns", self.program_finish_ns)
        _require_non_negative_integer(
            "sim_finish_ns",
            self.sim_finish_ns,
        )
        if self.sim_finish_ns < self.program_finish_ns:
            raise ValueError("sim_finish_ns must be greater than or equal to " "program_finish_ns")

        rank_finish_ns = tuple(self.rank_finish_ns)
        if len(rank_finish_ns) < 2:
            raise ValueError("rank_finish_ns must contain at least two ranks")
        for rank, finish_ns in enumerate(rank_finish_ns):
            _require_non_negative_integer(
                f"rank_finish_ns[{rank}]",
                finish_ns,
            )
            if finish_ns > self.program_finish_ns:
                raise ValueError(f"rank {rank} finishes after program_finish_ns")
        object.__setattr__(self, "rank_finish_ns", rank_finish_ns)

        counters = dict(self.counters)
        for name, value in counters.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"counter name must be non-empty, got {name!r}")
            _require_non_negative_integer(f"counter {name!r}", value)
        object.__setattr__(self, "counters", MappingProxyType(counters))

        if not isinstance(self.trace, SemanticTrace):
            raise TypeError("trace must be a SemanticTrace")
        if np.any(self.trace.time_ns > self.sim_finish_ns):
            raise ValueError("trace record time exceeds sim_finish_ns")

        if (
            not isinstance(self.trace_hash, str)
            or not self.trace_hash
            or self.trace_hash.strip() != self.trace_hash
        ):
            raise ValueError("trace_hash must be a non-empty trimmed string")
        object.__setattr__(
            self,
            "collective_times",
            MappingProxyType(dict(self.collective_times)),
        )
        object.__setattr__(
            self,
            "compute_times",
            MappingProxyType(dict(self.compute_times)),
        )


def _require_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")


def _require_non_negative_integer(name: str, value: int) -> None:
    _require_integer(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
