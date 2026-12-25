# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The Chakra execution trace's writer and reader.

A trace file is a flat stream of length-delimited messages: each is preceded by its
byte length as a protobuf varint, the first message is a `GlobalMetadata` and every
message after it is a `Node`. A trace does not name its GPU: the file `<prefix>.<g>.et` is GPU g's,
as ASTRA-sim opens it for GPU g. The reader converts what it reads to the `OpGraph` the engine
lowers (`chakra_conversion.cc`), which holds every rule of a Chakra trace.

Every producer of a Chakra file builds its nodes through this module. Spelling Chakra by hand is
how the same three attribute shapes came to be written out in four places.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .chakra_schema import et_def_pb2 as et
from .op_graph import OpGraphBytes

_SUFFIX = ".et"


def attribute(name: str, value: bool | int | str | Iterable[int]) -> et.AttributeProto:
    """One attribute, in whichever of the four shapes its value asks for."""
    if isinstance(value, bool):
        return et.AttributeProto(name=name, bool_val=value)
    if isinstance(value, str):
        return et.AttributeProto(name=name, string_val=value)
    if isinstance(value, int):
        return et.AttributeProto(name=name, int64_val=value)
    return et.AttributeProto(name=name, int64_list=et.Int64List(values=tuple(value)))


def node(
    node_id: int,
    name: str,
    node_type: int,
    attributes: Mapping[str, bool | int | str | Iterable[int]],
    *,
    ctrl_deps: Iterable[int] = (),
    data_deps: Iterable[int] = (),
) -> et.Node:
    """One operation. Attribute order follows the mapping, so bytes stay stable."""
    built = et.Node(
        id=node_id,
        name=name,
        type=node_type,
        attr=[attribute(key, value) for key, value in attributes.items()],
    )
    built.ctrl_deps.extend(ctrl_deps)
    built.data_deps.extend(data_deps)
    return built


def process_group_node(node_id: int, name_to_ranks: Mapping[str, Iterable[int]]) -> et.Node:
    """The metadata node that declares a trace's process groups, each `pg_name` (an integer as
    text) and its GPUs, written as Chakra's converter writes PyTorch's `process_group:init` node
    and as ASTRA-sim reads it (`Workload::issue_pytorch_pg_metadata`): `inputs.values` is Python's
    `str` of a list holding one JSON text."""
    groups = [{"pg_name": name, "ranks": list(ranks)} for name, ranks in name_to_ranks.items()]
    built = et.Node(id=node_id, name="## process_group:init ##", type=et.METADATA_NODE)
    built.inputs.values = str([json.dumps(groups)])
    return built


class ProcessGroups:
    """The process groups of one workload. A group is its GPUs and a label, so two groups of the
    same GPUs under two labels stay two. `name` numbers them from 1 in the order they are first
    named; `0` is every GPU to ASTRA-sim and is never given out."""

    def __init__(self) -> None:
        self._group_to_name: dict[tuple[str, tuple[int, ...]], str] = {}

    def name(self, ranks: Iterable[int], label: str = "") -> str:
        """The `pg_name` of the group of `ranks` under `label`."""
        group = (label, tuple(ranks))
        return self._group_to_name.setdefault(group, str(len(self._group_to_name) + 1))

    def declare(self, nodes: Iterable[et.Node]) -> tuple[et.Node, ...]:
        """`nodes`, one GPU's, behind node 0, which declares every group named so far
        (`process_group_node`); `nodes` alone when no group was named."""
        if not self._group_to_name:
            return tuple(nodes)
        name_to_ranks = {name: ranks for (_, ranks), name in self._group_to_name.items()}
        return (process_group_node(0, name_to_ranks), *nodes)


def _encode_varint(value: int) -> bytes:
    encoded = bytearray()
    while True:
        payload = value & 0x7F
        value >>= 7
        encoded.append(payload | (0x80 if value else 0))
        if not value:
            return bytes(encoded)


_VERSION = "0.0.4"


def _trace_bytes(nodes: Iterable[et.Node]) -> bytes:
    """One rank's nodes as the varint-delimited message stream a trace file holds."""
    messages = [et.GlobalMetadata(version=_VERSION).SerializeToString()] + [
        node.SerializeToString() for node in nodes
    ]
    return b"".join(_encode_varint(len(message)) + message for message in messages)


def _converted(blocks: list[bytes]) -> OpGraphBytes:
    """Block g is GPU g's trace, converted by the `_pybind_bindings` extension."""
    if not blocks:
        raise ValueError("a workload must contain at least one trace")
    # Imported here: a tree with no extension built still imports this module, to build it.
    from ultrasim import _pybind_bindings

    stream = np.frombuffer(_pybind_bindings.convert_chakra(blocks), dtype=np.uint8)
    return OpGraphBytes(stream, len(blocks))


def read_corpus(prefix: Path | str) -> OpGraphBytes:
    """The files `<prefix>.<g>.et`, GPU g's, as the `OpGraph` the engine lowers; refused unless
    their GPUs are exactly 0 to one below the file count."""
    numbered = re.compile(re.escape(str(prefix)) + r"\.(\d+)" + re.escape(_SUFFIX))
    rank_to_path = {
        int(match.group(1)): Path(name)
        for name in glob.glob(glob.escape(str(prefix)) + ".*" + _SUFFIX)
        if (match := numbered.fullmatch(name))
    }
    if not rank_to_path or sorted(rank_to_path) != list(range(len(rank_to_path))):
        raise ValueError(
            f"{prefix}.<g>{_SUFFIX} names GPUs {sorted(rank_to_path)}, not exactly 0 to one below "
            f"their count"
        )
    return read_traces(rank_to_path[rank] for rank in range(len(rank_to_path)))


def read_traces(paths: Iterable[Path | str]) -> OpGraphBytes:
    """The named trace files as the `OpGraph` the engine lowers: the first is GPU 0's, the next
    GPU 1's."""
    return _converted([Path(path).read_bytes() for path in paths])


def write_corpus(rank_nodes: Sequence[Iterable[et.Node]], prefix: Path | str) -> None:
    """One file a GPU, `<prefix>.<g>.et` holding `rank_nodes[g]`; the prefix's directory is made.
    Nothing is checked here: the reader's conversion refuses a trace it cannot run."""
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    for rank, nodes in enumerate(rank_nodes):
        Path(f"{prefix}.{rank}{_SUFFIX}").write_bytes(_trace_bytes(nodes))
