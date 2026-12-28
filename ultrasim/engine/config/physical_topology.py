# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Declare a physical topology, which the library reads.

A builder's parameters or a config file's machine section go into `libmsk.so` and the fabric's
columns come back. What stays here is the declaration surface -- the two element
types a caller writes out, the builders that name a shape, and the loader of a machine section
-- and the marshalling that hands one over; nothing here visits a declared node or link.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ultrasim.engine.lowering import library
from ultrasim.machine_profile import build_gpu_to_model, check_accelerators_form

from .device_protocol import SCALE_UP_LINK_KIND, get_node_types


class PhysicalNode(NamedTuple):
    """A GPU or switch declared by a physical topology."""

    id: int
    type: str
    server: int | None = None


class PhysicalLink(NamedTuple):
    """One undirected physical link with a declared rate and wire delay."""

    src: int
    dst: int
    kind: str
    bandwidth: str
    latency: str


@dataclass(frozen=True)
class PhysicalTopologySpec:
    """A validated declaration, as the canonical machine document it lowers from."""

    text: str


@dataclass(frozen=True)
class ExplicitTopologyBuilder:
    """Build a topology spec from explicit nodes, switches, and links."""

    nodes: tuple[PhysicalNode, ...]
    switch_ids: tuple[int, ...]
    links: tuple[PhysicalLink, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "switch_ids", tuple(self.switch_ids))
        object.__setattr__(self, "links", tuple(self.links))

    def build(self) -> PhysicalTopologySpec:
        return _spec(
            library.TOPOLOGY_EXPLICIT,
            tuple(node._asdict() for node in self.nodes),
            numbers=self.switch_ids,
            node_text=library.text_table(self.nodes, 3),
            link_text=library.text_table(self.links, 5),
        )


@dataclass(frozen=True)
class SingleSwitchBuilder:
    """Build a rank-ordered GPU topology attached to one leaf switch."""

    rank_count: int = 4
    link_bandwidth: str = "100Gbps"
    link_latency: str = "1us"

    def build(self) -> PhysicalTopologySpec:
        return _spec(
            library.TOPOLOGY_SINGLE_SWITCH,
            numbers=(self.rank_count,),
            link_text=library.text_table(((self.link_bandwidth, self.link_latency),), 2),
        )


@dataclass(frozen=True)
class ClosTopologyBuilder:
    """Build a rank-ordered leaf-spine Clos topology."""

    ranks_per_leaf: tuple[int, ...] = (2, 2)
    spine_count: int = 1
    gpu_leaf_bandwidth: str = "100Gbps"
    gpu_leaf_latency: str = "1us"
    leaf_spine_bandwidth: str = "50Gbps"
    leaf_spine_latency: str = "1us"

    def __post_init__(self) -> None:
        object.__setattr__(self, "ranks_per_leaf", tuple(self.ranks_per_leaf))

    def build(self) -> PhysicalTopologySpec:
        if not self.ranks_per_leaf:
            raise ValueError("ranks_per_leaf must not be empty")
        populations = np.asarray(self.ranks_per_leaf)
        if populations.dtype.kind != "i":
            raise ValueError("ranks_per_leaf entry must be an integer")
        return _spec(
            library.TOPOLOGY_CLOS,
            numbers=np.concatenate(([self.spine_count], populations)),
            link_text=library.text_table(
                (
                    (
                        self.gpu_leaf_bandwidth,
                        self.gpu_leaf_latency,
                        self.leaf_spine_bandwidth,
                        self.leaf_spine_latency,
                    ),
                ),
                4,
            ),
        )


class JSONTopologyLoader:
    """Read and write validated topology specs in the canonical JSON schema."""

    @classmethod
    def loads(cls, text: str) -> PhysicalTopologySpec:
        return _spec(library.TOPOLOGY_DOCUMENT, json.loads(text)["topology"]["nodes"], source=text)

    @classmethod
    def dumps(cls, spec: PhysicalTopologySpec) -> str:
        return spec.text


@dataclass(frozen=True)
class PhysicalTopologyDocument:
    """One validated topology: its provenance, and the fabric's columns.

    The columns are the library's own answer, in the order `ultrasim_lower_fabric` takes
    them: the five link columns, then the five node columns.
    """

    path: Path | None
    text: str
    sha256: str
    link_columns: tuple[np.ndarray, ...]
    node_columns: tuple[np.ndarray, ...]
    switch_ids: np.ndarray
    gpu_ids: np.ndarray
    gpu_servers: np.ndarray

    @property
    def gpu_count(self) -> int:
        return int(self.gpu_ids.size)

    @property
    def server_gpu_counts(self) -> tuple[int, ...]:
        """Each server's GPU count, the servers in the order of their first rank; servers may hold
        unequal counts."""
        _, first_rank, counts = np.unique(self.gpu_servers, return_index=True, return_counts=True)
        return tuple(counts[np.argsort(first_rank)].tolist())

    @property
    def server_count(self) -> int:
        return len(self.server_gpu_counts)

    @property
    def gpus_per_server(self) -> int:
        """The one GPU count every server holds; `ValueError` on servers of unequal counts."""
        counts = set(self.server_gpu_counts)
        if len(counts) != 1:
            raise ValueError(
                f"servers hold unequal GPU counts {list(self.server_gpu_counts)}; no one GPU "
                f"count a server"
            )
        return counts.pop()

    @property
    def link_count(self) -> int:
        return int(self.link_columns[0].size)

    @property
    def node_count(self) -> int:
        return int(self.node_columns[0].size)


def canonicalize_physical_topology(
    spec: PhysicalTopologySpec,
) -> PhysicalTopologyDocument:
    """Validate a spec and wrap its deterministic canonical JSON representation."""
    if not isinstance(spec, PhysicalTopologySpec):
        raise TypeError(
            "canonical topology input must be a PhysicalTopologySpec; " f"got {type(spec).__name__}"
        )
    return _document(spec.text, path=None)


def load_physical_topology(section: dict, path: Path) -> PhysicalTopologyDocument:
    """Validate the `machine` section of the configuration file at `path`, each GPU node's GPU model
    included (`build_gpu_to_model`), its device directory (`topology.device_directory`) a path
    relative to that file, carried as an absolute one."""
    topology = section.get("topology")
    if isinstance(topology, dict) and "device_directory" in topology:
        directory = str(path.parent / topology["device_directory"])
        section = {**section, "topology": {**topology, "device_directory": directory}}
    try:
        check_accelerators_form(section)
        document = _document(json.dumps(section), path=path)
        build_gpu_to_model(section)
        return document
    except ValueError as exc:
        raise ValueError(f"invalid machine section in {path}: {exc}") from exc


def resolve_physical_topology(
    value: PhysicalTopologyDocument | PhysicalTopologySpec,
) -> PhysicalTopologyDocument:
    """Resolve a loaded document or a programmatic topology spec."""
    if isinstance(value, PhysicalTopologyDocument):
        return value
    if isinstance(value, PhysicalTopologySpec):
        return canonicalize_physical_topology(value)
    raise TypeError(
        "topology must be a PhysicalTopologyDocument or a PhysicalTopologySpec; "
        f"got {type(value).__name__}"
    )


def _vocabulary(nodes: tuple = (), directory: str | None = None) -> tuple:
    """Each node type's device number and three properties (`does_mark_ecn`, `does_send_pfc`,
    `can_be_spine`), a custom type's as its descriptor declares it, and the scale-up tier's link
    kind.

    The vocabulary is `device_protocol`'s, handed over on every call, so a node type added
    there needs no second list in the library.
    """
    names, values = zip(
        *(
            (
                name,
                (
                    node_type.device.kind,
                    node_type.does_mark_ecn,
                    node_type.does_send_pfc,
                    node_type.can_be_spine,
                ),
            )
            for name, node_type in sorted(get_node_types(nodes, directory).items())
        )
    )
    encoded = np.ascontiguousarray(np.asarray(names, dtype=np.bytes_))
    return (
        encoded.view(np.uint8).reshape(-1),
        len(names),
        encoded.itemsize,
        np.asarray(values, dtype=np.int64).reshape(-1),
        np.frombuffer(SCALE_UP_LINK_KIND.encode("utf-8"), dtype=np.uint8),
    )


def _create_topology(kind: int, nodes: tuple = (), directory: str | None = None, **declaration):
    return library.create_topology(kind, _vocabulary(nodes, directory), **declaration)


def _spec(kind: int, nodes: tuple = (), **declaration) -> PhysicalTopologySpec:
    return PhysicalTopologySpec(_create_topology(kind, nodes, **declaration).document())


def _document(text: str, path: Path | None) -> PhysicalTopologyDocument:
    declared = json.loads(text)["topology"]
    topology = _create_topology(
        library.TOPOLOGY_DOCUMENT, declared["nodes"], declared.get("device_directory"), source=text
    )
    return PhysicalTopologyDocument(
        path=path,
        text=text,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        link_columns=tuple(
            topology.section(column)
            for column in range(library.LINK_SOURCE_ID, library.LINK_SCALE_UP + 1)
        ),
        node_columns=tuple(
            topology.section(column)
            for column in range(library.TOPOLOGY_NODE_ID, library.TOPOLOGY_CAN_NODE_BE_SPINE + 1)
        ),
        switch_ids=topology.section(library.SWITCH_IDS),
        gpu_ids=topology.section(library.GPU_IDS),
        gpu_servers=topology.section(library.GPU_SERVERS),
    )
