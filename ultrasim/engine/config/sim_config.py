# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Immutable configuration shared by whole-graph simulation engines."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .device_protocol import DCQCN_PROTOCOL, require_non_negative_integer, require_positive_integer

if TYPE_CHECKING:
    from .physical_topology import PhysicalTopologyDocument, PhysicalTopologySpec


# UltraSim models no drop and no retransmission, so it runs only DCQCN over a network PFC
# keeps lossless; every other configuration is refused rather than defaulted.
only_configuration = "UltraSim runs only DCQCN with PFC armed"
config_format = "ultrasim.config.v1"


@dataclass(frozen=True)
class SimConfig:
    """Topology-independent configuration for one bounded simulation.

    A field belongs here when both engines read it. One only `MSKEngine` reads -- the
    depths of the arena it allocates -- is a keyword of that engine instead.
    """

    physical_topology: PhysicalTopologyDocument | PhysicalTopologySpec | None = None
    transport_profile: str = DCQCN_PROTOCOL.name
    # The declared profile's own settings block: the profile owns its type, its defaults and
    # its rules, and a simulation that leaves it out gets those defaults. A mapping -- what a
    # configuration file carries -- is read as that block's fields.
    transport_settings: object | None = None
    payload_mtu_bytes: int = 1000
    data_header_bytes: int = 52
    ack_wire_bytes: int = 60
    interframe_gap_ns: int = 0
    # `SwitchNode`'s and `NVSwitchNode`'s `AckHighPrio`. Cleared, a switch leaves an
    # acknowledgement on the data queue instead of queue zero, so it waits behind the data
    # already queued there and is admitted to the same egress backlog. A host NIC is not the
    # attribute's owner: `RdmaEgressQueue::GetNextQindex` serves its acknowledgement queue
    # first whatever this says.
    ack_high_priority: bool = False
    # `QbbNetDevice`'s `QbbEnabled`, which is always set: UltraSim models no drop, so it runs
    # only where the reference cannot drop either. The four settings below are the switch
    # memory `SwitchMmu` meters:
    # `buffer_size`, and the `reserve`, `resume_offset` and base `pfc_a_shift` its constructor
    # and SimAI's `common.h` fix. Per-port headroom and the per-port shift are not declared --
    # `common.h:861-868` derives both from the port's own rate and delay, and so does the
    # lowering.
    pfc_enabled: bool = True
    switch_buffer_bytes: int = 32 * 1024 * 1024
    switch_reserve_bytes: int = 4 * 1024
    switch_resume_offset_bytes: int = 3 * 1024
    pfc_threshold_shift: int = 3
    # The least launch latency a simulation's flows may take, in ns. The quantum is the least link
    # latency and at most this, so a workload whose flows launch faster than every wire runs by
    # naming it; None bounds nothing, and such a workload is refused.
    launch_latency_floor_ns: int | None = None
    # Whether a flow whose launch latency is below the quantum launches at the quantum instead of
    # being refused; the quantum stays the least link latency (and the floor, where named). A
    # flow lifted this way finishes at most (quantum - its latency) later.
    launch_latency_lift_to_quantum: bool = False
    # The ring collective's per-step cost, by NCCL protocol (LL, LL128, Simple) and by whether the
    # two ranks share a server: the profile's default is SimAI's Ring rows (`entry.h`'s NVLINK and
    # NET tables, "unit: nanoseconds"), so a config that declares nothing lowers as the ns-3
    # reference does; a config declares its own rows.
    ring_step_same_server_ns: tuple[int, int, int] = (7_200, 15_900, 11_800)
    ring_step_across_servers_ns: tuple[int, int, int] = (9_300, 18_000, 22_400)
    # NCCL's `baseLat`: what a collective pays once a rank before its first step, by protocol
    # and locality (NCCL `src/graph/tuning.cc`, `ncclTopoGetAlgoTime`: time = baseLat + nsteps
    # × hwLat + bytes / bw). SimAI's model folds it into the step, so the default is 0 and an
    # undeclared config reads as today.
    collective_base_latency_same_server_ns: tuple[int, int, int] = (0, 0, 0)
    collective_base_latency_across_servers_ns: tuple[int, int, int] = (0, 0, 0)
    # The direct realization's latency a flow (a one-stage collective: every participant to
    # every peer at once), by protocol and locality. SimAI charges it one ring step, so the
    # default is the ring rows and an undeclared config reads as today; a config declares
    # the measured one-stage all-reduce.
    direct_latency_same_server_ns: tuple[int, int, int] = (7_200, 15_900, 11_800)
    direct_latency_across_servers_ns: tuple[int, int, int] = (9_300, 18_000, 22_400)
    # NCCL's channel count for the node. Declared, the lowering chooses each collective's algorithm
    # and protocol as NCCL's tuner does, from NCCL 2.27.3's tuning tables carried in nccl_tuner.cc
    # and the machine section's own facts (the GPU-switch link's bandwidth and wire delay, the
    # ranks' GPU models' compute capabilities, the collective tables it names, which price each
    # call); absent, SimAI's size rule and the ring. The H20 NVSwitch configs declare 32,
    # NCCL_MAX_NCHANNELS.
    nccl_channels: int | None = None
    # Whether NCCL's tuner may choose NVLS; the H20 node's image sets NCCL_NVLS_ENABLE=0.
    nccl_nvls_enabled: bool = True
    # A collective across servers is tuned by NCCL's multi-node model, which reads three facts
    # NCCL's topology search sets and logs: the communicator's channel count (`<n> coll
    # channels`), and its ring and tree graphs (`Pattern <p>, nChannels <n>, bw <intra>/<inter>,
    # ... sameChannels <s>`), each a mapping of `pattern`, `channels`, `bw_intra_gbps`,
    # `bw_inter_gbps`, `same_channels` and `latency_inter_us` (the graph's `latencyInter`, which
    # NCCL does not log: its network transport's latency, 0 for NCCL's IB transport). They
    # describe the whole-node communicator of the machine; a collective across servers without
    # them is refused.
    nccl_net_channels: int | None = None
    nccl_net_graphs: Mapping | None = None
    # A cross-server Tree lowers each group of this many of a tree's channels as one channel:
    # NCCL's parts, chunks and units of the group summed, its flows at the group's summed rate,
    # so the unloaded all-reduce time stays and the flows and joins drop by the group size. The
    # merged head carries the group's network traffic, so a group is declared only while that
    # stays within the NIC's line rate. It divides the tree graph's channel count; 1 merges none.
    nccl_tree_merged_channels: int = 1
    # What the launch line sets in NCCL's environment, in NCCL's own grammar: `NCCL_ALGO` and
    # `NCCL_PROTO` restrict the tuner to the algorithms and protocols they enable, and
    # `NCCL_IB_QPS_PER_CONNECTION` is accepted only at "1". The profile holds what the image or
    # the machine fixes (`nccl_nvls_enabled`, the channel counts, the graphs); this holds what the
    # launch line sets.
    nccl_env: Mapping | None = None
    # The serving loop's engine instances on this machine (`declarations` in
    # `ultrasim.frontend.serving.loop`, which validates it). The lowering does not read it.
    serving: Mapping | None = None

    @classmethod
    def from_path(cls, path: str | Path) -> SimConfig:
        """A configuration file: its `format`, the machine it runs on as its `machine` section,
        and these fields."""
        path = Path(path).resolve()
        return cls.from_dict(json.loads(path.read_text()), path)

    @classmethod
    def from_dict(cls, declared: Mapping, origin: Path) -> SimConfig:
        """A configuration file's content; `origin`, the file it stands for, resolves the machine's
        `device_directory`."""
        from .physical_topology import load_physical_topology

        declared = dict(declared)
        declared_format = declared.pop("format", None)
        if declared_format != config_format:
            raise ValueError(f"{origin}: expected format {config_format}, got {declared_format!r}")
        if "physical_topology" in declared:
            raise ValueError(
                f"{origin}: physical_topology is not a configuration key: the file carries "
                "its machine as its `machine` section"
            )
        machine = declared.pop("machine", None)
        if machine is not None:
            declared["physical_topology"] = load_physical_topology(machine, origin)
        return cls(**declared)

    def __post_init__(self) -> None:
        if self.transport_profile != DCQCN_PROTOCOL.name:
            raise ValueError(
                f"transport_profile={self.transport_profile!r} is refused: {only_configuration}"
            )
        if not isinstance(self.pfc_enabled, bool):
            raise ValueError(f"pfc_enabled must be a bool, got {self.pfc_enabled!r}")
        if not isinstance(self.nccl_nvls_enabled, bool):
            raise ValueError(f"nccl_nvls_enabled must be a bool, got {self.nccl_nvls_enabled!r}")
        _resolve_transport_settings(self)
        _resolve_nccl_tuner(self)
        if self.physical_topology is not None:
            _require_physical_topology_input(self.physical_topology)
        require_positive_integer("payload_mtu_bytes", self.payload_mtu_bytes)
        require_non_negative_integer("data_header_bytes", self.data_header_bytes)
        require_positive_integer("ack_wire_bytes", self.ack_wire_bytes)
        require_non_negative_integer("interframe_gap_ns", self.interframe_gap_ns)
        _require_protocol_rows(self)
        if self.ack_wire_bytes != 60:
            raise ValueError("the first packet profile requires ack_wire_bytes=60")
        require_positive_integer("switch_buffer_bytes", self.switch_buffer_bytes)
        require_non_negative_integer("switch_reserve_bytes", self.switch_reserve_bytes)
        require_non_negative_integer("switch_resume_offset_bytes", self.switch_resume_offset_bytes)
        require_non_negative_integer("pfc_threshold_shift", self.pfc_threshold_shift)
        if self.launch_latency_floor_ns is not None:
            require_positive_integer("launch_latency_floor_ns", self.launch_latency_floor_ns)


def _require_protocol_rows(config: SimConfig) -> None:
    """Each per-protocol latency row holds one value a protocol, held as a tuple."""
    for name in (
        "ring_step_same_server_ns",
        "ring_step_across_servers_ns",
        "collective_base_latency_same_server_ns",
        "collective_base_latency_across_servers_ns",
        "direct_latency_same_server_ns",
        "direct_latency_across_servers_ns",
    ):
        rows = tuple(getattr(config, name))
        if len(rows) != 3:
            raise ValueError(f"{name} needs one value a protocol (LL, LL128, Simple), got {rows!r}")
        for value in rows:
            if name.startswith("collective_base_latency"):
                require_non_negative_integer(name, value)
            else:
                require_positive_integer(name, value)
        object.__setattr__(config, name, rows)


def _resolve_transport_settings(config: SimConfig) -> None:
    """Fill in, or read, the settings block the declared profile owns."""
    settings_type = DCQCN_PROTOCOL.settings_type
    settings = config.transport_settings
    if settings is None:
        settings = settings_type()
    elif isinstance(settings, Mapping):
        settings = settings_type(**settings)
    elif not isinstance(settings, settings_type):
        raise ValueError(
            f"the {config.transport_profile} profile takes "
            f"{settings_type.__name__} settings, got {settings!r}"
        )
    object.__setattr__(config, "transport_settings", settings)


def _resolve_nccl_tuner(config: SimConfig) -> None:
    """A declared channel count is a positive integer. Ring rows declared beside it (measured
    ones, `does_declare_ring_rows`) price a tuned ring's steps across servers in place of NCCL's
    tables; the tuner still chooses the algorithm, the protocol and the bandwidth, and prices
    Tree's steps itself. One server's tuned ring that a collective table prices refuses them. The
    multi-node facts and the launch environment are read only by the tuner, so they are refused
    without it."""
    if config.nccl_channels is None:
        for name in ("nccl_net_channels", "nccl_net_graphs", "nccl_env"):
            if getattr(config, name) is not None:
                raise ValueError(f"{name} is read by NCCL's tuner, which nccl_channels declares")
        return
    require_positive_integer("nccl_channels", config.nccl_channels)
    if config.nccl_net_channels is not None:
        require_positive_integer("nccl_net_channels", config.nccl_net_channels)
    require_positive_integer("nccl_tree_merged_channels", config.nccl_tree_merged_channels)
    if config.nccl_net_graphs is not None:
        object.__setattr__(config, "nccl_net_graphs", nccl_net_graphs(config.nccl_net_graphs))
    if config.nccl_env is not None:
        object.__setattr__(config, "nccl_env", dict(config.nccl_env))
        nccl_enable_masks(config.nccl_env)


_RING_ROWS = (
    "ring_step_same_server_ns",
    "ring_step_across_servers_ns",
    "collective_base_latency_same_server_ns",
    "collective_base_latency_across_servers_ns",
)


def does_declare_ring_rows(config: SimConfig) -> bool:
    """Whether `config` declares a ring row other than its default: the tuner then prices ring
    steps from the declared rows, not from NCCL's tables."""
    fields = type(config).__dataclass_fields__
    return any(tuple(getattr(config, name)) != fields[name].default for name in _RING_ROWS)


def _require_physical_topology_input(value: object) -> None:
    from .physical_topology import PhysicalTopologyDocument, PhysicalTopologySpec

    if isinstance(value, (str, Path)):
        raise TypeError(
            f"physical_topology={str(value)!r} is refused: a path to a machine document is not a "
            "form; a configuration file carries its machine as its `machine` section "
            "(SimConfig.from_path)"
        )
    if not isinstance(value, (PhysicalTopologyDocument, PhysicalTopologySpec)):
        raise TypeError(
            "physical_topology must be a PhysicalTopologyDocument "
            f"or PhysicalTopologySpec; got {type(value).__name__}"
        )


# NCCL 2.27.3's names, in its own index order (`ncclFuncStr` over its tuned functions,
# `ncclAlgoStr`, `ncclProtoStr`): an enable mask's bit k is element k.
NCCL_FUNCTIONS = ("Broadcast", "Reduce", "AllGather", "ReduceScatter", "AllReduce")
NCCL_ALGORITHMS = ("Tree", "Ring", "CollNetDirect", "CollNetChain", "NVLS", "NVLSTree", "PAT")
NCCL_PROTOCOLS = ("LL", "LL128", "Simple")
_NCCL_ENV_KEYS = ("NCCL_ALGO", "NCCL_PROTO", "NCCL_IB_QPS_PER_CONNECTION")
# `NCCL_TOPO_PATTERN_*`: a ring graph's pattern, and the tree patterns.
_RING_PATTERN = 4
_TREE_PATTERNS = (1, 2, 3)
_GRAPH_FIELDS = (
    "pattern",
    "channels",
    "bw_intra_gbps",
    "bw_inter_gbps",
    "same_channels",
    "latency_inter_us",
)
# The (library, version) pairs whose multi-node decisions NCCL's tuner reproduces: the NCCL 2.27.3
# code it ports, and TCCL 2.28.7, the vendor build of NCCL whose logged tables and decisions its
# tests check. A machine's `collective_library` outside these is refused where the tuner runs.
NCCL_TUNER_LIBRARIES = (("NCCL", "2.27.3"), ("TCCL", "2.28.7"))


def nccl_enable_masks(nccl_env: Mapping) -> tuple[tuple[int, int, bool], ...]:
    """NCCL's `algoEnable` and `protoEnable` under `nccl_env`, one (algorithm bits, protocol bits,
    whether `NCCL_PROTO` sets them) a function of `NCCL_FUNCTIONS`. Unset, NCCL enables every
    algorithm and protocol, LL128 by its default rule, which the tuner applies. Raises `ValueError`
    for a key no modelled setting reads, for `NCCL_NVLS_ENABLE` (the profile's `nccl_nvls_enabled`),
    for `NCCL_IB_QPS_PER_CONNECTION` other than "1", and for a value NCCL's parser refuses."""
    for key, value in nccl_env.items():
        if key == "NCCL_NVLS_ENABLE":
            raise ValueError(
                "nccl_env sets NCCL_NVLS_ENABLE, which the image fixes: the profile declares it as "
                "nccl_nvls_enabled"
            )
        if key not in _NCCL_ENV_KEYS:
            raise ValueError(
                f"nccl_env sets {key}, which no modelled NCCL setting reads; it takes "
                f"{', '.join(_NCCL_ENV_KEYS)}"
            )
        if not isinstance(value, str):
            raise ValueError(f"nccl_env {key} must be a string, as NCCL reads it; got {value!r}")
    queue_pairs = nccl_env.get("NCCL_IB_QPS_PER_CONNECTION", "1")
    if queue_pairs != "1":
        raise ValueError(
            f"nccl_env NCCL_IB_QPS_PER_CONNECTION={queue_pairs!r} is refused: one QP a connection "
            "is modelled"
        )
    algorithms = _parse_nccl_list("NCCL_ALGO", nccl_env.get("NCCL_ALGO"), NCCL_ALGORITHMS)
    protocols = _parse_nccl_list("NCCL_PROTO", nccl_env.get("NCCL_PROTO"), NCCL_PROTOCOLS)
    return tuple(
        (
            _build_every_mask(NCCL_ALGORITHMS) if algorithm_mask is None else algorithm_mask,
            _build_every_mask(NCCL_PROTOCOLS) if protocol_mask is None else protocol_mask,
            protocol_mask is not None,
        )
        for algorithm_mask, protocol_mask in zip(algorithms, protocols)
    )


def _build_every_mask(elements: tuple[str, ...]) -> int:
    return (1 << len(elements)) - 1


def _parse_nccl_list(name: str, text: str | None, elements: tuple[str, ...]) -> list[int | None]:
    """NCCL's `parseList`: `[prefix:][^]element,...` entries split by `;`, a prefix a function
    name and only the first entry without one; `^` enables all but the listed elements. One bit
    mask a function, None for a function no entry sets, names compared without case."""
    masks: list[int | None] = [None] * len(NCCL_FUNCTIONS)
    if text is None:
        return masks
    entries = [entry for entry in text.split(";") if entry]
    if not entries:
        raise ValueError(f"nccl_env {name}={text!r} names no element")
    for position, entry in enumerate(entries):
        parts = [part for part in entry.split(":") if part]
        if len(parts) == 1 and position != 0:
            raise ValueError(
                f"nccl_env {name}={text!r}: every entry but the first needs a function prefix"
            )
        prefix, element_list = (None, parts[0]) if len(parts) == 1 else (parts[0], parts[1])
        functions = [
            index
            for index, function in enumerate(NCCL_FUNCTIONS)
            if prefix is None or prefix.lower() == function.lower()
        ]
        if not functions:
            raise ValueError(
                f"nccl_env {name}={text!r}: {prefix!r} is none of {', '.join(NCCL_FUNCTIONS)}"
            )
        mask = _nccl_element_mask(f"nccl_env {name}={text!r}", element_list, elements)
        for index in functions:
            masks[index] = mask
    return masks


def _nccl_element_mask(named: str, element_list: str, elements: tuple[str, ...]) -> int:
    """One entry's elements as a bit mask: the listed ones, or with a leading `^` all but them."""
    lowered = [element.lower() for element in elements]
    enabling = not element_list.startswith("^")
    listed = 0
    for token in element_list.removeprefix("^").split(","):
        if not token:
            continue
        if token.lower() not in lowered:
            raise ValueError(f"{named}: {token!r} is none of {', '.join(elements)}")
        listed |= 1 << lowered.index(token.lower())
    return listed if enabling else _build_every_mask(elements) & ~listed


def nccl_net_graphs(declared: Mapping) -> dict:
    """The declared `ring` and `tree` graphs, each with every field of `_GRAPH_FIELDS`: the five
    NCCL logs, and `latency_inter_us`, the graph's `latencyInter` (the latency its network transport
    reports, which NCCL adds to each step across servers and twice to a Simple one; NCCL's own IB
    transport reports 0, and NCCL does not log it). Raises `ValueError` for a missing or extra
    graph or field, a ring pattern other than NCCL's ring (4), a tree pattern other than its trees
    (1, 2, 3), a channel count that is not a positive integer, a bandwidth that is not a positive
    number, `same_channels` that is not a bool, or a negative `latency_inter_us`."""
    if not isinstance(declared, Mapping) or sorted(declared) != ["ring", "tree"]:
        raise ValueError(f"nccl_net_graphs declares the ring and tree graphs; got {declared!r}")
    graphs = {}
    for name, patterns in (("ring", (_RING_PATTERN,)), ("tree", _TREE_PATTERNS)):
        graph = declared[name]
        if not isinstance(graph, Mapping) or sorted(graph) != sorted(_GRAPH_FIELDS):
            raise ValueError(
                f"nccl_net_graphs {name} declares {', '.join(_GRAPH_FIELDS)}; got {graph!r}"
            )
        if graph["pattern"] not in patterns or isinstance(graph["pattern"], bool):
            raise ValueError(
                f"nccl_net_graphs {name} pattern must be one of {patterns}; got "
                f"{graph['pattern']!r}"
            )
        require_positive_integer(f"nccl_net_graphs {name} channels", graph["channels"])
        for field_name in ("bw_intra_gbps", "bw_inter_gbps"):
            value = graph[field_name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(
                    f"nccl_net_graphs {name} {field_name} must be a positive number; got {value!r}"
                )
        if not isinstance(graph["same_channels"], bool):
            raise ValueError(
                f"nccl_net_graphs {name} same_channels must be a bool; got "
                f"{graph['same_channels']!r}"
            )
        latency = graph["latency_inter_us"]
        if isinstance(latency, bool) or not isinstance(latency, (int, float)) or latency < 0:
            raise ValueError(
                f"nccl_net_graphs {name} latency_inter_us must be a non-negative number; got "
                f"{latency!r}"
            )
        graphs[name] = {field_name: graph[field_name] for field_name in _GRAPH_FIELDS}
    return graphs
