# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One workload and its configuration, the columns it lowers to, and the backend it runs on.

Nothing here depends on GPU allocation, queue arrival, or worker order.

The lowering itself runs in `libmsk.so`: the workload's `OpGraph` bytes, the declared
placement and the fabric's columns go in, and the program's columns come back. What
stays here is what names a Python object -- the topology overlay, the congestion rule,
and the program those columns are assembled into. An operation is named by its rank and
its position in that rank's list.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, fields

import numpy as np

from ultrasim.engine.config.collective import MEMBUS_TICK_NS, NCCL_PROTOCOL_MAX_BYTES
from ultrasim.engine.config.device_protocol import (
    FABRIC_SWITCH,
    NV_SWITCH,
    CongestionRule,
    build_congestion_rule,
)
from ultrasim.engine.config.physical_topology import (
    PhysicalTopologyDocument,
    resolve_physical_topology,
)
from ultrasim.engine.config.sim_config import (
    NCCL_TUNER_LIBRARIES,
    SimConfig,
    does_declare_ring_rows,
    nccl_enable_masks,
)
from ultrasim.engine.config.topology import (
    DESTINATION_PORT,
    ENDPOINT_ADDRESS_BASE,
    ENDPOINT_ADDRESS_STRIDE,
    SOURCE_PORT_BASE,
    SOURCE_PORT_SPAN,
)
from ultrasim.engine.simulation.launch import MSKEngine
from ultrasim.engine.simulation.sim_timeline import SimTimeline
from ultrasim.machine_profile import build_gpu_to_model
from ultrasim.paths import data_dir

from . import library
from .op_graph import OpGraphBytes
from .program_types import (
    Csr,
    DirectedLinkDeclaration,
    FlowDeclaration,
    OperationKind,
    ProgramError,
    RowTable,
    SwitchMemoryDeclaration,
    _are_columns_equal,
    _row_column,
)

# The words of one row of the lowering's `tuner_choices` (`TUNER_CHOICE_WORDS`).
TUNER_CHOICE_WORDS = 9

# Held while a launch is lowered and executed in this process: neither is shown safe from several
# threads at once, and a simulation's task threads may each launch here.
in_process_launch_lock = threading.Lock()


@dataclass(frozen=True, eq=False)
class SimProgram:
    """What is simulated, apart from what simulates it.

    A program is compiled from a workload and a configuration and carries the columns they
    lower to, and runs on any engine with `simulate(program, config)`, the kernel's by
    default. The columns are one immutable
    executable with no global event list and no precomputed schedule.
    """

    workload: OpGraphBytes = field(compare=False)
    config: SimConfig = field(compare=False)
    world_size: int = 0
    # The library's int64 columns, one entry an operation; a reader that needs one
    # `OperationKind` builds that one.
    op_ranks: np.ndarray = ()
    # Each operation's position in its rank's list; a wait or a join the lowering made takes a
    # position after every one of the list's.
    op_positions: np.ndarray = ()
    op_duration_ns: np.ndarray = ()
    predecessor_counts: np.ndarray = ()
    successors: Csr = Csr((), ())
    initial_ready: np.ndarray = ()
    op_kinds: np.ndarray = ()
    # A collective wait starts from its control dependencies and completes from
    # the named rank-local outputs, so its targets are a second input set rather
    # than more predecessors. `waiters` is the same joins read from the other end,
    # which is the form the kernel and both engines index.
    wait_targets: Csr = Csr((), ())
    waiters: Csr = Csr((), ())
    flows: tuple[FlowDeclaration, ...] = ()
    directed_links: tuple[DirectedLinkDeclaration, ...] = ()
    # Nodes are ranks below `world_size` and switches above it. A packet's route
    # is a link sequence indexed by its own identity, so a hop is a table read
    # rather than a topology search.
    node_count: int = 0
    # The net device each node runs, as the device ABI's kind index. Only the
    # fabric switch carries the MMU that marks, so the egress site reads this
    # rather than comparing a node id against the world size.
    node_device_kinds: np.ndarray = ()
    routes: Csr = Csr((), ())
    # Each route's own first link, which the lowering knows and the kernel would otherwise
    # re-derive on every send.
    route_first_links: tuple[int, ...] = ()
    # The equal-cost egress every route was hashed over, as one CSR the reference's own
    # `node * rank_count + rank` indexes, kept because it forwards from this table rather
    # than from a route.
    nexthops: Csr = Csr((), ())
    payload_mtu_bytes: int = 0
    data_header_bytes: int = 0
    ack_wire_bytes: int = 0
    # Whether a switch's egress serves acknowledgements ahead of data, which is the
    # `AckHighPrio` attribute the config declares.
    ack_high_priority: bool = True
    # The switch memory the scenario declares, or None where `QbbEnabled` is clear and no
    # port meters anything.
    switch_memory: SwitchMemoryDeclaration | None = None
    # SimAI's `maxBdp`: the one window every queue pair holds where the congestion rule declares
    # one.
    largest_pair_bdp_bytes: int = 0
    packet_capacity: int = 0
    congestion: CongestionRule | None = None
    # A ring's rank talks to one peer over one connection, so its steps to that peer leave in
    # release order and one of them is on the wire at a time, which is NCCL's transport. The
    # lowering always sets it; zero restores the queue pair a step the reference generator opens
    # per send, and is a diagnostic rather than a fixture setting.
    steps_ride_one_peer_connection: int = 1
    # How many peer connections the ring collectives named, one per (source rank, destination
    # rank, channel). It sizes the arena section their in-flight step and waiting chain live in.
    peer_connection_count: int = 0
    # The tuner's choice a collective, a row of (kind, bytes, participants, algorithm, protocol,
    # realization, servers, channels, chosen by) as the lowering's `tuner_choices` names them;
    # without the tuner block only vLLM's all-reduces have one.
    tuner_choices: np.ndarray = field(default=(), compare=False)
    # The lowering these columns were read off, which the sim image build reads in place; it is
    # freed with the last program holding it.
    lowered: library.Lowered | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        """The shapes the columns must agree on, which is all Python still checks.

        Everything a check used to visit row by row -- the routes, the flows and the
        graph -- is `libmsk.so`'s own output, and it refuses
        what it reads rather than derives before it returns these columns.
        """
        if self.world_size < 2:
            raise ProgramError(
                f"a distributed workload needs at least two ranks, got {self.world_size}"
            )
        operation_count = len(self.op_ranks)
        if operation_count == 0:
            raise ProgramError("the program declares no operations")
        for name in (
            "op_positions",
            "op_duration_ns",
            "predecessor_counts",
            "op_kinds",
            "wait_targets",
            "waiters",
        ):
            if len(getattr(self, name)) != operation_count:
                raise ProgramError(f"{name} does not cover every operation")
        if len(self.successors) != operation_count:
            raise ProgramError("successor offsets do not cover every operation")
        self._validate_transport()

    def __eq__(self, other) -> bool:
        if not isinstance(other, SimProgram):
            return NotImplemented
        return all(
            _are_columns_equal(getattr(self, column.name), getattr(other, column.name))
            for column in fields(self)
            if column.compare
        )

    @classmethod
    def compile(
        cls,
        workload: OpGraphBytes,
        config: SimConfig,
    ) -> "SimProgram":
        """The only public way to a program: compiling a workload is lowering it."""
        if not isinstance(workload, OpGraphBytes):
            raise TypeError("workload must be OpGraphBytes")
        if not isinstance(config, SimConfig):
            raise TypeError("config must be SimConfig")

        document = (
            resolve_physical_topology(config.physical_topology)
            if config.physical_topology is not None
            else None
        )
        rank_servers = _EMPTY if document is None else document.gpu_servers
        with library.raise_refusals_as_errors():
            lowered = library.lower_workload(
                workload.stream,
                rank_servers,
                np.asarray(config.ring_step_same_server_ns, dtype=np.int64),
                np.asarray(config.ring_step_across_servers_ns, dtype=np.int64),
                np.asarray(config.collective_base_latency_same_server_ns, dtype=np.int64),
                np.asarray(config.collective_base_latency_across_servers_ns, dtype=np.int64),
                np.asarray(config.direct_latency_same_server_ns, dtype=np.int64),
                np.asarray(config.direct_latency_across_servers_ns, dtype=np.int64),
                _nccl_tuner_words(config, document),
                *_collective_tables(document),
                np.asarray(NCCL_PROTOCOL_MAX_BYTES, dtype=np.int64),
                MEMBUS_TICK_NS,
            )
        return _assembled_program(lowered, workload, config, document)

    def simulate(self, engine=None) -> SimTimeline:
        if engine is None:
            engine = MSKEngine()
        return engine.simulate(self, self.config)

    def _validate_transport(self) -> None:
        if not self.flows:
            if self.congestion is not None:
                raise ProgramError("a congestion rule needs a flow to govern")
            return
        if not self.directed_links:
            raise ProgramError("a flow needs a directed link in each direction")
        if self.node_count < self.world_size:
            raise ProgramError(
                "the node set must contain every rank: "
                f"node_count={self.node_count}, world_size={self.world_size}"
            )
        if len(self.node_device_kinds) != self.node_count:
            raise ProgramError(
                "every node must declare the net device it runs: "
                f"{len(self.node_device_kinds)} kinds over "
                f"{self.node_count} nodes"
            )
        if self.payload_mtu_bytes < 1:
            raise ProgramError("a flow needs a positive payload MTU")
        if self.data_header_bytes < 0 or self.ack_wire_bytes < 1:
            raise ProgramError("packet wire sizes must be positive")
        expected_routes = 2 * self.flow_count
        if len(self.routes) != expected_routes:
            raise ProgramError("route offsets do not cover one route per flow direction")
        if len(self.route_first_links) != expected_routes:
            raise ProgramError("route first links must name one link per route")
        self._validate_scale_up()

    def _validate_scale_up(self) -> None:
        """The sim image pairs a GPU's ports through its one NVSwitch, so a chain of
        NVSwitches or a node on two of them is refused rather than resolved."""
        kinds = np.asarray(self.node_device_kinds, dtype=np.int64)
        sources = _row_column(self.directed_links, "source_node")
        destinations = _row_column(self.directed_links, "destination_node")
        climbers = sources[kinds[destinations] == NV_SWITCH.kind]
        nested = climbers[kinds[climbers] == NV_SWITCH.kind]
        if nested.size:
            raise ProgramError(
                "a scale-up link must not leave an NVSwitch: " f"{sorted(set(nested.tolist()))}"
            )
        crowded, counts = np.unique(climbers, return_counts=True)
        if (counts > 1).any():
            raise ProgramError(
                "a node must declare at most one scale-up link: " f"{crowded[counts > 1].tolist()}"
            )

    def route(self, route_index: int) -> tuple[int, ...]:
        return self.routes.row(route_index)

    def route_hops(self, route_index: int) -> int:
        return self.routes.offsets[route_index + 1] - self.routes.offsets[route_index]

    @property
    def route_offsets(self) -> tuple[int, ...]:
        return self.routes.offsets

    @property
    def route_links(self) -> tuple[int, ...]:
        return self.routes.indices

    @property
    def operation_count(self) -> int:
        return len(self.op_ranks)

    @property
    def link_count(self) -> int:
        return len(self.directed_links)

    @property
    def flow_count(self) -> int:
        return len(self.flows)

    def __repr__(self) -> str:
        """The lowered workload."""
        kinds = np.bincount(
            np.asarray(self.op_kinds, dtype=np.int64), minlength=max(OperationKind) + 1
        )
        collectives = sum(
            int(kinds[kind])
            for kind in OperationKind
            if kind
            not in (OperationKind.COMPUTE, OperationKind.COLLECTIVE_WAIT, OperationKind.HOST)
        )
        return "\n".join(
            [
                "SimProgram(",
                f"  ranks          = {self.world_size}",
                f"  operations     = {self.operation_count:,}  ({kinds[OperationKind.COMPUTE]:,} "
                f"compute, {collectives:,} collective, "
                f"{kinds[OperationKind.COLLECTIVE_WAIT]:,} wait)",
                f"  flows          = {self.flow_count:,}  (each the data one rank sends another "
                "in a collective)",
                f"  links          = {self.link_count:,}  (directed, between {self.node_count:,} "
                "GPUs and switches)",
                ")",
            ]
        )

    @property
    def flow_rates(self) -> np.ndarray:
        """Each flow's declared rate."""
        return _row_column(self.flows, "rate_bps")

    @property
    def congestion_timer_events(self) -> int:
        if self.congestion is None:
            return 0
        return self.congestion.congestion_timer_events(self.flow_count)

    @property
    def packet_offsets(self) -> tuple[int, ...]:
        """Where each flow's packets begin, as a prefix sum over its own count.

        `GetNxtPacket` cuts `min(mtu, bytes_left)` off a flow until nothing
        is left, so the count is a function of the payload and the MTU alone.
        """
        payload_bytes = _row_column(self.flows, "payload_bytes")
        packet_counts = -(-payload_bytes // self.payload_mtu_bytes)
        offsets = np.zeros(len(payload_bytes) + 1, dtype=np.int64)
        np.cumsum(packet_counts, out=offsets[1:])
        return offsets

    @property
    def data_packet_count(self) -> int:
        return int(self.packet_offsets[-1])

    @property
    def required_packets(self) -> int:
        """One cumulative acknowledgement per data packet.

        `ReceiveUdp` resets the receiver's milestone on every data packet, so at
        `ack_interval_bytes` 1 every in-order packet is acknowledged on its own.
        """
        return 2 * self.data_packet_count

    @property
    def total_packet_hops(self) -> int:
        payload_bytes = _row_column(self.flows, "payload_bytes")
        packet_counts = -(-payload_bytes // self.payload_mtu_bytes)
        route_hop_counts = np.diff(np.asarray(self.routes.offsets, dtype=np.int64))
        hops_per_flow = route_hop_counts[0::2] + route_hop_counts[1::2]
        return int(np.sum(packet_counts * hops_per_flow))

    @property
    def relay_count(self) -> int:
        """Hops that start at a transit node rather than at the packet's source."""
        return self.total_packet_hops - self.required_packets

    @property
    def wait_join_counts(self) -> np.ndarray:
        """A wait completes once its own start and every named output arrive.

        Counting the start as one input is what keeps launch, wait start and wait
        completion three separate observations whichever order they occur in.
        """
        joins = 1 + np.diff(np.asarray(self.wait_targets.offsets, dtype=np.int64))
        return np.where(self.op_kinds == int(OperationKind.COLLECTIVE_WAIT), joins, 0)

    @property
    def output_arrival_counts(self) -> np.ndarray:
        """How many arrivals and sends each collective launch's rank-local output waits on.

        An arrival counts on the receiving rank's launch and a last packet sent on the
        sending rank's, so the wait signals at zero once both of its rank's sides are done.
        """
        outputs = np.concatenate(
            (
                _row_column(self.flows, "output_operation"),
                _row_column(self.flows, "sent_operation"),
            )
        )
        return np.bincount(outputs[outputs >= 0], minlength=self.operation_count)


def _assembled_program(
    lowered: library.Lowered,
    workload: OpGraphBytes,
    config: SimConfig,
    document: PhysicalTopologyDocument | None,
) -> SimProgram:
    world_size = workload.rank_count
    moves_bytes = bool(lowered.section_size(library.FLOW_FIELDS))
    congestion = None
    if moves_bytes:
        if document is None:
            raise ProgramError("a workload that moves bytes requires a physical_topology")
        congestion = build_congestion_rule(config)
    # A program with no flows still takes its quantum from the declared fabric's links.
    if document is not None:
        # NCCL's NIC choice first: the fabric adds the NIC ports it routes over.
        plan = nic_plan(document, config)
        if plan is not None:
            with library.raise_refusals_as_errors():
                lowered.set_nic_plan(*plan)
        with library.raise_refusals_as_errors():
            lowered.lower_fabric(*_topology_columns(document, world_size, config))
    with library.raise_refusals_as_errors():
        lowered.lower_program(_transport_settings(config, congestion))

    scalars = lowered.section(library.SCALARS).tolist()
    flows = lowered.section(library.FLOW_FIELDS).reshape(11, -1)
    op_ranks = lowered.section(library.OP_RANK)
    predecessor_counts = lowered.section(library.PREDECESSOR_COUNTS)
    successor_offsets = lowered.section(library.SUCCESSOR_OFFSETS)
    successor_indices = lowered.section(library.SUCCESSOR_INDICES)
    route_offsets = lowered.section(library.ROUTE_OFFSETS)
    route_links = lowered.section(library.ROUTE_LINKS)
    directed_links = RowTable(
        DirectedLinkDeclaration,
        lowered.section(library.LINK_FIELDS).reshape(6, -1),
    )
    node_device_kinds = lowered.section(library.NODE_DEVICE_KINDS)
    flow_rows = RowTable(FlowDeclaration, flows)

    return SimProgram(
        workload=workload,
        config=config,
        world_size=world_size,
        op_ranks=op_ranks,
        op_positions=lowered.section(library.OP_POSITION),
        op_duration_ns=lowered.section(library.OP_DURATION_NS),
        predecessor_counts=predecessor_counts,
        successors=Csr(successor_offsets, successor_indices),
        initial_ready=np.flatnonzero(predecessor_counts == 0),
        op_kinds=lowered.section(library.OP_KIND),
        wait_targets=Csr(
            lowered.section(library.WAIT_OFFSETS),
            lowered.section(library.WAIT_INDICES),
        ),
        waiters=Csr(
            lowered.section(library.WAITER_OFFSETS),
            lowered.section(library.WAITER_INDICES),
        ),
        flows=flow_rows,
        directed_links=directed_links,
        node_count=scalars[library.NODE_COUNT],
        node_device_kinds=node_device_kinds,
        routes=Csr(route_offsets, route_links),
        route_first_links=route_links[route_offsets[:-1]],
        nexthops=Csr(
            lowered.section(library.NEXTHOP_OFFSETS),
            lowered.section(library.NEXTHOP_LINKS),
        ),
        payload_mtu_bytes=config.payload_mtu_bytes,
        data_header_bytes=config.data_header_bytes,
        ack_wire_bytes=config.ack_wire_bytes,
        ack_high_priority=config.ack_high_priority,
        switch_memory=_switch_memory(
            config, lowered.section(library.SWITCH_MEMORY), len(node_device_kinds)
        ),
        largest_pair_bdp_bytes=scalars[library.LARGEST_PAIR_BDP_BYTES],
        packet_capacity=scalars[library.PACKET_CAPACITY],
        congestion=congestion,
        tuner_choices=lowered.section(library.TUNER_CHOICES).reshape(-1, TUNER_CHOICE_WORDS),
        steps_ride_one_peer_connection=scalars[library.STEPS_RIDE_ONE_PEER_CONNECTION],
        peer_connection_count=scalars[library.PEER_CONNECTION_COUNT],
        lowered=lowered,
    )


# `PauseHeader` (9) + `Ipv4Header` (20) + `PppHeader` (14): what `SendPfc` puts on the wire.
_PAUSE_WIRE_BYTES = 43


def _switch_memory(config, books, node_count) -> SwitchMemoryDeclaration | None:
    """`SwitchMmu`'s books as the library resolved them: two columns a link, then one
    a node. A scenario that leaves `QbbEnabled` clear resolves none."""
    if books.size == 0:
        return None
    link_count = (books.size - node_count) // 2
    return SwitchMemoryDeclaration(
        reserve_bytes=config.switch_reserve_bytes,
        resume_offset_bytes=config.switch_resume_offset_bytes,
        pause_wire_bytes=_PAUSE_WIRE_BYTES,
        link_headroom_bytes=tuple(books[:link_count].tolist()),
        link_threshold_shift=tuple(books[link_count : 2 * link_count].tolist()),
        node_threshold_budget=tuple(books[2 * link_count :].tolist()),
    )


def _get_rank_compute_capability(
    config: SimConfig, document: PhysicalTopologyDocument | None
) -> int:
    """The compute capability ("9.0" -> 90) of the one GPU model the simulation's ranks are on, from
    the machine document's `accelerators`: the GPUs of the `serving` section's instances where the
    config holds one, since a serving machine may have GPUs no instance uses, else every GPU.
    Refuses ranks on several GPU models, and a GPU model that declares none."""
    if document is None:
        raise ProgramError("the NCCL tuner reads the machine document; none is declared")
    machine = json.loads(document.text)
    gpu_to_model = build_gpu_to_model(machine)
    gpus = gpu_to_model
    if config.serving is not None:
        gpus = [gpu for instance in config.serving["instances"] for gpu in instance["gpus"]]
    gpu_model, *others = dict.fromkeys(gpu_to_model[gpu] for gpu in gpus)
    if others:
        raise ProgramError(
            f"the NCCL tuner reads one GPU model's compute_capability; the ranks are on several "
            f"GPU models {[gpu_model, *others]}: remove nccl_channels, or put the ranks on one"
        )
    accelerator = machine.get("accelerators", {}).get(gpu_model, {})
    if "compute_capability" not in accelerator:
        raise ProgramError(
            "the NCCL tuner reads compute_capability of the ranks' GPU model in the machine "
            "document's accelerators; none is declared"
        )
    major, minor = str(accelerator["compute_capability"]).split(".")
    return int(major) * 10 + int(minor)


def _nccl_tuner_words(config: SimConfig, document: PhysicalTopologyDocument | None) -> np.ndarray:
    """The words NCCL's tuner reads, in the order `decode_tuner` takes them: the node's channel
    count, the NVLink bandwidth a GPU in GB/s x 1e6 (the first scale-up link's), the ranks' compute
    capability (`_get_rank_compute_capability`), one ring step's wire latency, two hops of that
    link, whether NVLS may be chosen, and the payload MTU and data header bytes; then the multi-node
    facts (the coll channel count, the host's CPU vendor, the ring and the tree graph as five words
    each, 0 for one undeclared), the launch environment's enable masks, an (algorithm, protocol) bit
    pair a function of `NCCL_FUNCTIONS`, one ring step's wire latency across servers, two hops of
    the first scale-out link (0 for a machine with none), 1 where the config declares its own ring
    rows (`does_declare_ring_rows`), which then price the ring steps, and the ring and the tree
    graph's `latency_inter_us` in us x 1e6. Refuses a machine whose `collective_library` is none of
    `NCCL_TUNER_LIBRARIES`."""
    if config.nccl_channels is None:
        return _EMPTY
    _require_tuned_library(document)
    compute_capability = _get_rank_compute_capability(config, document)
    scale_up_links = np.flatnonzero(document.link_columns[library.LINK_SCALE_UP])
    if scale_up_links.size == 0:
        raise ProgramError(
            "the NCCL tuner models NVLink; the machine document declares no scale-up link"
        )
    link = scale_up_links[0]
    bandwidth_gbs_scaled = int(document.link_columns[library.LINK_BANDWIDTH][link]) // 8_000
    step_link_latency_ns = 2 * int(document.link_columns[library.LINK_WIRE_DELAY][link])
    scale_out_links = np.flatnonzero(document.link_columns[library.LINK_SCALE_UP] == 0)
    net_step_link_latency_ns = (
        0
        if scale_out_links.size == 0
        else 2 * int(document.link_columns[library.LINK_WIRE_DELAY][scale_out_links[0]])
    )
    masks = nccl_enable_masks(config.nccl_env or {})
    graphs = config.nccl_net_graphs or {}
    return np.asarray(
        [
            config.nccl_channels,
            bandwidth_gbs_scaled,
            compute_capability,
            step_link_latency_ns,
            config.nccl_nvls_enabled,
            config.payload_mtu_bytes,
            config.data_header_bytes,
            config.nccl_net_channels or 0,
            _cpu_vendor_word(document),
            *_graph_words(graphs),
            *(bits for mask in masks for bits in mask),
            net_step_link_latency_ns,
            int(does_declare_ring_rows(config)),
            *(
                round(graphs[name]["latency_inter_us"] * 1e6) if name in graphs else 0
                for name in ("ring", "tree")
            ),
            config.nccl_tree_merged_channels,
        ],
        dtype=np.int64,
    )


def _require_tuned_library(document: PhysicalTopologyDocument | None) -> None:
    """Refuses a machine whose declared `collective_library` (`name`, `version`) is none of the
    libraries whose decisions NCCL's tuner reproduces; a machine that declares none is not
    checked."""
    library_fact = {} if document is None else json.loads(document.text).get("collective_library")
    if not library_fact:
        return
    declared = (library_fact.get("name"), library_fact.get("version"))
    if declared not in NCCL_TUNER_LIBRARIES:
        reproduced = ", ".join(f"{name} {version}" for name, version in NCCL_TUNER_LIBRARIES)
        raise ProgramError(
            f"the machine's collective_library is {declared[0]} {declared[1]}, and NCCL's tuner "
            f"reproduces the decisions of {reproduced} only"
        )


# NCCL's `cpuVendor` on x86, which the multi-node tuner reads (its network overhead and its LL
# bandwidth cap); word 1 + index, 0 undeclared.
_CPU_VENDORS = ("intel", "amd")


def _cpu_vendor_word(document: PhysicalTopologyDocument) -> int:
    """The machine's `host.cpu_vendor` as its word; refused when it is no vendor NCCL's tuner
    tells apart."""
    cpu_vendor = json.loads(document.text).get("host", {}).get("cpu_vendor")
    if cpu_vendor is None:
        return 0
    if cpu_vendor not in _CPU_VENDORS:
        raise ProgramError(
            f"machine host.cpu_vendor {cpu_vendor!r} is none of NCCL's x86 vendors "
            f"{', '.join(_CPU_VENDORS)}"
        )
    return 1 + _CPU_VENDORS.index(cpu_vendor)


def _graph_words(graphs: dict) -> list[int]:
    """The ring and the tree graph, five words each (pattern, channels, bwIntra and bwInter in
    GB/s x 1e6, sameChannels); zeros for one undeclared."""
    words = []
    for name in ("ring", "tree"):
        graph = graphs.get(name)
        if graph is None:
            words += [0] * 5
            continue
        words += [
            graph["pattern"],
            graph["channels"],
            round(graph["bw_intra_gbps"] * 1e6),
            round(graph["bw_inter_gbps"] * 1e6),
            int(graph["same_channels"]),
        ]
    return words


_COLLECTIVE_TABLE_DIRECTORY = data_dir() / "collective_tables"
# A table's `op_name` as the lowering's collective kind (engine.h `COLLECTIVE_*`).
_COLLECTIVE_TABLE_KINDS = {"all_reduce": 1, "all_gather": 2, "reduce_scatter": 3, "alltoall": 4}
_EMPTY_TABLE = np.empty((0, 4), dtype=np.float64)


def _collective_tables(document: PhysicalTopologyDocument | None) -> tuple[np.ndarray, np.ndarray]:
    """The NCCL and vLLM tables the machine document's `collective_tables` names, each as rows of
    [kind, GPUs, elements, ms]; a table not named is empty."""
    declared = {} if document is None else json.loads(document.text).get("collective_tables", {})
    return _collective_table(declared.get("nccl")), _collective_table(declared.get("vllm"))


def _collective_table(name: str | None) -> np.ndarray:
    if name is None:
        return _EMPTY_TABLE
    path = _COLLECTIVE_TABLE_DIRECTORY / f"{name}.csv"
    if not path.is_file():
        raise ProgramError(f"collective table {name!r} has no file {path}")
    rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=str, ndmin=2)
    unknown = sorted(set(rows[:, 0]) - _COLLECTIVE_TABLE_KINDS.keys())
    if unknown:
        raise ProgramError(
            f"collective table {name!r} names an op_name the lowering has no kind for: {unknown}"
        )
    kinds = [_COLLECTIVE_TABLE_KINDS[op_name] for op_name in rows[:, 0]]
    return np.column_stack([kinds, rows[:, 1:].astype(np.float64)])


# `nic_staging`'s measured kinds, by the lowering's collective kind (`COLLECTIVE_*`).
_STAGED_KINDS = {"all_gather": 2, "reduce_scatter": 3}


def _p2p_nics(node: dict, gpu_to_rank: dict[int, int]) -> list[int]:
    """A GPU node's four `nic.p2p` entries by rank: `pxn`, then `direct`, -1 past the second."""
    nic = node["nic"]
    if "p2p" not in nic:
        raise ValueError(f"GPU node {node['id']} declares no nic.p2p, and another does")
    out = []
    for arm in ("pxn", "direct"):
        ids = nic["p2p"][arm]
        if not 1 <= len(ids) <= 2 or any(gpu not in gpu_to_rank for gpu in ids):
            raise ValueError(
                f"GPU node {node['id']}'s nic.p2p.{arm} {ids} is not one or two GPU nodes"
            )
        out += [gpu_to_rank[gpu] for gpu in ids] + [-1] * (2 - len(ids))
    return out


def nic_plan(
    document: PhysicalTopologyDocument, config: SimConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None:
    """NCCL's network device choice by rank from the machine's GPU nodes, None when no GPU node
    declares `nic`: `nic.pix` true where the GPU has a PIX NIC of its own (nvidia-smi topo -m),
    `nic.home` the GPU node whose NIC NCCL gives this GPU when no PXN peer proxies it (NCCL's
    INIT `NET/IB` lines; a PIX GPU's own id). Both arrays are by rank, `home` as a rank.

    The third array is the wire rate, by collective kind, of a flow NCCL stages through host
    memory (no GPUDirect RDMA): the machine's `nic_staging.<kind>_busbw_GBps`, the bus bandwidth
    a one-GPU-a-server ring of non-PIX GPUs measured, as payload bytes, carried onto the wire
    with the data header each MTU payload pays. A kind it does not name is not capped.

    The fourth is a direct all-to-all's NICs, four entries a rank (empty when no GPU node declares
    `nic.p2p`): `nic.p2p.pxn`, then `nic.p2p.direct`, each one or two GPU nodes of the GPU's
    server whose (PIX) NICs carry its p2p traffic with PXN on and off, as NCCL's NET/IB lines
    show them, -1 past the second. The fifth is the machine's `nccl_pxn_disable`
    (NCCL_PXN_DISABLE, default false)."""
    machine = json.loads(document.text)
    nodes = [node for node in machine["topology"]["nodes"] if node["type"] == "gpu"]
    if not any("nic" in node for node in nodes):
        return None
    gpu_to_rank = {int(node_id): rank for rank, node_id in enumerate(document.gpu_ids.tolist())}
    pix, home, p2p = [], [], []
    declares_p2p = any("p2p" in node["nic"] for node in nodes if "nic" in node)
    for node in nodes:
        nic = node.get("nic")
        if nic is None:
            raise ValueError(f"GPU node {node['id']} declares no nic, and another GPU node does")
        if nic["home"] not in gpu_to_rank:
            raise ValueError(f"GPU node {node['id']}'s nic home {nic['home']} is not a GPU node")
        pix.append(1 if nic["pix"] else 0)
        home.append(gpu_to_rank[nic["home"]])
        if declares_p2p:
            p2p += _p2p_nics(node, gpu_to_rank)
    staged = np.zeros(max(_STAGED_KINDS.values()) + 1, dtype=np.int64)
    wire = (config.payload_mtu_bytes + config.data_header_bytes) / config.payload_mtu_bytes
    for kind, index in _STAGED_KINDS.items():
        rate = machine.get("nic_staging", {}).get(f"{kind}_busbw_GBps")
        if rate is not None:
            staged[index] = round(float(rate) * 8e9 * wire)
    return (
        np.asarray(pix, dtype=np.int64),
        np.asarray(home, dtype=np.int64),
        staged,
        np.asarray(p2p, dtype=np.int64),
        bool(machine.get("nccl_pxn_disable", False)),
    )


def _topology_columns(
    document: PhysicalTopologyDocument,
    world_size: int,
    config: SimConfig,
) -> tuple[list[np.ndarray], list[int], np.ndarray]:
    """The declared topology as the columns the library lowers the fabric from.

    The declaration was read in the library, so this hands its columns on
    beside the settings the fabric is built under.
    """
    if document.gpu_count != world_size:
        raise ValueError(
            f"graph world_size {world_size} does not match physical topology "
            f"GPU count {document.gpu_count}"
        )
    columns = [
        *document.link_columns,
        *document.node_columns,
        document.gpu_ids,
        document.gpu_servers,
    ]
    settings = np.array(
        [
            config.interframe_gap_ns,
            config.pfc_enabled,
            config.switch_buffer_bytes,
            config.switch_reserve_bytes,
            config.pfc_threshold_shift,
            FABRIC_SWITCH.kind,
        ],
        dtype=np.int64,
    )
    return (
        columns,
        [document.link_count, document.node_count, world_size],
        settings,
    )


_EMPTY = np.empty(0, dtype=np.int64)


def _transport_settings(config: SimConfig, congestion) -> np.ndarray:
    """The transport settings the lowering reads, in the order `lowering.cc` names."""
    settings = np.array(
        [
            config.payload_mtu_bytes,
            config.data_header_bytes,
            config.ack_wire_bytes,
            SOURCE_PORT_BASE,
            SOURCE_PORT_SPAN,
            DESTINATION_PORT,
            ENDPOINT_ADDRESS_BASE,
            ENDPOINT_ADDRESS_STRIDE,
            congestion is not None,
            congestion is not None and congestion.long_lived_flows,
            0 if congestion is None else congestion.rows_per_flow,
            0 if congestion is None else congestion.timers_per_arming,
            0 if congestion is None else congestion.words["minimum_rate_bps"],
            config.pfc_enabled,
            _PAUSE_WIRE_BYTES,
        ],
        dtype=np.int64,
    )
    return settings
