# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What a net-device kind and a transport protocol are, and what every congestion rule declares.

A congestion rule runs once, in CUDA. What lives here is the declaration both
sides read: `compile` generates the device ABI's compile-time facts and state
accessors from it, and `launch` writes the settings words and flow rows it
names. A device or a protocol that grows state grows it here, and nothing else
in Python names a congestion rule's fields.
"""

from __future__ import annotations

import runpy
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum, unique
from pathlib import Path
from types import MappingProxyType
from typing import Callable, NamedTuple

from ultrasim.engine.lowering.program_types import CORE_TRANSPORT_TRANSITION_KINDS


def _type_name(name: str, suffix: str) -> str:
    return "".join(word.capitalize() for word in name.split("_")) + suffix


def require_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def require_non_negative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass(frozen=True)
class NetDeviceKind:
    """One net device: its number in the device ABI and its name."""

    kind: int
    name: str

    @property
    def type_name(self) -> str:
        return _type_name(self.name, "Device")


HOST_NIC = NetDeviceKind(0, "host_nic")
# Every built-in switch. Number 2 was a second switch device and is not used again.
SWITCH = NetDeviceKind(1, "switch")
# A device module of the machine's device directory (`topology.device_directory`): its node type is
# its file's stem, its class its descriptor's.
CUSTOM_NIC = NetDeviceKind(3, "custom_nic")
CUSTOM_SWITCH = NetDeviceKind(4, "custom_switch")
NET_DEVICE_KINDS = (HOST_NIC, SWITCH, CUSTOM_NIC, CUSTOM_SWITCH)


@dataclass(frozen=True)
class NodeType:
    """One row of the node type table: the net device a node of the type runs, what the engine
    asks of the node, and the reference class the type is a port of (empty where it has none).

    `does_mark_ecn`: its egress compares its backlog against the ECN threshold.
    `does_send_pfc`: its ingress is metered, and pauses the device that feeds it.
    `can_be_spine`: the cut of a simulation over several simulator GPUs may take it as a spine.
    """

    device: NetDeviceKind
    does_mark_ecn: bool
    does_send_pfc: bool
    can_be_spine: bool
    reference_class: str


# Only `SwitchNode` carries the MMU that compares an egress backlog against the ECN
# threshold (`ShouldSendCN`) and sends PFC. `QbbNetDevice` on a server forwards without one,
# and so does `NVSwitchNode`: `SwitchNotifyDequeue` (`nvswitch-node.cc:171-183`) does the MMU
# admission bookkeeping and nothing else -- no `ShouldSendCN`, no INT hop, no PFC --
# so the scale-up tier is lossless by assumption.
_NAME_TO_NODE_TYPE = {
    "gpu": NodeType(
        HOST_NIC,
        does_mark_ecn=False,
        does_send_pfc=False,
        can_be_spine=False,
        reference_class="QbbNetDevice",
    ),
    "roce_switch": NodeType(
        SWITCH,
        does_mark_ecn=True,
        does_send_pfc=True,
        can_be_spine=True,
        reference_class="SwitchNode",
    ),
    # No port of a reference device: it runs the ported `SwitchNode` code with the ECN mark not
    # reached, and PFC stands in for PCIe's flow control.
    "pcie_switch": NodeType(
        SWITCH,
        does_mark_ecn=False,
        does_send_pfc=True,
        can_be_spine=True,
        reference_class="",
    ),
    "nvswitch": NodeType(
        SWITCH,
        does_mark_ecn=False,
        does_send_pfc=False,
        can_be_spine=False,
        reference_class="NVSwitchNode",
    ),
}


_class_to_custom = {"nic": CUSTOM_NIC, "switch": CUSTOM_SWITCH}


def module_descriptor(path: Path) -> dict:
    """A module's descriptor `<type>.py` beside its `<type>.cuh`, read by path: its `device_class`,
    `nic` or `switch`, and its `params`, an ordered tuple of `(name, int)` or `(name, {word: C++
    type})`.
    """
    values = runpy.run_path(str(path))
    if values.get("device_class") not in _class_to_custom or not isinstance(
        values.get("params"), tuple
    ):
        raise ValueError(f"{path} declares device_class 'nic' or 'switch' and a tuple of params")
    return {"device_class": values["device_class"], "params": values["params"]}


def custom_descriptors(directory: str | None) -> dict[str, dict]:
    """Each custom module's descriptor by node type: every `<type>.cuh` in the machine's device
    directory and the `<type>.py` beside it, a file without the other refused by name; none without
    a directory.
    """
    if directory is None:
        return {}
    modules = {path.stem for path in Path(directory).glob("*.cuh")}
    described = {path.stem for path in Path(directory).glob("*.py")}
    for stem in sorted(modules ^ described):
        missing = f"{stem}.py" if stem in modules else f"{stem}.cuh"
        raise ValueError(
            f"{Path(directory) / stem} has no {missing}: a module is a header and its descriptor"
        )
    return {stem: module_descriptor(Path(directory) / f"{stem}.py") for stem in modules}


def get_node_types(
    nodes: Iterable[Mapping] = (), directory: str | None = None
) -> dict[str, NodeType]:
    """The table row of each node type: the built-in types, then each custom type these nodes
    name, its class its descriptor's in `directory` and its three properties off. A node's class is
    its module's, so a node that writes one is refused."""
    descriptors = custom_descriptors(directory)
    name_to_node_type = dict(_NAME_TO_NODE_TYPE)
    for node in nodes:
        if "class" in node:
            raise ValueError(
                f"node {node['id']} declares class {node['class']!r}; a node's class is its "
                f"module descriptor's"
            )
        # A type no file declares is the library's to refuse, by name beside the types there are.
        descriptor = descriptors.get(node["type"])
        if descriptor is not None and node["type"] not in _NAME_TO_NODE_TYPE:
            name_to_node_type[node["type"]] = NodeType(
                _class_to_custom[descriptor["device_class"]],
                does_mark_ecn=False,
                does_send_pfc=False,
                can_be_spine=False,
                reference_class="",
            )
    return name_to_node_type


# The link kind that carries the scale-up tier `NVSwitchNode` serves. `GetNicIdxOfQp`
# keeps it as a second routing table, `m_rtTable_nxthop_nvswitch`, and picks it for a
# co-resident pair; here the tier is the link kind and co-residency the declared server.
SCALE_UP_LINK_KIND = "gpu-nvswitch"


PMAX_PER_UNIT = 1_000_000
# The curve an exported scenario carries for the reference's own switches, which
# `SwitchMmu::ConfigEcn` installs and the profile proof reads back off the simulation.
SCENARIO_CURVE_FIELDS = ("ecn_kmin_bytes", "ecn_kmax_bytes", "ecn_pmax")

# What a fresh flow starts a word at where the answer is the flow's own rather than
# a constant: its NIC's line rate.
LINE_RATE = "line_rate"


def double_bits(value: float) -> int:
    """One IEEE double as the int64 word the device ABI carries it in.

    `EwmaGain` and the alphas are doubles in the reference, and the rate a congestion rule
    produces is `(uint64_t)(m_bps * (1 - alpha/2))`, so a fixed-point alpha would
    round differently on the second update and diverge from there.
    """
    return struct.unpack("<q", struct.pack("<d", value))[0]


def _parts_per_million(value: float) -> int:
    return round(value * PMAX_PER_UNIT)


class CongestionWord(NamedTuple):
    """One ABI word a congestion rule's declared settings lower to.

    `name` is both the header suffix the sim image build resolves the word by and the name
    the device reads it under, `setting` is the field the simulation declared, and
    `convert` is what the device word takes it as.
    """

    name: str
    setting: str
    convert: Callable[[object], int] = int


class FlowWord(NamedTuple):
    """One word of a flow's row, and what a fresh queue pair leaves it at.

    `start` is a constant, or `LINE_RATE` where the answer is the flow's own
    line rate.
    """

    name: str
    start: int | str


@dataclass(frozen=True)
class TransportProtocol:
    """One congestion rule's declaration: the words it owns, and how it behaves.

    `settings_type` is the block a simulation declares for this protocol -- its own
    defaults and its own rules -- which `SimConfig` carries and `build_congestion_rule`
    lowers to `congestion_words`. A protocol with nothing to declare leaves it unset.

    Both word tuples are in device ABI order.

    `marks_on_dequeue` says where the congestion rule reads a switch's egress backlog.
    `SwitchMmu::ShouldSendCN` runs from `SwitchNotifyDequeue`, so DCQCN reads the
    backlog a frame leaves behind it; `simple_ecn_rate` reads the backlog a frame
    joins, which is its own congestion rule and makes no claim to be the reference's.

    `schedules_timers` says whether the congestion rule raises a congestion-timer event of its
    own rather than running its chain forward at the send or the acknowledgement
    that reads it.

    `long_lived_flows` says whether the lowering's own per-node timer census counts
    one ordered rank pair that outlives every request on it. DCQCN says otherwise:
    `AddQueuePair` opens a queue pair per request and `QpComplete` deletes it, so its
    rate state never outlives one flow.

    `orders_every_ack` says whether every acknowledgement the congestion rule reaches has to
    be ordered against the rest of its flow's round. A congestion rule whose acknowledgement
    writes the flow row says yes; DCQCN says no and names the few that do through
    `ack_orders_with_flow`, so the rest run in the advance phase.
    """

    name: str
    congestion_words: tuple[CongestionWord, ...] = ()
    flow_words: tuple[FlowWord, ...] = ()
    transition_kinds: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    settings_type: type | None = None
    marks_on_dequeue: bool = False
    schedules_timers: bool = False
    long_lived_flows: bool = True
    orders_every_ack: bool = True
    # Rows a retirement adds beyond the acknowledgement that retires the flow, and
    # the timers one arming schedules.
    rows_per_flow: int = 0
    timers_per_arming: int = 0

    @property
    def type_name(self) -> str:
        return _type_name(self.name, "Protocol")

    @property
    def has_congestion_control(self) -> bool:
        return bool(self.flow_words)

    @property
    def congestion_settings(self) -> tuple[str, ...]:
        return tuple(word.name for word in self.congestion_words)

    @property
    def flow_state(self) -> tuple[str, ...]:
        return tuple(word.name for word in self.flow_words)


@dataclass(frozen=True, slots=True)
class SimpleEcnRateSettings:
    """What a simulation declares for this congestion rule."""

    ecn_threshold_bytes: int = 65_536
    minimum_rate_bps: int = 1_000_000_000
    decrease_factor_numerator: int = 1
    decrease_factor_denominator: int = 2
    increase_step_bps: int = 1_000_000_000
    decrease_check_interval_ns: int = 1_000
    recovery_interval_ns: int = 1_000

    def __post_init__(self) -> None:
        require_non_negative_integer("ecn_threshold_bytes", self.ecn_threshold_bytes)
        for name in (
            "minimum_rate_bps",
            "decrease_factor_numerator",
            "decrease_factor_denominator",
            "increase_step_bps",
            "decrease_check_interval_ns",
            "recovery_interval_ns",
        ):
            require_positive_integer(name, getattr(self, name))
        if self.decrease_factor_numerator >= self.decrease_factor_denominator:
            raise ValueError(
                "decrease_factor_numerator must be less than " "decrease_factor_denominator"
            )


# `RdmaHw`'s own MinRate. `DcqcnSettings` defaults to the simple ECN rate's floor, which is
# ten times higher; a simulation on RdmaHw's rule names this one.
DCQCN_MINIMUM_RATE_BPS = 100_000_000


@dataclass(frozen=True, slots=True)
class DcqcnSettings:
    """What a simulation declares for Mellanox DCQCN.

    Defaulted to what `RdmaHw::GetTypeId` and `SwitchMmu::ConfigEcn` install when
    nothing overrides them, so a fixture that names the profile gets the
    reference's congestion rule rather than a fitted one.
    """

    ecn_kmin_bytes: int = 100_000
    ecn_kmax_bytes: int = 100_000
    ecn_pmax: float = 1.0
    minimum_rate_bps: int = 1_000_000_000
    ewma_gain: float = 1.0 / 16
    rate_ai_bps: int = 5_000_000
    rate_hai_bps: int = 50_000_000
    rp_timer_ns: int = 1_500_000
    rate_decrease_interval_ns: int = 4_000
    alpha_resume_interval_ns: int = 55_000
    fast_recovery_times: int = 5
    clamp_target_rate: bool = False
    # SimAI's `HAS_WIN 1` with `VAR_WIN 1`: every queue pair holds at most the fabric's
    # largest pair BDP in flight, scaled by its rate over its line rate.
    sender_window: bool = False

    def __post_init__(self) -> None:
        for name in (
            "ecn_kmin_bytes",
            "ecn_kmax_bytes",
            "minimum_rate_bps",
            "rate_ai_bps",
            "rate_hai_bps",
            "rp_timer_ns",
            "rate_decrease_interval_ns",
            "alpha_resume_interval_ns",
        ):
            require_positive_integer(name, getattr(self, name))
        require_non_negative_integer("fast_recovery_times", self.fast_recovery_times)
        if self.ecn_kmin_bytes > self.ecn_kmax_bytes:
            raise ValueError(
                "ecn_kmin_bytes must not exceed ecn_kmax_bytes, got "
                f"{self.ecn_kmin_bytes} and {self.ecn_kmax_bytes}"
            )
        # `SwitchMmu::ConfigEcn` takes kilobytes and stores bytes, so a threshold
        # that is not a whole kilobyte cannot reach the reference intact.
        if self.ecn_kmin_bytes % 1000 or self.ecn_kmax_bytes % 1000:
            raise ValueError(
                "ecn_kmin_bytes and ecn_kmax_bytes must be whole kilobytes, got "
                f"{self.ecn_kmin_bytes} and {self.ecn_kmax_bytes}"
            )
        if not 0 < self.ecn_pmax <= 1:
            raise ValueError(f"ecn_pmax must lie in (0, 1], got {self.ecn_pmax!r}")
        # The engine draws the band's coin in integers, so a probability off the
        # millionth grid would round on its way there and stop matching the `pmax`
        # the reference was configured with.
        if _parts_per_million(self.ecn_pmax) / PMAX_PER_UNIT != self.ecn_pmax:
            raise ValueError(f"ecn_pmax must be a whole millionth, got {self.ecn_pmax!r}")
        if not 0 < self.ewma_gain < 1:
            raise ValueError(
                f"ewma_gain must lie strictly between zero and one, got " f"{self.ewma_gain!r}"
            )


@dataclass(frozen=True, slots=True)
class DctcpSettings:
    """What a simulation declares for DCTCP under `CcMode` 8.

    The threshold is GeDES's `DCTCP_K` of 30 packets at the reference's own
    1,000-byte `Mtu` (`conf.h:17-40`); every other default is what
    `RdmaHw::GetTypeId` installs -- `MinRate` 100 Mb/s, `EwmaGain` 1/16, which is
    GeDES's `DCTCP_G`, and `DctcpRateAI` 1,000 Mb/s.
    """

    ecn_threshold_bytes: int = 30_000
    minimum_rate_bps: int = 100_000_000
    ewma_gain: float = 1.0 / 16
    rate_ai_bps: int = 1_000_000_000

    def __post_init__(self) -> None:
        for name in ("ecn_threshold_bytes", "minimum_rate_bps", "rate_ai_bps"):
            require_positive_integer(name, getattr(self, name))
        # `SwitchMmu::ConfigEcn` takes kilobytes and stores bytes, so a threshold
        # that is not a whole kilobyte cannot reach the reference intact.
        if self.ecn_threshold_bytes % 1000:
            raise ValueError(
                "ecn_threshold_bytes must be a whole kilobyte, got " f"{self.ecn_threshold_bytes}"
            )
        if not 0 < self.ewma_gain < 1:
            raise ValueError(
                f"ewma_gain must lie strictly between zero and one, got " f"{self.ewma_gain!r}"
            )

    # The reference marks against a curve; this congestion rule's threshold is one depth, so
    # the curve it exports is that depth at both ends and `ShouldSendCN` reaches
    # neither its band nor its coin.
    @property
    def ecn_kmin_bytes(self) -> int:
        return self.ecn_threshold_bytes

    @property
    def ecn_kmax_bytes(self) -> int:
        return self.ecn_threshold_bytes

    @property
    def ecn_pmax(self) -> float:
        return 1.0


# A program under this profile carries no congestion rule at all, which is what lets
# the device tree compile with no congestion code in it.
FIXED_RATE_PROTOCOL = TransportProtocol("fixed_rate", settings_type=None)

SIMPLE_ECN_RATE_PROTOCOL = TransportProtocol(
    "simple_ecn_rate",
    congestion_words=(
        CongestionWord("ecn_threshold_bytes", "ecn_threshold_bytes"),
        CongestionWord("minimum_rate_bps", "minimum_rate_bps"),
        CongestionWord("decrease_factor_numerator", "decrease_factor_numerator"),
        CongestionWord("decrease_factor_denominator", "decrease_factor_denominator"),
        CongestionWord("increase_step_bps", "increase_step_bps"),
        CongestionWord("decrease_check_interval_ns", "decrease_check_interval_ns"),
        CongestionWord("recovery_interval_ns", "recovery_interval_ns"),
    ),
    flow_words=(
        FlowWord("rate_bps", LINE_RATE),
        FlowWord("initial_rate_bps", LINE_RATE),
        FlowWord("remaining_transfers", 1),
        FlowWord("next_avail_ns", 0),
        FlowWord("last_wire_bytes", 0),
        FlowWord("decrease_pending", 0),
        FlowWord("timer_version", 0),
        FlowWord("pending_timers", 0),
    ),
    transition_kinds={
        "DECREASE_PENDING_SET": 122,
        "DECREASE_CHECK_ARMED": 123,
        "DECREASE_CHECK_FIRED": 124,
        "RATE_DECREASED": 125,
        "RATE_INCREASED": 128,
        "TERMINAL_CC_CLEANUP": 131,
    },
    settings_type=SimpleEcnRateSettings,
    schedules_timers=True,
    rows_per_flow=2,
    timers_per_arming=2,
)

DCQCN_PROTOCOL = TransportProtocol(
    "dcqcn",
    congestion_words=(
        CongestionWord("ecn_kmin_bytes", "ecn_kmin_bytes"),
        CongestionWord("ecn_kmax_bytes", "ecn_kmax_bytes"),
        CongestionWord("ecn_pmax_ppm", "ecn_pmax", _parts_per_million),
        CongestionWord("minimum_rate_bps", "minimum_rate_bps"),
        CongestionWord("ewma_gain_bits", "ewma_gain", double_bits),
        CongestionWord("rate_ai_bps", "rate_ai_bps"),
        CongestionWord("rate_hai_bps", "rate_hai_bps"),
        CongestionWord("rp_timer_ns", "rp_timer_ns"),
        CongestionWord("rate_decrease_interval_ns", "rate_decrease_interval_ns"),
        CongestionWord("alpha_resume_interval_ns", "alpha_resume_interval_ns"),
        CongestionWord("fast_recovery_times", "fast_recovery_times"),
        CongestionWord("clamp_target_rate", "clamp_target_rate"),
        CongestionWord("sender_window", "sender_window"),
    ),
    flow_words=(
        # The row's first word, because a flow that has seen no CNP stops there:
        # it paces at its line rate until `cnp_received_mlx`.
        FlowWord("first_cnp_seen", 0),
        FlowWord("rate_bps", LINE_RATE),
        FlowWord("initial_rate_bps", LINE_RATE),
        FlowWord("remaining_transfers", 1),
        # The frame the queue pair has reserved the wire for: when it goes on, how
        # big it is, and the rate `DequeueAndTransmit` read at that instant. The
        # reference schedules that dequeue as an event; this runtime reserves the
        # instant instead, so the rate is captured when the timer chain reaches it
        # rather than predicted when the frame is admitted.
        FlowWord("reserved_send_ns", -1),
        FlowWord("reserved_wire_bytes", 0),
        FlowWord("reserved_rate_bps", LINE_RATE),
        # The instant the pair's last frame went on at, while the rate that instant
        # reads is still owed: the reservation behind it is settled when the pair's
        # next frame is served, which is the first moment it is asked for.
        FlowWord("pending_send_ns", -1),
        # The rate a queue pair held before its most recent change, and when that
        # change was, so a send behind a timer the round has already run still
        # reads the rate the reference held at its own instant.
        FlowWord("rate_changed_ns", -1),
        FlowWord("rate_before_bps", LINE_RATE),
        FlowWord("target_rate_bps", LINE_RATE),
        FlowWord("alpha_bits", double_bits(1.0)),
        FlowWord("alpha_cnp_arrived", 0),
        FlowWord("decrease_cnp_arrived", 0),
        FlowWord("alpha_next_ns", -1),
        FlowWord("decrease_next_ns", -1),
        FlowWord("rp_next_ns", -1),
        FlowWord("rp_time_stage", 0),
    ),
    transition_kinds={
        "DATA_CE_MARKED": 120,
        "ACK_CNP_OBSERVED": 121,
        "PACING_RETIMED": 129,
        "UPDATE_ALPHA_MLX": 134,
        "CHECK_RATE_DECREASE_MLX": 135,
        "RATE_INC_EVENT_TIMER_MLX": 136,
    },
    settings_type=DcqcnSettings,
    marks_on_dequeue=True,
    schedules_timers=True,
    long_lived_flows=False,
    orders_every_ack=False,
    # One live carrier a queue pair, from the first CNP to `QpComplete`.
    timers_per_arming=1,
)

DCTCP_PROTOCOL = TransportProtocol(
    "dctcp",
    congestion_words=(
        CongestionWord("ecn_threshold_bytes", "ecn_threshold_bytes"),
        CongestionWord("minimum_rate_bps", "minimum_rate_bps"),
        CongestionWord("ewma_gain_bits", "ewma_gain", double_bits),
        CongestionWord("rate_ai_bps", "rate_ai_bps"),
    ),
    flow_words=(
        FlowWord("rate_bps", LINE_RATE),
        FlowWord("initial_rate_bps", LINE_RATE),
        FlowWord("remaining_transfers", 1),
        # The frame the queue pair has reserved the wire for, and the rate
        # `DequeueAndTransmit` read at that instant.
        FlowWord("reserved_send_ns", -1),
        FlowWord("reserved_wire_bytes", 0),
        FlowWord("reserved_rate_bps", LINE_RATE),
        # The payload of the reserved frame, which joins `snd_nxt` when the chain
        # reaches the instant that frame starts leaving.
        FlowWord("pending_payload_bytes", 0),
        # `qp->snd_nxt` and the four words of `qp->dctcp`.
        FlowWord("snd_nxt", 0),
        FlowWord("last_update_seq", 0),
        FlowWord("high_seq", 0),
        FlowWord("ca_state", 0),
        FlowWord("alpha_bits", double_bits(1.0)),
        FlowWord("ecn_count", 0),
        FlowWord("batch_size_of_alpha", 0),
    ),
    transition_kinds={
        "DCTCP_PACING_RETIMED": 132,
        "DCTCP_ACK_OBSERVED": 133,
    },
    settings_type=DctcpSettings,
    marks_on_dequeue=True,
    long_lived_flows=False,
)

# Tuple order is the device ABI's protocol index, so a protocol is appended and
# never inserted.
TRANSPORT_PROTOCOLS = (
    FIXED_RATE_PROTOCOL,
    SIMPLE_ECN_RATE_PROTOCOL,
    DCQCN_PROTOCOL,
    DCTCP_PROTOCOL,
)
NAME_TO_PROTOCOL = {protocol.name: protocol for protocol in TRANSPORT_PROTOCOLS}
# What a program with no congestion rule declares. The sim image build asks for the role
# rather than for a name, so it never spells a protocol.
UNCONGESTED_PROTOCOL = next(
    protocol for protocol in TRANSPORT_PROTOCOLS if not protocol.has_congestion_control
)


def _transition_kind_enum(
    declarations: Iterable[Mapping[str, int]],
) -> type[IntEnum]:
    """Assemble the kinds, refusing a collision instead of absorbing one.

    A protocol writes its trace rows through its own declared kind, so a
    redeclared name leaves this enum without a kind the trace still carries, and a
    redeclared value becomes an alias that iteration skips.
    """
    merged = dict(CORE_TRANSPORT_TRANSITION_KINDS)
    for declaration in declarations:
        if not merged.keys().isdisjoint(declaration):
            collisions = sorted(merged.keys() & declaration.keys())
            raise ValueError(f"transition kinds redeclared: {collisions}")
        merged.update(declaration)
    return unique(
        IntEnum(
            "TransportTransitionKind",
            sorted(merged.items(), key=lambda entry: entry[1]),
        )
    )


# The values reach the trace and therefore `trace_hash`, so they are declared
# rather than assigned; `compile` follows this enum into the device ABI.
TransportTransitionKind = _transition_kind_enum(
    protocol.transition_kinds for protocol in TRANSPORT_PROTOCOLS
)


@dataclass(frozen=True, slots=True)
class CongestionRule:
    """The congestion rule one program runs: its protocol, and the settings it declared lowered
    to the ABI words the sim image build writes and the device reads."""

    protocol: TransportProtocol
    words: Mapping[str, int]

    @property
    def long_lived_flows(self) -> bool:
        return self.protocol.long_lived_flows

    @property
    def rows_per_flow(self) -> int:
        return self.protocol.rows_per_flow

    @property
    def timers_per_arming(self) -> int:
        return self.protocol.timers_per_arming

    def congestion_timer_events(self, flow_count: int) -> int:
        """The timer events that can stand at one instant.

        A flow is one request, so it holds `timers_per_arming` live timers from the
        moment its congestion rule arms them: a firing rearms itself rather than leaving a
        second event behind.
        """
        return self.timers_per_arming * flow_count


def build_congestion_rule(config) -> CongestionRule | None:
    """The congestion rule the configuration declares, or none where it declares no congestion
    control. The conversion is the declaration's: a setting the simulation wrote in the
    reference's own units becomes the word the device reads."""
    protocol = NAME_TO_PROTOCOL[config.transport_profile]
    if not protocol.has_congestion_control:
        return None
    settings = config.transport_settings
    return CongestionRule(
        protocol,
        MappingProxyType(
            {
                word.name: int(word.convert(getattr(settings, word.setting)))
                for word in protocol.congestion_words
            }
        ),
    )
