# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A SimAI workload file, read into the `OpGraph` of one training step or one inference forward
pass (`build_op_graph`). Imports no framework.

The format is whatever `astra-sim-alibabacloud/astra-sim/workload/Workload.cc` reads. Its first
line is a parallelism policy followed by `key: value` pairs, its second is a layer count, and each
layer is twelve whitespace-separated tokens: a name, a dependency, then a forward, input-gradient
and weight-gradient triple of (compute time, collective, bytes), then a weight update time
(`Workload.cc:1285-1311`). The update time is read and never spent, because the fwd-in-bckwd loop
only ever charges the three compute times (`Workload.cc:793-900`).

Which ranks a collective spans is decided by its slot unless its name overrides it: a forward or
input-gradient `ALLREDUCE` spans the tensor-parallel group and a weight-gradient one the
data-parallel group, while an `_EP` or `_DP_EP` suffix names the group outright
(`Workload.cc:1320-1490`). `HYBRID_TRANSFORMER_FWD_IN_BCKWD` runs the forward pass over every
layer and then goes back down them, taking each layer's input gradient before its weight gradient,
which is the order a rank's operations are built in. A weight-gradient collective is issued
non-blocking and waited for only before that layer's next forward, so in one training step every
one of those waits comes after the rank's last compute.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ultrasim.engine.lowering.op_graph import (
    CollectiveKind,
    HardwareKind,
    HardwareResource,
    OpGraphBuilder,
    OpGraphBytes,
)

NO_COLLECTIVE = "NONE"
LAYER_TOKENS = 12

_COLLECTIVE_KINDS = {
    "ALLREDUCE": CollectiveKind.ALL_REDUCE,
    "ALLGATHER": CollectiveKind.ALL_GATHER,
    "REDUCESCATTER": CollectiveKind.REDUCE_SCATTER,
    "ALLTOALL": CollectiveKind.ALL_TO_ALL,
}
# The group a bare collective name spans, which is the slot's property rather than the name's.
_SLOT_GROUPS = {"forward": "tp", "input_grad": "tp", "weight_grad": "dp"}
# A suffix overrides the slot's group, and `Workload.cc` writes the longer one first.
_NAME_GROUPS = (("_DP_EP", "dp_ep"), ("_EP", "ep"))

# `Workload.cc:813-815`: a collective smaller than this is issued at this size.
ISSUE_FLOOR_BYTES = 4096

# The lanes of one rank. The stream runs every compute in schedule order. A blocking collective
# runs on one communicator lane, and the stream goes on only after its wait. Each deferred-wait
# collective runs on a lane of its own, from `_FIRST_DEFERRED_LANE` up in launch order, so the
# weight-gradient collectives overlap one another and the compute after them. A wait holds no
# lane, and every wait is on a lane that no operation holds: its `after` alone orders it, so a
# deferred wait does not wait for the stream.
_STREAM = HardwareResource(HardwareKind.GPU, 0)
_BLOCKING_COMMUNICATOR = HardwareResource(HardwareKind.GPU, 1)
_WAITS = HardwareResource(HardwareKind.GPU, 2)
_FIRST_DEFERRED_LANE = 3


class SimAIWorkloadError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SimAiSlot:
    compute_ns: int
    comm_type: str
    comm_bytes: int


@dataclass(frozen=True, slots=True)
class SimAiLayer:
    name: str
    dependency_layer: int
    forward: SimAiSlot
    input_grad: SimAiSlot
    weight_grad: SimAiSlot
    weight_update_ns: int


@dataclass(frozen=True)
class SimAIWorkload:
    policy: str
    parallelism: dict[str, int]
    layers: tuple[SimAiLayer, ...]

    def _header_value(self, name: str) -> int:
        if name not in self.parallelism:
            raise SimAIWorkloadError(f"the header of the SimAI workload has no `{name}:` value")
        return self.parallelism[name]

    @property
    def world_size(self) -> int:
        return self._header_value("all_gpus")

    @property
    def tensor_parallel_size(self) -> int:
        return self._header_value("model_parallel_NPU_group")

    @property
    def expert_parallel_size(self) -> int:
        return self._header_value("ep")

    @property
    def mode(self) -> int:
        """AICB's `mode:`: 0 (or absent) is a training step, 1 an inference forward pass."""
        return self.parallelism.get("mode", 0)


def parse_workload(path: Path | str) -> SimAIWorkload:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise SimAIWorkloadError("a SimAI workload needs a parallelism header and a layer count")
    header = lines[0].split()
    parallelism = {
        token.removesuffix(":"): int(header[index + 1])
        for index, token in enumerate(header)
        if index > 0 and token.endswith(":") and index + 1 < len(header)
    }
    for name in ("checkpoints", "checkpoint_initiates"):
        if parallelism.get(name):
            raise SimAIWorkloadError(f"{name} declares recomputation this reader does not expand")
    layer_count = int(lines[1])
    fields = " ".join(lines[2:]).split()
    if len(fields) != LAYER_TOKENS * layer_count:
        raise SimAIWorkloadError(
            f"{layer_count} layers need {LAYER_TOKENS * layer_count} tokens, got {len(fields)}"
        )
    return SimAIWorkload(
        policy=header[0],
        parallelism=parallelism,
        layers=tuple(
            _layer(fields[start : start + LAYER_TOKENS])
            for start in range(0, len(fields), LAYER_TOKENS)
        ),
    )


def write_repeated(workload: Path | str, steps: int, path: Path | str) -> None:
    """`steps` inference forward passes as one file: its rows repeated `steps` times, since SimAI
    and the simai section run one pass over a file's rows."""
    if parse_workload(workload).mode != 1:
        raise SimAIWorkloadError("only an inference (mode 1) workload repeats its rows")
    header, layer_count, *rows = Path(workload).read_text(encoding="utf-8").splitlines()
    lines = [header, str(int(layer_count) * steps), *rows * steps]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_op_graph(workload: SimAIWorkload) -> OpGraphBytes:
    """Every rank's operations, in the order the fwd-in-bckwd loop runs them, as one `OpGraph`:
    one collective call a scheduled slot and group that moves bytes."""
    builder = OpGraphBuilder(workload.world_size)
    calls: dict[tuple[int, tuple[int, ...]], int] = {}
    for rank in range(workload.world_size):
        _add_rank_operations(builder, workload, rank, calls)
    return builder.build()


def charged_compute_ns(workload: SimAIWorkload) -> int:
    """What the fwd-in-bckwd loop charges a rank in compute over one step.

    Every target spends the same declared times, so what a step takes beyond this is what its
    communication cost.
    """
    return sum(slot.compute_ns for _, _, slot in _scheduled_slots(workload))


def scheduled_collectives(workload: SimAIWorkload) -> tuple[str, ...]:
    """One name per collective the step moves bytes with, in the order it schedules them."""
    return tuple(
        slot.comm_type for _, _, slot in _scheduled_slots(workload) if not _does_move_nothing(slot)
    )


def _layer(tokens: list[str]) -> SimAiLayer:
    name, dependency_layer, *triple, weight_update_ns = tokens
    forward, input_grad, weight_grad = (
        SimAiSlot(int(triple[base]), triple[base + 1], int(triple[base + 2])) for base in (0, 3, 6)
    )
    return SimAiLayer(
        name=name,
        dependency_layer=int(dependency_layer),
        forward=forward,
        input_grad=input_grad,
        weight_grad=weight_grad,
        weight_update_ns=int(weight_update_ns),
    )


def _scheduled_slots(workload: SimAIWorkload) -> Iterator[tuple[int, str, SimAiSlot]]:
    """(layer index, slot name, slot) in the order the step runs them: an inference pass is the
    forward of each layer; a training step is every forward, then each layer's input gradient and
    weight gradient from the last layer down."""
    for index, layer in enumerate(workload.layers):
        yield index, "forward", layer.forward
    if workload.mode == 1:
        return
    for index in reversed(range(len(workload.layers))):
        layer = workload.layers[index]
        yield index, "input_grad", layer.input_grad
        yield index, "weight_grad", layer.weight_grad


def _does_defer_wait(slot_name: str) -> bool:
    """SimAI waits for a weight-gradient collective only before that layer's next forward."""
    return slot_name == "weight_grad"


def _does_move_nothing(slot: SimAiSlot) -> bool:
    """Whether the slot is compute alone: no collective, or one of no bytes.

    A collective of no bytes moves nothing, exactly as a one-rank communicator does,
    and AICB writes a dense model's two `moe_grad_norm` rows at zero bytes because their size is
    a multiple of an expert parameter count that is zero without experts.
    """
    return slot.comm_type == NO_COLLECTIVE or slot.comm_bytes < 1


def _add_rank_operations(
    builder: OpGraphBuilder,
    workload: SimAIWorkload,
    rank: int,
    calls: dict[tuple[int, tuple[int, ...]], int],
) -> None:
    """Rank `rank`'s operations: each slot's compute after the stream's previous compute or
    wait, then its collective's launch after that compute. A blocking collective's wait comes
    next and the stream goes on after it; a deferred one's waits come after the rank's last
    compute, in launch order. `calls` holds (slot index, group) -> call, shared by the ranks."""
    stream_after: tuple[int, ...] = ()
    deferred: list[tuple[str, int]] = []
    for slot_index, (layer_index, slot_name, slot) in enumerate(_scheduled_slots(workload)):
        label = f"{workload.layers[layer_index].name}_{layer_index}_{slot_name}"
        compute = builder.add_compute(rank, label, _STREAM, slot.compute_ns, after=stream_after)
        stream_after = (compute,)
        if _does_move_nothing(slot):
            continue
        kind, group = _collective_kind_and_group(slot.comm_type, slot_name)
        participants = _participants(workload, group, rank)
        # A one-rank communicator moves nothing; at TP 1 every tensor-parallel row of a SimAI
        # MoE workload is one.
        if len(participants) < 2:
            continue
        call = calls.get((slot_index, participants))
        if call is None:
            call = builder.add_collective(kind, _message_bytes(slot), participants)
            calls[slot_index, participants] = call
        if _does_defer_wait(slot_name):
            lane = HardwareResource(HardwareKind.GPU, _FIRST_DEFERRED_LANE + len(deferred))
            launch = builder.add_launch(rank, f"{label}_comm", lane, call, after=stream_after)
            deferred.append((label, launch))
            continue
        launch = builder.add_launch(
            rank, f"{label}_comm", _BLOCKING_COMMUNICATOR, call, after=stream_after
        )
        wait = builder.add_wait(rank, f"{label}_wait", _WAITS, [launch], after=[launch])
        stream_after = (wait,)
    for label, launch in deferred:
        builder.add_wait(rank, f"{label}_wait", _WAITS, [launch], after=[launch])


def _collective_kind_and_group(name: str, slot_name: str) -> tuple[CollectiveKind, str]:
    """Split a workload row's collective name into the kind and the group it spans.

    `Workload.cc` runs one if/else chain per slot over the same base names, each
    with a bare, an `_EP` and a `_DP_EP` form: the base name picks the kind, the
    suffix picks the group, and a bare name falls back to the slot's own group.
    """
    base_name, group = name, _SLOT_GROUPS[slot_name]
    for suffix, suffixed_group in _NAME_GROUPS:
        if name.endswith(suffix):
            base_name, group = name.removesuffix(suffix), suffixed_group
            break
    if base_name not in _COLLECTIVE_KINDS:
        raise SimAIWorkloadError(
            f"UltraSim admits {sorted(_COLLECTIVE_KINDS)} and this workload asks for {name!r}"
        )
    return _COLLECTIVE_KINDS[base_name], group


def _message_bytes(slot: SimAiSlot) -> int:
    return max(slot.comm_bytes, ISSUE_FLOOR_BYTES)


def _participants(workload: SimAIWorkload, group: str, rank: int) -> tuple[int, ...]:
    """The ranks one collective spans, as a subset communicator of the exact world.

    Megatron's default order is tp-cp-ep-dp-pp and this reader lays ranks out at cp 1
    and pp 1, so tensor parallelism is the fastest-varying dimension and expert
    parallelism the next: a tensor-parallel group is a contiguous block, an expert-parallel
    group is one tensor offset repeated through the surrounding `tp x ep` block, and a
    data-parallel group of either kind is every rank at this rank's own offset within the
    block its parallelism replicates.
    """
    group_size = workload.tensor_parallel_size
    if group == "tp":
        base = rank // group_size * group_size
        return tuple(range(base, base + group_size))
    if group == "ep":
        block = group_size * workload.expert_parallel_size
        base = rank // block * block + rank % group_size
        return tuple(range(base, base + block, group_size))
    if group in ("dp", "dp_ep"):
        if workload.parallelism.get("pp", 1) != 1:
            raise SimAIWorkloadError(
                "a data-parallel group does not span pipeline stages, and this "
                "reader only lays ranks out at pp 1"
            )
        stride = group_size
        if group == "dp_ep":
            stride *= workload.expert_parallel_size
        return tuple(range(rank % stride, workload.world_size, stride))
    raise SimAIWorkloadError(
        f"the {group!r} group's membership comes from SimAI's MockNcclGroup, which is "
        "not in the pinned reference, so this reader does not lay it out"
    )
