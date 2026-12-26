# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Record one rank's forward at a symbolic token count `T` into a symbolic recording, and bind it.

    guard_evaluator = GuardEvaluator(SymbolDomain(range(2, 257)))
    with (
        fake_mode,
        symbolic_tracing.record(world_size=2, model=model) as recording,
        symbolic_sizes(fake_mode, guard_evaluator, DispatchCache()) as tokens,
    ):
        model(torch.zeros(tokens, 16))
    at_129 = symbolic_tracing.bind(recording, guard_evaluator.symbol_domain, 129)

The symbolic recorder (`_SymbolicRecorder`) is the concrete recorder (`tracing._Recorder`) with its
size sites replaced. Every operation it records passes one unwrap point
(`_UnwrappedOperations.append`), which turns each torch symbolic value into its size node's
`symbolic.Node`, or the plain number when the node is a constant; `bind` evaluates the nodes at one
`T` into the recording a concrete block at that `T` records. A count over tensors whose sizes may
cross a threshold inside the domain is a value, never a decision: an op's element size, and the
live bytes, whose small-pool test is a select and whose peak is a max.

The two recorders are separate code paths until the symbolic one is proven: each site here that
repeats a concrete one says so in its docstring ("Duplicates `tracing...`").
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import weakref
from typing import Iterator

import torch
from torch._guards import active_fake_mode
from torch._subclasses.fake_tensor import DynamicOutputShapeException, FakeTensorMode
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nested._internal.nested_tensor import NestedTensor
from torch.utils._pytree import tree_leaves, tree_map

from . import fake_collectives, symbolic, tracing
from .fakification import fakify
from .memory import PeakMemory
from .size_node import SizeNode, call_site
from .symbolic import SymbolDomain, SymbolicRefusal

_symbolic_types = (torch.SymInt, torch.SymFloat, torch.SymBool)
_atom_types = frozenset((int, float, bool, str, type(None)))
_symbolic_names = frozenset(kind.__name__ for kind in _symbolic_types)


def _size_value(value: torch.SymInt | torch.SymFloat | torch.SymBool) -> symbolic.Operand:
    """A torch symbolic value as its size node's operand: the `symbolic.Node`, or the plain
    number of the node's type when the node is a constant. A symbolic value no size node carries
    refuses `escape`."""
    node = value.node
    if not isinstance(node, SizeNode):
        raise SymbolicRefusal(
            "escape",
            symbolic.T,
            call_site(),
            detail=f"a {type(value).__name__} carrying {type(node).__name__}, not a size node",
        )
    if isinstance(node.value, symbolic.Node):
        return node.value
    return node.pytype(node.value)


def _unwrapped(value):
    return _size_value(value) if isinstance(value, _symbolic_types) else value


def _sizes_mapped(value, convert):
    """`value` with `convert` applied to every value under its tuples, lists, dicts and
    dataclass instances that is none of them, the same object where none changed (an integer
    recording maps to itself)."""
    kind = type(value)
    if kind in _atom_types:
        return value
    if isinstance(value, (tuple, list)):
        items = [_sizes_mapped(item, convert) for item in value]
        if all(new is old for new, old in zip(items, value)):
            return value
        if isinstance(value, list):
            return items
        return kind(*items) if hasattr(kind, "_fields") else tuple(items)
    if isinstance(value, dict):
        items = {key: _sizes_mapped(item, convert) for key, item in value.items()}
        if all(items[key] is item for key, item in value.items()):
            return value
        return items
    if hasattr(kind, "__dataclass_fields__"):
        changed = {}
        for name in kind.__dataclass_fields__:
            item = getattr(value, name)
            new = _sizes_mapped(item, convert)
            if new is not item:
                changed[name] = new
        return dataclasses.replace(value, **changed) if changed else value
    return convert(value)


def _flop_count(flops) -> symbolic.Operand:
    """`int(flops)`; a symbolic count as the recorded `int` of its size, replayed at `bind`."""
    if isinstance(flops, _symbolic_types):
        return symbolic.int_(_size_value(flops))
    return int(flops)


def _symbolic_size(tensors) -> symbolic.Operand | None:
    """The first size a size node carries in the shapes of `tensors`, or None."""
    for tensor in tensors:
        for size in tensor.shape:
            if isinstance(size, torch.SymInt) and isinstance(size.node, SizeNode):
                return _size_value(size)
    return None


def _element_bytes(values) -> symbolic.Operand:
    """`tracing._element_bytes` as a value: the largest element count is a max, and the element
    size the widest of the tensors whose count is that largest, so it is exact at every `T` for
    every element size. Duplicates `tracing._element_bytes`."""
    sizes = [
        (_unwrapped(tensor.numel()), tensor.element_size())
        for tensor in tree_leaves(values)
        if isinstance(tensor, torch.Tensor)
    ]
    largest = functools.reduce(symbolic.maximum, (elements for elements, _ in sizes), 0)
    return functools.reduce(
        symbolic.maximum,
        (symbolic.where(symbolic.eq(elements, largest), size, 0) for elements, size in sizes),
        0,
    )


def _metadata(value, should_read_values: bool = True):
    """`tracing._metadata`, with a size kept as a value, which the unwrap point turns into its
    node."""
    if isinstance(value, _symbolic_types):
        return value
    return tracing._metadata(value, should_read_values)


def call_arguments(
    arguments, keywords, schema=None, should_read_values: bool = True
) -> tuple[tuple, dict]:
    """`tracing.call_arguments` with each size kept as a value (`_metadata`).
    Duplicates `tracing.call_arguments`."""
    if schema is not None:
        bound = {argument.name: argument.default_value for argument in schema.arguments}
        bound.update(zip((argument.name for argument in schema.arguments), arguments))
        arguments, keywords = (), {**bound, **keywords}
    return tree_map(
        functools.partial(_metadata, should_read_values=should_read_values),
        (tuple(arguments), dict(keywords)),
    )


class _UnwrappedOperations(list):
    """A symbolic recording's operations, and the unwrap point: each operation appended is recorded
    with each torch symbolic value in it as its size (`_size_value`). Every site of the recorder
    appends here, `tracing.record_operator` among them."""

    def append(self, operation: tracing.Operation) -> None:
        # a kernel's size argument recorded by `tracing.call_arguments` lost its value
        for argument in tree_leaves(operation.arguments):
            if (
                isinstance(argument, tracing.ObjectMetadata)
                and argument.type_name in _symbolic_names
            ):
                raise SymbolicRefusal(
                    "escape",
                    symbolic.T,
                    call_site(),
                    detail=(
                        f"{operation.name}: a {argument.type_name} argument recorded as an object"
                    ),
                )
        super().append(_sizes_mapped(operation, _unwrapped))


class _SymbolicRecorder(tracing._Recorder):
    """The concrete recorder with its size sites taken at a symbolic `T`: a data-dependent output
    shape refuses `unsupported`, a compute op's flops, size arguments and element size are recorded
    as values, its tensor bytes are kept by layout (`_tensor_bytes`), and a scope (`tracing.scope`)
    refuses, since a symbolic recording holds operations only.

    The live bytes and their peak are `symbolic` operands, and each counted storage keeps the
    reference that uncounts it with the bytes it counted. Their arithmetic is the size DAG's, which
    asks no guard, so a storage freed after `symbolic_sizes` closes (in a weakref callback)
    uncounts to a correct expression."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # each tensor layout's bytes (`_tensor_bytes`), for the recording's life
        self._bytes_at_layout: dict[tuple, symbolic.Operand] = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        try:
            return self._dispatched(func, types, args, kwargs or {})
        except DynamicOutputShapeException as error:
            # an output shape read off the data has no size at a symbolic T
            tensors = [
                argument
                for argument in tree_leaves((args, kwargs or {}))
                if isinstance(argument, torch.Tensor)
            ]
            size = _symbolic_size(tensors)
            if size is None:
                raise
            raise SymbolicRefusal(
                "unsupported", size, call_site(), detail=f"{func}: data-dependent output shape"
            ) from error

    def _dispatched(self, func, types, args, kwargs):
        """Duplicates `tracing._Recorder.__torch_dispatch__`, with the recorder's tensor bytes
        (`_tensor_bytes`)."""
        if DTensor in types or NestedTensor in types:
            return NotImplemented
        output, tensors = self._run(func, args, kwargs)
        if func is tracing.aten._local_scalar_dense.default:
            return output
        if not self.is_propagating and not self._is_outside_model():
            self._count_live(output, tensors)
        if func._overloadpacket is tracing.aten.to:
            if output is args[0]:
                return output
            if tracing._non_blocking(func, args, kwargs):
                kwargs = {**kwargs, "non_blocking": True}
            func = tracing.aten._to_copy.default
        if self._is_host_data_lift(func, output):
            self._record_compute(
                tracing.aten._to_copy.default, tracing.aten._to_copy, args, kwargs, output
            )
            self.synchronize((), "copy_to_device_sync")
            return output
        if self._is_passthrough(func, args, output):
            return output
        collective = fake_collectives.is_collective(func)
        packet = func._overloadpacket
        if (
            not collective
            and not self._tensor_bytes(output)
            and func._schema.returns
            and not tracing.get_custom_op_name(packet)
        ):
            return output
        self._wait_on_arguments((args, kwargs))
        self._record_operator(func, packet, args, kwargs, output, collective)
        return output

    def _tensor_bytes(self, values) -> symbolic.Operand:
        """Duplicates `tracing._tensor_bytes`, each tensor's bytes kept by its sizes, strides and
        element size for the recording's life, so that a tensor of a layout seen before asks no
        guard and builds no size. One tensor's bytes are its kept size itself, with no `0 +`."""
        total = None
        for leaf in tree_leaves(values):
            if isinstance(leaf, torch.Tensor):
                layout = (
                    tuple(_unwrapped(size) for size in leaf.shape),
                    tuple(_unwrapped(stride) for stride in leaf.stride()),
                    leaf.element_size(),
                )
                leaf_bytes = self._bytes_at_layout.get(layout)
                if leaf_bytes is None:
                    elements = math.prod(
                        size for size, stride in zip(leaf.shape, leaf.stride()) if stride
                    )
                    leaf_bytes = self._bytes_at_layout[layout] = elements * leaf.element_size()
                total = leaf_bytes if total is None else total + leaf_bytes
        return 0 if total is None else total

    def tensors(self, values) -> tuple[tuple[int, int, symbolic.Operand], ...]:
        """Duplicates `tracing._Recorder.tensors`, with the recorder's tensor bytes
        (`_tensor_bytes`)."""
        tensors = []
        for leaf in tree_leaves(values):
            if not isinstance(leaf, torch.Tensor):
                continue
            storage = StorageWeakRef(leaf.untyped_storage())
            held = self.storage_ids.get(storage)
            if held is None or held[1].expired():
                held = (self.storages_seen, storage)
                self.storages_seen += 1
                self.storage_ids[storage] = held
            tensors.append((held[0], leaf.storage_offset(), self._tensor_bytes(leaf)))
        return tuple(tensors)

    def _count_live(self, output, inputs) -> None:
        """Duplicates `tracing._Recorder._count_live`, with the small-pool test a select on the
        block-rounded size (`tracing.block_rounded`) and the peak a max."""
        input_storages = {StorageWeakRef(tensor.untyped_storage()) for tensor in inputs}
        for output_value in tree_leaves(output):
            if (
                not isinstance(output_value, torch.Tensor)
                or output_value.device.type != self.device.type
            ):
                continue
            storage = output_value.untyped_storage()
            if storage in self._live_storages or StorageWeakRef(storage) in input_storages:
                continue
            size = tracing.block_rounded(_unwrapped(storage.nbytes()))
            counted = symbolic.where(symbolic.gt(size, tracing.small_pool_bytes), size, 0)
            # a plain 0: the storage is in the small pool at every T
            if not isinstance(counted, symbolic.Node) and counted == 0:
                continue
            self._live_storages[storage] = (
                weakref.ref(storage, functools.partial(self._uncount_live, counted)),
                counted,
            )
            self.live_bytes += counted
            self.live_peak_bytes = symbolic.maximum(self.live_peak_bytes, self.live_bytes)

    @contextlib.contextmanager
    def uncounted_resizes(self) -> Iterator[None]:
        """Duplicates `tracing._Recorder.uncounted_resizes`, uncounting the bytes the storage
        counted."""
        resize = torch.UntypedStorage.resize_

        def resized(storage, size):
            if size == 0 and storage in self._live_storages:
                self.live_bytes -= self._live_storages[storage][1]
                del self._live_storages[storage]
            return resize(storage, size)

        torch.UntypedStorage.resize_ = resized
        try:
            yield
        finally:
            torch.UntypedStorage.resize_ = resize

    def part_peak(self) -> contextlib.AbstractContextManager:
        # its first operation refuses the scope; a scope with none holds nothing
        return contextlib.nullcontext(lambda: PeakMemory({}))

    def _attribution(self) -> dict:
        """Duplicates `tracing._Recorder._attribution`, with the peak a max; a scope refuses."""
        if self.scope:
            raise SymbolicRefusal(
                "unsupported",
                symbolic.T,
                call_site(),
                detail=f"tracing.scope {self.scope!r} in a symbolic recording",
            )
        called = {"live_peak_bytes": symbolic.maximum(self.live_peak_bytes, self.live_bytes)}
        self.live_peak_bytes = 0
        if self.host_call:
            called.update(
                host_call=self.host_call,
                host_engine=self.host_engine,
                host_call_start=not self.has_host_call_started,
            )
            self.has_host_call_started = True
        innermost = self.accumulating or max(
            sorted(self.modules.parents), key=lambda name: name.count(".")
        )
        if self.framework and len(self.modules.parents) == 1 and not self.accumulating:
            innermost = self.framework
        return {
            "module": innermost,
            "backward": self.modules.is_bw,
            "recomputed": self.modules.recomputing > 0,
            "fused": self.region,
            **called,
        }

    def _record_compute(self, func, packet, args, kwargs, output) -> None:
        """Duplicates `tracing._Recorder._record_compute`, with the symbolic flop count
        (`_flop_count`), size arguments (`call_arguments`) and element size (`_element_bytes`); its
        bytes are the concrete rule's (`tracing._calculate_moved_bytes`) over the recorder's tensor
        bytes (`_tensor_bytes`)."""
        flops = tracing.calculate_op_flops(func, args, kwargs)
        op_name = tracing.get_custom_op_name(packet)
        if op_name:
            identity = {
                "op_name": op_name,
                "arguments": call_arguments(args, kwargs, func._schema),
            }
        elif packet in tracing._copies:
            identity = {"features": tracing._copy_features(func, args, output)}
        elif packet in tracing._reductions:
            identity = {"features": (("input_element_bytes", args[0].element_size()),)}
        elif packet in tracing._fills:
            identity = {"features": (("element_bytes", args[0].element_size()),)}
        else:
            identity = {"features": (("element_bytes", _element_bytes((args, kwargs, output))),)}
        if not op_name:
            # an aten op's call as made, which a sweep replays (`profiler._make_replay`) on seeded
            # values: reading a real tensor's would synchronize the trace at every op
            identity["arguments"] = call_arguments(args, kwargs, should_read_values=False)
        pointwise = packet in tracing._pointwise_copies or (
            torch.Tag.pointwise in func.tags and not func._schema.is_mutable
        )
        read = (args, tracing._read_keywords(func, kwargs))
        self.operations.append(
            tracing.Operation(
                name=func.__name__,
                flops=_flop_count(flops),
                bytes=tracing._calculate_moved_bytes(
                    func, packet, args, kwargs, output, self._tensor_bytes
                ),
                shapes=tracing._tensor_shapes(read) + tracing._tensor_shapes(output),
                output_shapes=tracing._tensor_shapes(output),
                reads=self.tensors((args, kwargs)),
                writes=self.tensors(output),
                pointwise=pointwise,
                **identity,
                **self._attribution(),
            )
        )


@dataclasses.dataclass(frozen=True)
class Cut:
    """A symbolic recorder's state at one point of its block, no collective wait pending, with one
    tensor of the block as the head input (`cut`): what a block recorded later continues as the cut
    block would have (`record(cut=...)`). It holds no tensor: each storage by its weak reference,
    and the head input by its storage's id, its live bytes, its dtype and its sizes past the
    first.

    `live_bytes` counts every storage counted live at the cut; `live_storages` holds each of them
    but the head input's, with the bytes it counted, so a later block that frees one uncounts it as
    the cut block would have."""

    operations: tuple[tracing.Operation, ...]
    storage_ids: dict
    storages_seen: int
    live_bytes: symbolic.Operand
    live_peak_bytes: symbolic.Operand
    live_storages: tuple[tuple[weakref.ref, symbolic.Operand], ...]
    # the module tracker's names, so a module first called after the cut is named as before it
    module_names: weakref.WeakKeyDictionary
    seen_modules: weakref.WeakSet
    # None: the head input's storage has no id yet, or is not counted live
    head_input_storage_id: int | None
    head_input_live_bytes: symbolic.Operand | None
    head_input_dtype: torch.dtype
    head_input_device: torch.device
    head_input_inner_shape: tuple[int, ...]


def cut(head_input: torch.Tensor) -> Cut:
    """The active symbolic recorder's `Cut` here, with `head_input` the head input. A collective
    wait still pending, or a `head_input` that is not contiguous from offset 0 or has a symbolic
    size past its first, refuses `head-cut`: a later block reads a fresh tensor of the same layout
    in its place."""
    recorder = tracing._active_recorder()
    pending_launches = recorder.pending_launch_ids()
    if pending_launches:
        raise SymbolicRefusal(
            "head-cut", symbolic.T, call_site(), detail=f"{len(pending_launches)} waits pending"
        )
    inner_shape = tuple(_unwrapped(size) for size in head_input.shape[1:])
    if (
        head_input.storage_offset() != 0
        or not head_input.is_contiguous()
        or any(isinstance(size, symbolic.Node) for size in inner_shape)
    ):
        raise SymbolicRefusal(
            "head-cut",
            symbolic.T,
            call_site(),
            detail=(
                f"head input of stride {tuple(head_input.stride())}, "
                f"offset {head_input.storage_offset()}"
            ),
        )
    storage = head_input.untyped_storage()
    storage_entry = recorder.storage_ids.get(StorageWeakRef(storage))
    counted = recorder._live_storages.get(storage)
    return Cut(
        operations=tuple(recorder.operations),
        storage_ids=dict(recorder.storage_ids),
        storages_seen=recorder.storages_seen,
        live_bytes=recorder.live_bytes,
        live_peak_bytes=recorder.live_peak_bytes,
        live_storages=tuple(
            (weakref.ref(live_storage), live_storage_bytes)
            for live_storage, (_, live_storage_bytes) in recorder._live_storages.items()
            if live_storage is not storage
        ),
        module_names=weakref.WeakKeyDictionary(recorder.modules._known_modules),
        seen_modules=weakref.WeakSet(recorder.modules._seen_modules),
        head_input_storage_id=(
            None if storage_entry is None or storage_entry[1].expired() else storage_entry[0]
        ),
        head_input_live_bytes=None if counted is None else counted[1],
        head_input_dtype=head_input.dtype,
        head_input_device=head_input.device,
        head_input_inner_shape=inner_shape,
    )


def _continued(recorder: _SymbolicRecorder, at: Cut) -> None:
    """`recorder` set to the state `at` holds. Each storage counted live at the cut and still
    alive is counted by `recorder` until it is freed or resized to 0. One freed before `recorder`
    starts stays in its live bytes: what freed it is the end of the cut block (its inputs and
    locals going out of scope), which in the block the cut stands for comes after the
    continuation."""
    recorder.operations.extend(at.operations)
    recorder.storage_ids = dict(at.storage_ids)
    recorder.storages_seen = at.storages_seen
    recorder.live_bytes = at.live_bytes
    recorder.live_peak_bytes = at.live_peak_bytes
    for reference, live_storage_bytes in at.live_storages:
        live_storage = reference()
        if live_storage is not None:
            recorder._live_storages[live_storage] = (
                weakref.ref(
                    live_storage, functools.partial(recorder._uncount_live, live_storage_bytes)
                ),
                live_storage_bytes,
            )
    recorder.modules._known_modules.update(at.module_names)
    recorder.modules._seen_modules.update(at.seen_modules)


def head_input_stand_in(at: Cut, rows: int) -> torch.Tensor:
    """In a block continuing `at` (`record(cut=at)`), a fresh tensor of the head input's dtype
    and inner sizes, `rows` rows, standing for the head input's first `rows` rows: it has the head
    input storage's id and live bytes."""
    recorder = tracing._active_recorder()
    stand_in = torch.empty(
        (rows, *at.head_input_inner_shape), dtype=at.head_input_dtype, device=at.head_input_device
    )
    storage = stand_in.untyped_storage()
    if at.head_input_storage_id is not None:
        reference = StorageWeakRef(storage)
        recorder.storage_ids[reference] = (at.head_input_storage_id, reference)
    if at.head_input_live_bytes is not None:
        recorder._live_storages[storage] = (
            weakref.ref(
                storage, functools.partial(recorder._uncount_live, at.head_input_live_bytes)
            ),
            at.head_input_live_bytes,
        )
    return stand_in


@contextlib.contextmanager
def record(
    *,
    world_size: int,
    rank: int = 0,
    model: torch.nn.Module | None = None,
    device: torch.device | str = "cpu",
    cut: Cut | None = None,
) -> Iterator[tracing.Trace]:
    """`tracing.record` with the symbolic recorder: inside `size_node.symbolic_sizes` the block
    records a symbolic recording, which holds operations only: no scope, and an empty
    `peak_memory`, which a concrete recording of the same model gives. With
    `cut` the block continues it: the recording's operations start with the cut's, and its storage
    ids, live bytes and module names go on from the cut's. Duplicates `tracing.record`."""
    workload = tracing.Trace(world_size, _UnwrappedOperations())
    caller_mode = active_fake_mode()
    fake_mode = caller_mode or FakeTensorMode(allow_non_fake_inputs=True)
    modules = tracing._Modules()
    recorder = _SymbolicRecorder(workload.operations, modules, torch.device(device))
    if cut is not None:
        _continued(recorder, cut)
    with contextlib.ExitStack() as stack:
        stack.enter_context(fakify())
        stack.enter_context(fake_collectives.fake_process_group(world_size, rank))
        stack.enter_context(fake_collectives.deferred_functional_waits())
        stack.enter_context(fake_collectives.replicated_objects())
        stack.enter_context(tracing._fake_parameters(model, fake_mode, torch.device(device)))
        if caller_mode is None:
            stack.enter_context(fake_mode)
        stack.enter_context(modules)
        # so a module is named before its parameters are followed
        stack.callback(
            torch.nn.modules.module.register_module_forward_pre_hook(
                recorder.follow_parameters
            ).remove
        )
        stack.enter_context(recorder)
        stack.enter_context(recorder.unrecorded_sharding_propagation())
        stack.enter_context(recorder.uncounted_resizes())
        stack.enter_context(tracing.synchronizations())
        yield workload
    recorder.close()


def bind(recording: tracing.Trace, symbol_domain: SymbolDomain, t: int) -> tracing.Trace:
    """The symbolic `recording` at `T = t`: every node in its operations evaluated there, in
    Python's own arithmetic, by `symbol_domain` (the one its block's sizes asked), into the
    recording a concrete block at `t` records; a `t` outside `symbol_domain` refuses `domain`."""
    if t not in symbol_domain.token_counts:
        raise SymbolicRefusal("domain", symbolic.T, "symbolic_tracing.bind", witnesses=(t,))

    def bound(operand):
        return symbol_domain.value_at(operand, t) if isinstance(operand, symbolic.Node) else operand

    return tracing.Trace(
        recording.world_size,
        [_sizes_mapped(operation, bound) for operation in recording.operations],
    )
