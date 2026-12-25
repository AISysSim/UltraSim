# SPDX-FileCopyrightText: Copyright PyTorch contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: BSD-3-Clause

"""The live tensor memory of a block, by what holds it.

Migrated from PyTorch's `torch/distributed/_tools/mem_tracker.py` (`MemTracker`, BSD-3-Clause,
Copyright PyTorch contributors) at commit 08d8c569422ce8058f89d6cfb6735b7c16233aad. Every storage a
dispatched operator makes is counted once, at the bytes its device's allocator gives it, until it is
freed or resized. Each is a parameter, a buffer, a gradient, an activation, a temporary of the
backward, an optimizer's state or other, and moves from one type to another as its use is known.

What torch keeps beside that and nothing here reads is left out: the snapshots of each module at the
start, the end and the peak of its forward and backward, and the functions that print them. With
them went torch's refusal of a model whose forward runs again, which they alone needed.

What UltraSim's recordings need beside torch's is in the class: a fake collective's wait makes no
memory; a tensor the tracked block did not make counts from its first use; what an optimizer steps
and no module holds is the optimizer's state; a caller names what holds a tensor where no torch fact
does (`track_as`); no sharding propagation counts; the peak of a part of the block (`part_peak`).
"""

from __future__ import annotations

import contextlib
import math
import os
import weakref
from enum import Enum
from functools import partial
from typing import Callable, Iterator

import torch
from torch._guards import active_fake_mode
from torch.distributed._tools.common_utils import get_untyped_storages
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._sharding_prop import ShardingPropagator
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.weak import WeakIdKeyDictionary

from ultrasim.frontend import fake_collectives

from . import MemoryHolder, PeakMemory

# the CUDA caching allocator rounds every block up to 512 bytes (c10/cuda/CUDACachingAllocator.cpp)
_cuda_block_bytes = 2**9 if int(os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", 0)) == 0 else 1


class StorageType(Enum):
    """What a storage is used for."""

    PARAMETER = "parameter"
    BUFFER = "buffer"
    GRADIENT = "gradient"
    # made by a forward, one a checkpoint runs again in the backward included
    ACTIVATION = "activation"
    # made by a backward, the gradients of activations among it
    TEMPORARY = "temporary"
    OPTIMIZER_STATE = "optimizer_state"
    KV_CACHE = "kv_cache"
    OTHER = "other"


_storage_type_to_holder = {
    StorageType.PARAMETER: MemoryHolder.PARAMETERS,
    StorageType.GRADIENT: MemoryHolder.GRADIENTS,
    StorageType.OPTIMIZER_STATE: MemoryHolder.OPTIMIZER_STATE,
    StorageType.ACTIVATION: MemoryHolder.ACTIVATIONS,
    StorageType.TEMPORARY: MemoryHolder.ACTIVATIONS,
    StorageType.KV_CACHE: MemoryHolder.KV_CACHE,
    StorageType.BUFFER: MemoryHolder.OTHER,
    StorageType.OTHER: MemoryHolder.OTHER,
}


class _TrackedStorage:
    """A live storage: its device, its type and the bytes its device's allocator gives it, whole
    blocks of `block_bytes`. `owner_count` counts the storages that stand for it: a fake wait's
    output is its input's. `counted_at` is the tracker's step at which it took those bytes."""

    def __init__(
        self, storage: torch.UntypedStorage, device: torch.device, storage_type, block_bytes: int
    ) -> None:
        self.device = device
        self.block_bytes = block_bytes
        self.storage_type = storage_type
        self.owner_count = 1
        self.counted_at = 0
        self.set_bytes(storage)

    def set_bytes(self, storage: torch.UntypedStorage) -> None:
        self.storage_bytes = storage.nbytes()
        blocks = math.ceil(self.storage_bytes / self.block_bytes)
        self.allocated_bytes = blocks * self.block_bytes


class DeviceMemory:
    """The bytes held on one device at one instant, by type, and their sum; `copied_at` is the
    tracker's step at which a copy was made."""

    def __init__(self) -> None:
        self.type_to_bytes = dict.fromkeys(StorageType, 0)
        self.total_bytes = 0
        self.copied_at = 0

    def add(self, storage_type: StorageType, added_bytes: int) -> None:
        self.type_to_bytes[storage_type] += added_bytes
        self.total_bytes += added_bytes

    def copy(self, copied_at: int = 0) -> DeviceMemory:
        copied = DeviceMemory()
        copied.copied_at = copied_at
        copied.type_to_bytes = dict(self.type_to_bytes)
        copied.total_bytes = self.total_bytes
        return copied

    def to_peak_memory(self) -> PeakMemory:
        holder_to_bytes: dict[str, int] = {}
        for storage_type, held_bytes in self.type_to_bytes.items():
            if held_bytes:
                holder = _storage_type_to_holder[storage_type].value
                holder_to_bytes[holder] = holder_to_bytes.get(holder, 0) + held_bytes
        return PeakMemory(holder_to_bytes)


class MemoryTracker(TorchDispatchMode):
    """Counts the live storages of every device while it is entered. `modules` is a
    `torch.distributed._tools.mod_tracker.ModTracker`, entered around this mode, which tells a
    forward from a backward. A tensor made before it is entered counts from its first use, or from
    the start through `track_external`; every device is counted apart, and `device`, the block's,
    stands for a GPU: its storages are the CUDA caching allocator's blocks."""

    def __init__(self, modules, device: torch.device) -> None:
        super().__init__()
        self._modules = modules
        self._device = device
        self._storages = WeakIdKeyDictionary()
        self._device_to_live: dict[torch.device, DeviceMemory] = {}
        self._device_to_peak: dict[torch.device, DeviceMemory] = {}
        # the peaks of the parts of the block around the one running (`part_peak`)
        self._outer_peaks: list[dict[torch.device, DeviceMemory]] = []
        # grows by one each time a storage takes its bytes
        self._step = 0
        self._followed_modules: weakref.WeakSet = weakref.WeakSet()
        self._gradient_hooks = WeakIdKeyDictionary()
        self._global_hooks: tuple = ()
        self._is_optimizer_stepping = False
        # the module whose forward a checkpoint is running again in the backward, None outside one
        self._recomputed_module: weakref.ref | None = None
        self._fake_mode_at_entry = None
        self._is_propagating_sharding = False
        self._resize = torch.UntypedStorage.resize_
        self._propagate = ShardingPropagator._propagate_tensor_meta_non_cached

    def __enter__(self) -> MemoryTracker:
        hooks = torch.nn.modules.module
        self._global_hooks = (
            hooks.register_module_forward_pre_hook(self._enter_forward),
            hooks.register_module_forward_hook(self._leave_forward, always_call=True),
            register_optimizer_step_pre_hook(self._enter_optimizer_step),
            register_optimizer_step_post_hook(self._leave_optimizer_step),
        )
        self._follow_resizes()
        self._follow_sharding_propagation()
        self._device_to_peak = {}
        self._outer_peaks = []
        self._update_peaks()
        self._fake_mode_at_entry = active_fake_mode()
        return super().__enter__()

    def __exit__(self, *raised) -> None:
        super().__exit__(*raised)
        torch.UntypedStorage.resize_ = self._resize
        ShardingPropagator._propagate_tensor_meta_non_cached = self._propagate
        for handle in self._global_hooks:
            handle.remove()
        for handles in self._gradient_hooks.values():
            for handle in handles:
                handle.remove()
        self._gradient_hooks.clear()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # a DTensor first runs as the operators on its local shard, which come back here
        if DTensor in types:
            return NotImplemented
        kwargs = kwargs or {}
        if self._is_propagating_sharding or not self._is_block_fake_mode():
            return func(*args, **kwargs)
        for leaf in tree_leaves((args, kwargs)):
            if isinstance(leaf, torch.Tensor):
                self._track(leaf, StorageType.OTHER)
        output = func(*args, **kwargs)
        if func in fake_collectives.waits:
            self._share(args[0], output)
            return output
        if self._is_optimizer_stepping:
            storage_type = StorageType.OPTIMIZER_STATE
        elif self._modules.is_bw and self._recomputed_module is None:
            storage_type = StorageType.TEMPORARY
        else:
            storage_type = StorageType.ACTIVATION
        for leaf in tree_leaves(output):
            if isinstance(leaf, torch.Tensor):
                self._track(leaf, storage_type)
        self._update_peaks()
        return output

    def _is_block_fake_mode(self) -> bool:
        """Whether what runs now is the block's own: on real tensors, or under the fake mode the
        block runs in. An operator run under another fake mode asks for its output's shape alone."""
        fake_mode = active_fake_mode()
        return fake_mode is None or fake_mode is self._fake_mode_at_entry

    def track_external(self, *external) -> None:
        """Counts what was made before this mode is entered: modules (their parameters, buffers and
        gradients), optimizers (their states), and tensors, of type `OTHER`."""
        for held in tree_leaves(external):
            if isinstance(held, torch.Tensor):
                self._set_type(held, StorageType.OTHER)
            elif isinstance(held, torch.nn.Module):
                self._track_module(held)
            elif isinstance(held, torch.optim.Optimizer):
                self._track_optimizer_state(held)
            elif held is not None:
                raise TypeError(f"{type(held)} is no module, optimizer or tensor to track")

    def track_as(self, storage_type: StorageType, values) -> None:
        """The tensors in `values` counted as `storage_type`: for a tensor whose use no torch fact
        tells, a gradient a framework keeps in a buffer of its own or a KV cache."""
        for leaf in tree_leaves(values):
            if isinstance(leaf, torch.Tensor):
                self._set_type(leaf, storage_type, should_correct_peaks=True)

    def _track(self, tensor: torch.Tensor, storage_type: StorageType) -> None:
        """Counts the storages of `tensor` not counted yet as `storage_type`, one counted at its
        size now."""
        for storage in get_untyped_storages(tensor):
            entry = self._storages.get(storage)
            if entry is None:
                self._add(storage, tensor.device, storage_type)
            elif entry[0].storage_bytes != storage.nbytes():
                self._set_bytes(entry[0], storage)

    def _set_type(
        self, tensor: torch.Tensor, storage_type: StorageType, should_correct_peaks: bool = False
    ) -> None:
        """The storages of `tensor` counted as `storage_type`, whatever they were counted as; with
        `should_correct_peaks` in the peaks that held them too, for a use first known after the
        peak."""
        for storage in get_untyped_storages(tensor):
            entry = self._storages.get(storage)
            if entry is None:
                self._add(storage, tensor.device, storage_type)
                continue
            tracked = entry[0]
            holding = [self._device_to_live[tracked.device]]
            peaks = (self._device_to_peak, *self._outer_peaks) if should_correct_peaks else ()
            for device_to_peak in peaks:
                peak = device_to_peak.get(tracked.device)
                if peak is not None and tracked.counted_at <= peak.copied_at:
                    holding.append(peak)
            for memory in holding:
                memory.add(tracked.storage_type, -tracked.allocated_bytes)
                memory.add(storage_type, tracked.allocated_bytes)
            tracked.storage_type = storage_type

    def _add(self, storage: torch.UntypedStorage, device: torch.device, storage_type) -> None:
        block_bytes = _cuda_block_bytes if device.type == self._device.type else 1
        tracked = _TrackedStorage(storage, device, storage_type, block_bytes)
        self._storages[storage] = (tracked, weakref.ref(storage, partial(self._free, tracked)))
        self._count(tracked, tracked.allocated_bytes)

    def _share(self, launched: torch.Tensor, waited: torch.Tensor) -> None:
        """A real wait returns the tensor it is given; a fake one makes a new storage, which stands
        for that tensor's: the two count once, until both are freed."""
        tracked, _ = self._storages[launched.untyped_storage()]
        storage = waited.untyped_storage()
        if storage not in self._storages:
            tracked.owner_count += 1
            self._storages[storage] = (tracked, weakref.ref(storage, partial(self._free, tracked)))

    def _free(self, tracked: _TrackedStorage, _reference) -> None:
        tracked.owner_count -= 1
        if not tracked.owner_count:
            self._count(tracked, -tracked.allocated_bytes)

    def _set_bytes(self, tracked: _TrackedStorage, storage: torch.UntypedStorage) -> None:
        self._count(tracked, -tracked.allocated_bytes)
        tracked.set_bytes(storage)
        self._count(tracked, tracked.allocated_bytes)

    def _count(self, tracked: _TrackedStorage, added_bytes: int) -> None:
        if added_bytes > 0:
            self._step += 1
            tracked.counted_at = self._step
        live = self._device_to_live.setdefault(tracked.device, DeviceMemory())
        live.add(tracked.storage_type, added_bytes)

    def _follow_resizes(self) -> None:
        # `UntypedStorage.resize_` is no dispatched operator
        self._resize = resize = torch.UntypedStorage.resize_

        def tracked_resize(storage: torch.UntypedStorage, size: int):
            resized = resize(storage, size)
            entry = self._storages.get(storage)
            if entry is not None and entry[0].storage_bytes != storage.nbytes():
                self._set_bytes(entry[0], storage)
            return resized

        torch.UntypedStorage.resize_ = tracked_resize

    def _follow_sharding_propagation(self) -> None:
        """DTensor learns an operator's output shape by running it on global shapes, under the
        block's own fake mode when one is active: no rank allocates what that makes."""
        self._propagate = propagate = ShardingPropagator._propagate_tensor_meta_non_cached

        def uncounted_propagate(propagator, *arguments, **keywords):
            self._is_propagating_sharding = True
            try:
                return propagate(propagator, *arguments, **keywords)
            finally:
                self._is_propagating_sharding = False

        ShardingPropagator._propagate_tensor_meta_non_cached = uncounted_propagate

    def _update_peaks(self) -> None:
        for device, live in self._device_to_live.items():
            peak = self._device_to_peak.get(device)
            if peak is None or live.total_bytes > peak.total_bytes:
                self._device_to_peak[device] = live.copy(self._step)

    @contextlib.contextmanager
    def part_peak(self) -> Iterator[Callable[[], PeakMemory]]:
        """The part of the block run inside has a peak of its own, which the yielded function reads
        while the part runs and after it."""
        whole = self._device_to_peak
        self._outer_peaks.append(whole)
        self._device_to_peak = part = {}
        self._update_peaks()
        try:
            yield lambda: self._read(part)
        finally:
            self._device_to_peak = self._outer_peaks.pop()
            for device, peak in part.items():
                if device not in whole or peak.total_bytes > whole[device].total_bytes:
                    whole[device] = peak

    def peak_memory(self) -> PeakMemory:
        """What the block's device held at the instant it held the most."""
        return self._read(self._device_to_peak)

    def live_memory(self) -> PeakMemory:
        """What the block's device holds now."""
        return self._read(self._device_to_live)

    def _read(self, device_to_memory: dict[torch.device, DeviceMemory]) -> PeakMemory:
        held = [
            memory
            for device, memory in device_to_memory.items()
            if device.type == self._device.type
        ]
        if not held:
            return PeakMemory({})
        return max(held, key=lambda memory: memory.total_bytes).to_peak_memory()

    def _track_module(self, module: torch.nn.Module) -> None:
        for parameter in module.parameters():
            self._set_type(parameter, StorageType.PARAMETER)
            if parameter.grad is not None:
                self._set_type(parameter.grad, StorageType.GRADIENT)
        # a framework may name an attribute of its own `buffers` (Megatron's DDP)
        for buffer in torch.nn.Module.buffers(module):
            self._set_type(buffer, StorageType.BUFFER)

    def _track_optimizer_state(self, optimizer: torch.optim.Optimizer) -> None:
        for name_to_state in optimizer.state.values():
            for state in name_to_state.values():
                if isinstance(state, torch.Tensor):
                    self._set_type(state, StorageType.OPTIMIZER_STATE)

    def _track_stepped(self, optimizer: torch.optim.Optimizer) -> None:
        """What `optimizer` is given to step: a tensor no module holds is the optimizer's own copy
        of a parameter, part of its state."""
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                entry = self._storages.get(parameter.untyped_storage())
                if entry is None or entry[0].storage_type is not StorageType.PARAMETER:
                    self._set_type(
                        parameter, StorageType.OPTIMIZER_STATE, should_correct_peaks=True
                    )
                if parameter.grad is not None:
                    self._set_type(parameter.grad, StorageType.GRADIENT, should_correct_peaks=True)

    def _enter_forward(self, module: torch.nn.Module, inputs) -> None:
        if module not in self._followed_modules:
            self._followed_modules.add(module)
            self._track_module(module)
            self._follow_gradients(module)
        elif self._modules.is_bw and self._recomputed_module is None:
            self._recomputed_module = weakref.ref(module)

    def _leave_forward(self, module: torch.nn.Module, inputs, outputs) -> None:
        if self._recomputed_module is not None and self._recomputed_module() is module:
            self._recomputed_module = None

    def _follow_gradients(self, module: torch.nn.Module) -> None:
        """Each gradient of the module's parameters is a temporary of the backward until its
        parameter's hooks see it."""

        def track_gradient(gradient: torch.Tensor | None) -> None:
            # None: a framework's own hook has moved the gradient into its buffer
            if gradient is not None:
                self._set_type(gradient, StorageType.GRADIENT)

        for parameter in module.parameters():
            if parameter.requires_grad and parameter not in self._gradient_hooks:
                self._gradient_hooks[parameter] = (
                    parameter.register_hook(track_gradient),
                    parameter.register_post_accumulate_grad_hook(
                        lambda accumulated: track_gradient(accumulated.grad)
                    ),
                )

    def _enter_optimizer_step(self, optimizer, args, kwargs) -> None:
        self._track_stepped(optimizer)
        self._is_optimizer_stepping = True

    def _leave_optimizer_step(self, optimizer, args, kwargs) -> None:
        self._track_optimizer_state(optimizer)
        self._is_optimizer_stepping = False

    def peak(self) -> dict[torch.device, DeviceMemory]:
        """What each device held at the instant it held the most."""
        return {device: held.copy() for device, held in self._device_to_peak.items()}
