# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates
# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: BSD-3-Clause

"""The collectives a fake process group dispatches, read as UltraSim collectives.

Adapted from PyTorch's `torch/distributed/_tools/fake_collectives.py` (BSD-3-Clause, Copyright
(c) Meta Platforms, Inc. and affiliates): its operator sets and where each operator holds its
process group. UltraSim's own requirements differ from torch's in three places:

- A collective's bytes are its whole buffer, the `comm_size` the lowering divides among the
  ranks: an all-gather's output, a reduce-scatter's input, one side of an all-to-all. Torch's
  reads storage sizes, which count all of a buffer a view was cut from, and sums both sides of
  a functional all-to-all.
- Each operator is a collective kind (`CollectiveKind`), a wait, or ignored; any other is refused.
- A collective is waited on where it is: an eager one with `async_op=False` at once, a
  functional or `async_op=True` one where its output is first read, which under the fake
  process group is the only trace the wait leaves. A coalesced one is waited as its
  `_coalescing_manager` waits it.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Iterator

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as functional_collectives
from torch._C._distributed_c10d import FakeWork, ProcessGroup, _resolve_process_group
from torch.distributed.distributed_c10d import _coalescing_manager
from torch.utils._pytree import tree_leaves

from ultrasim.engine.lowering.op_graph import CollectiveKind

c10d = torch.ops.c10d
_c10d_functional = torch.ops._c10d_functional
_c10d_functional_autograd = torch.ops._c10d_functional_autograd

# Each supported launch: its collective kind, the argument that holds its process group (a boxed
# one for c10d, a group name for the functional ops) and the argument that is its whole buffer.
_launches = {
    c10d.allreduce_.default: (CollectiveKind.ALL_REDUCE, 1, 0),
    c10d.broadcast_.default: (CollectiveKind.BROADCAST, 1, 0),
    c10d.allgather_.default: (CollectiveKind.ALL_GATHER, 2, 0),
    c10d._allgather_base_.default: (CollectiveKind.ALL_GATHER, 2, 0),
    c10d.reduce_scatter_.default: (CollectiveKind.REDUCE_SCATTER, 2, 1),
    c10d._reduce_scatter_base_.default: (CollectiveKind.REDUCE_SCATTER, 2, 1),
    # `_coalescing_manager`'s fast path: one grouped NCCL launch of the summed buffers
    c10d.allgather_into_tensor_coalesced_.default: (CollectiveKind.ALL_GATHER, 2, 0),
    c10d.reduce_scatter_tensor_coalesced_.default: (CollectiveKind.REDUCE_SCATTER, 2, 1),
    c10d.alltoall_.default: (CollectiveKind.ALL_TO_ALL, 2, 1),
    c10d.alltoall_base_.default: (CollectiveKind.ALL_TO_ALL, 2, 1),
    _c10d_functional.all_reduce.default: (CollectiveKind.ALL_REDUCE, 2, 0),
    _c10d_functional.all_reduce_.default: (CollectiveKind.ALL_REDUCE, 2, 0),
    _c10d_functional.broadcast.default: (CollectiveKind.BROADCAST, 2, 0),
    _c10d_functional.broadcast_.default: (CollectiveKind.BROADCAST, 2, 0),
    _c10d_functional.all_gather_into_tensor.default: (CollectiveKind.ALL_GATHER, 2, None),
    _c10d_functional_autograd.all_gather_into_tensor.default: (CollectiveKind.ALL_GATHER, 2, None),
    _c10d_functional.all_gather_into_tensor_out.default: (CollectiveKind.ALL_GATHER, 2, "out"),
    _c10d_functional.reduce_scatter_tensor.default: (CollectiveKind.REDUCE_SCATTER, 3, 0),
    _c10d_functional_autograd.reduce_scatter_tensor.default: (CollectiveKind.REDUCE_SCATTER, 3, 0),
    _c10d_functional.all_to_all_single.default: (CollectiveKind.ALL_TO_ALL, 3, 0),
    _c10d_functional_autograd.all_to_all_single.default: (CollectiveKind.ALL_TO_ALL, 3, 0),
}
waits = {_c10d_functional.wait_tensor.default}


def _fake_work(*args):
    return FakeWork().boxed()


# torch's fake collectives (`torch.distributed._tools.fake_collectives`) give every c10d op a Meta
# kernel returning a FakeWork but the coalesced ones, which a fake tensor then cannot run; theirs,
# as torch writes the others
_coalesced_meta = torch.library.Library("c10d", "IMPL")
for _name in ("allgather_into_tensor_coalesced_", "reduce_scatter_tensor_coalesced_"):
    _coalesced_meta.impl(_name, _fake_work, "Meta")
# The functional output handed back under a new tensor, for autograd: still the same output.
# A torch without the operator has nothing to alias.
aliases = (
    {_c10d_functional._wrap_tensor_autograd.default}
    if hasattr(_c10d_functional, "_wrap_tensor_autograd")
    else set()
)
# A barrier synchronises and moves nothing a trace records.
ignored = {c10d.barrier.default, c10d.monitored_barrier_.default}


def is_collective(func) -> bool:
    """Whether `func` belongs to torch.distributed rather than to a computation."""
    return func.namespace in ("c10d", "_c10d_functional", "_c10d_functional_autograd", "_dtensor")


def kind(func) -> CollectiveKind:
    """The collective kind `func` launches; an unsupported one is refused."""
    if func not in _launches:
        raise NotImplementedError(f"tracing {func} is not supported yet")
    return _launches[func][0]


def group_ranks(func, args) -> tuple[int, ...]:
    """The global ranks of the process group `func` runs on."""
    held = args[_launches[func][1]]
    group = ProcessGroup.unbox(held) if func.namespace == "c10d" else _resolve_process_group(held)
    return tuple(dist.get_process_group_ranks(group))


def buffer_bytes(func, args, kwargs, output) -> int:
    """The whole buffer the collective moves, in the tensor's own bytes."""
    position = _launches[func][2]
    buffer = (
        output if position is None else kwargs[position] if position == "out" else args[position]
    )
    return sum(
        leaf.numel() * leaf.element_size()
        for leaf in tree_leaves(buffer)
        if isinstance(leaf, torch.Tensor)
    )


_coalesced = {
    c10d.allgather_into_tensor_coalesced_.default,
    c10d.reduce_scatter_tensor_coalesced_.default,
}


def _coalescing_async_ops() -> bool | None:
    """The `async_ops` of the `_coalescing_manager` running this launch, None outside one: read off
    its frame, as a caller may hold the manager under any name."""
    frame = sys._getframe()
    while frame is not None and frame.f_code is not _coalescing_manager.__wrapped__.__code__:
        frame = frame.f_back
    if frame is None:
        return None
    return frame.f_locals["async_ops"]


def does_wait_at_once(func, args, kwargs) -> bool:
    """An eager collective called with `async_op=False` waits before it returns; a functional
    one, or an eager one with `async_op=True`, waits where its output is first read. A coalesced
    one waits on its manager's exit when the manager's `async_ops` is False (`work.wait()` there),
    whatever its schema's `async_op`."""
    if func.namespace != "c10d":
        return False
    if func in _coalesced:
        async_ops = _coalescing_async_ops()
        if async_ops is not None:
            return not async_ops
    names = [argument.name for argument in func._schema.arguments]
    position = names.index("async_op")
    held = args[position] if position < len(args) else kwargs.get("async_op", True)
    return held is False


@contextlib.contextmanager
def fake_process_group(world_size: int, rank: int) -> Iterator[None]:
    """torch's fake process group as rank `rank` of `world_size`, unless the caller set one up."""
    if dist.is_initialized():
        if dist.get_world_size() != world_size:
            raise ValueError(
                f"the process group spans {dist.get_world_size()} ranks, " f"not {world_size}"
            )
        yield
        return
    from torch.testing._internal.distributed.fake_pg import FakeStore

    dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=world_size)
    try:
        yield
    finally:
        dist.destroy_process_group()


@contextlib.contextmanager
def replicated_objects() -> Iterator[None]:
    """An object all-gather answered as the SPMD world answers it, the captured rank's object from
    every rank of the group: torch pickles the object into a tensor, which under the fake mode is
    fake and cannot be read back.
    """
    gather = dist.all_gather_object

    def replicated(object_list, obj, group=None):
        object_list[:] = [obj] * len(object_list)

    dist.all_gather_object = replicated
    try:
        yield
    finally:
        dist.all_gather_object = gather


@contextlib.contextmanager
def deferred_functional_waits() -> Iterator[None]:
    """Functional collectives as in eager execution: under a `FakeTensorMode` torch takes them
    to be compiled and waits on each at once, which hides the overlap the trace must keep."""
    taken_as_traced = functional_collectives._are_we_tracing
    functional_collectives._are_we_tracing = lambda: False
    try:
        yield
    finally:
        functional_collectives._are_we_tracing = taken_as_traced
