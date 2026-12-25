# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Inductor's fusion rule, shared by a compiled serving launch and Megatron's compiled
regions: each run of fusible calls (`grouped_runs`) is one GPU kernel over the bytes crossing the
fused group's boundary (`fused_groups`); a pointwise value Inductor recomputes in its readers
(`inlined`) is not stored and is read as the tensors it is computed from."""

from __future__ import annotations

from .pricing import OpCall

# `run_group_key`'s answer for an extern call inside the compiled graph: Inductor schedules around
# it, so a fused group may span it
extern_kernel = object()
# torch 2.10 `torch/_inductor/config.py:687,691`: a value read more than once is stored above 4
# reads (`ir.py:8593-8613` `should_realize_on_reuse`), any value above 8 (`graph.py:1898-1902`,
# `ir.py:8581-8591`)
realize_reads_threshold = 4
realize_acc_reads_threshold = 8
# The op directory of a GPU kernel Inductor emits for a fused group, keyed by its boundary bytes
# alone.
FUSED_KERNEL_DIRECTORY = "inductor_fused_kernel"


def build_fused_kernel(run: list[OpCall], moved_bytes: int) -> OpCall:
    """The GPU kernel Inductor emits for the fused group `run`, moving `moved_bytes` across its
    boundary (`boundary_bytes`), at the members' common enclosing module."""
    key = (FUSED_KERNEL_DIRECTORY, ("boundary_bytes", moved_bytes))
    return OpCall(
        FUSED_KERNEL_DIRECTORY, key, 0, moved_bytes, _common_module(run), is_compiled=True
    )


def fused_runs(sequence: list, run_group_key) -> list:
    """`sequence` with each fused group replaced by its GPU kernel (`fused_kernel`); a fused group
    that emits none dropped."""
    found = []
    for entry, moved_bytes in fused_groups(sequence, run_group_key):
        if not isinstance(entry, list):
            found.append(entry)
        elif moved_bytes is not None:
            found.append(build_fused_kernel(entry, moved_bytes))
    return found


def fused_groups(sequence: list, run_group_key) -> list:
    """Each entry of `grouped_runs` with the bytes its GPU kernel moves: a run's boundary bytes
    (`boundary_bytes`), or None when every write a later call reads is inlined (Inductor stores
    none of them, so no GPU kernel runs); any other item with None."""
    grouped = grouped_runs(sequence, run_group_key)
    recomputed = inlined(grouped, run_group_key)
    # each fused group's storages read by a call after it, an inlined storage's read as reads of its
    # sources
    read_later = {}
    seen = set()
    for index in range(len(grouped) - 1, -1, -1):
        members = grouped[index]
        if isinstance(members, list):
            read_later[index] = set(seen)
        else:
            members = [members]
        for member in members:
            for storage, offset, size in member.reads:
                for source, _, _ in recomputed.get(storage, ((storage, offset, size),)):
                    seen.add(source)
    groups = []
    for index, entry in enumerate(grouped):
        if not isinstance(entry, list):
            groups.append((entry, None))
            continue
        stored = {
            storage
            for member in entry
            for storage, _, _ in member.writes
            if storage in read_later[index]
        }
        if stored and stored <= recomputed.keys():
            groups.append((entry, None))
            continue
        groups.append((entry, boundary_bytes(entry, read_later[index], recomputed)))
    return groups


# The aten ops Inductor leaves to a library GPU kernel (cuBLAS), as it does every op of another
# namespace (`ExternKernel`)
EXTERN_ATEN_DIRECTORIES = ("aten.mm", "aten.addmm", "aten.bmm")


def is_extern_directory(op_directory: str) -> bool:
    """Whether Inductor leaves a call of the op whose profiling-table directory is `op_directory`
    (`aten.mm`) to its own GPU kernel: a library GEMM or an op outside aten (a framework's or custom
    GPU kernel)."""
    return op_directory in EXTERN_ATEN_DIRECTORIES or not op_directory.startswith("aten.")


def is_extern(item: OpCall) -> bool:
    """Whether Inductor leaves `item` to its own GPU kernel (`is_extern_directory`)."""
    return is_extern_directory(item.op_directory)


def is_reduction_op(name: str) -> bool:
    """Whether an aten overload is a reduction (torch's `reduction` tag: a norm's mean) or a
    softmax, which Inductor lowers with the pointwise ops around it as one reduction GPU kernel."""
    import torch

    packet, _, overload = name.partition(".")
    operator = getattr(getattr(torch.ops.aten, packet, None), overload or "default", None)
    if packet in ("_softmax", "_log_softmax"):
        return True
    return operator is not None and torch.Tag.reduction in operator.tags


def is_pointwise_op(name: str) -> bool:
    """Whether an aten overload carries torch's `pointwise` tag: each output element a function of
    the input elements at its own index, one elementwise GPU kernel."""
    import torch

    packet, _, overload = name.partition(".")
    operator = getattr(getattr(torch.ops.aten, packet, None), overload or "default", None)
    return operator is not None and torch.Tag.pointwise in operator.tags


def is_view_op(name: str) -> bool:
    """Whether an aten overload returns an alias of its input (a slice of the gathered logits at one
    request), which launches no GPU kernel."""
    import torch

    packet, _, overload = name.partition(".")
    operator = getattr(getattr(torch.ops.aten, packet, None), overload or "default", None)
    if operator is None:
        return False
    return any(
        argument.alias_info is not None and not argument.alias_info.is_write
        for argument in operator._schema.arguments
    )


def pointwise_sources(call) -> tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...]:
    """Each storage `call` (its operations in order) writes through pointwise ops alone
    (`Operation.pointwise`), with the tensors that computation reads from outside that chain: a
    tensor from outside the call, or one a non-pointwise op of the call wrote (a reduction's output,
    which Inductor stores). A view passes its tensor through.
    """
    computed = {}
    for operation in call:
        if operation.pointwise:
            sources = {}
            for storage, offset, size in operation.reads:
                for tensor in computed.get(storage, ((storage, offset, size),)):
                    key = tensor[0], tensor[1]
                    sources[key] = max(tensor[2], sources.get(key, 0))
            tensors = tuple((source, offset, size) for (source, offset), size in sources.items())
            for storage, _, _ in operation.writes:
                computed[storage] = tensors
            continue
        if is_view_op(operation.name):
            continue
        for storage, _, _ in operation.writes:
            computed.pop(storage, None)
    return tuple(computed.items())


def _producers_and_readers(grouped: list, run_group_key) -> tuple[dict, dict]:
    """Each pointwise value's (piece, sources), its first producer's, and each produced storage's
    later readers as (piece, member) in order."""
    # a piece is one compiled graph: it ends at a boundary item and, in a training region, where the
    # region changes
    piece = 0
    piece_key = None
    producers = {}
    readers = {}
    for entry in grouped:
        member = isinstance(entry, list)
        items = entry if member else [entry]
        key = run_group_key(items[0])
        if key is None or (member and key != piece_key):
            piece += 1
            piece_key = key
        for item in items:
            # an extern call's output is a buffer it writes, so only a fused group member computes a
            # value Inductor may inline
            own = dict(item.pointwise_sources) if member else {}
            for storage, _, _ in item.reads:
                if storage in producers and storage not in own:
                    readers.setdefault(storage, []).append((piece, member))
            for storage, sources in own.items():
                producers.setdefault(storage, (piece, sources))
    return producers, readers


def inlined(grouped: list, run_group_key) -> dict[int, tuple[tuple[int, int, int], ...]]:
    """The storages Inductor recomputes in their readers instead of storing, each with the stored
    tensors its recomputation reads. A pointwise value (`OpCall.pointwise_sources`) is recomputed
    unless Inductor realizes it (torch 2.10): an extern call reads it (`ir.py:6146`
    `ExternKernel.realize_input`), it leaves the compiled piece (`graph.py:1479`, a graph output: a
    reader past a boundary item, or none), it is read more than once from over
    `realize_reads_threshold` tensors (`graph.py:1895` `mark_reuse`), or it reads over
    `realize_acc_reads_threshold` (`graph.py:1898`). A reduction's output has no pointwise source,
    so it is always stored (`lowering.py:6220`).
    """
    producers, readers = _producers_and_readers(grouped, run_group_key)
    decided = {}
    for storage, (piece, sources) in producers.items():
        found = readers.get(storage, [])
        if not found or any(not member or reader_piece != piece for reader_piece, member in found):
            continue
        resolved = {}
        for source in sources:
            for tensor in decided.get(source[0], (source,)):
                key = tensor[0], tensor[1]
                resolved[key] = max(tensor[2], resolved.get(key, 0))
        reused = len(found) > 1 and len(resolved) > realize_reads_threshold
        if reused or len(resolved) > realize_acc_reads_threshold:
            continue
        decided[storage] = tuple(
            (source, offset, size) for (source, offset), size in resolved.items()
        )
    return decided


def grouped_runs(sequence: list, run_group_key) -> list:
    """`sequence` with each fused group a list placed at its first member (`run_group_key`: the
    fused group an item may join, None for a boundary Inductor fuses nothing across,
    `extern_kernel` for an extern call a fused group may span). A member joins the open fused
    group unless its key differs, a reduction precedes it over a different
    element count, its call's (`OpCall.output_elements`) where it belongs to a module call (the
    q/k norm and its rotary), it depends on an extern or boundary item placed after the fused
    group's first member, or it writes a storage such an item reads or writes (the MLA q and kv
    norms around q_b are one combo GPU kernel)."""
    grouped = []
    run = []
    run_key = None
    run_start = 0
    # each storage's latest extern or boundary position it depends on (a member's write inherits its
    # reads'), and the latest extern or boundary position that read it
    storage_to_written_position = {}
    storage_to_read_position = {}
    for position, item in enumerate(sequence):
        key = run_group_key(item)
        if key is None or key is extern_kernel:
            if key is None:
                run = []
            grouped.append(item)
            for storage, _, _ in getattr(item, "reads", ()):
                storage_to_read_position[storage] = position
            for storage, _, _ in getattr(item, "writes", ()):
                storage_to_written_position[storage] = position
            continue
        latest = max(
            (storage_to_written_position.get(storage, -1) for storage, _, _ in item.reads),
            default=-1,
        )
        hazard = max(
            (
                max(
                    storage_to_read_position.get(storage, -1),
                    storage_to_written_position.get(storage, -1),
                )
                for storage, _, _ in item.writes
            ),
            default=-1,
        )
        if run and (
            key != run_key or max(latest, hazard) > run_start or _does_end_run(run[-1], item)
        ):
            run = []
        if not run:
            grouped.append(run)
            run_key = key
            run_start = position
        run.append(item)
        for storage, _, _ in item.writes:
            storage_to_written_position[storage] = latest
    return grouped


def _does_end_run(previous: OpCall, item: OpCall) -> bool:
    if not previous.is_reduction or item.is_reduction:
        return False
    return previous.output_elements != item.output_elements


def boundary_bytes(run: list[OpCall], read_later: set[int], recomputed: dict | None = None) -> int:
    """The bytes a fused group moves: the tensors it reads from outside it and the tensors it writes
    that a later call reads (`read_later`, by storage), each (storage, offset) once. A read of a
    storage Inductor recomputes (`inlined`) reads the tensors it is computed from instead, and its
    write is not stored."""
    recomputed = recomputed or {}
    written = set()
    crossing = {}
    for member in run:
        for storage, offset, size in member.reads:
            if storage in written:
                continue
            for source, source_offset, source_size in recomputed.get(
                storage, ((storage, offset, size),)
            ):
                if source not in written:
                    key = "read", source, source_offset
                    crossing[key] = max(source_size, crossing.get(key, 0))
        for storage, offset, size in member.writes:
            written.add(storage)
            if storage in read_later and storage not in recomputed:
                crossing["write", storage, offset] = max(
                    size, crossing.get(("write", storage, offset), 0)
                )
    return sum(crossing.values())


def _common_module(members: list[OpCall]) -> str:
    """The longest module path the members share: one rotary module serves every layer, traced under
    one layer's path, so a q/k norm and rotary fused group's is the layers or its own attention."""
    paths = [member.module.split(".") for member in members]
    common = []
    for parts in zip(*paths):
        if any(part != parts[0] for part in parts):
            break
        common.append(parts[0])
    return ".".join(common)
