# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The PyTorch bytes GPU kernels take inside themselves, which no recording sees: a call's scratch
and a math library's workspaces, both measured by calibration, on top of what a recording held."""

from __future__ import annotations

import numbers
from collections.abc import Callable

from ultrasim.frontend.compute_modeling.pricer import Pricer
from ultrasim.frontend.compute_modeling.pricing import (
    WORKSPACE_POINT,
    OpCall,
    OpCallPricer,
    format_op_call_key,
)
from ultrasim.frontend.operator_cost import build_operation_op_calls

from . import MemoryHolder, PeakMemory

# the calls that run in cuBLAS or cuBLASLt
_gemm_directories = {"aten.mm", "aten.addmm", "aten.bmm", "aten.baddbmm"}


def calculate_peak_with_scratch(
    workload,
    pricer: OpCallPricer,
    workspace_bytes: int | None,
    build_op_calls=build_operation_op_calls,
    step: tuple[int, int] | None = None,
) -> PeakMemory:
    """The peak of the recording `workload` with what its kernels take (`_calculate_kernel_peak`), a
    call's scratch the measured one (`OpCallPricer.find_scratch_bytes`). What no calibration
    measured counts 0 and is an unmeasured point of `pricer`. `build_op_calls` gives a graph's
    operations' op calls by index, and `step` the (tokens, request count) a serving step's are read
    at; a training call is read at its own tokens."""

    def build_index_to_scratch_bytes(_, calls: dict[int, OpCall]) -> dict[int, int]:
        return {
            index: pricer.find_scratch_bytes(
                op_call.op_directory,
                format_op_call_key(op_call.key),
                *(step or (op_call.tokens, 0)),
            )
            for index, op_call in calls.items()
        }

    return _calculate_kernel_peak(
        workload,
        build_op_calls,
        build_index_to_scratch_bytes,
        workspace_bytes,
        pricer.unmeasured_points,
    )


def calculate_traced_peak(
    workload, pricer: Pricer, workspace_bytes: int | None, unmeasured_points: set
) -> PeakMemory:
    """The peak of an `ultrasim.trace` recording `workload` with what its kernels take
    (`_calculate_kernel_peak`), an operation's scratch the one `pricer` gives. A `workspace_bytes`
    no calibration measured is added to `unmeasured_points`. Raises `ValueError` for scratch bytes
    that are no integer of 0 or more."""

    def build_index_to_scratch_bytes(operations, calls: dict[int, OpCall]) -> dict[int, int]:
        index_to_scratch_bytes = {}
        for index in calls:
            scratch_bytes = pricer.find_scratch_bytes(operations[index])
            if not isinstance(scratch_bytes, numbers.Integral) or scratch_bytes < 0:
                raise ValueError(
                    f"the pricer returned {scratch_bytes!r} for the scratch bytes of operation "
                    f"{index} ({operations[index].name}); scratch bytes are an integer, 0 or more"
                )
            index_to_scratch_bytes[index] = int(scratch_bytes)
        return index_to_scratch_bytes

    return _calculate_kernel_peak(
        workload,
        build_operation_op_calls,
        build_index_to_scratch_bytes,
        workspace_bytes,
        unmeasured_points,
    )


def _calculate_kernel_peak(
    workload,
    build_op_calls,
    build_index_to_scratch_bytes: Callable[[list, dict[int, OpCall]], dict[int, int]],
    workspace_bytes: int | None,
    unmeasured_points: set,
) -> PeakMemory:
    """The peak of the recording `workload` (`Trace`, its scopes among it) with what its kernels
    take: the most, over its operations, that its device held while one ran and that one's scratch
    (`build_index_to_scratch_bytes` of a graph's operations and their op calls), or its peak where
    that is more; and in `OTHER` the `workspace_bytes` a math library keeps for each thread that
    runs a GEMM, the forward's and the backward's, 0 and one of `unmeasured_points` when None."""
    peak = workload.peak_memory
    scratch_bytes = 0
    gemm_passes = set()
    for graph in (workload, *workload.scopes.values()):
        calls = build_op_calls(graph.operations)
        index_to_scratch_bytes = build_index_to_scratch_bytes(graph.operations, calls)
        for index, op_call in calls.items():
            if op_call.op_directory in _gemm_directories:
                gemm_passes.add(graph.operations[index].backward)
            call_bytes = index_to_scratch_bytes[index]
            held = graph.operation_memory[index]
            if held.total_bytes + call_bytes > peak.total_bytes + scratch_bytes:
                peak, scratch_bytes = held, call_bytes
    if workspace_bytes is None and gemm_passes:
        unmeasured_points.add(WORKSPACE_POINT)
    added = {
        MemoryHolder.OTHER: (workspace_bytes or 0) * len(gemm_passes),
        MemoryHolder.KERNEL_SCRATCH: scratch_bytes,
    }
    holder_to_bytes = dict(peak.holder_to_bytes)
    for holder, holder_bytes in added.items():
        if holder_bytes:
            holder_to_bytes[holder.value] = holder_to_bytes.get(holder.value, 0) + holder_bytes
    return PeakMemory(holder_to_bytes)
