# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The PyTorch bytes GPU kernels take inside themselves, which no recording sees: a call's scratch
and a math library's workspaces, both measured by calibration, on top of what a recording held."""

from __future__ import annotations

from ultrasim.frontend.compute_modeling.pricing import OpCallPricer, format_op_call_key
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
    """The peak of the recording `workload` (`Trace`, its scopes among it) with what its kernels
    take: the most, over its operations, that its device held while one ran and that one's scratch
    (`OpCallPricer.find_scratch_bytes`), or its peak where that is more; and in `OTHER`
    the `workspace_bytes` a math library keeps for each thread that runs a GEMM, the forward's and
    the backward's. What no calibration measured counts 0 and is an unmeasured point of `pricer`.
    `build_op_calls` gives a graph's operations' op calls by index, and `step` the (tokens, request
    count) a serving step's are read at; a training call is read at its own tokens."""
    peak = workload.peak_memory
    scratch_bytes = 0
    gemm_passes = set()
    for graph in (workload, *workload.scopes.values()):
        for index, op_call in build_op_calls(graph.operations).items():
            if op_call.op_directory in _gemm_directories:
                gemm_passes.add(graph.operations[index].backward)
            tokens, request_count = step or (op_call.tokens, 0)
            call_bytes = pricer.find_scratch_bytes(
                op_call.op_directory, format_op_call_key(op_call.key), tokens, request_count
            )
            held = graph.operation_memory[index]
            if held.total_bytes + call_bytes > peak.total_bytes + scratch_bytes:
                peak, scratch_bytes = held, call_bytes
    if workspace_bytes is None and gemm_passes:
        pricer.unmeasured_points.add(("workspace_bytes", "", "scratch_bytes"))
    added = {
        MemoryHolder.OTHER: (workspace_bytes or 0) * len(gemm_passes),
        MemoryHolder.KERNEL_SCRATCH: scratch_bytes,
    }
    holder_to_bytes = dict(peak.holder_to_bytes)
    for holder, holder_bytes in added.items():
        if holder_bytes:
            holder_to_bytes[holder.value] = holder_to_bytes.get(holder.value, 0) + holder_bytes
    return PeakMemory(holder_to_bytes)
