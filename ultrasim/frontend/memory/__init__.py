# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One rank's device memory, as `tracing.record` records it, and whether it fits the rank's GPU.

`PeakMemory` (`Trace.peak_memory`) is the most PyTorch bytes the recorded block held on its device
at one instant, by what held them. `report_memory` is the one verdict on it, of a traced model, a
training rank and a serving engine rank alike. What a process holds beyond PyTorch's bytes (the CUDA
context, NCCL's buffers) is no part of a recording: it is measured, and given to the verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

GIB = 2**30

# the project's fidelity band: how far below the real execution's a simulated peak may be
PEAK_ERROR_FRACTION = 0.10


class MemoryHolder(StrEnum):
    """What holds a live PyTorch byte. `OTHER` is a module's buffers, what the block was given from
    outside it and the workspaces a math library keeps; `KERNEL_SCRATCH` what a kernel takes inside
    itself while it runs (`memory.scratch`)."""

    PARAMETERS = "parameters"
    GRADIENTS = "gradients"
    OPTIMIZER_STATE = "optimizer_state"
    ACTIVATIONS = "activations"
    KV_CACHE = "kv_cache"
    OTHER = "other"
    KERNEL_SCRATCH = "kernel_scratch"


@dataclass(frozen=True)
class PeakMemory:
    """The PyTorch bytes live at the instant a block held the most, by `MemoryHolder`; a holder that
    held nothing then is absent."""

    holder_to_bytes: dict[str, int]

    @property
    def total_bytes(self) -> int:
        return sum(self.holder_to_bytes.values())


class MemoryFit(StrEnum):
    """Whether one rank's memory fits its GPU (`report_memory`)."""

    OK = "ok"
    AT_RISK = "at_risk"
    OUT_OF_MEMORY = "out_of_memory"


def report_memory(peak_memory: PeakMemory, non_torch_bytes: int, gpu_memory_bytes: int) -> dict:
    """The memory metrics of a rank whose PyTorch bytes peak at `peak_memory`, in a process that
    holds `non_torch_bytes` beyond them, on a GPU of `gpu_memory_bytes`: out of memory when the two
    pass the GPU's memory, at risk when they pass it at a peak whose estimated part is
    `PEAK_ERROR_FRACTION` higher: all of it but the KV cache, which the engine sizes to what the
    rest leaves."""
    peak_bytes = peak_memory.total_bytes
    estimated_bytes = peak_bytes - peak_memory.holder_to_bytes.get(MemoryHolder.KV_CACHE, 0)
    headroom_bytes = gpu_memory_bytes - peak_bytes - non_torch_bytes
    fit = MemoryFit.OK
    if headroom_bytes < 0:
        fit = MemoryFit.OUT_OF_MEMORY
    elif headroom_bytes - estimated_bytes * PEAK_ERROR_FRACTION < 0:
        fit = MemoryFit.AT_RISK
    return {
        "peak_memory_bytes": peak_bytes,
        "memory_headroom_bytes": headroom_bytes,
        "memory_fit": fit,
        "holder_to_peak_bytes": dict(peak_memory.holder_to_bytes),
    }


def format_memory_section(peak_memory: PeakMemory, non_torch_bytes: int) -> str:
    """The `breakdown.md` section of a rank's memory: its peak's bytes by holder, then those its
    process holds beyond PyTorch's."""
    rows = [*peak_memory.holder_to_bytes.items(), ("non_torch", non_torch_bytes)]
    lines = ["", "| memory holder | GiB |", "| --- | --- |"]
    lines += [f"| {holder} | {held_bytes / GIB:.2f} |" for holder, held_bytes in rows]
    return "\n".join(lines) + "\n"
