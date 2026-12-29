# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The machine rates, each measured on its own mechanism on the node with torch; each
prints `BENCH <mechanism> <value> <spread>`. The CUDA terms' microbenchmarks
(`host_cost.CUDA_TERMS`), torch, the driver and torch.distributed only, each returning {variant:
`TermReading`}, or those {term: {variant: ...}} of one benchmark several terms share.

Started by ultrasim.calibrate only, in a process that sees only the cards it measures
(`host_cards.select_cards`); not a user command.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

copy_bytes = 1 << 30
repeats = 5
empty_cache_shapes = ((1 << 30, 4), (1 << 30, 64), (4 << 30, 4), (4 << 30, 64))


@dataclass(frozen=True)
class Reading:
    """One machine rate: the mechanism measured, the resource it holds, its unit, its value and its
    spread."""

    mechanism: str
    resource: str
    unit: str
    value_ns: float
    spread: float


def _timed_ns(run, setup=None) -> list[int]:
    """`run()` once to warm up, then `repeats` times, each after `setup()`, in ns, the device
    synchronized."""
    import torch

    samples = []
    for repeat in range(repeats + 1):
        if setup is not None:
            setup()
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        run()
        torch.cuda.synchronize()
        if repeat:
            samples.append(time.perf_counter_ns() - started)
    return samples


def _reading(mechanism: str, resource: str, unit: str, samples: list[int], count: int) -> Reading:
    per_count = [sample / count for sample in samples]
    median = statistics.median(per_count)
    return Reading(mechanism, resource, unit, median, (max(per_count) - min(per_count)) / median)


def _copy(mechanism: str, source, destination) -> Reading:
    samples = _timed_ns(lambda: destination.copy_(source))
    return _reading(mechanism, "train_pcie", "byte", samples, copy_bytes)


def pcie_h2d_pinned() -> Reading:
    """A 1 GiB pinned host-to-device copy, median of 5 after a warm-up, in ns a byte."""
    import torch

    source = torch.ones(copy_bytes, dtype=torch.uint8, pin_memory=True)
    return _copy(
        "pcie_h2d_pinned", source, torch.empty(copy_bytes, dtype=torch.uint8, device="cuda")
    )


def pcie_d2h_pinned() -> Reading:
    """A 1 GiB device-to-pinned-host copy, median of 5 after a warm-up, in ns a byte."""
    import torch

    source = torch.ones(copy_bytes, dtype=torch.uint8, device="cuda")
    return _copy(
        "pcie_d2h_pinned", source, torch.empty(copy_bytes, dtype=torch.uint8, pin_memory=True)
    )


def h2d_pageable() -> Reading:
    """A 1 GiB pageable host-to-device copy, median of 5 after a warm-up, in ns a byte."""
    import torch

    source = torch.ones(copy_bytes, dtype=torch.uint8)
    return _copy("h2d_pageable", source, torch.empty(copy_bytes, dtype=torch.uint8, device="cuda"))


def empty_cache_terms(shapes_ns) -> tuple[Reading, Reading]:
    """The two mechanisms kill fact 9 showed, from (bytes, segments, ns) at two sizes × two segment
    counts: ns a segment, the segment slope at each size, and ns a byte, the size slope at each
    segment count; each the mean of its two slopes, its spread their difference over that mean."""
    ns = {(total_bytes, segments): value for total_bytes, segments, value in shapes_ns}
    small, large = sorted({total_bytes for total_bytes, _segments in ns})
    few, many = sorted({segments for _bytes, segments in ns})
    per_segment = [(ns[size, many] - ns[size, few]) / (many - few) for size in (small, large)]
    per_byte = [
        (ns[large, segments] - ns[small, segments]) / (large - small) for segments in (few, many)
    ]
    terms = []
    for mechanism, unit, slopes in (
        ("empty_cache_segment", "segment", per_segment),
        ("empty_cache", "byte", per_byte),
    ):
        mean = sum(slopes) / len(slopes)
        terms.append(
            Reading(mechanism, "train_host", unit, mean, (max(slopes) - min(slopes)) / mean)
        )
    return tuple(terms)


def empty_cache() -> tuple[Reading, Reading]:
    """`torch.cuda.empty_cache` after freeing a known allocation, at two sizes × two segment counts
    (kill fact 9), each printed as an `EMPTY_CACHE` line; the readings are `empty_cache_terms` of
    the four medians."""
    import torch

    shapes_ns = []
    for total_bytes, segments in empty_cache_shapes:

        def allocate(total_bytes=total_bytes, segments=segments):
            tensors = [
                torch.empty(total_bytes // segments, dtype=torch.uint8, device="cuda")
                for _ in range(segments)
            ]
            del tensors

        torch.cuda.empty_cache()
        samples = _timed_ns(torch.cuda.empty_cache, allocate)
        reserved = torch.cuda.memory_reserved()
        median = statistics.median(samples)
        shapes_ns.append((total_bytes, segments, median))
        print(
            f"EMPTY_CACHE bytes {total_bytes} segments {segments} ns {median:.0f} "
            f"spread {(max(samples) - min(samples)) / median:.1%} reserved_after {reserved}",
            flush=True,
        )
    return empty_cache_terms(shapes_ns)


def d2h_pageable() -> Reading:
    """A 1 GiB device-to-pageable-host copy, median of 5 after a warm-up, in ns a byte."""
    import torch

    source = torch.ones(copy_bytes, dtype=torch.uint8, device="cuda")
    return _copy("d2h_pageable", source, torch.empty(copy_bytes, dtype=torch.uint8))


@dataclass(frozen=True)
class TermReading:
    """One CUDA term's variant: its unit, the median ns a count, the spread of its repeats and its
    source (measured, or estimated: an NCCL term at world size 1)."""

    unit: str
    value_ns: float
    spread: float
    source: str = "measured"


call_batches = 11
calls_per_batch = 100
# torch's large-pool page under expandable segments: the allocator maps and unmaps memory a 20 MiB
# handle at a time
handle_bytes = 20 << 20
handle_counts = (16, 64)
ipc_tensors = 32


def device_line() -> str:
    """The visible GPU, torch's version and the visible GPU count."""
    import torch

    return (
        f"device {torch.cuda.get_device_name()} torch {torch.__version__} "
        f"visible {torch.cuda.device_count()}"
    )


def _median(unit: str, samples: list[float], source: str = "measured") -> TermReading:
    median = statistics.median(samples)
    return TermReading(unit, median, (max(samples) - min(samples)) / median, source)


def _call_ns(call, unit: str = "call") -> TermReading:
    """`call()` `calls_per_batch` times from an idle device, timed on the host; the median over
    `call_batches` batches after a warm-up batch. A batch stays below the launch queue's depth, so
    an asynchronous call never waits on the device."""
    import torch

    samples = []
    for batch in range(call_batches + 1):
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        for _ in range(calls_per_batch):
            call()
        elapsed = time.perf_counter_ns() - started
        if batch:
            samples.append(elapsed / calls_per_batch)
    torch.cuda.synchronize()
    return _median(unit, samples)


def launch_floor() -> dict[str, TermReading]:
    """An empty kernel's launch (torch's spin kernel at 0 cycles, no dispatcher), ns a kernel."""
    import torch

    return {"kernel": _call_ns(lambda: torch.cuda._sleep(0), "kernel")}


def graph_launch() -> dict[str, TermReading]:
    """The replay of a captured graph of one empty kernel, ns a graph."""
    import torch

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.cuda._sleep(0)
    return {"graph": _call_ns(graph.replay, "graph")}


def sync() -> dict[str, TermReading]:
    """A host sync's return on an idle device, ns a call: an event recorded and synchronized, the
    current stream's and the device's synchronize, `item()` of a one-element tensor and a blocking
    copy of a four-element one to the host.
    """
    import torch

    event = torch.cuda.Event()
    scalar = torch.ones(1, device="cuda")
    small = torch.ones(4, device="cuda")

    def event_sync():
        event.record()
        event.synchronize()

    return {
        "event": _call_ns(event_sync),
        "stream": _call_ns(torch.cuda.current_stream().synchronize),
        "device": _call_ns(torch.cuda.synchronize),
        "item": _call_ns(scalar.item),
        "blocking_copy": _call_ns(lambda: small.to("cpu")),
    }


def copy() -> dict[str, TermReading]:
    """The four PCIe copies of 1 GiB, ns a byte, each the median of `repeats` readings."""
    rates = {
        "h2d_pinned": pcie_h2d_pinned,
        "d2h_pinned": pcie_d2h_pinned,
        "h2d_pageable": h2d_pageable,
        "d2h_pageable": d2h_pageable,
    }
    return {
        variant: _median("byte", [rate().value_ns for _ in range(repeats)])
        for variant, rate in rates.items()
    }


copy_variants = ("h2d_pinned", "d2h_pinned", "h2d_pageable", "d2h_pageable")
# The GPU counts copying at once the node's concurrent copies are measured at, GPUs 0 to k - 1.
concurrent_gpus = (2, 4, 8)


class RankExitedError(RuntimeError):
    """A benchmark rank's process exited before it put all its readings."""


class _RankReadings:
    """The items the ranks put on `queue`, an item's first field its rank, and the ranks that have
    exited short of `puts_per_rank` items."""

    def __init__(self, queue, processes: list, puts_per_rank: int) -> None:
        self.queue, self.processes, self.puts_per_rank = queue, processes, puts_per_rank
        self.found: list = []
        self.delivered = [0] * len(processes)

    @property
    def is_complete(self) -> bool:
        return len(self.found) == len(self.processes) * self.puts_per_rank

    def try_take(self, timeout_s: float) -> bool:
        """Takes one item within `timeout_s`; whether one came."""
        import queue as queue_module

        try:
            item = self.queue.get(timeout=timeout_s)
        except queue_module.Empty:
            return False
        self.found.append(item)
        self.delivered[item[0]] += 1
        return True

    def list_short_ranks(self) -> list[int]:
        return [
            rank
            for rank, process in enumerate(self.processes)
            if process.exitcode is not None and self.delivered[rank] < self.puts_per_rank
        ]

    def gather(self, name: str) -> None:
        """Takes every item, or raises `RankExitedError` once a rank has exited short."""
        while not self.is_complete:
            if self.try_take(1) or not self.list_short_ranks():
                continue
            # what an exited rank put before it exited is already in the pipe
            while self.try_take(1):
                pass
            if short := self.list_short_ranks():
                codes = {rank: self.processes[rank].exitcode for rank in short}
                raise RankExitedError(
                    f"{name}: ranks {short} exited before their readings (exit codes {codes})"
                )


def run_ranks_at_once(target, count: int, arguments: tuple, puts_per_rank: int) -> list:
    """`target(rank, *arguments, barrier, queue)` in one spawned process a rank, ranks 0 to
    `count` - 1 sharing `barrier`; returns the `puts_per_rank` items each rank puts on `queue`,
    an item's first field its rank.

    A rank that exits before it has put all its items (a crash, a CUDA error, a kill) raises
    `RankExitedError` and stops the other ranks: they would wait at the barrier, and this process
    on the queue, forever."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(count), context.Queue()
    processes = [
        context.Process(target=target, args=(rank, *arguments, barrier, queue))
        for rank in range(count)
    ]
    for process in processes:
        process.start()
    readings = _RankReadings(queue, processes, puts_per_rank)
    try:
        readings.gather(target.__name__)
    finally:
        if not readings.is_complete:
            for process in processes:
                if process.exitcode is None:
                    process.terminate()
        for process in processes:
            process.join()
    return readings.found


def _copies_at_once(rank: int, barrier, queue) -> None:
    """One GPU's four copies of 1 GiB, each repeat begun with the other processes' (`barrier`): ns
    a byte, the median of `repeats` after a warm-up, put on `queue` by variant."""
    import torch

    torch.cuda.set_device(rank)
    device = torch.ones(copy_bytes, dtype=torch.uint8, device="cuda")
    pinned = torch.ones(copy_bytes, dtype=torch.uint8, pin_memory=True)
    pageable = torch.ones(copy_bytes, dtype=torch.uint8)
    copies = {
        "h2d_pinned": lambda: device.copy_(pinned),
        "d2h_pinned": lambda: pinned.copy_(device),
        "h2d_pageable": lambda: device.copy_(pageable),
        "d2h_pageable": lambda: pageable.copy_(device),
    }
    for variant, run in copies.items():
        samples = []
        for repeat in range(repeats + 1):
            torch.cuda.synchronize()
            barrier.wait()
            started = time.perf_counter_ns()
            run()
            torch.cuda.synchronize()
            if repeat:
                samples.append((time.perf_counter_ns() - started) / copy_bytes)
        queue.put((rank, variant, samples))


def _copy_readings(count: int) -> dict[str, TermReading]:
    """The four copies with GPUs 0 to `count` - 1 copying at once, one process a GPU: each
    variant's slowest process's median, since a step waits for its slowest rank."""
    found = run_ranks_at_once(_copies_at_once, count, (), len(copy_variants))
    readings = {}
    for variant in copy_variants:
        medians = [_median("byte", samples) for _, each, samples in found if each == variant]
        readings[variant] = max(medians, key=lambda reading: reading.value_ns)
    return readings


def _readings_at_counts(
    measured: dict[int, dict[str, TermReading]], counts: tuple[int, ...], suffix: str
) -> dict[str, TermReading]:
    """`measured` ({count at once: {part: reading}}) as `<part>_<count>_<suffix>` a count of
    `counts`: a count measured is its reading; a count above the most measured is that reading
    scaled by the counts, estimated, as processes sharing a resource no worse than evenly."""
    most = max(measured)
    readings = {}
    for count in counts:
        for part, base in measured[most].items():
            if count in measured:
                reading = measured[count][part]
            else:
                reading = TermReading(
                    base.unit, base.value_ns * count / most, base.spread, "estimated"
                )
            readings[f"{part}_{count}_{suffix}"] = reading
    return readings


def concurrent_readings(measured: dict[int, dict[str, TermReading]]) -> dict[str, TermReading]:
    """`measured` ({GPUs copying at once: {variant: reading}}) as the concurrent copy's variants,
    `<variant>_<k>_gpus` a count of `concurrent_gpus` (`_readings_at_counts`)."""
    return _readings_at_counts(measured, concurrent_gpus, "gpus")


def concurrent_copy() -> dict[str, TermReading]:
    """The four PCIe copies of 1 GiB with k of the visible GPUs copying at once
    (`concurrent_gpus`), ns a byte (`concurrent_readings`); one GPU's alone where the node shows
    one."""
    import torch

    visible = torch.cuda.device_count()
    measured = {count: _copy_readings(count) for count in (1, *concurrent_gpus) if count <= visible}
    print(f"CONCURRENT_COPY visible {visible} measured {sorted(measured)}", flush=True)
    return concurrent_readings(measured)


# The rank counts the node's offloaded optimizer step is measured at, one process a GPU, GPUs 0 to
# k - 1, every rank stepping at once.
offloaded_ranks = (1, 2, 4, 8)
# The rank counts of the local arm: the ranks of one NUMA node, the GPUs a node of the host holds
# (the H20 node's NUMA node has 4), their state on the node they step on.
offloaded_local_ranks = (4,)
# A rank's two CPU sub-optimizers (a dense and an expert gradient buffer's), elements each, far
# above the host's caches, in fp32 tensors of `adam_tensor_elements`.
adam_call_elements = (1 << 28, 1 << 32)
adam_tensor_elements = 1 << 22
# A trainer's torch threads: a Ray actor and a torchrun rank each start with one.
adam_threads = 1


# The two placements a rank is stepped at: `unpinned`, where the scheduler puts it, and `remote`,
# its state first-touched on one NUMA node and its steps run on the next node's CPUs, the bound a
# step of unpinned ranks waits for once one of them lands remote.
offloaded_placements = ("unpinned", "remote")


def numa_node_cpus(cpulists: dict[int, str], allowed: set[int]) -> dict[int, set[int]]:
    """{NUMA node: its CPUs among `allowed`} from each node's `cpulist` (`0-3,8`), a node without
    one left out."""
    nodes = {}
    for node, cpulist in cpulists.items():
        cpus = set()
        for span in cpulist.strip().split(","):
            first, _, last = span.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
        if cpus & allowed:
            nodes[node] = cpus & allowed
    return nodes


def remote_placement(nodes: dict[int, set[int]], rank: int) -> tuple[set[int], set[int]] | None:
    """The CPUs a remote rank first-touches its state on and the CPUs it steps on: the rank's node
    of `nodes` in turn and the next one; None on a host of one node, which has no remote memory."""
    if len(nodes) < 2:
        return None
    order = sorted(nodes)
    return nodes[order[rank % len(order)]], nodes[order[(rank + 1) % len(order)]]


def _host_numa_cpus() -> dict[int, set[int]]:
    """`numa_node_cpus` of this host's nodes (`/sys/devices/system/node`), this process's CPUs."""
    import os
    from pathlib import Path

    cpulists = {
        int(path.name[4:]): (path / "cpulist").read_text()
        for path in Path("/sys/devices/system/node").glob("node[0-9]*")
    }
    return numa_node_cpus(cpulists, os.sched_getaffinity(0))


def _offloaded_calls(call_elements: tuple[int, ...], tensor_elements: int) -> list:
    """A sub-optimizer of each `call_elements` on the current GPU: (its device views, its pageable
    fp32 parameters with pinned fp32 gradients, its fused CPU AdamW)."""
    import torch

    calls = []
    for elements in call_elements:
        sizes = [
            min(tensor_elements, elements - start) for start in range(0, elements, tensor_elements)
        ]
        device = torch.ones(elements, dtype=torch.float32, device="cuda")
        parameters = [torch.ones(size, dtype=torch.float32) for size in sizes]
        for parameter in parameters:
            parameter.grad = torch.empty(parameter.shape, dtype=torch.float32, pin_memory=True)
        optimizer = torch.optim.AdamW(parameters, lr=1e-6, weight_decay=0.01, fused=True)
        calls.append((device.split(sizes), parameters, optimizer))
    return calls


def _offloaded_step_ns(calls: list) -> tuple[list[int], list[int]]:
    """One step of `calls` (`_offloaded_calls`), each sub-optimizer's gradients to the host, its
    Adam and its parameters back: the Adam ns and the copy-back ns of each sub-optimizer."""
    import torch

    adam_ns, copy_ns = [], []
    for views, parameters, optimizer in calls:
        for view, parameter in zip(views, parameters, strict=True):
            parameter.grad.copy_(view, non_blocking=True)
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        optimizer.step()
        stepped = time.perf_counter_ns()
        for view, parameter in zip(views, parameters, strict=True):
            view.copy_(parameter, non_blocking=True)
        torch.cuda.synchronize()
        adam_ns.append(stepped - started)
        copy_ns.append(time.perf_counter_ns() - stepped)
    return adam_ns, copy_ns


def _offloaded_rank(
    rank: int,
    call_elements: tuple[int, ...],
    tensor_elements: int,
    placement: str,
    barrier,
    queue,
) -> None:
    """One rank's offloaded optimizer steps as megatron-core 0.16.1's HybridDeviceOptimizer takes
    them at offload 1.0 (fp32 updates, no copy overlap), a sub-optimizer of each `call_elements`:
    its gradients copied to pinned fp32 memory, torch's fused CPU AdamW on its pageable fp32
    parameters on `adam_threads` threads, then the parameters copied back to the GPU from pageable
    memory, at `placement` (`offloaded_placements`): a remote rank first-touches its parameters,
    its gradients and, in the warm-up step, Adam's state on the first CPUs of `remote_placement`,
    then steps on the second. Each step begins with the other ranks' (`barrier`). Puts (rank,
    [(Adam ns, copy-back ns) a step], [Adam ns a sub-optimizer, the steps summed], placement line)
    on `queue`, `repeats` steps after the warm-up."""
    import os

    import torch

    nodes = _host_numa_cpus()
    cpus = remote_placement(nodes, rank) if placement == "remote" else None
    if cpus is not None:
        os.sched_setaffinity(0, cpus[0])
    torch.set_num_threads(adam_threads)
    torch.cuda.set_device(rank)
    calls = _offloaded_calls(call_elements, tensor_elements)
    steps, call_ns = [], [0] * len(calls)
    for repeat in range(repeats + 1):
        if repeat == 1 and cpus is not None:
            os.sched_setaffinity(0, cpus[1])
        torch.cuda.synchronize()
        barrier.wait()
        adam_ns, copy_ns = _offloaded_step_ns(calls)
        if repeat:
            steps.append((sum(adam_ns), sum(copy_ns)))
            call_ns = [total + each for total, each in zip(call_ns, adam_ns, strict=True)]
    queue.put((rank, steps, call_ns, _placement(nodes)))


def _placement(nodes: dict[int, set[int]]) -> str:
    """This process's torch threads, the NUMA nodes of the CPUs it may run on (`nodes`), the CPU it
    last ran on and its node, and its pages on each NUMA node (`/proc/self/numa_maps`)."""
    import os
    import re

    import torch

    pages: dict[str, int] = {}
    with open("/proc/self/numa_maps", encoding="utf-8") as handle:
        for node, count in re.findall(r"\b(N\d+)=(\d+)", handle.read()):
            pages[node] = pages.get(node, 0) + int(count)
    with open("/proc/self/stat", encoding="utf-8") as handle:
        cpu = int(handle.read().rsplit(")", 1)[1].split()[36])
    allowed = os.sched_getaffinity(0)
    allowed_nodes = ",".join(str(node) for node, each in sorted(nodes.items()) if each & allowed)
    cpu_node = next((node for node, each in nodes.items() if cpu in each), "none")
    page_nodes = " ".join(f"{node}={count}" for node, count in sorted(pages.items()))
    return (
        f"threads {torch.get_num_threads()} cpus_allowed {len(allowed)} cpu_nodes {allowed_nodes} "
        f"cpu {cpu} cpu_node {cpu_node} pages {page_nodes}"
    )


def offloaded_rank_readings(
    steps: dict[int, list[tuple[float, float]]], elements: int, copied_bytes: int
) -> dict[str, TermReading]:
    """Each part of the offloaded step of the ranks of `steps` ({rank: [(Adam ns, copy-back ns) a
    step]}), each rank stepping `elements` and copying back `copied_bytes` a step: the slowest
    rank's median, since a step waits for its slowest rank."""
    medians = {
        "cpu_adam_step": [
            _median("element", [adam_ns / elements for adam_ns, _ in each])
            for each in steps.values()
        ],
        "h2d_pageable_under_adam": [
            _median("byte", [copy_ns / copied_bytes for _, copy_ns in each])
            for each in steps.values()
        ],
    }
    return {
        part: max(readings, key=lambda reading: reading.value_ns)
        for part, readings in medians.items()
    }


def _offloaded_step_at(
    count: int, call_elements: tuple[int, ...], tensor_elements: int, placement: str
) -> dict[str, TermReading]:
    """The offloaded step with GPUs 0 to `count` - 1 stepping at once at `placement`, one process a
    rank (`_offloaded_rank`), each rank's printed as an `OFFLOADED_STEP` line; its readings are
    `offloaded_rank_readings`."""
    found = run_ranks_at_once(
        _offloaded_rank, count, (call_elements, tensor_elements, placement), 1
    )
    elements = sum(call_elements)
    for rank, steps, call_ns, rank_placement in sorted(found):
        per_call = " ".join(
            f"{ns / repeats / size:.4g}" for ns, size in zip(call_ns, call_elements, strict=True)
        )
        adam = " ".join(f"{adam_ns / elements:.4g}" for adam_ns, _ in steps)
        copied = " ".join(f"{copy_ns / (4 * elements):.4g}" for _, copy_ns in steps)
        print(
            f"OFFLOADED_STEP {placement} ranks {count} rank {rank} adam_ns_per_element {adam} "
            f"h2d_ns_per_byte {copied} call_ns_per_element {per_call} {rank_placement}",
            flush=True,
        )
    rank_to_steps = {rank: steps for rank, steps, _, _ in found}
    return offloaded_rank_readings(rank_to_steps, elements, 4 * elements)


def offloaded_step_readings(
    measured: dict[int, dict[str, TermReading]], local: dict[int, dict[str, TermReading]]
) -> dict[str, TermReading]:
    """`measured` ({ranks stepping at once: {part: reading}}, the remote arm) as the offloaded
    step's variants `<part>_<k>_ranks`, a count of `offloaded_ranks`, and `local` (the same at the
    local arm) as `<part>_<k>_ranks_local`, a count of `offloaded_local_ranks`
    (`_readings_at_counts`)."""
    return {
        **_readings_at_counts(measured, offloaded_ranks, "ranks"),
        **_readings_at_counts(local, offloaded_local_ranks, "ranks_local"),
    }


def offloaded_step(
    call_elements: tuple[int, ...] = adam_call_elements,
    tensor_elements: int = adam_tensor_elements,
) -> dict[str, TermReading]:
    """An offloaded optimizer step with k of the visible GPUs' ranks stepping at once
    (`offloaded_ranks`, `_offloaded_rank`) at each placement (`offloaded_placements`), each count's
    printed as an `OFFLOADED_STEP_PLACEMENTS` line: the remote placement's CPU Adam, ns an element,
    and its parameter copy back from pageable memory while the other ranks still step, ns a byte
    (`offloaded_step_readings`), since unpinned ranks are remote from their state as often as not;
    and the unpinned placement's, the local arm of the ranks of one NUMA node, a rank's state on
    the node it steps on.
    """
    import torch

    visible = torch.cuda.device_count()
    measured, local = {}, {}
    for count in offloaded_ranks:
        if count > visible:
            continue
        placed = {
            placement: _offloaded_step_at(count, call_elements, tensor_elements, placement)
            for placement in offloaded_placements
        }
        print(
            f"OFFLOADED_STEP_PLACEMENTS ranks {count} "
            + " ".join(
                f"{placement} {part} {reading.value_ns:.4g} spread {reading.spread:.1%}"
                for placement, readings in placed.items()
                for part, reading in readings.items()
            ),
            flush=True,
        )
        measured[count] = placed["remote"]
        local[count] = placed["unpinned"]
    print(f"OFFLOADED_STEP visible {visible} measured {sorted(measured)}", flush=True)
    return offloaded_step_readings(measured, local)


def read_numa_free_bytes(meminfos: list[str]) -> list[int]:
    """The `MemFree` bytes of each NUMA node's `meminfo` text (`Node 0 MemFree: 596663192 kB`)."""
    free = []
    for meminfo in meminfos:
        fields = next(line.split() for line in meminfo.splitlines() if "MemFree:" in line)
        free.append(int(fields[-2]) << 10)
    return free


def numa_capacity() -> dict[str, TermReading]:
    """The bytes of rank pages one NUMA node holds before the next ranks' pages go to another
    node: the least free memory of the host's NUMA nodes now (`/sys/devices/system/node`). A
    node's page cache is not counted, as the kernel fills another node before it reclaims the
    cache; a state that does not fit is priced at the remote arm, so a low reading errs slow."""
    from pathlib import Path

    nodes = Path("/sys/devices/system/node").glob("node[0-9]*")
    free = read_numa_free_bytes([(node / "meminfo").read_text() for node in nodes])
    return {"rank_pages": TermReading("byte", float(min(free)), 0.0)}


def ipc_collect() -> dict[str, TermReading]:
    """`torch.cuda.ipc_collect()` with nothing exported, ns a call."""
    import torch

    return {"call": _call_ns(torch.cuda.ipc_collect)}


def ipc_export() -> dict[str, TermReading]:
    """torch's CUDA IPC export (`reduce_tensor`) of a fresh tensor of its own segment, ns a handle
    (`_export_ns`), in a process of its own: an export is never opened, so its memory stays exported
    until its process ends.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        samples = pool.submit(_export_ns).result()
    return {"handle": _median("handle", samples)}


def _export_ns() -> list[float]:
    """`ipc_tensors` exports a repeat, ns a handle, over `call_batches` repeats after a warm-up."""
    import torch
    from torch.multiprocessing.reductions import reduce_tensor

    samples = []
    for repeat in range(call_batches + 1):
        tensors = [
            torch.empty(handle_bytes, dtype=torch.uint8, device="cuda") for _ in range(ipc_tensors)
        ]
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        handles = [reduce_tensor(tensor) for tensor in tensors]
        elapsed = time.perf_counter_ns() - started
        del handles, tensors
        if repeat:
            samples.append(elapsed / ipc_tensors)
    return samples


def expandable_segments() -> dict[str, dict[str, TermReading]]:
    """The allocator under expandable segments, by term: memory_map, its map of a 20 MiB handle, ns
    a handle; memory_release, its unmap of one, ns a handle, and `torch.cuda.empty_cache()` with
    nothing cached, ns a call.
    """
    import torch

    torch.cuda.empty_cache()
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    maps, releases = [], []
    try:
        for repeat in range(call_batches + 1):
            map_ns, release_ns = {}, {}
            for handles in handle_counts:
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                tensor = torch.empty(handles * handle_bytes, dtype=torch.uint8, device="cuda")
                map_ns[handles] = time.perf_counter_ns() - started
                reserved = torch.cuda.memory_reserved()
                del tensor
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                torch.cuda.empty_cache()
                release_ns[handles] = time.perf_counter_ns() - started
                print(
                    f"HANDLES {handles} map_ns {map_ns[handles]} release_ns {release_ns[handles]} "
                    f"reserved {reserved}",
                    flush=True,
                )
            few, many = handle_counts
            if repeat:
                maps.append((map_ns[many] - map_ns[few]) / (many - few))
                releases.append((release_ns[many] - release_ns[few]) / (many - few))
    finally:
        torch.cuda.memory._set_allocator_settings("expandable_segments:False")
    release = {"call": _call_ns(torch.cuda.empty_cache), "handle": _median("handle", releases)}
    return {"memory_map": {"handle": _median("handle", maps)}, "memory_release": release}


nccl_elements = 4096


def _nccl_rank(rank: int, world: int, store_path: str, out_path: str) -> None:
    import json

    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    store = dist.FileStore(store_path, world)
    init_ns = []
    for repeat in range(repeats + 1):
        started = time.perf_counter_ns()
        dist.init_process_group(
            "nccl",
            store=dist.PrefixStore(str(repeat), store),
            rank=rank,
            world_size=world,
            device_id=device,
        )
        elapsed = time.perf_counter_ns() - started
        if repeat:
            init_ns.append(elapsed)
        if repeat < repeats:
            dist.destroy_process_group()
    tensor = torch.ones(nccl_elements, device=device)
    gathered = torch.empty(nccl_elements * world, device=device)
    scattered = torch.empty(nccl_elements // world, device=device)
    exchanged = torch.empty(nccl_elements, device=device)
    calls = {
        "all_reduce": lambda: dist.all_reduce(tensor),
        "all_gather": lambda: dist.all_gather_into_tensor(gathered, tensor),
        "reduce_scatter": lambda: dist.reduce_scatter_tensor(scattered, tensor),
        "broadcast": lambda: dist.broadcast(tensor, 0),
        "all_to_all": lambda: dist.all_to_all_single(exchanged, tensor),
    }
    enqueue = {}
    for kind, call in calls.items():
        dist.barrier()
        enqueue[kind] = _call_ns(call)
    dist.destroy_process_group()
    if rank == 0:
        source = "measured" if world > 1 else "estimated"
        readings = {"rank": _median("rank", init_ns, source)}
        readings.update(
            {
                kind: TermReading(each.unit, each.value_ns, each.spread, source)
                for kind, each in enqueue.items()
            }
        )
        with open(out_path, "w") as handle:
            json.dump({kind: reading.__dict__ for kind, reading in readings.items()}, handle)


def nccl() -> dict[str, dict[str, TermReading]]:
    """NCCL on every visible GPU up to 2, by term: nccl_comm_init, a rank's communicator init, ns a
    rank; nccl_enqueue, a collective's host enqueue, ns a call by collective."""
    import json
    import tempfile

    import torch
    import torch.multiprocessing

    world = min(torch.cuda.device_count(), 2)
    with tempfile.TemporaryDirectory() as work:
        out_path = f"{work}/nccl.json"
        torch.multiprocessing.spawn(_nccl_rank, (world, f"{work}/store", out_path), nprocs=world)
        with open(out_path) as handle:
            readings = json.load(handle)
    print(f"NCCL world_size {world}", flush=True)
    enqueue = {kind: TermReading(**reading) for kind, reading in readings.items()}
    return {"nccl_comm_init": {"rank": enqueue.pop("rank")}, "nccl_enqueue": enqueue}


def _median_reading(readings: list[Reading]) -> Reading:
    """The median of one mechanism's repeated readings, its spread their range over that median."""
    values = [reading.value_ns for reading in readings]
    median = statistics.median(values)
    first = readings[0]
    return Reading(
        first.mechanism, first.resource, first.unit, median, (max(values) - min(values)) / median
    )


def run_all() -> tuple[Reading, ...]:
    """Every machine rate above, in order, each measured `repeats` times and read as the median of
    those."""
    rates = (pcie_h2d_pinned, pcie_d2h_pinned, h2d_pageable, empty_cache)
    readings = []
    for rate in rates:
        repeated = {}
        for _ in range(repeats):
            rate_readings = rate()
            if isinstance(rate_readings, Reading):
                rate_readings = (rate_readings,)
            for reading in rate_readings:
                repeated.setdefault(reading.mechanism, []).append(reading)
        for mechanism_readings in repeated.values():
            reading = _median_reading(mechanism_readings)
            readings.append(reading)
            print(
                f"BENCH {reading.mechanism} {reading.value_ns:.6g} {reading.spread:.1%}", flush=True
            )
        print(f"BENCH {rate.__name__} done", flush=True)
    return tuple(readings)


def main() -> int:
    import torch

    print(
        f"BENCH device {torch.cuda.get_device_name()} torch {torch.__version__} threads "
        f"{torch.get_num_threads()}",
        flush=True,
    )
    readings = run_all()
    for reading in readings:
        _print_reading(reading)
    return 0


def _print_reading(reading: Reading) -> None:
    print(
        f"READING {reading.mechanism} {reading.resource} {reading.unit.replace(' ', '_')} "
        f"{reading.value_ns!r} "
        f"{reading.spread!r}",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
