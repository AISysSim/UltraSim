# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What one simulation reports: the timeline's finish instants and counters (`timeline_report`) and
rank 0's view of it (`SimReport`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ultrasim.engine.lowering.op_graph import OpGraphBytes, read_op_graph

from .sim_timeline import SimTimeline


def timeline_report(timeline: SimTimeline) -> dict:
    """What one simulation prints.

    The reference arm's report is reduced rather than padded: the trace and the kernel's
    counters are UltraSim's own record, and a backend that produces neither omits them
    instead of printing a field it has no answer for.
    """
    report = {
        "program_finish_ns": timeline.program_finish_ns,
        "sim_finish_ns": timeline.sim_finish_ns,
        "rank_finish_ns": list(timeline.rank_finish_ns),
    }
    if timeline.backend != "msk":
        return report
    report["trace_records"] = len(timeline.trace)
    report["counters"] = dict(sorted(timeline.counters.items()))
    ran_instrumented_cubin = len(timeline.trace) > 0
    if ran_instrumented_cubin:
        report["trace_hash"] = timeline.trace_hash
    return report


def format_device_section(devices: dict) -> str:
    """The `breakdown.md` section of `metrics["devices"]` (`ultrasim.frontend.task.report_device`),
    one row a GPU model: its ranks and the seconds each one's GPU kernels take, in the same order,
    one rank's peak memory of the GPU's, and the share of its device time at each pricing label."""
    lines = [
        "",
        "## GPU models",
        "",
        "| GPU model | ranks | compute_s | peak GiB | memory GiB | memory fit | time by label |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for gpu_model, device in devices.items():
        cells = [
            gpu_model,
            ", ".join(str(rank) for rank in device["ranks"]),
            ", ".join(f"{seconds:.4f}" for seconds in device["compute_s"]),
            f"{device['peak_memory_bytes'] / 2**30:.2f}",
            f"{device['memory_capacity_bytes'] / 2**30:.2f}",
            device["memory_fit"],
            ", ".join(
                f"{label} {fraction:.3f}"
                for label, fraction in device["label_to_time_fraction"].items()
            ),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_flows(flows, timeline, path) -> None:
    """`path`: one row a flow of the program's `flows` (its declarations), its ranks and bytes,
    and its start, finish and completion time from the timeline."""
    rows = ["source,destination,bytes,start_ns,finish_ns,fct_ns"]
    for flow, declaration in enumerate(flows):
        rows.append(
            f"{declaration.source_rank},{declaration.destination_rank},"
            f"{declaration.payload_bytes},"
            f"{timeline.flow_start_ns[flow]},{timeline.flow_finish_ns[flow]},"
            f"{timeline.flow_fct_ns[flow]}"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_links(program, timeline, path) -> None:
    """`path`: one row a directed link of `program`, its two nodes (a rank below the world size,
    a switch at or above it) and rate, the flows whose data is routed over it, their payload
    bytes, and those bytes over what the link carries at its rate in the simulated time."""
    from ultrasim.engine.lowering.program_types import _row_column

    links = program.directed_links
    offsets = np.asarray(program.routes.offsets, dtype=np.int64)
    route_link_indices = np.asarray(program.routes.indices, dtype=np.int64)
    # A flow's data route is its first, its acknowledgements' the second.
    flow_hop_counts = offsets[1::2] - offsets[0:-1:2]
    hop_flow_indices = np.repeat(np.arange(flow_hop_counts.size), flow_hop_counts)
    hop_link_indices = route_link_indices[
        np.repeat(offsets[0:-1:2], flow_hop_counts) + _build_run_positions(flow_hop_counts)
    ]
    payload_bytes = _row_column(program.flows, "payload_bytes")
    link_flow_counts = np.bincount(hop_link_indices, minlength=len(links))
    link_bytes = np.bincount(
        hop_link_indices, weights=payload_bytes[hop_flow_indices], minlength=len(links)
    )
    link_rates_bps = _row_column(links, "bandwidth_bps")
    capacity_bits = link_rates_bps * (timeline.sim_finish_ns / 1e9)
    utilization_fractions = np.divide(
        8 * link_bytes, capacity_bits, out=np.zeros(len(links)), where=capacity_bits > 0
    )
    link_rows = zip(
        _row_column(links, "source_node").tolist(),
        _row_column(links, "destination_node").tolist(),
        link_rates_bps.tolist(),
        link_flow_counts.tolist(),
        link_bytes.astype(np.int64).tolist(),
        utilization_fractions.tolist(),
    )
    rows = ["source,destination,rate_bps,flow_count,bytes,utilization_fraction"]
    rows.extend(
        f"{source},{destination},{rate},{count},{carried},{used:.6f}"
        for source, destination, rate, count, carried, used in link_rows
    )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _build_run_positions(lengths: np.ndarray) -> np.ndarray:
    """Each element's place in its own run, for runs of `lengths`: 0, 1, ... a run."""
    starts = np.cumsum(lengths) - lengths
    return np.arange(int(lengths.sum())) - np.repeat(starts, lengths)


_KIND_NAMES = {
    1: "all_reduce",
    2: "all_gather",
    3: "reduce_scatter",
    4: "all_to_all",
    5: "broadcast",
}
_ALGORITHM_NAMES = (
    "ring",
    "tree",
    "nvls",
    "vllm_one_stage",
    "vllm_two_stage",
    "vllm_symmetric",
    "direct",
)
_PROTOCOL_NAMES = ("LL", "LL128", "Simple")
_CHOSEN_BY_NAMES = (
    "tuner",
    "nccl_env",
    "partial_server_ring",
    "untuned_all_to_all",
    "undeclared_library_ring",
)


def write_collectives(tuner_choices, path) -> None:
    """`path`: one row a tuned collective of the program's `tuner_choices`, in lowering order: its
    kind, bytes, ranks and servers, the algorithm and protocol the tuner chose, the channels of the
    graph it runs on, and who chose it (`tuner`, or `nccl_env` where NCCL_ALGO or NCCL_PROTO removed
    the option the tuner would otherwise pick, `partial_server_ring` for an all-reduce, all-gather,
    reduce-scatter or broadcast across servers that takes part of a server, or unequal rank counts
    of its servers, which keeps the untuned ring, `untuned_all_to_all` for an all-to-all across
    servers, which NCCL does not tune and which keeps the direct realization, or
    `undeclared_library_ring` for one of the other kinds across servers of a machine that declares
    neither `nccl_net_channels` nor `nccl_net_graphs`, which keeps the untuned ring). Across
    servers the channels are the
    declared graph's nChannels, not the per-call count NCCL may spread a small call over; a vLLM
    choice has neither a protocol nor channels and leaves both empty."""
    rows = [
        "kind,bytes,ranks,nodes,algorithm,protocol,"
        "declared_graph_channels_not_per_call,chosen_by"
    ]
    for kind, size, ranks, algorithm, protocol, _, nodes, channels, chosen_by in tuner_choices:
        rows.append(
            f"{_KIND_NAMES[kind]},{size},{ranks},{nodes},{_ALGORITHM_NAMES[algorithm]},"
            f"{_PROTOCOL_NAMES[protocol] if protocol >= 0 else ''},"
            f"{channels if channels >= 0 else ''},{_CHOSEN_BY_NAMES[chosen_by]}"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class SimReport:
    """One simulation as rank 0 saw it: the simulated time, what it computed, and each
    collective."""

    simulated_ns: int
    compute_ns: int
    collectives: tuple[dict, ...]
    rank_finish_ns: tuple[int, ...]
    counters: dict

    @classmethod
    def from_metrics(cls, metrics: dict) -> SimReport:
        """A Traces simulation's `metrics.json`, read back."""
        return cls(
            simulated_ns=metrics["program_finish_ns"],
            compute_ns=metrics["compute_ns"],
            collectives=tuple(metrics["collectives"]),
            rank_finish_ns=tuple(metrics["rank_finish_ns"]),
            counters=dict(metrics.get("counters", {})),
        )

    @classmethod
    def from_timeline(cls, workload: OpGraphBytes, report) -> SimReport:
        """`report`: a launch's `SimTimeline`, or the sweep's reduced report of it. Rank 0's compute
        is the sum of its GPU compute operations' durations."""
        graph = read_op_graph(workload)
        operations = graph.operations(0)
        collectives = graph.collectives
        rows = []
        for (rank, position), (start_ns, finish_ns) in sorted(report.collective_times.items()):
            if rank != 0:
                continue
            operation = operations[position]
            rows.append(
                {
                    "position": position,
                    "name": operation.name.split("_", 1)[-1],
                    "bytes": collectives[operation.collective].bytes,
                    "start_ns": start_ns,
                    "finish_ns": finish_ns,
                    "duration_ns": finish_ns - start_ns,
                }
            )
        return cls(
            simulated_ns=report.program_finish_ns,
            compute_ns=graph.gpu_compute_ns(0),
            collectives=tuple(rows),
            rank_finish_ns=report.rank_finish_ns,
            counters=dict(report.counters),
        )

    @property
    def collective_ns(self) -> int:
        return sum(row["duration_ns"] for row in self.collectives)

    def __repr__(self) -> str:
        alike: dict[tuple[str, int], list[int]] = {}
        for row in self.collectives:
            alike.setdefault((row["name"], row["bytes"]), []).append(row["duration_ns"])
        lines = [
            "SimReport(",
            f"  simulated_ms     = {self.simulated_ns / 1e6:,.2f}   # every rank done",
            f"    compute_ms     = {self.compute_ns / 1e6:,.2f}   # rank 0, at the accelerator's "
            f"peaks",
            f"    collective_ms  = {self.collective_ns / 1e6:,.2f}   # rank 0, simulated packet by "
            f"packet",
            "  collectives(",
            *(
                f"    {len(times):>3} x {name:<24} {size / 2**20:,.1f} MiB, "
                f"mean {np.mean(times) / 1e3:,.1f} us"
                for (name, size), times in alike.items()
            ),
            "  )",
        ]
        if "kernel_device_time_ns" in self.counters:
            lines.append(
                f"  kernel_ms        = {self.counters['kernel_device_time_ns'] / 1e6:,.2f}"
                "   # the physical GPU's time to simulate it"
            )
        return "\n".join(lines + [")"])
