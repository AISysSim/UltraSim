# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The flow engine's host side. It reads the lowered program's columns, derives each flow's wire
bytes, rate cap, links (with weights), NIC entry and propagation, runs `fluid.cc` (built into
`libmsk.so`) and returns a `SimTimeline`."""

from __future__ import annotations

import ctypes
import threading
import time
from concurrent.futures import Future

import numpy as np

from ultrasim.engine.lowering.program_types import OperationKind, _row_column, canonical_trace_hash
from ultrasim.engine.simulation.sim_timeline import SemanticTrace, SimTimeline

_solve_entry = None
_solve_lock = threading.Lock()

_I64 = ctypes.POINTER(ctypes.c_int64)
_F64 = ctypes.POINTER(ctypes.c_double)


def _load():
    """`ultrasim_flow_solve` from `libmsk.so`, which builds fluid.cc beside the lowering."""
    global _solve_entry
    with _solve_lock:
        if _solve_entry is None:
            from ultrasim.engine.lowering import library

            solve = library._library().ultrasim_flow_solve
            solve.restype = ctypes.c_int64
            _solve_entry = solve
        return _solve_entry


def _ptr(array: np.ndarray, kind):
    return array.ctypes.data_as(kind)


def _i64(values) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.int64))


def _f64(values) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64))


def _entries(program, egress, data_hops, ack_hops, carries, route_offsets, route_links, wire):
    """Each flow's NIC entry (sim_image.cc `ring_keys`): a queued peer connection's flows share
    one, a step VOQ's (same final link of its predecessor, same latency, same source and channel)
    share one, every other flow is one alone; -1 where the flow has no data route."""
    flows = program.flow_count
    successor = _row_column(program.flows, "successor_flow")
    release = _row_column(program.flows, "release_operation")
    source = _row_column(program.flows, "source_rank")
    latency = _row_column(program.flows, "launch_latency_ns")
    connection = _row_column(program.flows, "peer_connection")
    queued = np.zeros(flows, np.int64)
    if program.lowered is not None:
        queued = program.lowered.section(22)
    if queued.size != flows:
        queued = np.zeros(flows, np.int64)
    predecessor = np.full(flows, -1, dtype=np.int64)
    has = successor >= 0
    predecessor[successor[has]] = np.flatnonzero(has)
    channel = np.full(flows, -1, dtype=np.int64)
    opened: dict = {}
    succ_list = successor.tolist()
    for flow in np.flatnonzero(predecessor < 0).tolist():
        key = (int(release[flow]), int(source[flow]))
        chain = opened.get(key, 0)
        opened[key] = chain + 1
        at = flow
        while at >= 0:
            channel[at] = chain
            at = succ_list[at]
    entry = np.full(flows, -1, dtype=np.int64)
    ids: dict = {}
    for flow in range(flows):
        if egress[flow] < 0 or wire[flow] <= 0:
            continue
        ahead = predecessor[flow]
        if queued[flow] != 0 and carries[flow]:
            key = (int(egress[flow]), 0, int(connection[flow]))
        elif (
            carries[flow]
            and ahead >= 0
            and carries[ahead]
            and data_hops[ahead] > 0
            and ack_hops[ahead] > 0
        ):
            final_link = int(route_links[route_offsets[2 * ahead + 1] - 1])
            key = (
                int(egress[flow]),
                1,
                final_link,
                int(latency[flow]),
                int(source[flow]),
                int(channel[flow]),
            )
        else:
            key = (int(egress[flow]), 2, flow)
        entry[flow] = ids.setdefault(key, len(ids))
    return entry, len(ids)


def _column(rows, name: str) -> np.ndarray:
    return _row_column(rows, name).astype(np.float64)


def _graph_columns(program) -> list[np.ndarray]:
    """The operation graph's columns, in `ultrasim_flow_solve`'s order."""
    n_ops = program.operation_count
    if program.flow_count:
        outputs_left = _i64(program.output_arrival_counts)
    else:
        outputs_left = np.zeros(n_ops, np.int64)
    release = _row_column(program.flows, "release_operation")
    order = np.argsort(np.where(release >= 0, release, n_ops), kind="stable")
    order = order[release[order] >= 0]
    rel_off = np.zeros(n_ops + 1, np.int64)
    np.add.at(rel_off, release[order] + 1, 1)
    return [
        _i64(program.op_kinds),
        _i64(program.op_duration_ns),
        _i64(program.predecessor_counts),
        _i64(program.successors.offsets),
        _i64(program.successors.indices),
        _i64(program.waiters.offsets),
        _i64(program.waiters.indices),
        _i64(program.wait_join_counts),
        outputs_left,
        _i64(np.cumsum(rel_off)),
        _i64(order),
    ]


def _flow_columns(program) -> tuple[dict, int]:
    """Each flow's wire bytes, rate cap (wire bytes a ns), propagation, NIC entry and links with
    their weights, and each link's capacity."""
    flows = program.flow_count
    mtu, header = program.payload_mtu_bytes, program.data_header_bytes
    payload = _column(program.flows, "payload_bytes")
    packets = np.ceil(payload / max(mtu, 1))
    wire = payload + packets * header
    cap = _column(program.flows, "rate_bps") / 8e9
    fill = program.lowered.section(23) if program.lowered is not None and flows else np.zeros(0)
    if flows and fill.size == flows:
        capped = fill > 0
        cap[capped] = np.minimum(cap[capped], fill[capped] / 8e9)
    route_offsets = np.asarray(program.routes.offsets, dtype=np.int64)
    route_links = np.asarray(program.routes.indices, dtype=np.int64)
    hops = np.diff(route_offsets) if route_offsets.size else np.zeros(0, np.int64)
    data_hops, ack_hops = hops[0::2], hops[1::2]
    first = route_links[np.minimum(route_offsets[0:-1:2], max(route_links.size - 1, 0))]
    egress = np.where(data_hops > 0, first, -1)
    bandwidth = _column(program.directed_links, "bandwidth_bps")
    gap = _column(program.directed_links, "interframe_gap_ns")
    frame = float(mtu + header)
    link_cap = (bandwidth / 8e9) * frame / (frame + gap * bandwidth / 8e9)
    entry, entry_count = _entries(
        program, egress, data_hops, ack_hops, payload > 0, route_offsets, route_links, wire
    )
    # each flow's links: its data route at weight 1, its ACK route at its ACK bytes a wire byte
    lk_off = np.zeros(flows + 1, np.int64)
    lk_off[1:] = np.cumsum(data_hops + ack_hops)
    owner = np.repeat(np.arange(flows), data_hops + ack_hops)
    position = np.arange(route_links.size) - lk_off[owner]
    on_data = position < data_hops[owner]
    ack_weight = np.where(wire > 0, packets * program.ack_wire_bytes / np.maximum(wire, 1), 0.0)
    lk_w = np.where(on_data, 1.0, ack_weight[owner])
    # arrival after the last wire byte leaves the NIC: each data link's wire delay and the last
    # frame's serialization at each hop after the first
    last_frame = np.where(packets > 0, payload - (packets - 1) * mtu + header, 0.0)
    wire_delay_ns = _column(program.directed_links, "wire_delay_ns")
    prop = np.zeros(flows, np.float64)
    np.add.at(prop, owner[on_data], wire_delay_ns[route_links[on_data]])
    later = on_data & (position > 0)
    np.add.at(prop, owner[later], last_frame[owner[later]] * 8e9 / bandwidth[route_links[later]])
    columns = {
        "wire": _f64(wire),
        "cap": _f64(cap),
        "prop": _f64(prop),
        "entry": _i64(entry),
        "lk_off": _i64(lk_off),
        "lk_idx": _i64(route_links),
        "lk_w": _f64(lk_w),
        "link_cap": _f64(link_cap),
    }
    return columns, entry_count


def _solve(program, graph: list[np.ndarray], cols: dict) -> tuple[list[np.ndarray], np.ndarray]:
    flows = program.flow_count
    named = [
        _i64(_row_column(program.flows, name))
        for name in (
            "launch_latency_ns",
            "successor_flow",
            "completion_operation",
            "output_operation",
            "sent_operation",
        )
    ]
    out = [np.zeros(program.operation_count, np.float64)] + [np.zeros(flows) for _ in range(3)]
    counters = np.zeros(8, np.int64)
    i64, f64 = (lambda a: _ptr(a, _I64)), (lambda a: _ptr(a, _F64))
    _load()(
        ctypes.c_int64(program.operation_count),
        *map(i64, graph),
        ctypes.c_int64(int(OperationKind.COLLECTIVE_WAIT)),
        ctypes.c_int64(flows),
        *map(f64, (cols["wire"], cols["cap"], cols["prop"])),
        *map(i64, named),
        *map(i64, (cols["entry"], cols["lk_off"], cols["lk_idx"])),
        f64(cols["lk_w"]),
        ctypes.c_int64(program.link_count),
        f64(cols["link_cap"]),
        *map(f64, out),
        i64(counters),
    )
    return out, counters


class FlowEngine:
    """The lowered program on a fluid max-min fair network (fluid.cc): it keeps the kernel's
    operation graph and models no DCQCN, PFC, ECN, window or queueing delay."""

    def __init__(self) -> None:
        self.host_figures: dict = {}

    def simulate(self, program, config=None) -> SimTimeline:
        from ultrasim.engine.simulation.launch import _operation_times

        started = time.perf_counter()
        graph = _graph_columns(program)
        cols, entry_count = _flow_columns(program)
        prepared = time.perf_counter()
        (op_finish, flow_start, _sent, flow_arrive), counters = _solve(program, graph, cols)
        solved = time.perf_counter()
        if counters[4]:
            raise RuntimeError(
                f"the flow engine: {counters[4]} of {program.operation_count} operations never "
                f"finished (flows {program.flow_count}, events {counters[0]})"
            )
        finish = np.rint(op_finish).astype(np.int64)
        ranks = np.asarray(program.op_ranks, dtype=np.int64)
        latest = np.where(np.bincount(ranks, minlength=program.world_size), -1, 0)
        np.maximum.at(latest, ranks, finish)
        program_finish = int(finish.max())
        start_ns = np.rint(flow_start).astype(np.int64)
        finish_ns = np.rint(flow_arrive).astype(np.int64)
        trace = SemanticTrace(**{c: np.zeros(0, dtype=np.int64) for c in SemanticTrace.columns})
        collective_times, compute_times = _operation_times(program, finish)
        self.host_figures = {
            "prepare_s": prepared - started,
            "solve_s": solved - prepared,
        }
        solver_counters = {
            "events": int(counters[0]),
            "rate_solves": int(counters[1]),
            "fill_iterations": int(counters[2]),
            "most_active_flows": int(counters[3]),
            "forced_freezes": int(counters[5]),
            "entries": int(entry_count),
        }
        return SimTimeline(
            program_finish_ns=program_finish,
            sim_finish_ns=max(program_finish, int(finish_ns.max()) if finish_ns.size else 0),
            rank_finish_ns=tuple(latest[: program.world_size].tolist()),
            counters={
                "kernel_device_time_ns": int((solved - started) * 1e9),
                "epochs": 0,
                **solver_counters,
            },
            trace=trace,
            trace_hash=canonical_trace_hash(trace),
            flow_start_ns=start_ns,
            flow_finish_ns=finish_ns,
            flow_fct_ns=finish_ns - start_ns,
            collective_times=collective_times,
            compute_times=compute_times,
            backend="flow",
        )


class FlowLauncher:
    """A launcher whose launches lower in this process and run on `FlowEngine`
    (host CPU, no GPU slot). Fills `figures` (`lower_s`, `launch_s`) as the slot launcher does."""

    def submit(self, workload, config, figures: dict | None = None, trace_s: float = 0.0) -> Future:
        # lowering is not shown safe from several threads at once: the in-process launcher's lock
        from ultrasim.engine.lowering.program import SimProgram, in_process_launch_lock

        done = Future()
        try:
            started = time.perf_counter()
            with in_process_launch_lock:
                program = SimProgram.compile(workload, config)
            lowered = time.perf_counter()
            engine = FlowEngine()
            timeline = engine.simulate(program, config)
            if figures is not None:
                figures.update(lower_s=lowered - started, launch_s=time.perf_counter() - lowered)
                figures.update(engine.host_figures)
                figures.update(
                    ops=program.operation_count, flows=program.flow_count, links=program.link_count
                )
            done.set_result(timeline)
        except Exception as error:  # held in the future, as completed_call does
            done.set_exception(error)
        return done

    def simulate(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        return self.submit(workload, config, figures, trace_s).result()
