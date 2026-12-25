# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Checks several tests repeat. The kernel helpers execute the real kernel on the GPU; they import
the launch inside themselves, so a `cpu_only` module imports this one in the base install."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

# Every time a timeline settles, all but the device time its launch measured.
settled_timeline_fields = (
    "program_finish_ns",
    "rank_finish_ns",
    "collective_times",
    "compute_times",
    "packet_rtt_ns",
    "flow_start_ns",
    "flow_finish_ns",
    "flow_fct_ns",
)


def kernel_result(program, *, mode: str = "normal"):
    """`program` executed by the real kernel in one launch, answering in `mode` (`normal`, or
    `debug`, which adds every packet's round trip): its `SimTimeline`. The cubin compiles once a
    kernel spec into the kernel cache, so the tests of one config share it."""
    from ultrasim.engine.simulation.launch import execute_program

    return execute_program(program, mode=mode)


def assert_matches_flow(program, rel: float):
    """Asserts the kernel's `program_finish_ns` for `program` lies within `rel` of the fluid
    `FlowEngine`'s, and returns both timelines (kernel, flow) for the test's further checks."""
    import pytest

    from ultrasim.engine.flow.engine import FlowEngine

    kernel = kernel_result(program)
    flow = FlowEngine().simulate(program)
    assert kernel.program_finish_ns == pytest.approx(flow.program_finish_ns, rel=rel)
    return kernel, flow


def _feed(hasher, value) -> None:
    """Feeds `value` whole: an array as its dtype, shape and every element (its `repr` elides a
    long one), a mapping as its items in key order, a sequence item by item, anything else as its
    `repr`; each part is framed by its kind and length, so two values never feed the same bytes."""
    if isinstance(value, np.ndarray):
        data = np.ascontiguousarray(value).tobytes()
        hasher.update(f"array {value.dtype.str} {value.shape} {len(data)}:".encode() + data)
    elif hasattr(value, "items"):
        items = sorted(value.items(), key=lambda item: repr(item[0]))
        hasher.update(f"mapping {len(items)}:".encode())
        for key, item in items:
            _feed(hasher, key)
            _feed(hasher, item)
    elif isinstance(value, (list, tuple)):
        hasher.update(f"sequence {len(value)}:".encode())
        for item in value:
            _feed(hasher, item)
    else:
        text = repr(value).encode()
        hasher.update(f"value {len(text)}:".encode() + text)


def digest(result, sections: Sequence[str]) -> str:
    """One SHA-256 of the named `sections` of `result`, in their order: of a `run_kernel` result
    dict, its `sections` entries by their names (`result.flows.fct_ns`); of a `SimTimeline`, its
    fields by theirs (`settled_timeline_fields`)."""
    hasher = hashlib.sha256()
    for name in sections:
        value = result["sections"][name] if isinstance(result, dict) else getattr(result, name)
        hasher.update(f"section {name}:".encode())
        _feed(hasher, value)
    return hasher.hexdigest()


def results_within(timeout_s: float, *calls) -> list:
    """Each of `calls` (a function of no argument) executed at once, in a daemon thread of its own:
    their results, in order, or the first one's error. A call that has not returned `timeout_s`
    after the start fails the test, instead of hanging it; its daemon thread never holds the
    session open."""
    import threading
    import time

    outcomes: list[dict] = [{} for _call in calls]

    def execute(call, outcome: dict) -> None:
        try:
            outcome["result"] = call()
        except BaseException as error:  # handed to the test's thread
            outcome["error"] = error

    threads = [
        threading.Thread(target=execute, args=(call, outcome), daemon=True)
        for call, outcome in zip(calls, outcomes)
    ]
    for thread in threads:
        thread.start()
    deadline_s = time.monotonic() + timeout_s
    for thread in threads:
        thread.join(max(0.0, deadline_s - time.monotonic()))
    assert not any(thread.is_alive() for thread in threads), f"no answer in {timeout_s} s"
    for outcome in outcomes:
        if "error" in outcome:
            raise outcome["error"]
    return [outcome["result"] for outcome in outcomes]


def timeline_rows(loop_result) -> dict[int, dict]:
    """A serving session's closed timeline (`LoopResult.timeline`, JSON lines) as its rows by
    request id."""
    import json

    lines = loop_result.timeline.read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def op_graph_records(workload) -> list:
    """The `Record` messages of the `OpGraphBytes` `workload`, in stream order, each read behind
    its varint length."""
    from ultrasim.engine.lowering.op_graph_schema import op_graph_pb2 as op_graph

    data = workload.stream.tobytes()
    records, at = [], 0
    while at < len(data):
        length, shift = 0, 0
        while True:
            byte = data[at]
            at += 1
            length |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                break
        records.append(op_graph.Record.FromString(data[at : at + length]))
        at += length
    return records


def rank_operations(records, rank: int) -> list:
    """Rank `rank`'s operations of the `op_graph_records` `records`, in list order."""
    operations, current = [], None
    for record in records:
        entry = record.WhichOneof("entry")
        if entry == "rank_marker":
            current = record.rank_marker
        elif entry == "operation" and current == rank:
            operations.append(record.operation)
    return operations


def collective_groups(records) -> list[list[int]]:
    """Each collective call's ranks, by call index, of the `op_graph_records` `records`."""
    (header,) = [record.header for record in records if record.WhichOneof("entry") == "header"]
    return [
        list(header.groups[record.collective.group].ranks)
        for record in records
        if record.WhichOneof("entry") == "collective"
    ]
