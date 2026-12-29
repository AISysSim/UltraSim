# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The launch rows of a Megatron step (`launch, megatron, <row> call`) measured on the real step the
`cpu` driver runs. `measure` runs in the driver's process: it times each call the trace records and
no torch operator marks, and the two passes of a micro-batch, with a clock on steps without a
profiler, then reads the aten and custom operators off steps under torch.profiler. `build_rows`
runs in `ultrasim calibrate`: it joins the measurement with the micro-batch's traced operations
into rows, the two framework rows the pass time that no other row of the micro-batch holds.

A profiler adds its own time to every event under a span, so a span is read off it only where no
clock reaches. A clocked pass holds the marks' own time and one span hook's, which the framework
rows then hold: they err slow.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import re
import statistics
import sys
import time
from typing import Callable, Iterator

CLOCKED_STEP_COUNT = 10
PROFILED_STEP_COUNT = 3
# one step of clocks, one step that pays the profiler's start, then the measured ones
STEP_COUNT = CLOCKED_STEP_COUNT + 1 + PROFILED_STEP_COUNT
OVERHEAD_CALL_COUNT = 20000
OVERHEAD_ROUND_COUNT = 5
MEASUREMENT_FILE = "launch_row_measurement.json"
FORWARD_PASS = "forward"
BACKWARD_PASS = "backward"
_STEP_SPAN = "ultrasim.step"
_SEAM_SPAN = "ultrasim.seam"
_PASS_SPAN_TO_PASS = {
    "ultrasim.forward_pass": FORWARD_PASS,
    "ultrasim.backward_pass": BACKWARD_PASS,
}
# a CUDA runtime or driver call as torch.profiler names it (`cudaLaunchKernel`, `cuLaunchKernelEx`)
_RUNTIME_CALL = re.compile(r"cu(da)?[A-Z]\w*")
_DEVICE_WORK = re.compile(r"cu(da)?(LaunchKernel|Memcpy|Memset)\w*")
_DEVICE_WAITS = ("cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize")
_AUTOGRAD_NODE = "autograd::engine::evaluate_function"


class _Marks:
    """The clocks and spans on a step's seams: each seam's clocked calls by its label, each pass's
    clocked calls, and whether the step runs under the profiler (a span a call, no clock)."""

    def __init__(self) -> None:
        self.is_profiled = False
        self.is_backward = False
        self.seam_to_call_ns: dict[tuple[str, str, int], list[int]] = {}
        self.pass_to_call_ns: dict[str, list[int]] = {FORWARD_PASS: [], BACKWARD_PASS: []}

    def mark_seam(self, function: Callable, label_call: Callable) -> Callable:
        """`function` clocked under `label_call(positional, keywords)`, a seam's (kind, row,
        calls); a call with no label runs unmarked."""
        from torch.profiler import record_function

        @functools.wraps(function)
        def call(*positional, **keywords):
            if self.is_profiled:
                with record_function(_SEAM_SPAN):
                    return function(*positional, **keywords)
            start_ns = time.perf_counter_ns()
            returned = function(*positional, **keywords)
            call_ns = time.perf_counter_ns() - start_ns
            label = label_call(positional, keywords)
            if label is not None:
                self.seam_to_call_ns.setdefault(label, []).append(call_ns)
            return returned

        return call

    def mark_pass(self, function: Callable, span: str) -> Callable:
        from torch.profiler import record_function

        pass_name = _PASS_SPAN_TO_PASS[span]

        @functools.wraps(function)
        def call(*positional, **keywords):
            self.is_backward = pass_name == BACKWARD_PASS
            try:
                if self.is_profiled:
                    with record_function(span):
                        return function(*positional, **keywords)
                start_ns = time.perf_counter_ns()
                returned = function(*positional, **keywords)
                self.pass_to_call_ns[pass_name].append(time.perf_counter_ns() - start_ns)
                return returned
            finally:
                self.is_backward = False

        return call


def _replace_everywhere(stack: contextlib.ExitStack, original, replacement) -> None:
    """`original` replaced by `replacement` in every loaded module that holds it under a name
    (`from module import function` copies it), restored by `stack`."""
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is None:
            continue
        for name, value in list(namespace.items()):
            if value is original:
                stack.callback(setattr, module, name, original)
                setattr(module, name, replacement)


def _mark_extension_functions(stack: contextlib.ExitStack, marks: _Marks) -> None:
    """Every registered op that is an extension module's function (TransformerEngine's, apex's)
    marked at the row its launch is charged at (`get_host_issue`, else its op directory once). A
    call charged for its tensors besides has no row of one call and is left unmarked."""
    from ultrasim.frontend.compute_modeling.op_registry import list_registered_non_aten_ops
    from ultrasim.frontend.compute_modeling.pricing import get_op_directory_name

    for op_name, op_class in list_registered_non_aten_ops().items():
        module_name, _, attribute = op_name.rpartition(".")
        module = sys.modules.get(module_name)
        function = getattr(module, attribute, None)
        if "::" in op_name or type(function).__name__ != "builtin_function_or_method":
            continue
        directory = get_op_directory_name(op_name)

        def label_call(positional, keywords, op_class=op_class, directory=directory):
            if not hasattr(op_class, "get_host_issue"):
                return "row", directory, 1
            row, call_count, tensor_count = op_class.get_host_issue(
                directory, positional, keywords, marks.is_backward
            )
            return None if tensor_count or not call_count else ("row", row, call_count)

        _replace_everywhere(stack, function, marks.mark_seam(function, label_call))


def _mark_compiled_regions(stack: contextlib.ExitStack, marks: _Marks) -> None:
    """Each of Megatron's compiled functions (`fused_operators.regions`) marked under its name and
    the pass that calls it."""
    from ultrasim.frontend.training.megatron.fused_operators import regions

    for region in regions:
        module_name, _, attribute = region.rpartition(".")
        function = getattr(importlib.import_module(module_name), attribute)

        def label_call(positional, keywords, attribute=attribute):
            return ("backward_region" if marks.is_backward else "forward_region"), attribute, 1

        _replace_everywhere(stack, function, marks.mark_seam(function, label_call))


@contextlib.contextmanager
def _mark_step() -> Iterator[_Marks]:
    """The step's seams and passes marked until the block ends: the extension functions, the
    compiled regions, a collective's call (a span only: its row is a CUDA term's) and Megatron's
    `forward_step` and `backward_step`."""
    import megatron.core.pipeline_parallel.schedules as schedules
    import torch

    marks = _Marks()
    with contextlib.ExitStack() as stack:
        _mark_extension_functions(stack, marks)
        _mark_compiled_regions(stack, marks)
        for name in ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor"):
            function = getattr(torch.distributed, name)
            marked = marks.mark_seam(function, lambda positional, keywords: None)
            _replace_everywhere(stack, function, marked)
        for attribute, span in (
            ("forward_step", "ultrasim.forward_pass"),
            ("backward_step", "ultrasim.backward_pass"),
        ):
            function = getattr(schedules, attribute)
            stack.callback(setattr, schedules, attribute, function)
            setattr(schedules, attribute, marks.mark_pass(function, span))
        yield marks


def _measure_profiler_ns() -> tuple[float, float]:
    """The profiler's ns for one operator event and for one launch under it: a host-bound loop of
    one small add under the profiler less the same loop without, on the CPU (an event an add) and on
    the GPU (an event and a launch an add)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    def measure_add_ns(device: str) -> float:
        left, right = torch.ones(8, device=device), torch.ones(8, device=device)
        rounds = []
        for _ in range(OVERHEAD_ROUND_COUNT):
            torch.cuda.synchronize()
            start_ns = time.perf_counter_ns()
            for _ in range(OVERHEAD_CALL_COUNT):
                torch.add(left, right)
            rounds.append((time.perf_counter_ns() - start_ns) / OVERHEAD_CALL_COUNT)
            torch.cuda.synchronize()
        return statistics.median(rounds)

    device_to_plain_add_ns = {device: measure_add_ns(device) for device in ("cpu", "cuda")}
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        device_to_profiled_add_ns = {device: measure_add_ns(device) for device in ("cpu", "cuda")}
    event_ns = max(device_to_profiled_add_ns["cpu"] - device_to_plain_add_ns["cpu"], 0.0)
    launch_ns = max(
        device_to_profiled_add_ns["cuda"] - device_to_plain_add_ns["cuda"] - event_ns, 0.0
    )
    return event_ns, launch_ns


class _ProfilerEvent:
    """One host event of the profiler with the events inside it on its thread."""

    def __init__(self, event) -> None:
        self.name = event.name
        self.start_us = event.time_range.start
        self.end_us = event.time_range.end
        self.is_runtime_call = not event.is_user_annotation and bool(
            _RUNTIME_CALL.fullmatch(event.name)
        )
        self.children: list[_ProfilerEvent] = []

    def count_inside(self, is_counted: Callable[[_ProfilerEvent], bool]) -> int:
        return sum(is_counted(child) + child.count_inside(is_counted) for child in self.children)

    def sum_wait_us(self) -> float:
        own = self.end_us - self.start_us if self.name in _DEVICE_WAITS else 0.0
        return own + sum(child.sum_wait_us() for child in self.children)

    def is_inside(self, others: list[_ProfilerEvent]) -> bool:
        """Whether the event starts inside one of `others`, on any thread."""
        return any(other.start_us <= self.start_us < other.end_us for other in others)

    def does_issue_device_work(self) -> bool:
        return bool(_DEVICE_WORK.fullmatch(self.name)) or any(
            child.does_issue_device_work() for child in self.children
        )


def _build_thread_spans(events) -> dict[int, list[_ProfilerEvent]]:
    """The host events of the profiler as each thread's outermost spans, in time order."""
    import torch

    thread_to_events: dict[int, list] = {}
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CPU:
            thread_to_events.setdefault(event.thread, []).append(event)
    thread_to_spans = {}
    for thread, thread_events in thread_to_events.items():
        thread_events.sort(key=lambda event: (event.time_range.start, -event.time_range.end))
        outermost: list[_ProfilerEvent] = []
        open_spans: list[_ProfilerEvent] = []
        for event in thread_events:
            span = _ProfilerEvent(event)
            while open_spans and span.start_us >= open_spans[-1].end_us:
                open_spans.pop()
            (open_spans[-1].children if open_spans else outermost).append(span)
            open_spans.append(span)
        thread_to_spans[thread] = outermost
    return thread_to_spans


def _list_events(thread_to_events: dict[int, list[_ProfilerEvent]]) -> list[_ProfilerEvent]:
    """Every event of every thread, each before the events inside it."""
    listed = []
    pending = [event for events in thread_to_events.values() for event in reversed(events)]
    while pending:
        event = pending.pop()
        listed.append(event)
        pending.extend(reversed(event.children))
    return listed


def _is_device_operator(event: _ProfilerEvent) -> bool:
    """Whether an event is an operator (`aten::mm`, a custom op) that issues device work."""
    is_operator = "::" in event.name and not event.name.startswith("autograd::")
    return is_operator and event.does_issue_device_work()


def _read_operator_calls(
    event: _ProfilerEvent, event_ns: float, launch_ns: float, operator_calls: tuple[dict, dict]
) -> None:
    """Each operator that issues device work at or inside `event`, outside a marked seam, added to
    `operator_calls` (every such operator's calls by its name, then those with no such operator
    inside): a call's ns less the profiler's time for the events and launches under it and less its
    device waits."""
    if event.name == _SEAM_SPAN:
        return
    if _is_device_operator(event):
        event_count = event.count_inside(lambda inner: not inner.is_runtime_call)
        launch_count = event.count_inside(lambda inner: bool(_DEVICE_WORK.fullmatch(inner.name)))
        call_ns = (
            (event.end_us - event.start_us - event.sum_wait_us()) * 1e3
            - event_count * event_ns
            - launch_count * launch_ns
        )
        operator_to_call_ns, leaf_operator_to_call_ns = operator_calls
        operator_to_call_ns.setdefault(event.name, []).append(call_ns)
        if not any(_is_device_operator(child) for child in event.children):
            leaf_operator_to_call_ns.setdefault(event.name, []).append(call_ns)
    for child in event.children:
        _read_operator_calls(child, event_ns, launch_ns, operator_calls)


def _read_autograd_start_ns(events: list[_ProfilerEvent], steps: list[_ProfilerEvent]) -> list:
    """The ns from the start of each backward pass inside `steps` to its first autograd node."""
    node_starts_us = sorted(
        event.start_us for event in events if event.name.startswith(_AUTOGRAD_NODE)
    )
    autograd_start_ns = []
    for event in events:
        if _PASS_SPAN_TO_PASS.get(event.name) != BACKWARD_PASS or not event.is_inside(steps):
            continue
        first_node_us = next((start for start in node_starts_us if start >= event.start_us), None)
        if first_node_us is not None and first_node_us < event.end_us:
            autograd_start_ns.append((first_node_us - event.start_us) * 1e3)
    return autograd_start_ns


def _read_profiled_steps(profiler_events, event_ns: float, launch_ns: float) -> dict:
    """What the profiled steps give: each operator's calls (`_read_operator_calls`:
    `operator_to_call_ns`, `leaf_operator_to_call_ns`) and the ns from each backward pass's start to
    its first autograd node (`autograd_start_ns`)."""
    thread_to_events = _build_thread_spans(profiler_events)
    events = _list_events(thread_to_events)
    steps = [event for event in events if event.name == _STEP_SPAN]
    operator_calls: tuple[dict, dict] = ({}, {})
    for thread_events in thread_to_events.values():
        for event in thread_events:
            if event.is_inside(steps):
                _read_operator_calls(event, event_ns, launch_ns, operator_calls)
    return {
        "operator_to_call_ns": operator_calls[0],
        "leaf_operator_to_call_ns": operator_calls[1],
        "autograd_start_ns": _read_autograd_start_ns(events, steps),
    }


def measure(step: Callable[[], None]) -> dict:
    """`STEP_COUNT` calls of `step` (one training step of the process's Megatron model, warm
    already) measured: `CLOCKED_STEP_COUNT` with a clock on every seam and pass, then, under
    torch.profiler, one unread step and `PROFILED_STEP_COUNT` read ones. Returns a JSON document:
    `seams`, each a (kind, row, calls a call) with the ns of each clocked call; `pass_to_call_ns`,
    the clocked ns of each `forward_step` and `backward_step`; and what `_read_profiled_steps`
    reads. The marks are gone when it returns."""
    from torch.profiler import ProfilerActivity, profile, record_function

    with _mark_step() as marks:
        for _ in range(CLOCKED_STEP_COUNT):
            step()
        event_ns, launch_ns = _measure_profiler_ns()
        marks.is_profiled = True
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            step()
            for _ in range(PROFILED_STEP_COUNT):
                with record_function(_STEP_SPAN):
                    step()
    return {
        "seams": [
            {"kind": kind, "row": row, "call_count": call_count, "call_ns": call_ns}
            for (kind, row, call_count), call_ns in marks.seam_to_call_ns.items()
        ],
        "pass_to_call_ns": marks.pass_to_call_ns,
        **_read_profiled_steps(profiler.events(), event_ns, launch_ns),
    }


def get_refusal(options: dict) -> str | None:
    """Why the launch rows of a Megatron experiment of `options` are not measured, None when they
    are: under pipeline parallelism each stage runs a part of the micro-batch, and under activation
    recomputation a backward pass calls the forward's functions, which a mark cannot tell apart."""
    if options.get("pipeline_model_parallel_size", 1) > 1:
        return "the experiment has pipeline parallelism"
    if options.get("recompute_granularity") is not None:
        return "the experiment recomputes activations"
    return None


def run_unmeasured(step: Callable[[], None]) -> None:
    """The steps `measure` runs, on a rank that measures nothing: its peers' collectives need
    theirs."""
    for _ in range(STEP_COUNT):
        step()


def _is_pointwise(operator: str) -> bool:
    """Whether a profiled operator (`aten::add`) has an overload with torch's `pointwise` tag."""
    import torch

    namespace, _, packet_name = operator.partition("::")
    packet = getattr(torch.ops.aten, packet_name, None) if namespace == "aten" else None
    return packet is not None and any(
        torch.Tag.pointwise in getattr(packet, overload).tags for overload in packet.overloads()
    )


def _build_measured_rows(measurement: dict, read_rows: set[str]) -> dict[str, float]:
    """Each launch row the measurement holds, to its ns a call (the median of its calls): every
    clocked seam's, a compiled region's under its mechanism, and of `read_rows` each a profiled
    operator carries, `elementwise` the pointwise operators' calls together."""
    from ultrasim.frontend.compute_modeling.pricing import get_op_directory_name
    from ultrasim.frontend.operator_cost import ELEMENTWISE_ISSUE_ROW, region_direction_to_mechanism

    row_to_call_ns: dict[str, list[float]] = {}
    for seam in measurement["seams"]:
        row = seam["row"]
        if seam["kind"] != "row":
            row = region_direction_to_mechanism.get((row, seam["kind"] == "backward_region"))
        if row is not None:
            row_to_call_ns.setdefault(row, []).extend(
                ns / seam["call_count"] for ns in seam["call_ns"]
            )
    row_to_ns = {row: statistics.median(call_ns) for row, call_ns in row_to_call_ns.items()}
    directory_to_call_ns = {
        get_op_directory_name(operator): call_ns
        for operator, call_ns in measurement["operator_to_call_ns"].items()
    }
    for row in read_rows - set(row_to_ns):
        if row in directory_to_call_ns:
            row_to_ns[row] = statistics.median(directory_to_call_ns[row])
    elementwise_call_ns = [
        ns
        for operator, call_ns in measurement["leaf_operator_to_call_ns"].items()
        if _is_pointwise(operator)
        for ns in call_ns
    ]
    if ELEMENTWISE_ISSUE_ROW in read_rows and elementwise_call_ns:
        row_to_ns[ELEMENTWISE_ISSUE_ROW] = statistics.median(elementwise_call_ns)
    if measurement["autograd_start_ns"]:
        row_to_ns["autograd_pass_start"] = statistics.median(measurement["autograd_start_ns"])
    return {row: max(ns, 0.0) for row, ns in row_to_ns.items()}


def build_rows(measurement: dict, operations, host_profile) -> tuple[list[tuple], list[str]]:
    """The category rows (category, framework, unit, value) of `measurement` (`measure`'s) for a
    micro-batch whose traced operations are `operations`, read on `host_profile`, and a line for
    each thing left out. A launch row is the median of its measured calls. A framework row is, for
    its pass, the median clocked pass less every other host charge of the pass's operations at the
    measured rows (`operator_cost.calculate_host_ns`), a traced operation of the pass: the two are
    written only when the pass issues no host sync, whose wait for the device the clock holds, and
    when neither comes out below 0."""
    import copy

    from ultrasim.frontend.operator_cost import (
        build_operation_op_calls,
        calculate_host_ns,
        calculate_issue_ns,
        get_launch_row,
    )

    calls = build_operation_op_calls(operations, None)
    read_rows: set[str] = set()

    def record_row(operation) -> float:
        row = get_launch_row(operation)
        if row is not None:
            read_rows.add(row)
        return 0.0

    # on a copy: pricing records what it estimates in the profile it reads
    calculate_host_ns(operations, calls, copy.copy(host_profile), record_row)
    row_to_ns = _build_measured_rows(measurement, read_rows)
    lines = [
        f"LEFT OUT launch row {row}: the real step gave no call of it"
        for row in sorted(read_rows - set(row_to_ns))
    ]
    measured_profile = copy.copy(host_profile)
    measured_profile.unmeasured = set()
    measured_profile.values = {
        **host_profile.values,
        **{("launch", "megatron", f"{row} call"): ns for row, ns in row_to_ns.items()},
    }
    host_ns = calculate_host_ns(
        operations, calls, measured_profile, functools.partial(calculate_issue_ns, measured_profile)
    )
    sync_count = sum(1 for operation in operations if operation.host_sync)
    framework_row_to_ns = {}
    for pass_name, is_backward in ((FORWARD_PASS, False), (BACKWARD_PASS, True)):
        charged = [
            ns
            for operation, ns in zip(operations, host_ns)
            if bool(operation.backward) == is_backward
        ]
        pass_call_ns = measurement["pass_to_call_ns"][pass_name]
        if charged and pass_call_ns:
            framework_row_to_ns[f"framework_{pass_name}"] = (
                statistics.median(pass_call_ns) - sum(charged)
            ) / len(charged)
    if sync_count:
        lines.append(
            f"LEFT OUT the framework rows: the micro-batch issues {sync_count} host syncs, so a "
            "clocked pass holds a wait for the device; measure them on a model that issues none"
        )
    elif len(framework_row_to_ns) < 2:
        lines.append("LEFT OUT the framework rows: a pass has no operation or no clocked call")
    elif min(framework_row_to_ns.values()) < 0:
        lines.append(
            "LEFT OUT the framework rows: a pass's launch rows exceed its clocked time "
            f"({framework_row_to_ns})"
        )
    else:
        row_to_ns.update(framework_row_to_ns)
    rows = [("launch", "megatron", f"{row} call", ns) for row, ns in sorted(row_to_ns.items())]
    return rows, lines
