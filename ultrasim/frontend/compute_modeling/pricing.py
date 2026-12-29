# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The price of one traced op call: its time in the GPU's profiling table, else one roofline model,

    ms = GPU kernels × floor_ms[mode] + work_ms ÷ efficiency,

`work_ms` the larger of its compute and memory time at the GPU's peaks, `floor_ms` the GPU's
shortest profiled one-GPU-kernel call in the mode, and `efficiency` its op's efficiency model's
(`FallbackEfficiency` unless the op names another), learned from profiled points.

An op call's key is its overload and its arguments as the trace recorded them: each tensor its
dtype, shape and strides, each other argument its value; a `layer_name` argument is left out, as
one layer's call and another's are the same call. An attention call's key ends with two more parts,
its layer's features and its batch (each request's (query, KV) lengths, or an MLA call's sums),
which its op's efficiency model reads. The profiling table holds one directory an op and one row a
call profiled at one step. A row's key template writes each size that follows the step as an
expression of the step's token count `T` or its request count `R` (`"$T"`, `"$(2 * T)"`). A call
reads the row whose key template, at the step's `T` and `R`, is the call's key. The rows of a key
template of one step symbol are a line along that symbol: a call between two of its profiled points
reads the time linear between them.

    operators/<gpu>/<run id>/<op directory>/points.csv
        key, tokens, request_count, flops, moved_bytes, scratch_bytes, <mode>_ms,
        <mode>_kernel_count a mode

`scratch_bytes` is what the call allocates inside itself beyond its outputs, as PyTorch counts it
(`ProfilingTable.find_scratch_bytes`); an empty cell, or a file without the column, is not
measured.

An op's directory is its qualified name with `::` written `.` (`aten.mm`). A run is the points one
`ultrasim calibrate --type gpu` measured, written once and never changed; its id sorts by time. A
GPU's profiling table is every run of every calibration it is read from
(`ProfilingTable.from_run_directories`): deleting a run's directory removes its points.
"""

from __future__ import annotations

import ast
import bisect
import collections
import csv
import functools
import heapq
import json
import math
import re
import threading
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# The modes a call is profiled in: its GPU kernels alone, launched outside a CUDA graph, and its
# GPU kernels replayed in a CUDA graph. A call launched outside a graph waits for the host's issue,
# which the step prices (`serving.vllm.step.issue_bound_ms`), never the point.
PROFILING_MODES = ("kernel_only", "graph_replay")
# The column of a call launched from a CUDA graph's replay
GRAPH_MODE = "graph_replay"
# The arguments a key leaves out: they name one layer's call among the model's identical ones.
_UNKEYED_ARGUMENT_NAMES = ("layer_name",)
# A symbolic size in a key template's JSON: `"$<expression>"`.
_SYMBOLIC_SIZE_PATTERN = re.compile(r'"\$([^"]*)"')
# A size in the JSON of a key or a key template: a symbolic size or a number.
_SIZE_PATTERN = re.compile(r'"\$[^"]*"|-?\d+')
# The step symbols a symbolic size reads, and the step axis each names.
_SYMBOL_TO_STEP_AXIS = {"T": "tokens", "R": "requests"}


def get_op_directory_name(op_name: str) -> str:
    """The directory of the op `op_name` (`aten::mm`) in a profiling table (`aten.mm`)."""
    return op_name.replace("::", ".")


def _get_recorded_argument_key(value):
    """A recorded argument (`tracing.call_arguments`) as a key part: a tensor (dtype, shape,
    strides), a dtype, device, layout or memory format by name, a sequence and a mapping part by
    part."""
    kind = type(value)
    if kind.__name__ == "TensorMetadata":
        stride = None if value.stride is None else tuple(value.stride)
        return ("tensor", str(value.dtype).removeprefix("torch."), tuple(value.shape), stride)
    if kind.__name__ == "ObjectMetadata":
        return ("object", value.type_name, value.name)
    if kind.__module__ == "torch" and kind.__name__ in (
        "dtype",
        "device",
        "layout",
        "memory_format",
    ):
        return str(value).removeprefix("torch.")
    if isinstance(value, (list, tuple)):
        return tuple(_get_recorded_argument_key(item) for item in value)
    if isinstance(value, dict):
        return tuple(
            (name, _get_recorded_argument_key(item))
            for name, item in value.items()
            if name not in _UNKEYED_ARGUMENT_NAMES
        )
    return value


def get_recorded_op_name(operation) -> str:
    """The qualified op name of a recorded call: an aten call's is `aten::<op>`, any other's its
    `op_name` (`vllm::moe_forward`)."""
    return operation.op_name or f"aten::{operation.name.split('.')[0]}"


def does_launch_gpu_kernel(operation) -> bool:
    """Whether a recorded call launches a GPU kernel: a view, and a contiguous copy (a memcpy into a
    tensor of the same layout, `tracing._copy_features`), launch none."""
    from .inductor import is_view_op  # pylint: disable=import-outside-toplevel

    features = dict(operation.features)
    return not (is_view_op(operation.name) or features.get("contiguous"))


def get_op_call_key(operation) -> tuple:
    """`operation`'s key: (its overload, its positional arguments, its keyword arguments), as
    recorded (`tracing.call_arguments`: a dispatcher op's by name alone). Its sizes are the
    trace's: numbers, or size nodes on a symbolic trace."""
    positional, keywords = operation.arguments or ((), {})
    return (
        operation.name,
        _get_recorded_argument_key(tuple(positional)),
        _get_recorded_argument_key(dict(keywords)),
    )


def _get_json_key_part(value):
    """A key part as JSON holds it: a number or string as is, a sequence a list, a symbolic size
    `"$<expression>"`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_get_json_key_part(item) for item in value]
    return f"${value!r}"


def format_op_call_key(key) -> str:
    """`key` (`get_op_call_key`) as a profiling table writes it: compact JSON."""
    return json.dumps(_get_json_key_part(key), separators=(",", ":"))


@dataclass(frozen=True)
class OpCall:
    """One traced call that launches GPU kernels, as a step prices it: its op directory
    (`get_op_directory_name`) and key, the flops and bytes its roofline reads, and what
    Inductor's rule reads of it."""

    op_directory: str
    key: tuple  # its key's parts (`get_op_call_key`), written as `format_op_call_key`
    flops: float
    moved_bytes: float
    module: str
    is_eager: bool = (
        False  # launched outside the step's CUDA graph (vLLM's sampler): read kernel-only
    )
    # the tensors its call reads from outside the call and writes (`call_tensors`), each (storage,
    # offset, bytes)
    reads: tuple[tuple[int, int, int], ...] = ()
    writes: tuple[tuple[int, int, int], ...] = ()
    is_compiled: bool = (
        False  # a GPU kernel Inductor emits for a fused group: issued as `inductor_kernel`
    )
    # each storage its call writes through pointwise ops alone, with the tensors (storage, offset,
    # bytes) that computation reads from outside the call; a non-pointwise op's output (a
    # reduction's) counts as read
    pointwise_sources: tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...] = ()
    # a call of a module call that holds a reduction (an RMSNorm's mean, a softmax), which Inductor
    # lowers with the call's pointwise ops as one reduction
    is_reduction: bool = False
    # the elements of the widest output of the module call it belongs to: a fused group that holds a
    # reduction ends at a call of another width, whose first aten op may match the reduction's rows
    # (a rotary's cos/sin gather after a k norm)
    output_elements: int = 0
    # the step value its key's token line is read at
    # (`ProfilingTable.find_price`): a training grouped GEMM's tokens an
    # expert; 0 for a call whose key is a point
    tokens: int = 0


# The operators and calls a symbolic size may hold: a table is read from disk, so its expressions
# are parsed, never run as Python.
_NODE_TYPE_TO_SIZE_OPERATOR = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.FloorDiv: lambda left, right: left // right,
}
_NAME_TO_SIZE_CALL = {"min": min, "max": max}


def _build_size_function(node: ast.expr, expression: str):
    """`node` of the size `expression` as a function of (T, R); raises `ValueError` for any node
    but an int literal, a step symbol, + - * // and a call of min or max."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
        return lambda step: value
    if isinstance(node, ast.Name) and node.id in _SYMBOL_TO_STEP_AXIS:
        symbol = node.id
        return lambda step: step[symbol]
    if isinstance(node, ast.BinOp) and type(node.op) in _NODE_TYPE_TO_SIZE_OPERATOR:
        operator = _NODE_TYPE_TO_SIZE_OPERATOR[type(node.op)]
        left, right = _build_size_function(node.left, expression), _build_size_function(
            node.right, expression
        )
        return lambda step: operator(left(step), right(step))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _NAME_TO_SIZE_CALL
        and node.args
        and not node.keywords
    ):
        call = _NAME_TO_SIZE_CALL[node.func.id]
        arguments = [_build_size_function(argument, expression) for argument in node.args]
        return lambda step: call(argument(step) for argument in arguments)
    raise ValueError(
        f"size expression {expression!r}: only int literals, T, R, + - * // and min/max calls"
    )


@functools.lru_cache(maxsize=None)
def _compile_size_expression(expression: str):
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"size expression {expression!r}: {error.msg}") from error
    return _build_size_function(tree.body, expression)


def get_key_at_step(key_template: str, tokens: int, request_count: int) -> str:
    """The key `key_template` names at a step of `tokens` and `request_count`."""
    if "$" not in key_template:
        return key_template
    step = {"T": tokens, "R": request_count}
    return _SYMBOLIC_SIZE_PATTERN.sub(
        lambda match: str(_compile_size_expression(match[1])(step)), key_template
    )


def _split_sizes(key: str) -> tuple[str, list[str]]:
    """The text of `key`, a key or a key template, without its sizes, and those sizes in order. A
    key template and every key it names have one text, and differ in its symbolic sizes alone."""
    return _SIZE_PATTERN.sub("#", key), _SIZE_PATTERN.findall(key)


def _drop_positions(sizes: list[str], positions: frozenset[int]) -> tuple[str, ...]:
    return tuple(size for position, size in enumerate(sizes) if position not in positions)


def get_step_axis(key_template: str) -> str | None:
    """The step axis (`tokens`, `requests`) the sizes of `key_template` follow; None for a template
    of both step symbols or none, which is read only at its profiled points."""
    symbols = set()
    for expression in _SYMBOLIC_SIZE_PATTERN.findall(key_template):
        symbols.update(
            symbol for symbol in _SYMBOL_TO_STEP_AXIS if re.search(rf"\b{symbol}\b", expression)
        )
    if len(symbols) != 1:
        return None
    return _SYMBOL_TO_STEP_AXIS[symbols.pop()]


@dataclass(frozen=True)
class ProfiledOpCall:
    """One profiled call: its key template, the step it was profiled at, its flops and the bytes
    its tensors hold (inputs and outputs), its (ms, GPU kernels) by profiling mode, and the bytes
    it allocates inside itself beyond its outputs (None: not measured, which is not 0)."""

    key_template: str
    tokens: int
    request_count: int
    flops: int
    moved_bytes: int
    mode_to_ms_and_kernel_count: Mapping[str, tuple[float, int]]
    scratch_bytes: int | None = None


@dataclass(frozen=True)
class ProfiledStepLine:
    """The points of one key template in one mode along its step axis, by step value ascending."""

    step_values: tuple[int, ...]
    times_ms: tuple[float, ...]
    kernel_counts: tuple[int, ...]

    def find_price(self, step_value: int) -> tuple[float, int, str] | None:
        """(ms, GPU kernels, label) at `step_value`: its point's (`measured`), else linear between
        the two points around it, the GPU kernels of the nearer (`interpolated`); None outside the
        line."""
        values = self.step_values
        if not values[0] <= step_value <= values[-1]:
            return None
        above = bisect.bisect_left(values, step_value)
        if values[above] == step_value:
            return self.times_ms[above], self.kernel_counts[above], MEASURED
        weight = (step_value - values[above - 1]) / (values[above] - values[above - 1])
        below_ms, above_ms = self.times_ms[above - 1], self.times_ms[above]
        nearer = above if weight >= 0.5 else above - 1
        return below_ms + weight * (above_ms - below_ms), self.kernel_counts[nearer], INTERPOLATED


@dataclass(frozen=True)
class ProfiledScratchLine:
    """The measured scratch bytes of one key template along its step axis, by step value
    ascending."""

    step_values: tuple[int, ...]
    scratch_bytes: tuple[int, ...]

    def find_scratch_bytes(self, step_value: int) -> int | None:
        """The scratch bytes at `step_value`: its point's, else linear between the two points
        around it; None outside the line."""
        values = self.step_values
        if not values[0] <= step_value <= values[-1]:
            return None
        above = bisect.bisect_left(values, step_value)
        if values[above] == step_value:
            return self.scratch_bytes[above]
        weight = (step_value - values[above - 1]) / (values[above] - values[above - 1])
        below_bytes, above_bytes = self.scratch_bytes[above - 1], self.scratch_bytes[above]
        return round(below_bytes + weight * (above_bytes - below_bytes))


class ProfilingTable:
    """One GPU's profiled op calls, the merge of `runs`, each run's {op directory:
    [ProfiledOpCall]}, highest precedence first, read by key at a step (`find_price`). A key at a
    step in a mode reads the first run that holds it. Each run's points of a key template in a mode
    are one line, so no line joins two runs' measurements, and a call reads the first run's line
    that covers its step value: a run's line hides another run's only where it covers the step
    value. `op_directory_to_calls` holds each key at its step in each mode once, the first run's, by
    key template and step: what an efficiency model learns from. A call's scratch bytes
    (`find_scratch_bytes`) read the same way, from the runs that measured them."""

    def __init__(self, *runs: Mapping[str, list[ProfiledOpCall]]) -> None:
        # (op directory, key, mode) → (ms, GPU kernels) of each profiled point, its key at its step
        self.point_to_ms_and_kernel_count: dict[tuple[str, str, str], tuple[float, int]] = {}
        # (op directory, key template, mode) → each run's line, highest precedence first, a key
        # template of one step symbol
        self.directory_template_mode_to_step_lines: dict[
            tuple[str, str, str], list[ProfiledStepLine]
        ] = {}
        # (op directory, key) → the scratch bytes of its first run that measured it
        self.point_to_scratch_bytes: dict[tuple[str, str], int] = {}
        # (op directory, key template) → each run's scratch line, highest precedence first
        self.directory_template_to_scratch_lines: dict[
            tuple[str, str], list[ProfiledScratchLine]
        ] = {}
        directory_to_step_to_call: dict[str, dict[tuple[str, int, int], ProfiledOpCall]] = {}
        for run in runs:
            line_to_points: dict[tuple[str, str, str], list[tuple[int, float, int]]] = {}
            line_to_scratch: dict[tuple[str, str], list[tuple[int, int]]] = {}
            for directory, calls in run.items():
                step_to_call = directory_to_step_to_call.setdefault(directory, {})
                for call in calls:
                    self._merge_call(directory, call, step_to_call, line_to_points)
                    self._merge_scratch(directory, call, line_to_scratch)
            for line, scratch_points in line_to_scratch.items():
                step_values, scratch_bytes = zip(*sorted(scratch_points))
                self.directory_template_to_scratch_lines.setdefault(line, []).append(
                    ProfiledScratchLine(step_values, scratch_bytes)
                )
            for line, points in line_to_points.items():
                step_values, times_ms, kernel_counts = zip(*sorted(points))
                self.directory_template_mode_to_step_lines.setdefault(line, []).append(
                    ProfiledStepLine(step_values, times_ms, kernel_counts)
                )
        self.op_directory_to_calls = {
            directory: [step_to_call[step] for step in sorted(step_to_call)]
            for directory, step_to_call in sorted(directory_to_step_to_call.items())
            if step_to_call
        }
        # (op directory, text without sizes) → the positions of the symbolic sizes in the key
        # templates of one step symbol that have the text
        self.text_to_symbolic_positions: dict[tuple[str, str], set[frozenset[int]]] = {}
        # (op directory, text without sizes, those positions, the other sizes) → the key templates
        self.sizes_to_line_key_templates: dict[
            tuple[str, str, frozenset[int], tuple[str, ...]], list[str]
        ] = {}
        for directory, key_template in {
            line[:2] for line in self.directory_template_mode_to_step_lines
        } | set(self.directory_template_to_scratch_lines):
            text, sizes = _split_sizes(key_template)
            positions = frozenset(
                position for position, size in enumerate(sizes) if size.startswith('"')
            )
            self.text_to_symbolic_positions.setdefault((directory, text), set()).add(positions)
            self.sizes_to_line_key_templates.setdefault(
                (directory, text, positions, _drop_positions(sizes, positions)), []
            ).append(key_template)

    def _merge_call(
        self,
        directory: str,
        call: ProfiledOpCall,
        step_to_call: dict[tuple[str, int, int], ProfiledOpCall],
        line_to_points: dict[tuple[str, str, str], list[tuple[int, float, int]]],
    ) -> None:
        """`call` of `directory`, of a run after every run of higher precedence: each mode its key
        holds no point in yet becomes that point and joins `step_to_call`, and each mode joins its
        run's line of its key template (`line_to_points`)."""
        key = get_key_at_step(call.key_template, call.tokens, call.request_count)
        axis = get_step_axis(call.key_template)
        mode_to_new_point = {}
        for mode, point in call.mode_to_ms_and_kernel_count.items():
            if (directory, key, mode) not in self.point_to_ms_and_kernel_count:
                self.point_to_ms_and_kernel_count[directory, key, mode] = point
                mode_to_new_point[mode] = point
            if axis is not None:
                step_value = call.request_count if axis == "requests" else call.tokens
                line_to_points.setdefault((directory, call.key_template, mode), []).append(
                    (step_value, *point)
                )
        if not mode_to_new_point:
            return
        step = (call.key_template, call.tokens, call.request_count)
        held = step_to_call.get(step)
        step_to_call[step] = replace(
            held or call,
            mode_to_ms_and_kernel_count={
                **(held.mode_to_ms_and_kernel_count if held else {}),
                **mode_to_new_point,
            },
        )

    def _merge_scratch(
        self,
        directory: str,
        call: ProfiledOpCall,
        line_to_scratch: dict[tuple[str, str], list[tuple[int, int]]],
    ) -> None:
        """`call`'s scratch bytes, when measured: its key's point unless a run of higher
        precedence measured it, and a point of its run's line of its key template."""
        if call.scratch_bytes is None:
            return
        key = get_key_at_step(call.key_template, call.tokens, call.request_count)
        self.point_to_scratch_bytes.setdefault((directory, key), call.scratch_bytes)
        axis = get_step_axis(call.key_template)
        if axis is not None:
            step_value = call.request_count if axis == "requests" else call.tokens
            line_to_scratch.setdefault((directory, call.key_template), []).append(
                (step_value, call.scratch_bytes)
            )

    def find_line_key_template(
        self, directory: str, key: str, tokens: int, request_count: int
    ) -> str | None:
        """The key template of the line that names the call `key` at a step of `tokens` and
        `request_count`, which names the call at another step; None for a call on no line. Of two
        that name it, the last in text order. Only the key templates that have the key's text and
        its other sizes are read at the step: a table holds thousands an op."""
        text, sizes = _split_sizes(key)
        found = [
            key_template
            for positions in self.text_to_symbolic_positions.get((directory, text), ())
            for key_template in self.sizes_to_line_key_templates.get(
                (directory, text, positions, _drop_positions(sizes, positions)), ()
            )
            if get_key_at_step(key_template, tokens, request_count) == key
        ]
        return max(found, default=None)

    def find_price(
        self, directory: str, key: str, tokens: int, request_count: int, mode: str
    ) -> tuple[float, int, str] | None:
        """(ms, GPU kernels, label) of the call `key` of the op directory `directory` at a step of
        `tokens` and `request_count` in `mode`: its profiled point (`measured`), else linear on the
        first run's line of its key template that covers the step (`ProfiledStepLine.find_price`);
        None when neither."""
        point = self.point_to_ms_and_kernel_count.get((directory, key, mode))
        if point is not None:
            return *point, MEASURED
        key_template = self.find_line_key_template(directory, key, tokens, request_count)
        if key_template is None:
            return None
        step_value = request_count if get_step_axis(key_template) == "requests" else tokens
        for line in self.directory_template_mode_to_step_lines.get(
            (directory, key_template, mode), ()
        ):
            found = line.find_price(step_value)
            if found is not None:
                return found
        return None

    def find_scratch_bytes(
        self, directory: str, key: str, tokens: int, request_count: int
    ) -> int | None:
        """The bytes the call `key` of the op directory `directory` at a step of `tokens` and
        `request_count` allocates inside itself beyond its outputs: its measured point's, else
        linear on the first run's line of its key template that covers the step; None when no run
        measured it, which is not 0."""
        point = self.point_to_scratch_bytes.get((directory, key))
        if point is not None:
            return point
        key_template = self.find_line_key_template(directory, key, tokens, request_count)
        if key_template is None:
            return None
        step_value = request_count if get_step_axis(key_template) == "requests" else tokens
        for line in self.directory_template_to_scratch_lines.get((directory, key_template), ()):
            found = line.find_scratch_bytes(step_value)
            if found is not None:
                return found
        return None

    def get_nearest_kernel_count(
        self, directory: str, key: str, tokens: int, request_count: int, mode: str
    ) -> int:
        """The GPU kernels of the profiled point nearest the call `key` on its key template's lines
        in `mode`: the first line that covers its step value, else the nearest end of any line, the
        first run's of a tie; for a call of no line, the count most of its op's points in `mode`
        launched, else 1."""
        key_template = self.find_line_key_template(directory, key, tokens, request_count)
        lines = (
            ()
            if key_template is None
            else self.directory_template_mode_to_step_lines.get((directory, key_template, mode), ())
        )
        if not lines:
            return self._get_common_kernel_count(directory, mode)
        step_value = request_count if get_step_axis(key_template) == "requests" else tokens
        for line in lines:
            found = line.find_price(step_value)
            if found is not None:
                return found[1]
        ends = [
            (abs(step_value - line.step_values[end]), line.kernel_counts[end])
            for line in lines
            for end in (0, -1)
        ]
        return min(ends, key=lambda distance_and_count: distance_and_count[0])[1]

    @functools.lru_cache(maxsize=1024)
    def _get_common_kernel_count(self, directory: str, mode: str) -> int:
        counts = collections.Counter(
            call.mode_to_ms_and_kernel_count[mode][1]
            for call in self.op_directory_to_calls.get(directory, ())
            if mode in call.mode_to_ms_and_kernel_count
        )
        return counts.most_common(1)[0][0] if counts else 1

    @classmethod
    def from_run_directories(cls, runs: Iterable[Path]) -> ProfilingTable:
        """The profiling table of `runs`, run directories (`<op directory>/points.csv` an op),
        highest precedence first; empty for none. A row's flops and bytes are counted from its key
        as the trace counts them (`recount_op_call`), so a corrected count reaches every run."""
        return cls(
            *(
                {
                    path.parent.name: [
                        recount_op_call(call, path.parent.name)
                        for call in read_profiled_op_calls(path)
                    ]
                    for path in sorted(Path(run).glob("*/points.csv"))
                }
                for run in runs
            )
        )


def recount_op_call(call: ProfiledOpCall, directory: str) -> ProfiledOpCall:
    """`call` of the op directory `directory` with the flops and bytes the trace counts for it now,
    from its key at its step: an aten call's by the trace's rule
    (`tracing.calculate_aten_call_counts`), any other op's by its op class
    (`Op.calculate_counts_at_key`). Such an op whose key does not hold its count, and an aten
    call meta tensors cannot run, keep the row's stored count. A row's flops and bytes are
    derived, never measured."""
    key = get_key_at_step(call.key_template, call.tokens, call.request_count)
    if directory.startswith("aten."):
        from ultrasim.frontend.tracing import (  # pylint: disable=import-outside-toplevel
            calculate_aten_call_counts,
        )

        try:
            flops, moved_bytes = calculate_aten_call_counts(key)
        except ValueError:
            return call
        return replace(call, flops=flops, moved_bytes=moved_bytes)
    from .op_registry import get_op_class_in_directory  # pylint: disable=import-outside-toplevel

    counts = get_op_class_in_directory(directory).calculate_counts_at_key(json.loads(key))
    if counts is None:
        return call
    return replace(call, flops=round(counts[0]), moved_bytes=round(counts[1]))


def list_calibration_runs(operators: Path) -> list[Path]:
    """The run directories of one GPU's `operators`, newest first (a run id sorts by time); none
    when `operators` does not exist."""
    if not operators.is_dir():
        return []
    return sorted((path for path in operators.iterdir() if path.is_dir()), reverse=True)


def read_profiled_op_calls(path: Path) -> list[ProfiledOpCall]:
    """The profiled op calls of one op's `points.csv`."""
    calls = []
    # a multi-tensor call's key holds every tensor it steps, past csv's default field limit; no
    # field is longer than its file
    csv.field_size_limit(max(csv.field_size_limit(), path.stat().st_size))
    with path.open(encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            mode_to_ms_and_kernel_count = {}
            for mode in PROFILING_MODES:
                ms, kernel_count = record[f"{mode}_ms"], record[f"{mode}_kernel_count"]
                if ms and kernel_count:
                    mode_to_ms_and_kernel_count[mode] = (float(ms), int(kernel_count))
            calls.append(
                ProfiledOpCall(
                    record["key"],
                    int(record["tokens"]),
                    int(record["request_count"]),
                    int(record["flops"]),
                    int(record["moved_bytes"]),
                    mode_to_ms_and_kernel_count,
                    # a file written before the column holds none
                    int(scratch_bytes) if (scratch_bytes := record.get("scratch_bytes")) else None,
                )
            )
    return calls


def write_profiled_op_calls(path: Path, calls: Iterable[ProfiledOpCall]) -> None:
    """`calls` as one op's `points.csv`, sorted by key template and step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["key", "tokens", "request_count", "flops", "moved_bytes", "scratch_bytes"]
    for mode in PROFILING_MODES:
        columns += [f"{mode}_ms", f"{mode}_kernel_count"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for call in sorted(
            calls, key=lambda call: (call.key_template, call.tokens, call.request_count)
        ):
            record = [
                call.key_template,
                call.tokens,
                call.request_count,
                call.flops,
                call.moved_bytes,
                "" if call.scratch_bytes is None else call.scratch_bytes,
            ]
            for mode in PROFILING_MODES:
                ms, kernel_count = call.mode_to_ms_and_kernel_count.get(mode, ("", ""))
                record += ["" if ms == "" else repr(ms), kernel_count]
            writer.writerow(record)


# The efficiency model fit: one random forest of XGBoost trees on the log efficiency of its points.
EFFICIENCY_FOREST = {
    "num_parallel_tree": 200,
    "subsample": 0.8,
    "colsample_bynode": 0.8,
    "eta": 1.0,
    "max_depth": 16,
    "min_child_weight": 1,
    "reg_lambda": 1e-5,
    "tree_method": "hist",
    "seed": 0,
    "nthread": 4,
}
# A point teaches an efficiency only when its time is at least this many times its GPU kernels'
# floor: below it the time is the floor's, and the ratio measures no rate.
FLOOR_MULTIPLE = 2.0
# An efficiency model needs this many points it learns from.
MIN_LEARNED_POINT_COUNT = 3
# The labels of a price: a profiled point's time (`MEASURED`), a time linear between two points of
# a token line (`INTERPOLATED`), which no point measured but no efficiency model estimates, and
# each efficiency model's estimate, which adds `UNCALIBRATED_GPU` when the model is learned on the
# default calibration's table at its GPU's peaks: for a GPU of no table of its own, and for a call
# in a mode its GPU's own table learns no fallback in (`OpCallPricer._default_calibration_pricer`).
# An excess over a call the table holds at that call's efficiency (`OpCallPricer.price_excess`) is
# an estimate of its own.
MEASURED = "measured"
INTERPOLATED = "interpolated"
# The labels of a time the table holds, not an estimate.
_TABLE_LABELS = (MEASURED, INTERPOLATED)
MEASURED_EFFICIENCY = "measured_efficiency"
UNCALIBRATED_GPU = "uncalibrated_gpu"


# The fields of an entry of `machine.json`'s `accelerators` a roofline reads: its peaks and its SMs.
ACCELERATOR_FIELDS = ("peak_tflops_mm", "peak_memory_bandwidth_GBps", "multiprocessor_count")


# The point of a machine whose calibration measured no `workspace_bytes` of a math library: a fact
# of the machine and of no GPU model, though each GPU model's peak memory reads it.
WORKSPACE_POINT = ("workspace_bytes", "", "scratch_bytes")


@dataclass(frozen=True)
class DevicePricing:
    """How one simulation's work was priced on one GPU model."""

    unmeasured_points: Set[tuple[str, str, str]]
    """The op calls priced or sized with no measurement (`OpCallPricer.unmeasured_points`), and
    `WORKSPACE_POINT`; it may still grow while the simulation runs."""
    host_profile: object
    """The `HostProfile` the work read, which holds the rows it lacks."""
    label_to_ms: Mapping[str, float]
    """The device ms of the work at each pricing label, each price counted as many times as the
    work runs it."""


def calculate_label_fractions(label_to_ms: Mapping[str, float]) -> dict[str, float]:
    """The share of the device time `label_to_ms` at each pricing label, by label; empty for no
    device time."""
    total_ms = sum(label_to_ms.values())
    return {label: ms / total_ms for label, ms in sorted(label_to_ms.items()) if total_ms}


def build_pricing_report(
    is_calibrated: bool,
    gpu_models_and_pricings: Iterable[tuple[str, DevicePricing]],
    label_to_ms: Mapping[str, float],
    are_memory_units_measured: bool,
) -> dict:
    """The metrics of how a simulation's times were priced: `calibrated`, `is_calibrated` (whether
    a calibration run holds every GPU model of its ranks, `MachineProfile.is_calibrated`);
    `unmeasured_points`, the count of what no calibration measured: each GPU model's op calls
    priced by an efficiency model (each distinct (op directory, key, mode)) and its CUDA terms, and
    once for the machine each host category row, the workspaces of its math library and its memory
    units (`are_memory_units_measured` false); and `label_to_time_fraction`, the share of the
    device time of rank 0 (`label_to_ms`) at each pricing label (`measured`, `interpolated`, an
    efficiency model's label, `measured_efficiency`; `custom` for the times of a caller's pricer,
    `ultrasim.Pricer`)."""
    points = set()
    for gpu_model, pricing in gpu_models_and_pricings:
        for point in pricing.unmeasured_points:
            points.add((None if point == WORKSPACE_POINT else gpu_model, point))
        for row in pricing.host_profile.unmeasured:
            is_gpu_model_row = row.startswith("cuda ")
            points.add((gpu_model if is_gpu_model_row else None, pricing.host_profile.profile, row))
    return {
        "calibrated": is_calibrated,
        "unmeasured_points": len(points) + (0 if are_memory_units_measured else 1),
        "label_to_time_fraction": calculate_label_fractions(label_to_ms),
    }


@dataclass(frozen=True)
class GpuPeaks:
    """One GPU's peaks, and its shortest profiled one-GPU-kernel call in each profiling mode."""

    flops_per_ms: float
    bytes_per_ms: float
    mode_to_floor_ms: Mapping[str, float]

    @classmethod
    def from_accelerator(
        cls, accelerator: Mapping, mode_to_floor_ms: Mapping[str, float]
    ) -> GpuPeaks:
        """From an entry of `machine.json`'s `accelerators` (`peak_tflops_mm`,
        `peak_memory_bandwidth_GBps`)."""
        return cls(
            accelerator["peak_tflops_mm"] * 1e9,
            accelerator["peak_memory_bandwidth_GBps"] * 1e6,
            dict(mode_to_floor_ms),
        )


def calculate_mode_to_floor_ms(table: ProfilingTable) -> dict[str, float]:
    """{mode: ms} of the shortest profiled call of one GPU kernel in `table`: the GPU's floor; a
    mode no such call is profiled in has none."""
    mode_to_floor_ms: dict[str, float] = {}
    for (_, _, mode), (ms, kernel_count) in table.point_to_ms_and_kernel_count.items():
        if kernel_count == 1 and ms > 0:
            mode_to_floor_ms[mode] = min(mode_to_floor_ms.get(mode, math.inf), ms)
    return mode_to_floor_ms


def fill_mode_to_floor_ms(mode_to_floor_ms: Mapping[str, float]) -> dict[str, float]:
    """`mode_to_floor_ms` in every profiling mode: a mode of none takes the largest of the others,
    so its GPU kernels' floor errs slow."""
    return {
        mode: mode_to_floor_ms.get(mode, max(mode_to_floor_ms.values())) for mode in PROFILING_MODES
    }


def select_learned_points(
    table: ProfilingTable, peaks: GpuPeaks, mode: str, directory: str | None = None
):
    """Each profiled point of `table` in `mode` an efficiency model learns from, of the op
    directory `directory` (None: every op's): a call of work whose time is at least
    `FLOOR_MULTIPLE` times its GPU kernels' floor, as (op directory, call, its roofline at `peaks`,
    its efficiency, its roofline work over its time less its GPU kernels' floor). Every efficiency
    is at most 1 unless the call's count or its measurement is wrong."""
    floor_ms = peaks.mode_to_floor_ms[mode]
    directory_to_calls = table.op_directory_to_calls
    for name in directory_to_calls if directory is None else [directory]:
        for call in directory_to_calls.get(name, ()):
            timed = call.mode_to_ms_and_kernel_count.get(mode)
            if timed is None:
                continue
            ms, kernel_count = timed
            call_roofline = calculate_roofline(call.flops, call.moved_bytes, peaks)
            if call_roofline.work_ms <= 0 or ms < FLOOR_MULTIPLE * kernel_count * floor_ms:
                continue
            yield name, call, call_roofline, call_roofline.work_ms / (ms - kernel_count * floor_ms)


@dataclass(frozen=True)
class Roofline:
    """A call's roofline at a GPU's peaks: `work_ms` the larger of its compute and memory time,
    `intensity_log2` its compute time over its memory time (0 on the ridge, -inf with no flops),
    `size_log2` its work over the GPU's kernel-only floor (-inf with no work)."""

    work_ms: float
    intensity_log2: float
    size_log2: float


def _log2_ratio(numerator: float, denominator: float) -> float:
    if numerator <= 0:
        return -math.inf
    if denominator <= 0:
        return math.inf
    return math.log2(numerator / denominator)


def calculate_roofline(flops: float, moved_bytes: float, peaks: GpuPeaks) -> Roofline:
    """The roofline of a call of `flops` and `moved_bytes` at `peaks`."""
    compute_ms = flops / peaks.flops_per_ms
    memory_ms = moved_bytes / peaks.bytes_per_ms
    work_ms = max(compute_ms, memory_ms)
    return Roofline(
        work_ms,
        _log2_ratio(compute_ms, memory_ms),
        _log2_ratio(work_ms, peaks.mode_to_floor_ms["kernel_only"]),
    )


def get_key_part(key: list, name: str) -> dict:
    """The named part of a parsed key (`["layer", [[name, value], ...]]`) as a dict; empty when the
    key has none."""
    for part in key[3:]:
        if part[0] == name:
            return dict(part[1])
    return {}


# The bytes of an element of each dtype a key or a KV cache names, by its torch name: a cpu-only
# reader imports no torch
DTYPE_TO_ELEMENT_BYTES = {
    "bool": 1,
    "uint8": 1,
    "int8": 1,
    "float8_e4m3fn": 1,
    "float8_e4m3fnuz": 1,
    "float8_e5m2": 1,
    "float8_e5m2fnuz": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "float32": 4,
    "int32": 4,
    "float64": 8,
    "int64": 8,
}


def count_key_tensor_elements(value) -> int:
    """The elements of a key's tensor (`("tensor", dtype, shape, strides)`)."""
    elements = 1
    for size in value[2]:
        elements *= size
    return elements


def get_key_tensor_bytes(value) -> int:
    """The bytes of a key's tensor (`("tensor", dtype, shape, strides)`) at its dtype."""
    return count_key_tensor_elements(value) * DTYPE_TO_ELEMENT_BYTES[value[1]]


class FallbackEfficiency:
    """The efficiency of a call no profiled point prices and whose op names no efficiency model of
    its own: learned from every op's profiled points in the mode over the call's intensity and
    size, and divided by `slow_factor` so it errs slow."""

    label = "fallback_efficiency"
    slow_factor = 1.25
    does_learn_from_own_op = False

    @staticmethod
    def calculate_features(key: list, call_roofline: Roofline, multiprocessor_count: int) -> tuple:
        return (call_roofline.intensity_log2, call_roofline.size_log2)


# The query rows of one attention tile, a work item of the wave tail
ATTENTION_TILE_ROW_COUNT = 128


@functools.lru_cache(maxsize=4096)
def calculate_wave_tail(
    sequences: tuple, head_count: int, window: int, multiprocessor_count: int
) -> float:
    """The share of the GPU an attention call's tiles keep busy: each head's tiles of
    `ATTENTION_TILE_ROW_COUNT` query rows a request, each a work item of the keys it reads (its
    window's at most), put in turn, heaviest first, on the least-loaded SM; the total work over the
    SMs times the heaviest SM's work (1: no tail)."""
    items = []
    for q, kv in sequences:
        reads = min(kv, window) if window else kv
        items += [reads] * (-(-q // ATTENTION_TILE_ROW_COUNT))
    items = sorted(items * head_count, reverse=True)
    if not items:
        return 1.0
    loads = [0] * min(multiprocessor_count, len(items))
    heapq.heapify(loads)
    for work in items:
        heapq.heapreplace(loads, loads[0] + work)
    return sum(items) / (multiprocessor_count * max(loads))


class AttentionEfficiency:
    """The efficiency of a FlashAttention call (a serving call over a paged KV cache, a training
    call over a micro-batch's rows), learned from its op's own profiled points in the mode, every
    layer configuration pooled: its requests' (query, KV) lengths as sums (requests, the pairs of
    each request's queries with its context, the squares of its queries, the mean KV length), its
    intensity and size, its wave tail, and its layer's numeric features."""

    label = "attention_efficiency"
    slow_factor = 1.0
    does_learn_from_own_op = True

    @staticmethod
    def calculate_features(key: list, call_roofline: Roofline, multiprocessor_count: int) -> tuple:
        layer = get_key_part(key, "layer")
        batch = get_key_part(key, "attention_batch")
        sequences = tuple(tuple(sequence) for sequence in batch["sequences"])
        request_count = len(sequences)
        return (
            request_count,
            sum(q * (kv - q) for q, kv in sequences),
            sum(q * q for q, _ in sequences),
            sum(kv for _, kv in sequences) / max(request_count, 1),
            batch["max_splits"],
            calculate_wave_tail(sequences, layer["heads"], layer["window"], multiprocessor_count),
            layer["heads"],
            layer["kv_heads"],
            layer["head_dim"],
            layer["window"],
            layer["sinks"],
            call_roofline.intensity_log2,
            call_roofline.size_log2,
        )


class MlaAttentionEfficiency:
    """The efficiency of a multi-head latent attention call, learned from its op's own profiled
    points in the mode: its batch's sums (its prefills' causal pairs and KV, its requests, its
    decodes' KV, their count and query length), its intensity and size, and its layer's sizes. A
    decode-only batch (`is_decode_only`) holds its decodes as its requests, and no decodes apart."""

    label = "attention_efficiency"
    slow_factor = 1.0
    does_learn_from_own_op = True

    @staticmethod
    def calculate_features(key: list, call_roofline: Roofline, multiprocessor_count: int) -> tuple:
        layer = get_key_part(key, "layer")
        batch = get_key_part(key, "attention_batch")
        is_decode_only = batch["is_decode_only"]
        return (
            batch["s1c"],
            batch["kv_sum"],
            batch["requests"],
            0 if is_decode_only else batch["decode_kv_sum"],
            0 if is_decode_only else batch["decodes"],
            batch["decode_query_tokens"],
            layer["heads"],
            layer["kv_lora_rank"],
            layer["qk_nope_head_dim"],
            layer["qk_rope_head_dim"],
            layer["v_head_dim"],
            call_roofline.intensity_log2,
            call_roofline.size_log2,
        )


@dataclass(frozen=True, eq=False)
class EfficiencyForest:
    """An efficiency model's forest (`EFFICIENCY_FOREST`) over its features, each feature clipped
    to its learned points' finite range, so a call outside it reads the forest's edge."""

    booster: object
    feature_ranges: tuple[tuple[float, float], ...]

    @classmethod
    def learn(cls, features: np.ndarray, efficiencies: np.ndarray) -> EfficiencyForest:
        """The forest of the rows (`features`, `efficiencies`), learned in their order by value
        (each feature in turn, then the efficiency): the forest subsamples its rows by position, so
        it is a function of the points alone, whatever order their table read them in."""
        import xgboost  # pylint: disable=import-outside-toplevel

        rows = np.column_stack([features, efficiencies])
        order = np.lexsort(rows.T[::-1])
        features, efficiencies = features[order], efficiencies[order]
        ranges = []
        for column in features.T:
            finite = column[np.isfinite(column)]
            ranges.append((float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0))
        clipped = _clip_features(features, ranges)
        booster = xgboost.train(
            EFFICIENCY_FOREST,
            xgboost.DMatrix(clipped, label=np.log(efficiencies)),
            num_boost_round=1,
        )
        return cls(booster, tuple(ranges))

    def predict_efficiencies(self, rows: list[tuple[float, ...]]) -> np.ndarray:
        """The efficiency of each feature row of `rows`, read in one prediction."""
        import xgboost  # pylint: disable=import-outside-toplevel

        clipped = _clip_features(np.array(rows, dtype=float), self.feature_ranges)
        return np.exp(self.booster.predict(xgboost.DMatrix(clipped)))


def _clip_features(features: np.ndarray, ranges) -> np.ndarray:
    clipped = np.array(features, dtype=float)
    for column, (lowest, highest) in enumerate(ranges):
        clipped[:, column] = np.clip(clipped[:, column], lowest, highest)
    return clipped


@dataclass(frozen=True)
class _PartialPrice:
    """A call's estimate before its efficiency: its GPU kernels' floor, its GPU kernels, its label,
    and its roofline work times its efficiency model's slow factor over the efficiency `forest`
    reads at `features` (None: a call of no work, its floor alone)."""

    floor_ms: float
    kernel_count: int
    label: str
    slowed_work_ms: float
    forest: EfficiencyForest | None
    features: tuple[float, ...]

    def price(self, efficiency: float | None = None) -> tuple[float, int, str]:
        """(ms, GPU kernels, label) at the efficiency `forest` read."""
        ms = self.floor_ms
        if self.forest is not None:
            ms += self.slowed_work_ms / efficiency
        return ms, self.kernel_count, self.label


class OpCallPricer:
    """Prices one GPU's op calls (`price`): a call's time from `table` (`ProfilingTable.find_price`:
    its profiled point, else its token line), every other call its GPU kernels at the GPU's floor
    plus its roofline work over its op's efficiency model's efficiency (`Op.efficiency_model`), and
    kept in `unmeasured_points`. A forest is learned on the first call it prices: the fallback's one
    a mode from every op's points, an op's own one a mode from its own points. Missing data is
    estimated, never refused: an op whose own points are too few in a mode is priced by the
    fallback; a mode with no one-GPU-kernel call takes another mode's floor
    (`fill_mode_to_floor_ms`), a table with none the default calibration's; and a mode the table
    learns no fallback in is priced on the default calibration's table
    (`_default_calibration_pricer`).

    A GPU with no table of its own is priced on another GPU's `table` (`default_accelerator` the
    peaks it was profiled at): no profiled time is read, since another GPU's times do not carry, and
    each efficiency, a fraction of the peaks, is learned at the default calibration's peaks and
    spent at this GPU's; its label adds `uncalibrated_gpu`."""

    def __init__(
        self, table: ProfilingTable, accelerator: Mapping, default_accelerator=None
    ) -> None:
        self.table = table
        self.accelerator = dict(accelerator)
        self.default_accelerator = default_accelerator
        self.is_calibrated = default_accelerator is None
        # (efficiency model, op directory or None, mode) → its forest, None with too few points
        self._model_directory_mode_to_forest: dict[tuple, EfficiencyForest | None] = {}
        self._forest_lock = threading.Lock()
        self._default_pricer: OpCallPricer | None = None
        # (op directory, key, mode) of each call an efficiency model priced
        self.unmeasured_points: set[tuple[str, str, str]] = set()
        # (op directory, mode, key, tokens, requests, flops, bytes moved) → its price: a key holds
        # no layer name, so a model's identical layers read one price. The pricing threads share it
        # without a lock: each read and write is atomic, and a race prices one call twice alike.
        self._call_to_price: dict[tuple, tuple[float, int, str]] = {}
        mode_to_floor_ms = calculate_mode_to_floor_ms(table)
        if not mode_to_floor_ms:
            mode_to_floor_ms = calculate_mode_to_floor_ms(self._default_calibration_pricer().table)
        mode_to_floor_ms = fill_mode_to_floor_ms(mode_to_floor_ms)
        self.peaks = GpuPeaks.from_accelerator(accelerator, mode_to_floor_ms)
        self.learning_peaks = (
            self.peaks
            if default_accelerator is None
            else GpuPeaks.from_accelerator(default_accelerator, mode_to_floor_ms)
        )
        self.multiprocessor_count = accelerator["multiprocessor_count"]
        self.learning_multiprocessor_count = (default_accelerator or accelerator)[
            "multiprocessor_count"
        ]

    def get_efficiency_model(self, directory: str):
        """The efficiency model of the op directory `directory` (`Op.efficiency_model`)."""
        from .op_registry import (  # pylint: disable=import-outside-toplevel
            get_op_class_in_directory,
        )

        return get_op_class_in_directory(directory).efficiency_model

    def price(
        self,
        directory: str,
        key: str,
        tokens: int,
        request_count: int,
        flops: float,
        moved_bytes: float,
        mode: str,
    ) -> tuple[float, int, str]:
        """(ms, GPU kernels, label) of one call of the op directory `directory`, `key` at a step of
        `tokens` and `request_count`, in `mode`."""
        return self.price_calls(
            directory, mode, [(key, tokens, request_count, flops, moved_bytes)]
        )[0]

    def price_calls(
        self, directory: str, mode: str, calls: list[tuple[str, int, int, float, float]]
    ) -> list[tuple[float, int, str]]:
        """`price` of each call of `calls`, each (key, tokens, requests, flops, moved_bytes), of the
        op directory `directory` in `mode`: the calls a forest prices read it in one prediction."""
        prices: list[tuple[float, int, str] | None] = [None] * len(calls)
        unpriced = []
        for index, call in enumerate(calls):
            held = (directory, mode, *call)
            prices[index] = self._call_to_price.get(held)
            if prices[index] is not None:
                continue
            key, tokens, request_count, _, _ = call
            if self.is_calibrated:
                found = self.table.find_price(directory, key, tokens, request_count, mode)
                if found is not None:
                    prices[index] = self._call_to_price[held] = found
                    continue
            self.unmeasured_points.add((directory, key, mode))
            unpriced.append(index)
        estimates = self._estimate_calls(directory, mode, [calls[index] for index in unpriced])
        for index, estimate in zip(unpriced, estimates, strict=True):
            prices[index] = self._call_to_price[(directory, mode, *calls[index])] = estimate
        return prices

    def find_scratch_bytes(self, directory: str, key: str, tokens: int, request_count: int) -> int:
        """The bytes one call allocates inside itself beyond its outputs
        (`ProfilingTable.find_scratch_bytes`); a call no run measured counts 0 and is an unmeasured
        point."""
        found = None
        if self.is_calibrated:
            found = self.table.find_scratch_bytes(directory, key, tokens, request_count)
        if found is None:
            self.unmeasured_points.add((directory, key, "scratch_bytes"))
            return 0
        return found

    def price_excess(
        self,
        directory: str,
        mode: str,
        call: tuple[str, int, int, float, float],
        base_call: tuple[str, int, int, float, float],
    ) -> tuple[float, str]:
        """(ms, label) by which `call` outlasts `base_call`, each (key, tokens, requests, flops,
        moved_bytes) of the op directory `directory` in `mode`, two calls of the same GPU kernels
        that differ in their work. Both read from the table: their difference, kept when below 0,
        `measured` when both are profiled points and `interpolated` when either is read on its
        token line. One read from the table: that call keeps its efficiency on the other's work, so
        the excess is its time less its GPU kernels' floor, times the difference of their roofline
        work over its own (`MEASURED_EFFICIENCY`). Neither, or one of no work, which holds no
        efficiency: the difference of their efficiency model's estimates (its label). The last two
        are at least 0, and the calls the table lacks count as unmeasured points (`price_calls`)."""
        (ms, kernel_count, label), (base_ms, base_kernel_count, base_label) = self.price_calls(
            directory, mode, [call, base_call]
        )
        is_in_table, is_base_in_table = (each in _TABLE_LABELS for each in (label, base_label))
        if is_in_table and is_base_in_table:
            return ms - base_ms, MEASURED if label == base_label == MEASURED else INTERPOLATED
        if not is_in_table and not is_base_in_table:
            return max(0.0, ms - base_ms), label
        table_ms, table_kernel_count, table_call = (
            (ms, kernel_count, call) if is_in_table else (base_ms, base_kernel_count, base_call)
        )
        work_ms, base_work_ms, table_work_ms = (
            calculate_roofline(flops, moved_bytes, self.peaks).work_ms
            for _, _, _, flops, moved_bytes in (call, base_call, table_call)
        )
        if table_work_ms == 0:
            # a call of no work holds no efficiency to keep, so it is estimated as the other is
            ((table_ms, _, _),) = self._estimate_calls(directory, mode, [table_call])
            if is_in_table:
                return max(0.0, table_ms - base_ms), base_label
            return max(0.0, ms - table_ms), label
        floor_ms = table_kernel_count * self.peaks.mode_to_floor_ms[mode]
        excess_ms = (table_ms - floor_ms) * (work_ms - base_work_ms) / table_work_ms
        return max(0.0, excess_ms), MEASURED_EFFICIENCY

    def _estimate_calls(
        self, directory: str, mode: str, calls: list[tuple[str, int, int, float, float]]
    ) -> list[tuple[float, int, str]]:
        """Each call of `calls`'s efficiency model estimate, whether or not the table holds it: the
        calls a forest prices read it in one prediction."""
        prices: list[tuple[float, int, str] | None] = [None] * len(calls)
        forest_to_partial_prices: dict[EfficiencyForest, list[tuple[int, _PartialPrice]]] = {}
        for index, call in enumerate(calls):
            partial_price = self._build_partial_price(directory, *call, mode)
            if partial_price.forest is None:
                prices[index] = partial_price.price()
            else:
                forest_to_partial_prices.setdefault(partial_price.forest, []).append(
                    (index, partial_price)
                )
        for forest, partial_prices in forest_to_partial_prices.items():
            efficiencies = forest.predict_efficiencies(
                [partial_price.features for _, partial_price in partial_prices]
            )
            for (index, partial_price), efficiency in zip(
                partial_prices, efficiencies, strict=True
            ):
                prices[index] = partial_price.price(float(efficiency))
        return prices

    def _build_partial_price(
        self,
        directory: str,
        key: str,
        tokens: int,
        request_count: int,
        flops: float,
        moved_bytes: float,
        mode: str,
    ) -> _PartialPrice:
        """The estimate of a call no profiled point prices, before its forest's efficiency."""
        model = self.get_efficiency_model(directory)
        kernel_count = self.table.get_nearest_kernel_count(
            directory, key, tokens, request_count, mode
        )
        call_roofline = calculate_roofline(flops, moved_bytes, self.peaks)
        floor_ms = kernel_count * self.peaks.mode_to_floor_ms[mode]
        forest, features = None, ()
        if call_roofline.work_ms > 0:
            forest = self._get_forest(model, directory, mode)
            if forest is None and model.does_learn_from_own_op:
                model = FallbackEfficiency
                forest = self._get_forest(model, directory, mode)
            if forest is None:
                return self._default_calibration_pricer()._build_partial_price(
                    directory, key, tokens, request_count, flops, moved_bytes, mode
                )
            features = model.calculate_features(
                json.loads(key), call_roofline, self.multiprocessor_count
            )
        label = model.label if self.is_calibrated else f"{model.label}_{UNCALIBRATED_GPU}"
        return _PartialPrice(
            floor_ms,
            kernel_count,
            label,
            call_roofline.work_ms * model.slow_factor,
            forest,
            features,
        )

    def _default_calibration_pricer(self) -> OpCallPricer:
        """This GPU priced on the default calibration's table
        (`machine_profile.list_default_calibration_runs`), as a GPU with no table of its own;
        raises `LookupError` on that table itself, which then lacks what every simulation reads."""
        # pylint: disable-next=import-outside-toplevel
        from ultrasim.machine_profile import (
            list_default_calibration_runs,
            read_default_calibration_accelerator,
        )

        if not self.is_calibrated:
            raise LookupError(
                "the default calibration's table holds no one-kernel call or too few points"
            )
        with self._forest_lock:
            if self._default_pricer is None:
                self._default_pricer = OpCallPricer(
                    ProfilingTable.from_run_directories(list_default_calibration_runs()),
                    self.accelerator,
                    read_default_calibration_accelerator(),
                )
            return self._default_pricer

    def _get_forest(self, model, directory: str, mode: str) -> EfficiencyForest | None:
        """`model`'s forest for a call of `directory` in `mode`; None with too few points."""
        held = (model, directory if model.does_learn_from_own_op else None, mode)
        with self._forest_lock:
            if held not in self._model_directory_mode_to_forest:
                self._model_directory_mode_to_forest[held] = self._learn(*held)
            return self._model_directory_mode_to_forest[held]

    def _learn(self, model, own_directory: str | None, mode: str) -> EfficiencyForest | None:
        """`model`'s forest in `mode`, learned from the points of `own_directory` (None: every
        op's) an efficiency model learns from (`select_learned_points`), at the peaks the table was
        profiled at."""
        features, efficiencies = [], []
        for _, call, call_roofline, efficiency in select_learned_points(
            self.table, self.learning_peaks, mode, own_directory
        ):
            key = json.loads(get_key_at_step(call.key_template, call.tokens, call.request_count))
            features.append(
                model.calculate_features(key, call_roofline, self.learning_multiprocessor_count)
            )
            efficiencies.append(efficiency)
        if len(features) < MIN_LEARNED_POINT_COUNT:
            return None
        return EfficiencyForest.learn(np.array(features, dtype=float), np.array(efficiencies))
