# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The two terms and the closure of one hooked real execution's span directory; pure, no framework
import."""

from __future__ import annotations

import bisect
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .targets import targets

max_gap_share = 0.02
max_prediction_error = 0.10
fixed_and_per_unit_leaves = frozenset(
    (each.engine, each.mechanism)
    for target in targets
    for each in (target, *target.calls)
    if each.fixed_and_per_unit
)


class UnexitedSpanError(ValueError):
    """A span entered and never exited (an entry line with no exit line, or a parent id no exit line
    holds): its process died inside it."""


@dataclass(frozen=True)
class Span:
    """One JSON line of `spans.<pid>.jsonl`: `id` unique in its process, `parent` the enclosing
    span's id in the same thread or task (None at the top), `kind` leaf | outer | wait, `count` what
    the target's count reader read (None: the reader raised), `stream_idle` and `stream_idle_exit`
    the current stream's `query()` at entry and at exit (None before CUDA is initialised),
    `count_ns` the count readers' ns and `passthrough_queries` the stream queries that wrote no
    span, both since the process's previous span line; `cpu0_ns` and `cpu1_ns` the process's CPU
    time at entry and at exit (None on a scoped tensor leaf); `loop` a leaf over a generator's loop,
    whose consumer's spans inside it are not its children."""

    role: str
    pid: int
    id: int
    parent: int | None
    target: str
    engine: str
    mechanism: str | None
    kind: str
    t0_ns: int
    t1_ns: int
    count: int | None
    stream_idle: bool | None
    stream_idle_exit: bool | None
    count_ns: int = 0
    passthrough_queries: int = 0
    cpu0_ns: int | None = None
    cpu1_ns: int | None = None
    loop: bool = False

    @property
    def ns(self) -> int:
        return self.t1_ns - self.t0_ns


@dataclass(frozen=True)
class Gap:
    """An outer key's worst instance: `share` = (span − covered) / span, covered = the union of its
    direct children's intervals (a wait span: and of the other roles' top spans inside it); `kind`
    outer | wait, `waited` the worst instance entered with the stream busy and left it idle,
    `total_gap_s` the gap over every instance, `items` the instrumented items inside them, each a
    span edge the instrument writes there: their direct children and the instances themselves."""

    share: float
    gap_s: float
    span_s: float
    instances: int
    kind: str = "outer"
    waited: bool = False
    total_gap_s: float = 0.0
    items: int = 0


@dataclass(frozen=True)
class Terms:
    """A leaf's terms, from each process's calls after its first and after its measured mark
    (`measured_marks`, a driver's warm-up step) less those that may have waited on
    the device in their own time (`Calibration.busy`), each call's own time (its span less the spans
    inside it): ns = per_call_ns + per_unit_ns × count. One count: `per_call_ns` is the median span
    and `per_unit_ns` None; a per-item loop at two or more counts: `per_unit_ns` the difference
    between its smallest and largest counts' median loops over their difference in count,
    `per_call_ns` the smallest count's median loop less that many units; a leaf whose target
    declares a fixed and a per-unit part (`targets.Target.fixed_and_per_unit`) at two or more
    counts: the least-squares line through its calls, its `per_call_ns` None where the calls
    resolve no fixed part (`_least_squares`), the slowest process's when several made them
    (`_slowest_line`); a loop at one count, or another leaf at two or
    more counts: `per_unit_ns` the median of span ÷ count over its calls, and `per_call_ns` the
    median of its own calls of count 0 when it has any, else None; `counts` = distinct counts."""

    per_call_ns: float | None
    per_unit_ns: float | None
    count_low: int
    count_high: int
    counts: int

    def predict_ns(self, count: int) -> float:
        return (self.per_call_ns or 0.0) + (self.per_unit_ns or 0.0) * count


@dataclass(frozen=True)
class First:
    """A leaf's first call in each process less the median unit × its count (a first-firing term),
    in seconds."""

    mean_s: float
    max_s: float
    processes: int


@dataclass(frozen=True)
class Calibration:
    """`terms`: (engine, mechanism, role) -> its terms; `gaps`: (role, outer target) -> its worst
    instance; `spreads`: (engine, mechanism, role) -> (max − min) / mean of a leaf's ns ÷ count
    across calls, for reference; `first`: a leaf -> its first-firing term; `busy`: the leaf spans
    that may have waited on the device in their own time (a stretch of it between the spans inside
    it that began with the stream busy and ended with it idle); `overhead`: role -> the worst
    process's spans × one empty span's ns + its stream queries × one query's ns + its count readers'
    ns, in seconds; `spans`: every span read; `waits`: a leaf whose every call after its first may
    have waited on the device, a device wait rather than host work -> its terms over all those
    calls."""

    terms: dict[tuple[str, str, str], Terms]
    gaps: dict[tuple[str, str], Gap]
    spreads: dict[tuple[str, str, str], float]
    first: dict[tuple[str, str, str], First]
    busy: tuple[Span, ...]
    overhead: dict[str, float]
    spans: tuple[Span, ...] = ()
    waits: dict[tuple[str, str, str], Terms] = field(default_factory=dict)


def union_ns(intervals: list[tuple[int, int]]) -> int:
    covered = 0
    end = None
    for t0, t1 in sorted(intervals):
        if end is None or t0 > end:
            covered += t1 - t0
            end = t1
        elif t1 > end:
            covered += t1 - end
            end = t1
    return covered


def _load(directory: Path) -> tuple[list[Span], dict[int, dict]]:
    spans = []
    costs = defaultdict(dict)
    entries = {}
    for path in sorted(Path(directory).glob("spans.*.jsonl")):
        for text in path.read_text().splitlines():
            if not text.strip():
                continue
            line = json.loads(text)
            if line.get("kind") == "overhead":
                costs[line["pid"]].update(line)
                continue
            if line.get("kind") == "entry":
                entries[(line["pid"], line["id"])] = line
                continue
            spans.append(Span(**line))
    exited = {(span.pid, span.id) for span in spans}
    open_entries = [line for key, line in entries.items() if key not in exited]
    if open_entries:
        first = open_entries[0]
        raise UnexitedSpanError(
            f"{first['target']} pid {first['pid']} id {first['id']} never exited "
            f"({len(open_entries)} open entries)"
        )
    orphans = [
        span for span in spans if span.parent is not None and (span.pid, span.parent) not in exited
    ]
    if orphans:
        first = orphans[0]
        raise UnexitedSpanError(
            f"parent id {first.parent} of {first.target} pid {first.pid} never exited "
            f"({len(orphans)} spans under an open parent)"
        )
    return spans, costs


def _covered_ns(
    span: Span, children: list[Span], by_start: dict[int, tuple[list[int], list[Span]]], index: dict
) -> int:
    """`by_start`: each process's spans sorted by entry, beside their entry times."""
    intervals = [(child.t0_ns, child.t1_ns) for child in children]
    if span.kind != "wait":
        return union_ns(intervals)
    for pid, (starts, others) in by_start.items():
        first = bisect.bisect_left(starts, span.t0_ns)
        last = bisect.bisect_right(starts, span.t1_ns)
        for other in others[first:last]:
            if other.role == span.role or other.t1_ns > span.t1_ns:
                continue
            parent = index.get((pid, other.parent))
            parent_inside = (
                parent is not None and parent.t0_ns >= span.t0_ns and parent.t1_ns <= span.t1_ns
            )
            if not parent_inside:
                intervals.append((other.t0_ns, other.t1_ns))
    return union_ns(intervals)


def _inner(
    span: Span, children: list[Span], by_start: dict[int, tuple[list[int], list[Span]]]
) -> list[Span]:
    """The spans inside a leaf that are not its own time: its direct children, and for a loop leaf
    every span of its process inside its interval (its consumer's, which are not its children)."""
    if not span.loop:
        return children
    starts, ordered = by_start[span.pid]
    first = bisect.bisect_left(starts, span.t0_ns)
    last = bisect.bisect_right(starts, span.t1_ns)
    return [
        other for other in ordered[first:last] if other is not span and other.t1_ns <= span.t1_ns
    ]


def own_time_ns(span: Span, inner: list[Span]) -> int:
    return span.ns - union_ns([(other.t0_ns, other.t1_ns) for other in inner])


def _waited(span: Span, inner: list[Span]) -> bool:
    """A stretch of the leaf's own time, between the spans inside it, began with the stream busy and
    ended idle."""
    entry_idle = span.stream_idle
    end = None
    for other in sorted(inner, key=lambda other: other.t0_ns):
        if end is not None and other.t0_ns < end:
            end = max(end, other.t1_ns)
            continue
        if entry_idle is False and other.stream_idle is True:
            return True
        entry_idle = other.stream_idle_exit
        end = other.t1_ns
    return entry_idle is False and span.stream_idle_exit is True


def _least_squares(calls: list[tuple[Span, int]]) -> tuple[float | None, float]:
    """(fixed ns, ns a unit) of the least-squares line own ns = fixed + per unit × count through
    `calls`. Where that line's fixed part is below 0, the calls do not resolve one (the per-unit
    part hides it): the fixed part is None and the per-unit part the line's through the origin."""
    mean_count = statistics.fmean(span.count for span, _ in calls)
    mean_ns = statistics.fmean(own_ns for _, own_ns in calls)
    covariance = sum((span.count - mean_count) * (own_ns - mean_ns) for span, own_ns in calls)
    variance = sum((span.count - mean_count) ** 2 for span, _ in calls)
    per_unit_ns = covariance / variance
    fixed_ns = mean_ns - per_unit_ns * mean_count
    if fixed_ns >= 0:
        return fixed_ns, per_unit_ns
    products = sum(span.count * own_ns for span, own_ns in calls)
    return None, products / sum(span.count**2 for span, _ in calls)


def _slowest_line(calls: list[tuple[Span, int]]) -> tuple[float | None, float]:
    """The least-squares line through `calls`, or, when several processes made them, the line of
    the process (at two or more counts) that predicts most at the calls' mean count: a
    tensor-parallel step waits for its slowest rank."""
    by_pid = defaultdict(list)
    for span, own_ns in calls:
        by_pid[span.pid].append((span, own_ns))
    lines = [
        _least_squares(each)
        for each in by_pid.values()
        if len({span.count for span, _ in each}) > 1
    ]
    if len(by_pid) == 1 or not lines:
        return _least_squares(calls)
    mean_count = statistics.fmean(span.count for span, _ in calls)
    return max(lines, key=lambda line: (line[0] or 0.0) + line[1] * mean_count)


def _terms(calls: list[tuple[Span, int]], empty_calls: list[int]) -> Terms:
    """A leaf's terms from its calls with their own ns and the own ns of its calls of count 0
    (`Terms`)."""
    by_count = defaultdict(list)
    for span, own_ns in calls:
        by_count[span.count].append(own_ns)
    counts = sorted(by_count)
    count_low, count_high = counts[0], counts[-1]
    if len(counts) == 1 and not calls[0][0].loop:
        return Terms(statistics.median(by_count[count_low]), None, count_low, count_high, 1)
    if len(counts) > 1 and calls[0][0].loop:
        loop_low_ns = statistics.median(by_count[count_low])
        loop_high_ns = statistics.median(by_count[count_high])
        per_unit_ns = (loop_high_ns - loop_low_ns) / (count_high - count_low)
        fixed_ns = loop_low_ns - per_unit_ns * count_low
        return Terms(fixed_ns, per_unit_ns, count_low, count_high, len(counts))
    first = calls[0][0]
    if len(counts) > 1 and (first.engine, first.mechanism) in fixed_and_per_unit_leaves:
        fixed_ns, per_unit_ns = _slowest_line(calls)
        return Terms(fixed_ns, per_unit_ns, count_low, count_high, len(counts))
    per_call_ns = statistics.median(empty_calls) if empty_calls else None
    per_item = [own_ns / span.count for span, own_ns in calls]
    return Terms(per_call_ns, statistics.median(per_item), count_low, count_high, len(counts))


def _index(
    spans: list[Span],
) -> tuple[dict, dict, dict[int, tuple[list[int], list[Span]]]]:
    """Each span's children by (pid, parent id), each process's spans, and each process's spans by
    start: (starts, spans)."""
    children = defaultdict(list)
    pid_to_spans = defaultdict(list)
    for span in spans:
        pid_to_spans[span.pid].append(span)
        if span.parent is not None:
            children[(span.pid, span.parent)].append(span)
    by_start = {}
    for pid, pid_spans in pid_to_spans.items():
        ordered = sorted(pid_spans, key=lambda span: span.t0_ns)
        by_start[pid] = ([span.t0_ns for span in ordered], ordered)
    return children, pid_to_spans, by_start


def measured_marks(directory: Path) -> dict[int, int]:
    """{pid: perf_counter ns} of each `measured.<pid>.json` under `directory`: where a driver's
    warm-up ended in that process (`drivers.mark_measured`)."""
    marks = {}
    for path in sorted(Path(directory).glob("measured.*.json")):
        line = json.loads(path.read_text())
        marks[line["pid"]] = line["t_ns"]
    return marks


def _leaf_calls(
    spans: list[Span], children: dict, by_start: dict, renamed: dict, marks: dict | None = None
) -> tuple:
    """The leaves in start order: (per-item ns by key, each (key, pid)'s first counted call, the
    later calls with their own ns by key, the unwaited empty calls' own ns by key after each
    process's first, own ns by (pid, id), the leaves that may have waited on the device). A call
    that starts before its process's measured mark (`marks`, `measured_marks`) is a warm-up call,
    never a later one."""
    marks = marks or {}
    per_count = defaultdict(list)
    first_calls = {}
    later = defaultdict(list)
    empty = defaultdict(list)
    first_empty = set()
    own = {}
    busy = []
    for span in sorted(spans, key=lambda span: span.t0_ns):
        if span.kind != "leaf":
            continue
        inner = _inner(span, children[(span.pid, span.id)], by_start)
        key = (span.engine, renamed.get((span.pid, span.id), span.mechanism), span.role)
        waited = _waited(span, inner)
        if waited:
            busy.append(span)
        if span.count is None:
            continue
        warm = span.t0_ns < marks.get(span.pid, span.t0_ns)
        if span.count == 0:
            if not waited and (key, span.pid) in first_empty and not warm:
                empty[key].append(own_time_ns(span, inner))
            first_empty.add((key, span.pid))
            continue
        own_ns = own_time_ns(span, inner)
        own[(span.pid, span.id)] = own_ns
        per_count[key].append(own_ns / span.count)
        if (key, span.pid) not in first_calls:
            first_calls[(key, span.pid)] = span
        elif not warm:
            later[key].append((span, own_ns))
    return per_count, first_calls, later, empty, own, busy


def _terms_by_key(later: dict, empty: dict, busy: list[Span]) -> tuple[dict, dict]:
    """The terms of each key from its unwaited later calls, and of each key whose later calls all
    waited from those calls."""
    waited_ids = {(span.pid, span.id) for span in busy}
    terms = {}
    waits = {}
    for key, calls in later.items():
        unwaited = [
            (span, own_ns) for span, own_ns in calls if (span.pid, span.id) not in waited_ids
        ]
        if not unwaited:
            waits[key] = _terms(calls, [])
            continue
        terms[key] = _terms(unwaited, empty[key])
    return terms, waits


def _first_excess(first_calls: dict, own: dict, terms: dict) -> dict:
    """Each key's first-call excess over its terms' prediction, over the processes."""
    excess_s = defaultdict(list)
    for (key, _pid), span in first_calls.items():
        if key in terms:
            excess_s[key].append(
                (own[(span.pid, span.id)] - terms[key].predict_ns(span.count)) / 1e9
            )
    return {
        key: First(sum(values) / len(values), max(values), len(values))
        for key, values in excess_s.items()
    }


def _spreads(per_count: dict) -> dict:
    """Each key's per-item ns range over its mean."""
    spreads = {}
    for key, values in per_count.items():
        mean = sum(values) / len(values)
        spreads[key] = (max(values) - min(values)) / mean if mean else 0.0
    return spreads


def _gaps(spans: list[Span], children: dict, by_start: dict, index: dict) -> dict:
    """Each (role, target)'s worst uncovered share over its non-leaf spans, with its totals."""
    gaps = {}
    for span in spans:
        if span.kind == "leaf":
            continue
        covered = _covered_ns(span, children[(span.pid, span.id)], by_start, index)
        share = (span.ns - covered) / span.ns if span.ns else 0.0
        key = (span.role, span.target)
        worst = gaps.get(key)
        instances = worst.instances + 1 if worst else 1
        total_gap_s = (worst.total_gap_s if worst else 0.0) + (span.ns - covered) / 1e9
        items = (worst.items if worst else 0) + len(children[(span.pid, span.id)]) + 1
        if worst is None or share > worst.share:
            waited = span.stream_idle is False and span.stream_idle_exit is True
            worst = Gap(
                share, (span.ns - covered) / 1e9, span.ns / 1e9, instances, span.kind, waited
            )
        gaps[key] = Gap(
            worst.share,
            worst.gap_s,
            worst.span_s,
            instances,
            worst.kind,
            worst.waited,
            total_gap_s,
            items,
        )
    return gaps


def _overhead(pid_to_spans: dict, costs: dict) -> dict:
    """Each role's largest per-process bound of the hooks' own seconds."""
    overhead = {}
    for pid, pid_spans in pid_to_spans.items():
        cost = costs.get(pid, {})
        queried = sum(
            (span.stream_idle is not None)
            + (span.stream_idle_exit is not None)
            + span.passthrough_queries
            for span in pid_spans
        )
        count_ns = sum(span.count_ns for span in pid_spans)
        bound_ns = (
            len(pid_spans) * cost.get("empty_span_ns", 0)
            + queried * cost.get("query_ns", 0)
            + count_ns
        )
        role = pid_spans[0].role
        overhead[role] = max(overhead.get(role, 0.0), bound_ns / 1e9)
    return overhead


def read(
    directory: Path, mechanisms: Callable[[list[Span], dict], dict] | None = None
) -> Calibration:
    """Read every `spans.<pid>.jsonl` and the overhead lines under `directory`, each process's calls
    before its measured mark (`measured_marks`) left out of its terms; an open (unclosed) span is
    refused. `mechanisms(spans, index)`: {(pid, id): mechanism} renames a leaf's key from
    its context (a caller's rule, as a message's type); None renames none."""
    spans, costs = _load(directory)
    index = {(span.pid, span.id): span for span in spans}
    children, pid_to_spans, by_start = _index(spans)
    renamed = mechanisms(spans, index) if mechanisms else {}
    per_count, first_calls, later, empty, own, busy = _leaf_calls(
        spans, children, by_start, renamed, measured_marks(directory)
    )
    terms, waits = _terms_by_key(later, empty, busy)
    first = _first_excess(first_calls, own, terms)
    spreads = _spreads(per_count)
    gaps = _gaps(spans, children, by_start, index)
    overhead = _overhead(pid_to_spans, costs)
    return Calibration(terms, gaps, spreads, first, tuple(busy), overhead, tuple(spans), waits)
