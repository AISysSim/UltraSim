# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A framework's host time as host categories and CUDA-platform terms × the step's counts, from the
category table of a CPU class and the CUDA terms of a GPU model (`HostProfile`)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ultrasim.frontend.host_spans import benchmarks


@dataclass(frozen=True)
class Term:
    """One named mechanism's share of a phase: `count` derived from the framework's code and the
    launch, `unit_s` measured on the mechanism. `engine`: a category term's framework (`mechanism`
    "<category> <unit>"), a CUDA term's term (`mechanism` its variant), an `other` term's framework
    (`mechanism` its phase), operators (a profiling table's row) or ultrasim (a simulated term:
    `unit_s` is the kernel's simulated time for one launch, never a profile row); `resource`: where
    the term's time is spent, so a phase's terms name the rows it reads; `awaited_interaction`:
    the interaction its time waits on, empty for the node's own work."""

    engine: str
    mechanism: str
    count: float
    unit_s: float
    resource: str = ""
    awaited_interaction: str = ""

    @property
    def seconds(self) -> float:
        return self.count * self.unit_s


@dataclass(frozen=True)
class ReadStart:
    """What a decode instance's step pays on its host to start its KV reads: `call` once a step
    that starts any, `tensor` once a KV tensor each read posts, `tensors_per_read` of them. A count
    of 0 keeps its row's unit, so a session's every step carries both terms."""

    call: Term
    tensor: Term
    tensors_per_read: int

    def terms(self, reads: int) -> dict[str, Term]:
        return {
            "kv_read_start_call": replace(self.call, count=min(reads, 1)),
            "kv_read_start": replace(self.tensor, count=reads * self.tensors_per_read),
        }

    def ns(self, reads: int) -> int:
        return sum(round(term.seconds * 1e9) for term in self.terms(reads).values())


@dataclass(frozen=True)
class OutputRead:
    """What a step pays on its engine core's host to read its workers' responses: `call` once a
    response, `request` once a request a response carries; `ranks` answer each RPC."""

    call: Term
    request: Term
    ranks: int

    def terms(self, requests: int, rpcs: int) -> dict[str, Term]:
        return {
            "worker_output_read_call": replace(self.call, count=rpcs * self.ranks),
            "worker_output_read": replace(self.request, count=requests * self.ranks),
        }


@dataclass(frozen=True)
class Phase:
    """One link of a firing's chain, serial with the next, on one Resource (`resource`, a graph
    Resource's name)."""

    name: str
    resource: str
    terms: tuple[Term, ...]

    @property
    def seconds(self) -> float:
        return sum(term.seconds for term in self.terms)


CATEGORIES = {
    "schedule": ("step", "request"),
    "prepare_inputs": ("step", "micro-batch", "request", "sample", "token", "byte"),
    "launch": ("tensor", "byte", "<kind> call"),
    "sample": ("step", "request"),
    "process_outputs": ("step", "micro-batch", "request", "sample"),
    "hand_off": ("step", "request", "prompt", "sample", "tensor", "token"),
    "weight_sync": ("step", "tensor", "bucket", "byte"),
    "memory_transition": ("transition", "byte", "copy"),
    "optimizer_host": ("step", "tensor", "byte", "call", "element"),
    "comm_init": ("rank", "weight sync"),
    "other": ("step", "sample", "call", "process"),
}


def is_unit(category: str, unit: str) -> bool:
    for each in CATEGORIES[category]:
        pattern = each.replace("<kind>", r"[\w.]+")
        if re.fullmatch(pattern, unit) or re.fullmatch(r"\w+ " + pattern, unit):
            return True
    return False


def kind_unit(mechanism: str, unit: str) -> str:
    """The unit `<kind> <unit>` of one leaf mechanism, its kind the mechanism's name: a category key
    a leaf mechanism, so a pool merges only one mechanism's readings."""
    return f"{mechanism} {unit}"


def launch_kind(unit: str) -> str | None:
    """The kind of a unit `<kind> call` (an op class or an op directory, `aten.mm`); None for any
    other unit."""
    match = re.fullmatch(r"([\w.]+) call", unit)
    return match.group(1) if match else None


CUDA_TERMS = {
    "launch_floor": (benchmarks.launch_floor, ("kernel",)),
    "graph_launch": (benchmarks.graph_launch, ("graph",)),
    "sync": (benchmarks.sync, ("event", "stream", "device", "item", "blocking_copy")),
    "copy": (benchmarks.copy, benchmarks.copy_variants),
    "concurrent_copy": (
        benchmarks.concurrent_copy,
        tuple(
            f"{variant}_{count}_gpus"
            for count in benchmarks.concurrent_gpus
            for variant in benchmarks.copy_variants
        ),
    ),
    "offloaded_step": (
        benchmarks.offloaded_step,
        tuple(
            f"{part}_{count}_ranks"
            for count in benchmarks.offloaded_ranks
            for part in ("cpu_adam_step", "h2d_pageable_under_adam")
        )
        + tuple(
            f"{part}_{count}_ranks_local"
            for count in benchmarks.offloaded_local_ranks
            for part in ("cpu_adam_step", "h2d_pageable_under_adam")
        ),
    ),
    "memory_release": (benchmarks.expandable_segments, ("call", "handle")),
    "memory_map": (benchmarks.expandable_segments, ("handle",)),
    "ipc_collect": (benchmarks.ipc_collect, ("call",)),
    "ipc_export": (benchmarks.ipc_export, ("handle",)),
    "nccl_enqueue": (
        benchmarks.nccl,
        ("all_reduce", "all_gather", "reduce_scatter", "broadcast", "all_to_all"),
    ),
    "nccl_comm_init": (benchmarks.nccl, ("rank",)),
}

# The rows a run of the machine measured, not a microbenchmark of `calibrate --type gpu`: term to
# its variants. `numa_capacity rank_pages` is the bytes of rank pages one NUMA node held before
# the next ranks' pages spilled to the other node.
RECORDED_TERMS = {"numa_capacity": ("rank_pages",)}


class HostProfile:
    """One machine's host costs. The category table (a calibration's `host_costs.csv`): one row a
    key (category, framework, unit), the category one of `CATEGORIES` and the unit one of its units,
    `value` ns a count. The CUDA terms of its GPU model (`cuda_terms.csv` of the GPU model's
    directory of a calibration): one row a key (term, variant), the term one of `CUDA_TERMS`,
    `value` ns a count (a rate: ns a byte), `source` measured or estimated (an NCCL term at world
    size 1), a recorded term (`RECORDED_TERMS`) its run's name. `queued`: an interaction's unit in
    seconds, overriding every term marked with its name (0 excludes it); `others`: each phase priced
    `other` (`other`), its framework and unit. A key a table lacks is estimated (`row_ns`,
    `cuda_ns`) and recorded in `unmeasured`; a table no calibration holds lacks every key."""

    columns = ["category", "framework", "unit", "value"]
    cuda_columns = ["term", "variant", "unit", "value", "source"]

    def __init__(
        self,
        categories: Path | None,
        cuda_terms: Path | None = None,
        default_host_profile: HostProfile | None = None,
    ) -> None:
        """Reads the two tables, one of None holding no row, refusing in each a header other than
        its columns, a key twice and a value below 0; in `categories` a phase column, a category
        not in `CATEGORIES` and a unit not its category's; in `cuda_terms` a term not in
        `CUDA_TERMS`. `default_host_profile`: the default calibration's profile a key these tables
        lack is read from first; `profile` and `cuda_path` name its table for one of None."""
        self.profile = categories
        self.cuda_path = cuda_terms
        if default_host_profile is not None:
            self.profile = categories or default_host_profile.profile
            self.cuda_path = cuda_terms or default_host_profile.cuda_path
        self.default_host_profile = default_host_profile
        self.unmeasured: set[str] = set()
        self.values: dict[tuple[str, str, str], float] = {}
        if categories is not None:
            self.values = _rows(categories, self.columns, 3)
        for category, framework, unit in self.values:
            if category not in CATEGORIES:
                raise ValueError(
                    f"{categories}: {category} is no host category ({sorted(CATEGORIES)})"
                )
            if not is_unit(category, unit):
                raise ValueError(
                    f"{categories}: {unit} is no unit of {category} ({CATEGORIES[category]})"
                )
        self.cuda_values: dict[tuple[str, str], float] = {}
        if cuda_terms is not None:
            self.cuda_values = _rows(cuda_terms, self.cuda_columns, 2)
        for term, _ in self.cuda_values:
            if term not in CUDA_TERMS and term not in RECORDED_TERMS:
                raise ValueError(
                    f"{cuda_terms}: {term} has no entry in CUDA_TERMS ({sorted(CUDA_TERMS)}) or "
                    f"RECORDED_TERMS ({sorted(RECORDED_TERMS)})"
                )
        self.queued: dict[str, float] = {}
        self.others: dict[tuple[str, str], str] = {}

    @classmethod
    def load(cls, categories: Sequence[Path], cuda_terms: Sequence[Path]) -> HostProfile:
        """The host profile of a machine's `categories` and a GPU model's `cuda_terms` tables, those
        of each calibration in the order listed: a key reads the first table that holds it, else
        the default calibration's (`get_default_calibration_directory`)."""
        from ultrasim.machine_profile import (
            get_default_calibration_directory,
            get_default_cuda_terms_path,
        )

        default_host_profile = cls(
            get_default_calibration_directory() / "host_costs.csv", get_default_cuda_terms_path()
        )
        host_profile = cls(None, None, default_host_profile)
        # an earlier table is written over a later one
        for path in reversed(categories):
            host_profile.values.update(cls(path).values)
        for path in reversed(cuda_terms):
            host_profile.cuda_values.update(cls(None, path).cuda_values)
        return host_profile

    def row_ns(self, key: tuple[str, str, str]) -> float:
        """The category row `key`'s ns a count. A key the table lacks reads the default
        calibration's row, else the highest row of its category in the same count unit (`token`,
        `request`), else of its category, else of the table: an unmeasured unit errs slow, and a row
        never reads one of another count unit while its own unit has a row."""
        if key not in self.values:
            self.unmeasured.add("host " + " ".join(key))
        if key in self.values:
            return self.values[key]
        if self.default_host_profile is not None and key in self.default_host_profile.values:
            return self.default_host_profile.values[key]
        tables = [
            self.values,
            *([self.default_host_profile.values] if self.default_host_profile is not None else []),
        ]
        category, _, unit = key
        for alike in (
            lambda row: row[0] == category and row[2].split()[-1] == unit.split()[-1],
            lambda row: row[0] == category,
            lambda row: True,
        ):
            found = [value for table in tables for row, value in table.items() if alike(row)]
            if found:
                return max(found)
        raise ValueError(f"{self.profile}: an empty host table")

    def category(
        self,
        category: str,
        framework: str,
        unit: str,
        count: float,
        resource: str = "",
        awaited_interaction: str = "",
    ) -> Term:
        """`count` × the row (category, framework, unit), a term on `resource` (`row_ns`)."""
        unit_s = self._row(category, framework, unit)
        return self._term(
            framework, f"{category} {unit}", count, unit_s, resource, awaited_interaction
        )

    def cuda(self, term: str, variant: str, count: float, resource: str = "") -> Term:
        """`count` × the CUDA term (term, variant), a term on `resource` (`cuda_ns`)."""
        return self._term(term, variant, count, self.cuda_ns(term, variant) / 1e9, resource, "")

    def cuda_ns(self, term: str, variant: str) -> float:
        """The CUDA term's ns a count. A key the machine lacks reads the default calibration's row,
        else the highest row of its term, else of the table's timed rows (not `RECORDED_TERMS`): an
        unmeasured term errs slow."""
        key = (term, variant)
        if key not in self.cuda_values:
            self.unmeasured.add(f"cuda {term} {variant}")
        if key in self.cuda_values:
            return self.cuda_values[key]
        default_host_profile = (
            self.default_host_profile.cuda_values if self.default_host_profile is not None else {}
        )
        if key in default_host_profile:
            return default_host_profile[key]
        tables = [self.cuda_values, default_host_profile]
        for alike in (lambda row: row[0] == term, lambda row: row[0] not in RECORDED_TERMS):
            found = [value for table in tables for row, value in table.items() if alike(row)]
            if found:
                return max(found)
        raise ValueError(f"{self.cuda_path}: an empty CUDA term table")

    def numa_rank_pages_bytes(self) -> float | None:
        """The bytes of rank pages one NUMA node holds (`RECORDED_TERMS`): the machine's row, else
        the default calibration's, else None, which no state fits (the node's capacity is unknown).
        A row the machine lacks is recorded in `unmeasured`."""
        key = ("numa_capacity", "rank_pages")
        if key not in self.cuda_values:
            self.unmeasured.add("cuda numa_capacity rank_pages")
        if key in self.cuda_values:
            return self.cuda_values[key]
        if self.default_host_profile is not None:
            return self.default_host_profile.cuda_values.get(key)
        return None

    def other(
        self,
        framework: str,
        phase: str,
        unit: str,
        count: float,
        resource: str = "",
        awaited_interaction: str = "",
    ) -> Term:
        """A phase outside the categories: `count` × the row (other, framework, unit), `estimated`,
        listed in `others` (a simulation's `metrics.json["host_categories"]["other"]`)."""
        self.others[(framework, phase)] = unit
        return self._term(
            framework,
            phase,
            count,
            self._row("other", framework, unit),
            resource,
            awaited_interaction,
        )

    def _row(self, category: str, framework: str, unit: str) -> float:
        return self.row_ns((category, framework, unit)) / 1e9

    def _term(
        self,
        engine: str,
        mechanism: str,
        count: float,
        unit_s: float,
        resource: str,
        awaited_interaction: str,
    ) -> Term:
        if awaited_interaction in self.queued:
            unit_s = self.queued[awaited_interaction]
        return Term(engine, mechanism, count, unit_s, resource, awaited_interaction)


def _rows(path: Path, columns: list[str], keys: int) -> dict[tuple, float]:
    """{key: value} of a CSV whose first `keys` columns are its key: `{path}: a phase column ...`
    for a category table keyed by phase; `{path}: columns {header}, not {columns}`; `{path}: key
    {key} appears twice`; `{path}: {key} is {value}, below 0`."""
    import csv

    values = {}
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "category" in columns and "phase" in (reader.fieldnames or ()):
            raise ValueError(
                f"{path}: a phase column; the category table is keyed by (category, framework, "
                f"unit)"
            )
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: columns {reader.fieldnames}, not {columns}")
        for row in reader:
            key = tuple(row[column] for column in columns[:keys])
            if key in values:
                raise ValueError(f"{path}: key {key} appears twice")
            values[key] = float(row["value"])
            if values[key] < 0:
                raise ValueError(f"{path}: {key} is {values[key]}, below 0")
    return values


def cpu_class(config) -> str | None:
    """The machine section's `host.cpu_class`."""
    machine = (
        json.loads(config.physical_topology.text) if config.physical_topology is not None else {}
    )
    return machine.get("host", {}).get("cpu_class")
