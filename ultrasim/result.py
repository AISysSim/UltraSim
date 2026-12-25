# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`Result`: one output directory read back. One simulation: `metrics` is its `metrics.json`. A
sweep or list: `metrics` is empty, `runs` holds each finished simulation by its name (a sweep in a
list is one, holding its own) and `failed` each failed one's `log`; a name is in exactly one.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Result:
    """One output directory read back, by `ultrasim.simulate` or `from_path`. `directory` is the
    output directory; `metrics`, `runs` and `failed` are as the module describes them."""

    directory: Path
    """The output directory."""
    metrics: dict
    """The simulation's `metrics.json`; empty for a sweep or list."""
    runs: dict[str, Result] = field(default_factory=dict)
    """Each finished simulation of a sweep or list, by its name."""
    failed: dict[str, str] = field(default_factory=dict)
    """Each failed simulation's log, by its name."""

    @classmethod
    def from_path(cls, directory) -> Result:
        """An output directory (it holds `metrics.json`) or a sweep's (it holds `summary.md`, one
        row a simulation). Raises `ValueError` for a directory that holds neither."""
        directory = Path(directory)
        metrics_file = directory / "metrics.json"
        if metrics_file.exists():
            return cls(directory, json.loads(metrics_file.read_text(encoding="utf-8")))
        summary = directory / "summary.md"
        if not summary.exists():
            raise ValueError(f"{directory} holds neither metrics.json nor a sweep's summary.md")
        runs, failed = {}, {}
        for name in summary_names(summary):
            run = directory / name
            if (run / "metrics.json").exists() or (run / "summary.md").exists():
                runs[name] = cls.from_path(run)
                continue
            log = run / "log"
            failed[name] = log.read_text(encoding="utf-8").strip() if log.exists() else "no log"
        return cls(directory, {}, runs, failed)

    def failed_count(self) -> int:
        """The count of failed simulations, those inside a nested sweep included."""
        return len(self.failed) + sum(run.failed_count() for run in self.runs.values())


def summary_names(summary: Path) -> list[str]:
    """The simulation names of a sweep's `summary.md`, its first table's first column; a table
    below it is the launch slots'. A name may hold `/` (a swept file path), so the directory's
    subdirectories do not name the simulations."""
    lines = summary.read_text(encoding="utf-8").splitlines()
    first = next(at for at, line in enumerate(lines) if line.startswith("| "))
    table = list(itertools.takewhile(lambda line: line.startswith("| "), lines[first:]))
    rows = table[2:]
    return [row.removeprefix("| ").split(" | ", 1)[0] for row in rows]


def clear(out: Path) -> None:
    """`out` made, its last result removed before a simulation, so a simulation that dies leaves
    none for `Result.from_path`."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "log", "flows.csv", "links.csv", "collectives.csv", "summary.md"):
        (out / name).unlink(missing_ok=True)
