# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`Traces`: the `OpGraph` of one program and the config it runs on; `run_resolved` simulates it
into an output directory on a launcher."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ultrasim.result import Result

    from .config.sim_config import SimConfig
    from .lowering.op_graph import OpGraphBytes


@dataclass
class Traces:
    """`workload` and `config` are None while an `ultrasim.trace` block is open, and stay None when
    it `raised`; `pricing` holds how the durations it was traced with were priced, `calibrated`,
    `unmeasured_points` and `label_to_time_fraction` (`{}` from disk)."""

    workload: OpGraphBytes | None
    """Every rank's operations, as the `OpGraph` the lowering reads; None while the block is open
    or raised."""
    config: SimConfig | None
    """The config the traces run on; None while the block is open or raised."""
    pricing: dict = field(default_factory=dict)
    """How the durations were priced: `calibrated`, `unmeasured_points` and
    `label_to_time_fraction`."""
    memory: dict = field(default_factory=dict)
    """The memory metrics of a rank of rank 0's GPU model
    (`ultrasim.frontend.memory.report_memory`); `{}` from disk: a trace file holds no memory."""
    memory_section: str = ""
    """The `breakdown.md` of that memory by holder; empty from disk."""
    devices: dict = field(default_factory=dict)
    """What each GPU model of the ranks computes and holds, by its name
    (`ultrasim.frontend.task.report_device`); `{}` from disk: a trace file names no GPU model."""
    raised: bool = False
    """Whether the `ultrasim.trace` block raised."""

    @classmethod
    def from_experiment(cls, experiment) -> Traces:
        """A chakra_et experiment's trace files (a missing or an extra one refused), converted to
        an `OpGraph`, or a simai experiment's workload file (a missing one or a rank count that is
        not its topology's refused), read into one; and its hardware as the config. Raises
        `ValueError` for an experiment with neither section."""
        from ultrasim import chakra_et_experiment, simai_experiment

        from .lowering.chakra import read_traces

        if experiment.simai is not None:
            config = simai_experiment.kernel_config(experiment)
            return cls(simai_experiment.read_op_graph(experiment, config), config)
        if experiment.chakra_et is None:
            raise ValueError("the experiment declares no chakra_et or simai section")
        config = chakra_et_experiment.kernel_config(experiment)
        return cls(read_traces(chakra_et_experiment.trace_paths(experiment, config)), config)

    def check_filled(self) -> None:
        """Raises `ValueError` for Traces whose `ultrasim.trace` block raised or is still open."""
        if self.raised:
            raise ValueError("the Traces' ultrasim.trace block raised, so it holds no traces")
        if self.workload is None or self.config is None:
            raise ValueError("the Traces' ultrasim.trace block is still open")


def run_resolved(traces: Traces, out: Path, launcher, flows: bool = False) -> Result:
    """`out/metrics.json`: the timeline of the program `launcher` (`simulate(workload, config)`)
    executes, its report, rank 0's compute and collectives and the traces' `memory` and `pricing`,
    and their `devices` where they hold any; the memory by holder and the table of the GPU models
    in `out/breakdown.md`; with
    `flows`, `out/flows.csv`, one row a flow (`write_flows`), and `out/links.csv`, one row a
    directed link (`write_links`); and where NCCL's tuner chose a
    collective's algorithm, `out/collectives.csv`, one row a choice (`write_collectives`)."""
    from ultrasim.result import Result

    from .lowering.program import SimProgram
    from .simulation.report import (
        SimReport,
        format_device_section,
        timeline_report,
        write_collectives,
        write_flows,
        write_links,
    )

    traces.check_filled()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    timeline = launcher.simulate(traces.workload, traces.config)
    report = SimReport.from_timeline(traces.workload, timeline)
    metrics = {
        **timeline_report(timeline),
        "compute_ns": report.compute_ns,
        "collective_ns": report.collective_ns,
        "collectives": list(report.collectives),
        **traces.memory,
        **traces.pricing,
    }
    if traces.devices:
        metrics["devices"] = traces.devices
    tuned = traces.config.nccl_channels is not None
    if flows or tuned:
        program = SimProgram.compile(traces.workload, traces.config)
        if flows:
            write_flows(program.flows, timeline, out / "flows.csv")
            write_links(program, timeline, out / "links.csv")
        if len(program.tuner_choices):
            write_collectives(program.tuner_choices.tolist(), out / "collectives.csv")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    if traces.memory_section:
        (out / "breakdown.md").write_text(
            traces.memory_section + format_device_section(traces.devices), encoding="utf-8"
        )
    return Result.from_path(out)
