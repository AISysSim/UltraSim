# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import time
from importlib.metadata import version
from pathlib import Path

from .engine import Traces
from .experiment import Experiment
from .frontend.compute_modeling.pricer import Pricer
from .machine_profile import MachineProfile
from .result import Result

__version__ = version("ultrasim")


def simulate(
    simulated: Experiment | Traces | list[Experiment | Traces],
    *,
    out,
    flows: bool = False,
    slots_per_gpu: int | None = None,
    max_processes: int | None = None,
    dry_run: bool = False,
) -> Result:
    """The one simulation entry: `simulated`, an `Experiment` (a sweep included), a `Traces`, or a
    list of them through one scheduler (one directory an item under `out`: `000`, `001`, ...),
    simulated into the output directory `out` on a launch scheduler over every visible GPU.
    `flows` (a chakra_et or simai experiment without a sweep, or a Traces) writes `out/flows.csv`
    and `out/links.csv`.
    `slots_per_gpu` splits each GPU into that many equal launch slots, the whole GPU for one;
    unset, a sweep or list with more than one experiment process alive at once on a GPU takes one
    launch slot a live process (`ProcessSlots`), one chakra_et or simai experiment or one Traces
    takes the whole GPU, and any other simulation the slots the driver makes. `max_processes`
    bounds the point processes of a sweep or list alive at once; unset, all at once. A sweep's
    or list's launch record (`shared.json`) holds the invocation's wall, from this call to the
    last result written.

    `dry_run` (one experiment without a sweep, or a Traces) launches nothing: the simulation
    stops at its first program, once that program's sim image is built for the launch slot it
    would execute in, and the `Result`'s `metrics` hold `dry_run`, with `does_fit` (whether the
    slot's sim image budget holds the sim image) and `detail` (the program, the slot and the
    bytes, or the refusal). Nothing is written to `out`'s `metrics.json`.

    Returns the `Result` of the output directory: one simulation's `metrics`, or a sweep's or
    list's `runs` and `failed`. Raises `TypeError` for an empty list or an item that is no
    `Experiment` or `Traces`, and `ValueError` for `flows` on a simulation that writes no
    `flows.csv` (a serving or training experiment, a sweep, a list), for a `max_processes`
    below one and for `dry_run` on a sweep or a list, each before a scheduler opens or `out` is
    cleared."""
    from .engine.simulation.slot_layout import EqualSlots
    from .kinds import input_kind
    from .result import clear
    from .sweep import run_list, run_sweep

    invoked = time.monotonic()
    if max_processes is not None and max_processes < 1:
        raise ValueError(f"max_processes must be at least 1, not {max_processes}")
    if dry_run and _is_many(simulated):
        raise ValueError("a dry run takes one experiment without a sweep")
    out = Path(out)
    layout = None if slots_per_gpu is None else EqualSlots(slots_per_gpu)
    if isinstance(simulated, list):
        if not simulated:
            raise TypeError(
                "ultrasim.simulate takes an Experiment, a Traces or a list of them, not []"
            )
        for item in simulated:
            input_kind(item)
        if flows:
            raise ValueError(
                "a list's simulations write no flows.csv; pass flows with one chakra_et or "
                "simai experiment or a Traces"
            )
        clear(out)
        run_list(simulated, out, layout=layout, max_processes=max_processes, invoked=invoked)
        return Result.from_path(out)
    kind = input_kind(simulated)
    if flows and not kind.writes_flows:
        raise ValueError(
            "a serving or training simulation writes no flows.csv; pass flows with a chakra_et "
            "or simai experiment or a Traces"
        )
    if isinstance(simulated, Experiment) and simulated.sweep:
        if flows:
            raise ValueError(
                "flows.csv is written for a chakra_et or simai experiment without a sweep"
            )
        clear(out)
        run_sweep(simulated, out, layout=layout, max_processes=max_processes, invoked=invoked)
        return Result.from_path(out)
    clear(out)
    return _simulate_one(kind, simulated, out, layout, flows, dry_run)


def _simulate_one(kind, simulated, out: Path, layout, flows: bool, is_dry_run: bool) -> Result:
    """One simulation of `kind` on a launch scheduler of its own, or its dry run's answer."""
    from .engine.simulation.launch import DryRunEndError
    from .engine.simulation.launch_scheduler import start_launch_scheduler
    from .engine.simulation.slot_layout import whole_gpu_layout

    config = kind.kernel_config(simulated)
    if layout is None and kind.one_program:
        # More slots would only cut the one program's memory and SMs.
        layout = whole_gpu_layout
    try:
        with start_launch_scheduler([config], 1, layout=layout, is_dry_run=is_dry_run) as scheduler:
            return kind.run_resolved(simulated, out, scheduler, flows)
    except DryRunEndError as end:
        return Result(out, {"dry_run": {"does_fit": end.does_fit, "detail": end.detail}})


def _is_many(simulated) -> bool:
    """Whether `simulated` is more than one simulation: a list, or an experiment with a sweep."""
    return isinstance(simulated, list) or bool(getattr(simulated, "sweep", None))


def __getattr__(name):
    """`trace` loads on first use, so `import ultrasim` imports no torch."""
    if name == "trace":
        from .frontend.api import trace

        return trace
    raise AttributeError(f"module 'ultrasim' has no attribute {name!r}")


__all__ = ["Experiment", "MachineProfile", "Pricer", "Result", "Traces", "simulate", "trace"]
