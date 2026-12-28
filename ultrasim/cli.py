# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The command `ultrasim` (`python -m ultrasim` where the package is on the path and not installed)
and its two subcommands.

    ultrasim simulate --input <experiment.yaml> [<experiment.yaml> ...] [--out <dir>]
        [--summary-only] [--slots-per-gpu N] [--max-processes N] [--flows]
    ultrasim calibrate --input <experiment.yaml> [--rank N] [--type gpu|cpu] [--out <dir>]

`simulate` runs Experiments through `ultrasim.simulate`, each output directory written —
`experiment.resolved.yaml`, `metrics.json`, and `breakdown.md` for a serving or training
simulation, `timeline.jsonl` for a serving one, `flows.csv` and `links.csv` for a chakra_et or
simai one given `--flows`.
`calibrate` measures through `ultrasim.calibrate` (its module holds the command's description).

Every experiment prints a report in the `SimReport` layout and its output directory, and a
chakra_et or simai experiment given `--flows` its flows. An experiment
with a `sweep:` section runs each of its resolved experiments in its own directory under `--out` and
writes `summary.md` (`ultrasim.sweep`). Several YAMLs run through one scheduler, each in its own
directory `<index>` under `--out`, with `summary.md` listing them. The command exits 1 when any
simulation failed.

A resolved experiment estimates the op call times of each GPU model of its ranks that no calibration
run holds (`hardware.calibrations`, then the default calibration) from the datasheet, and prints one
`WARNING` line for each first (`ultrasim.frontend.api.warn_uncalibrated`).

A refused experiment (an unknown or unset field) prints `REFUSED` and exits 2 before anything is
simulated.

`--slots-per-gpu N` splits each GPU into N equal launch slots, the whole GPU for 1, to diagnose or
measure a slot count; unset, a sweep or list with more than one experiment process alive at once
on a GPU takes one launch slot a live process, one chakra_et or simai experiment takes the whole
GPU, and any other simulation takes every equal group of SMs the driver makes and the SMs they
leave as one larger slot.

`--max-processes N` bounds the point processes of a sweep or list alive at once, the next spawned
as one ends; unset, all start at once. It chooses how the points execute, never the experiment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import ultrasim


def main(argv=None) -> int:
    """The `ultrasim` command: its first argument names the subcommand, which reads the rest."""
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(
        prog="ultrasim",
        usage="ultrasim {simulate,calibrate} ...",
        description="simulate: simulate the experiments of Experiment YAMLs. calibrate: measure "
        "what an experiment reads into a calibration. `ultrasim <command> --help` lists a "
        "command's flags.",
        epilog="See docs/cli.md.",
    )
    parser.add_argument("command", choices=tuple(_commands))
    command = parser.parse_args(argv[:1]).command
    return _commands[command](argv[1:])


def _simulate(argv: list[str]) -> int:
    """`ultrasim simulate`."""
    parser = argparse.ArgumentParser(
        prog="ultrasim simulate",
        usage="ultrasim simulate --input <experiment.yaml> [<experiment.yaml> ...] "
        "[--out <dir>] [--summary-only] [--slots-per-gpu N] [--max-processes N] [--flows]",
        epilog="See docs/cli.md, ultrasim simulate.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        help="the Experiment YAMLs (docs/experiment-yaml.md)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="the output directory; runs/<the input file's name> when unset (several inputs: "
        "runs/list)",
    )
    parser.add_argument(
        "--summary-only", action="store_true", help="a sweep's summary.md rebuilt without running"
    )
    parser.add_argument(
        "--slots-per-gpu",
        type=_slot_count,
        metavar="N",
        help="N equal launch slots a GPU, the whole GPU for 1; unset, one a live experiment "
        "process where a sweep or list has more than one on a GPU, the whole GPU for one "
        "chakra_et or simai experiment, else the driver's equal groups of SMs and the SMs they "
        "leave",
    )
    parser.add_argument(
        "--max-processes",
        type=_process_count,
        metavar="N",
        help="at most N point processes of a sweep or list alive at once; unset, all at once",
    )
    parser.add_argument(
        "--flows",
        action="store_true",
        help="a chakra_et or simai experiment: write links.csv, one row a link with the bytes it "
        "carries, and flows.csv, one row a flow with its completion time, and "
        "print it after the report",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="launch nothing: print whether the first program's sim image fits the GPU's launch "
        "slot, and the bytes it takes",
    )
    args = parser.parse_args(argv)
    if not args.input:
        parser.print_usage()
        return 2
    from .engine.simulation.launch import KernelUnavailableError
    from .frontend import MissingExtraError

    try:
        return _simulate_inputs(args)
    except ValueError as error:
        print(f"REFUSED {error}", flush=True)
        return 2
    except (MissingExtraError, KernelUnavailableError) as error:
        return _print_unrunnable(error)


def _calibrate(argv: list[str]) -> int:
    """`ultrasim calibrate`: the measuring is `ultrasim.calibrate`'s."""
    from . import calibrate
    from .engine.simulation.launch import KernelUnavailableError
    from .frontend import MissingExtraError, require

    parser = argparse.ArgumentParser(
        prog="ultrasim calibrate",
        description="A machine profile (hardware.machine_profile) is the machine's datasheet "
        "(machine.json); a calibration (hardware.calibrations) is a directory of points measured "
        "on it. calibrate measures what the experiment reads into a calibration. See docs/cli.md, "
        "ultrasim calibrate.",
    )
    parser.add_argument(
        "--type",
        choices=calibrate.MEASURED_TYPES,
        help="gpu: the op calls and the CUDA terms of one GPU model that the calibration lacks; "
        "cpu: its host rows; unset, gpu, then cpu where the experiment's engine has a driver for "
        "it",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="the Experiment YAML (docs/experiment-yaml.md)",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=0,
        metavar="N",
        help="gpu: the rank whose GPU model is measured, on the cards of its server that hold "
        "that GPU model and that this host has; a serving experiment's rank N is the N-th GPU it "
        "uses",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="the calibration directory written; the experiment's first hardware.calibrations "
        "when unset",
    )
    args = parser.parse_args(argv)
    try:
        experiment = _read_experiment(args.input)
        out = calibrate.destination(args.out, experiment)
        for section in ("serving", "training"):
            if getattr(experiment, section) is not None:
                require(section)
        return calibrate.measure(experiment, out, args.type, args.rank)
    except ValueError as error:
        print(f"REFUSED {error}", flush=True)
        return 1
    except (MissingExtraError, KernelUnavailableError) as error:
        return _print_unrunnable(error)


def _read_experiment(path: Path):
    """The Experiment of one `--input`. Raises `ValueError` for a path that is no file, and for
    every refusal of `Experiment.from_yaml`."""
    from .experiment import Experiment

    if not path.is_file():
        raise ValueError(f"--input {path}: no such file")
    return Experiment.from_yaml(path)


def _print_unrunnable(error: Exception) -> int:
    """Prints the line of an experiment this installation (`MISSING`) or this machine
    (`UNAVAILABLE`) cannot run, and returns its exit code."""
    label = "MISSING" if isinstance(error, ImportError) else "UNAVAILABLE"
    print(f"{label} {error}", flush=True)
    return 2


def _simulate_inputs(args) -> int:
    from .sweep import expand, write_summary

    experiments = [_read_experiment(path) for path in args.input]
    if args.dry_run and args.summary_only:
        raise ValueError("--dry-run simulates nothing, so it does not take --summary-only")
    if args.dry_run and (len(experiments) > 1 or experiments[0].sweep):
        raise ValueError("--dry-run takes one experiment without a sweep")
    if len(experiments) > 1:
        if args.summary_only or args.flows:
            raise ValueError("--summary-only and --flows take one experiment")
        out = args.out or Path("runs") / "list"
        result = ultrasim.simulate(
            experiments,
            out=out,
            slots_per_gpu=args.slots_per_gpu,
            max_processes=args.max_processes,
        )
        for index, path in enumerate(args.input):
            print(f"INPUT {index:03d} {path}", flush=True)
        failed = result.failed_count()
        print(f"LIST failed {failed}; summary {out / 'summary.md'}", flush=True)
        return 1 if failed else 0
    experiment = experiments[0]
    out = args.out or Path("runs") / args.input[0].stem
    if experiment.sweep and args.summary_only:
        failed = write_summary(experiment, expand(experiment), out)
        print(f"SWEEP failed {failed}; summary {out / 'summary.md'}", flush=True)
        return 1 if failed else 0
    result = ultrasim.simulate(
        experiment,
        out=out,
        flows=args.flows,
        slots_per_gpu=args.slots_per_gpu,
        max_processes=args.max_processes,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        verdict = result.metrics["dry_run"]
        print(f"DRY-RUN {'fits' if verdict['does_fit'] else 'does not fit'}: {verdict['detail']}")
        return 0 if verdict["does_fit"] else 1
    if experiment.sweep:
        print(f"SWEEP failed {len(result.failed)}; summary {out / 'summary.md'}", flush=True)
        return 1 if result.failed else 0
    _printers[experiment.kind](result.metrics, out, args.flows)
    return 0


def _print_sim_report(metrics: dict, out: Path, flows: bool) -> None:
    from .engine.simulation.report import SimReport

    print(SimReport.from_metrics(metrics), flush=True)
    print(f"Output directory: {out}", flush=True)
    if flows:
        print((out / "flows.csv").read_text(encoding="utf-8"), end="", flush=True)


def _print_steps(metrics: dict, out: Path, _flows: bool) -> None:
    print(steps_report(metrics), flush=True)
    print(f"Output directory: {out}", flush=True)


def steps_report(metrics: dict) -> str:
    """A training or serving simulation's `metrics.json` in the layout of the `SimReport` a
    chakra_et or simai experiment prints: the simulated time, rank 0's compute and collective
    seconds, the serving latencies, the memory verdict of rank 0's GPU model, and a line for each
    GPU model whose memory does not fit with its margin."""
    lines = ["SimReport("]
    for name, firing in metrics.get("firings", {}).items():
        if "makespan_s" in metrics:
            lines.append(
                f"  makespan_s       = {metrics['makespan_s']:,.2f}"
                f"   # {metrics['requests']} requests"
            )
        elif f"{name}_s" in metrics:
            lines.append(f"  {name + '_s':<16} = {metrics[f'{name}_s']:,.4f}")
        lines.append(f"    compute_s      = {firing['compute_s']:,.4f}   # rank 0")
        lines.append(
            f"    collective_s   = {firing['collective_s']:,.4f}"
            "   # rank 0, simulated packet by packet"
        )
    if "makespan_s" in metrics:
        ttft = " / ".join(f"{metrics[f'ttft_{p}_ms']:,.1f}" for p in ("p50", "p95", "p99"))
        tpot = " / ".join(f"{metrics[f'tpot_{p}_ms']:,.2f}" for p in ("p50", "p95", "p99"))
        lines.append(f"  tokens_per_s     = {metrics['throughput_tokens_per_s']:,.0f}")
        lines.append(f"  ttft_ms          = {ttft}   # p50 / p95 / p99")
        lines.append(f"  tpot_ms          = {tpot}   # p50 / p95 / p99")
    if "peak_memory_bytes" in metrics:
        lines.append(
            f"  peak_memory_gib  = {metrics['peak_memory_bytes'] / 2**30:,.2f}"
            f"   # {metrics['memory_fit']}"
        )
    for gpu_model, device in metrics.get("devices", {}).items():
        if device["memory_fit"] != "ok":
            lines.append(
                f"  memory_fit       = {device['memory_fit']}   # {gpu_model}: peak "
                f"{device['peak_memory_bytes'] / 2**30:,.2f} of "
                f"{device['memory_capacity_bytes'] / 2**30:,.2f} GiB"
            )
    return "\n".join(lines + [")"])


def _slot_count(text: str) -> int:
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError(f"a GPU holds at least one launch slot, not {count}")
    return count


def _process_count(text: str) -> int:
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError(f"at least one process must be allowed, not {count}")
    return count


# What the command prints of one simulation, by its experiment's kind.
_printers = {
    "serving": _print_steps,
    "training": _print_steps,
    "chakra_et": _print_sim_report,
    "simai": _print_sim_report,
}

# Each subcommand of `ultrasim`, reading the arguments after its name.
_commands = {"simulate": _simulate, "calibrate": _calibrate}
