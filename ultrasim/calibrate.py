# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Calibrate what a simulation needs, measuring only what the experiment's calibrations lack:

    ultrasim calibrate --input <experiment.yaml> [--rank N] [--type gpu|cpu] [--out <dir>]

Without `--type` it measures `gpu`, then `cpu` where the experiment's engine has a driver for it
(`select_measured_types`). Each type writes into `--out`, else into the first calibration the
experiment names (`hardware.calibrations`); with neither it is refused, and so is a directory inside
the package's data (`destination`). Name the calibration in `hardware.calibrations` for a simulation
to read it.

`--type gpu` measures one GPU model: that of the rank `--rank`, on the cards of the rank's server
that hold it and that this host holds (`select_rank_cards`), into `operators/<gpu>/` of `--out`. It
measures the op calls (`calibrate`), then the CUDA terms that the simulation reads
(`list_cuda_terms`) and the GPU model's `cuda_terms.csv` lacks (`calibrate_cuda_terms`). Whatever
the rank, the experiment is recorded at the GPU model of rank 0, as its simulation records it.

`--type cpu` measures the host rows: the machine benchmarks, then the experiment's serving or
training engine, executed under the span hooks (`host_spans.drivers`), its closure as rows keyed
(engine, mechanism, resource), checked and printed; the rows of a leaf with a host category are
merged into the calibration's category table `host_costs.csv` (`host`). A Megatron step's launch
rows are measured on the same execution and merged with them (`build_launch_rows`), which reads the
machine profile to trace the micro-batch. It needs a visible GPU for each GPU process its driver
starts (`host_spans.drivers.check_driver_runs`).

`calibrate` measures what the experiment's simulation reads that the calibration's profiling tables
(`operators/<gpu>/`) lack. Its serving engine prices every op call a simulation of its launch can
read (`price_reachable_op_calls`), each one the tables do not hold kept
(`UnprofiledOpCallRecorder`), and those profiled on the selected cards by replaying each call
(`measure_op_calls`): every token-level call, and of an attention op's calls a sample its efficiency
model learns from (`select_op_calls_to_profile`). A token-level call the efficiency model would
price is still missing: a profiled call is priced at its profiled time, the efficiency model only
estimates. It then traces every training firing (`training_firings`), reads its op calls as a
simulation reads them (Megatron's `get_firing_op_calls`) and profiles the same kinds of calls
(`_find_unprofiled_training_op_calls`). Each pricing prints a MISSING line for each op directory it
lacks calls of, with their count; the experiment is priced and profiled again for a few rounds
(`profile_missing_op_calls`), and with nothing missing it prints COVERED. What it measures is one
new run, `operators/<gpu>/<run id>/` of `--out` (`open_calibration_run`), written whole or not at
all; no earlier run is changed, and deleting a run's directory removes its points. A call still
missing after the last round (one no replay launches) prints an UNCOVERED line for its op
directory and the command exits 1, with every point it measured written: a simulation estimates
that call.

The rest is the host-span machinery a host calibration reads its units with: a hooked real
execution's closure as profile rows, their merge, the gap rule and the machine benchmarks; the
tables of a framework's targets, roles and read spans are its caller's.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

MEASURED_TYPES = ("gpu", "cpu")


def destination(out: Path | None, experiment) -> Path:
    """The calibration a calibrate writes into: `out`, else the first the experiment names;
    refused with neither, and inside the package's data, which a calibrate never writes."""
    from .paths import data_dir

    chosen = out or next(iter(experiment.hardware.calibrations), None)
    if chosen is None:
        raise ValueError(
            "no calibration to write: pass --out <dir>, or name one in hardware.calibrations"
        )
    if Path(chosen).resolve().is_relative_to(data_dir().resolve()):
        raise ValueError(
            f"{chosen} is in the package's data, which a calibrate never writes: pass --out <dir>"
        )
    return Path(chosen)


def measure(experiment, out: Path, measured_type: str | None = None, rank: int = 0) -> int:
    """The `ultrasim calibrate` of `experiment` into `out`: `measured_type`, or each type its engine
    has a driver for (`select_measured_types`), the `gpu` type at the GPU model of `rank`. Returns
    the exit status, 0 when every type that ran measured all it had to. Raises `ValueError`, before
    it measures anything, for an experiment or a host that one of the types refuses; for cards of
    another compute capability than the GPU model's, once there is an op call to replay on them."""
    from .engine.simulation.launch import visible_gpu_count
    from .frontend.host_cards import run_on_cards
    from .frontend.host_spans.drivers import check_driver_runs

    measured_types = select_measured_types(experiment, measured_type)
    if "gpu" in measured_types:
        profile = read_machine_profile(experiment, (out,))
        gpu_model, cards = select_rank_cards(experiment, profile, rank)
        cuda_terms = list_cuda_terms(experiment, profile)
    if "cpu" in measured_types:
        check_driver_runs(experiment, visible_gpu_count())
    if measured_type is None and "cpu" not in measured_types:
        engine = _get_section(experiment).engine
        print(f"LEFT OUT cpu: calibrate has no driver for {engine}", flush=True)
    statuses = []
    if "gpu" in measured_types:
        # on the selected cards too: the recording opens a CUDA context of its own
        card_indices = [card.index for card in cards]
        coverage = run_on_cards(card_indices, calibrate, experiment, out, None, rank)
        if not coverage.missing_calls and not coverage.directory_to_profiled_calls:
            print("COVERED nothing missing, no op call measured", flush=True)
        calibrate_cuda_terms(out, gpu_model, cards, cuda_terms)
        statuses.append(1 if coverage.missing_calls else 0)
    if "cpu" in measured_types:
        statuses.append(host(experiment, out))
    return max(statuses)


def _get_section(experiment):
    """The serving or the training section of `experiment`. Raises `ValueError` for one of another
    kind."""
    section = experiment.serving or experiment.training
    if section is None:
        raise ValueError("the experiment declares neither a serving nor a training section")
    return section


def select_measured_types(experiment, measured_type: str | None) -> tuple[str, ...]:
    """The types a calibrate of `experiment` measures, in order: `measured_type`, or, when None,
    those of `MEASURED_TYPES` its engine has a driver for. Raises `ValueError` for `cpu` at an
    engine with none."""
    from .frontend.host_spans.drivers import ENGINE_TO_DRIVER

    engine = _get_section(experiment).engine
    if engine in ENGINE_TO_DRIVER:
        return MEASURED_TYPES if measured_type is None else (measured_type,)
    if measured_type == "cpu":
        raise ValueError(
            f"calibrate --type cpu has no driver for {engine}: a simulation estimates its host rows"
        )
    return ("gpu",)


def read_machine_profile(experiment, calibrations: tuple[Path, ...]):
    """The experiment's machine profile, reading `calibrations` before the experiment's own."""
    from .machine_profile import MachineProfile

    if experiment.hardware.machine_profile is None:
        raise ValueError("hardware.machine_profile is unset; detection is not carried yet")
    return MachineProfile.from_path(
        experiment.hardware.machine_profile, (*calibrations, *experiment.hardware.calibrations)
    )


def select_rank_cards(experiment, profile, rank: int) -> tuple[str, list]:
    """The GPU model of `rank` and the cards of this host (`host_cards.HostCard`) to measure it on:
    of those that the profile's own nodes give the rank's server for that GPU model
    (`MachineProfile.get_rank_cards`), the ones this host holds and this process may use
    (`host_cards.select_measured_cards`). Raises `ValueError` where there is none."""
    from .frontend.host_cards import list_host_cards, list_visible_uuids, select_measured_cards

    gpu_model, card_indices = profile.get_rank_cards(experiment.rank_gpus, rank)
    try:
        cards = select_measured_cards(list_host_cards(), list_visible_uuids(), card_indices)
    except ValueError as error:
        raise ValueError(f"rank {rank} is on {gpu_model}: {error}") from error
    return gpu_model, cards


def format_cards(cards: list) -> str:
    """Each of `cards` (`host_cards.HostCard`) by its index and its name."""
    return ", ".join(f"card {card.index} {card.name}" for card in cards)


def build_run_id() -> str:
    """A run id: the UTC time to the second, then a random suffix, so ids sort by time and two
    runs of one second differ."""
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}"


@contextlib.contextmanager
def open_calibration_run(out: Path, gpu: str):
    """A run of `out`'s profiling table of the GPU model `gpu` being measured. It yields a
    calibration directory of its own, hidden in `out`, whose `operators/<gpu>/` holds the one run
    (`build_run_id`) the run's points are written into and read back from. When the block ends with
    points written, the run is renamed to `out/operators/<gpu>/<run id>`, so a reader sees it whole
    or not at all; a block that raises or measures nothing leaves no run. A killed process leaves
    the hidden directory, which no profiling table reads."""
    out.mkdir(parents=True, exist_ok=True)
    run_id = build_run_id()
    work = Path(tempfile.mkdtemp(prefix=".run-", dir=out))
    run = work / "operators" / gpu / run_id
    run.mkdir(parents=True)
    try:
        yield work
        if any(run.glob("*/points.csv")):
            published = out / "operators" / gpu / run_id
            published.parent.mkdir(parents=True, exist_ok=True)
            run.rename(published)
            print(f"WROTE run {published}", flush=True)
    finally:
        shutil.rmtree(work)


@dataclass(frozen=True)
class CalibrationCoverage:
    """What one `calibrate --type gpu` did: the calls it profiled into its run, by op directory,
    and the calls its simulation still reads that no run holds after its last round, which a
    simulation estimates."""

    directory_to_profiled_calls: dict[str, list]
    missing_calls: list


def calibrate(
    experiment, out: Path, list_training_firings=None, rank: int = 0
) -> CalibrationCoverage:
    """What the experiment's simulation reads that no run of the profiling table of `rank`'s GPU
    model holds (`out`'s, the experiment's calibrations' and the default calibration's), measured on
    that GPU model's cards of this host (`select_rank_cards`) into a new run of `out`
    (`open_calibration_run`): its serving op calls
    (`_find_unprofiled_serving_op_calls`), then its training firings'
    (`_find_unprofiled_training_op_calls`; `list_training_firings`, `training_firings`, the caller's
    firings). The run holds every point measured, whether or not a call stays missing; each op
    directory of a call still missing prints an `UNCOVERED` line. Raises `ValueError` for a serving
    experiment on a machine of several GPU models, which no simulation runs."""
    from .frontend.compute_capability import parse_compute_capability, set_compute_capability

    _get_section(experiment)
    profile = read_machine_profile(experiment, (out,))
    if experiment.serving is not None:
        profile.get_rank_gpu_model(range(experiment.hardware.gpus))
    # the recording's GPU model, whatever the rank: a simulation records the step at rank 0's
    recorded_gpu_model = profile.list_rank_gpu_models(experiment.rank_gpus)[0]
    gpu_model, cards = select_rank_cards(experiment, profile, rank)
    print(f"GPU MODEL {gpu_model} on {format_cards(cards)}", flush=True)
    gpu = gpu_model.lower()
    profiled_calls, missing_calls = [], []
    with open_calibration_run(out, gpu) as run_calibration:
        profile = read_machine_profile(experiment, (run_calibration, out))
        set_compute_capability(
            parse_compute_capability(profile.accelerator(recorded_gpu_model)),
            does_trace_vllm=experiment.serving is not None,
        )
        if experiment.serving is not None:
            profiled, missing = _find_unprofiled_serving_op_calls(
                experiment, profile, gpu_model, cards
            )
            profiled_calls += profiled
            missing_calls += missing
        profiled, missing = _find_unprofiled_training_op_calls(
            experiment, profile, gpu_model, cards, list_training_firings
        )
        profiled_calls += profiled
        missing_calls += missing
        for line in format_points_above_efficiency_one(
            profile.list_profiling_runs(gpu_model), profile.accelerator(gpu_model)
        ):
            print(line, flush=True)
    for directory, count in _count_op_directories(missing_calls):
        print(f"UNCOVERED {directory} {count} calls: a simulation estimates them", flush=True)
    if not missing_calls:
        print(f"COVERED: the launch's op calls all read from the {gpu} profiling table", flush=True)
    directory_to_profiled_calls = defaultdict(list)
    for call in profiled_calls:
        directory_to_profiled_calls[call.op_directory].append(call)
    return CalibrationCoverage(dict(directory_to_profiled_calls), missing_calls)


def format_points_above_efficiency_one(runs: tuple[Path, ...], accelerator: dict) -> list[str]:
    """An `ABOVE_ONE` line for each point of the run `runs[0]` an efficiency model learns from
    (`pricing.select_learned_points`) above efficiency 1, its efficiency read at `accelerator`'s
    peaks and the floors of the table `runs` make: its mode, op directory, efficiency, step and key.
    Such a point has a wrong count or a measurement on a warm cache (compute_modeling/AGENTS.md)."""
    from .frontend.compute_modeling.pricing import (
        PROFILING_MODES,
        OpCallPricer,
        ProfilingTable,
        select_learned_points,
    )

    written = ProfilingTable.from_run_directories(runs[:1])
    peaks = OpCallPricer(ProfilingTable.from_run_directories(runs), accelerator).learning_peaks
    return [
        f"ABOVE_ONE {mode} {directory} efficiency {efficiency:.3f} tokens {call.tokens} "
        f"requests {call.request_count} {call.key_template}"
        for mode in PROFILING_MODES
        for directory, call, _, efficiency in select_learned_points(written, peaks, mode)
        if efficiency > 1
    ]


def _count_op_directories(calls: list) -> list[tuple[str, int]]:
    """(op directory, how many of `calls` are its) of each op directory of `calls`, by name."""
    return sorted(Counter(call.op_directory for call in calls).items())


def profile_missing_op_calls(list_missing_op_calls, measure_op_calls, round_count: int):
    """Up to `round_count` rounds, each profiling the calls `list_missing_op_calls()` finds (a
    `MISSING` line an op directory) by `measure_op_calls(calls)`, which returns how many
    measurements failed, until none is missing. Returns (each call a round profiled, the calls still
    missing after the last round): a call no replay launches costs none of the points the rounds
    measured."""

    def find_missing_op_calls() -> list:
        missing = list_missing_op_calls()
        for directory, count in _count_op_directories(missing):
            print(f"MISSING {directory} {count} calls", flush=True)
        return missing

    profiled, missing = [], find_missing_op_calls()
    for _ in range(round_count):
        if not missing:
            break
        failed_count = measure_op_calls(missing)
        print(f"PROFILED {len(missing)} op calls, {failed_count} failed", flush=True)
        profiled += missing
        missing = find_missing_op_calls()
    return profiled, missing


# How many times a serving calibration prices the experiment and profiles what it lacks: a call
# read at a step its first pass did not reach (a hot MoE rank's tokens past its line) is found in
# the next.
SERVING_PROFILING_ROUND_COUNT = 3


def _find_unprofiled_serving_op_calls(
    experiment, profile, gpu_model: str, cards: list
) -> tuple[list, list]:
    """The op calls the experiment's serving simulation reads that `gpu_model`'s profiling table
    (`profile.list_profiling_runs`) lacks, found by pricing every op call its launch can reach
    (`price_reachable_op_calls`) on a fresh engine reading `profile`'s calibrations, with an
    `UnprofiledOpCallRecorder` for its pricer, and profiled on the host's `cards` into
    its first run (`measure_op_calls`): every token-level call, and an attention op's sample
    (`select_op_calls_to_profile`), for `SERVING_PROFILING_ROUND_COUNT` rounds
    (`profile_missing_op_calls`). Returns (each call profiled, the calls still missing)."""
    from .frontend.compute_capability import check_card_compute_capability
    from .frontend.compute_modeling import profiler
    from .frontend.compute_modeling.pricing import ProfilingTable
    from .frontend.serving.experiment import model_config
    from .frontend.serving.vllm.engine import VllmEngine
    from .frontend.serving.vllm.reachable_calls import price_reachable_op_calls

    model = profiler.hf_config(str(model_config(experiment.model)))
    # the engine of the latest pricing, whose scheduler limits vLLM's layers are built under
    engines = []

    def list_missing_op_calls() -> list:
        engines[:] = [VllmEngine(experiment, profile)]
        recorder = profiler.UnprofiledOpCallRecorder(
            ProfilingTable.from_run_directories(profile.list_profiling_runs(gpu_model))
        )
        engines[0].step_pricer.op_call_pricer = recorder
        price_reachable_op_calls(engines[0])
        return profiler.select_op_calls_to_profile(
            recorder.list_unprofiled_op_calls(), recorder.table
        )

    def measure_op_calls(calls: list) -> int:
        check_card_compute_capability(profile.accelerator(gpu_model), cards)
        card_indices = [card.index for card in cards]
        scheduler_limits = profiler.get_scheduler_limits(engines[0].vllm_config)
        runs = profile.list_profiling_runs(gpu_model)
        return profiler.measure_op_calls(calls, runs, model, scheduler_limits, card_indices)

    profiled, missing = profile_missing_op_calls(
        list_missing_op_calls, measure_op_calls, SERVING_PROFILING_ROUND_COUNT
    )
    if not missing:
        print(
            "COVERED: the serving instance's op calls all read from the profiling table",
            flush=True,
        )
    return profiled, missing


# How many times a training calibration prices its firings' op calls and profiles what they lack:
# a training call's key is fixed by the experiment, so one round profiles them all (an attention
# op's sample), and the second profiles what the first failed to measure.
TRAINING_PROFILING_ROUND_COUNT = 2


def _find_unprofiled_training_op_calls(
    experiment, profile, gpu_model: str, cards: list, list_training_firings=None
) -> tuple[list, list]:
    """The op calls the experiment's training firings (`training_firings`) price that `gpu_model`'s
    profiling table (`profile.list_profiling_runs`) lacks: every firing's micro-batch groups traced
    and read as a simulation reads them (`megatron.engine.get_firing_op_calls`; torchtitan's train
    steps, `torchtitan.experiment.get_train_step_op_calls`), each priced in the training mode by an
    `UnprofiledOpCallRecorder`, and those it keeps (`select_op_calls_to_profile`: every token-level
    call and an attention op's sample) profiled on the host's `cards` into its first
    run (`measure_op_calls`), for `TRAINING_PROFILING_ROUND_COUNT` rounds
    (`profile_missing_op_calls`). Returns (each call profiled, the calls still missing)."""
    from .frontend.compute_capability import check_card_compute_capability
    from .frontend.compute_modeling import profiler
    from .frontend.compute_modeling.pricing import ProfilingTable
    from .frontend.operator_cost import RecordingOpCallPricer
    from .frontend.training.experiment import training_mode
    from .frontend.training.megatron.engine import get_firing_op_calls

    training = experiment.training
    if training is not None and training.engine == "torchtitan":
        from .frontend.training.torchtitan.experiment import get_train_step_op_calls

        calls = get_train_step_op_calls(experiment)
    else:
        with tempfile.TemporaryDirectory() as work:
            firings = training_firings(experiment, profile, Path(work), list_training_firings)
            calls = get_firing_op_calls(firings) if firings else []

    def list_missing_op_calls() -> list:
        recorder = profiler.UnprofiledOpCallRecorder(
            ProfilingTable.from_run_directories(profile.list_profiling_runs(gpu_model))
        )
        pricer = RecordingOpCallPricer(recorder)
        for call in calls:
            pricer.price(call, training_mode)
        return profiler.select_op_calls_to_profile(
            recorder.list_unprofiled_op_calls(), recorder.table
        )

    def measure_op_calls(missing: list) -> int:
        check_card_compute_capability(profile.accelerator(gpu_model), cards)
        card_indices = [card.index for card in cards]
        runs = profile.list_profiling_runs(gpu_model)
        return profiler.measure_op_calls(missing, runs, {}, {}, card_indices)

    return profile_missing_op_calls(
        list_missing_op_calls, measure_op_calls, TRAINING_PROFILING_ROUND_COUNT
    )


def training_firings(experiment, profile, work: Path, list_training_firings=None) -> list:
    """Every training firing the experiment reaches, each an engine and its `TrainingFiring`:
    `list_training_firings(experiment, profile, work)`'s, else its training section's at uniform
    routing; none without either. Files go in `work`."""
    if list_training_firings is not None:
        return list_training_firings(experiment, profile, work)
    if experiment.training is None:
        return []
    from .frontend.compute_capability import parse_compute_capability
    from .frontend.training.experiment import firings, sim_config, training_firing

    recorded_gpu_model = profile.list_rank_gpu_models(experiment.rank_gpus)[0]
    compute_capability = parse_compute_capability(profile.accelerator(recorded_gpu_model))
    config = work / "config.json"
    config.write_text(json.dumps(sim_config(experiment, profile)), encoding="utf-8")
    return [
        training_firing(experiment, config, train, compute_capability) for train in firings.values()
    ]


def list_cuda_terms(experiment, profile) -> tuple[str, ...]:
    """The CUDA terms (`host_cost.CUDA_TERMS`) a simulation of `experiment` on the machine `profile`
    reads: a training section's (`training.experiment.list_cuda_terms`); a serving section reads
    none, as its host time is of host categories alone."""
    from .frontend.training import experiment as training_experiment

    if experiment.training is None:
        return ()
    return training_experiment.list_cuda_terms(experiment, profile)


def calibrate_cuda_terms(
    out: Path, gpu_model: str, cards: list, cuda_terms: tuple[str, ...]
) -> None:
    """Of `cuda_terms`, those the `cuda_terms.csv` of `gpu_model` in `out` lacks a variant of,
    measured on the host's `cards` in a process of their own (`measure_cuda_terms`) and added to the
    file, whose rows stay as they are. Prints the terms kept (a `KEPT` line), those left out since
    `cuda_terms` does not name them (`LEFT OUT`) and those measured (`MEASURED`)."""
    from .frontend.host_cards import run_on_cards
    from .frontend.host_cost import CUDA_TERMS
    from .machine_profile import CUDA_TERMS_FILE, get_gpu_directory

    path = get_gpu_directory(out, gpu_model) / CUDA_TERMS_FILE
    held_keys = read_cuda_term_keys(path)
    missing_terms = select_missing_cuda_terms(cuda_terms, held_keys)
    # a term's first row gives its place
    held_terms = dict.fromkeys(term for term, _ in held_keys)
    kept_terms = [term for term in held_terms if term not in missing_terms]
    left_out_terms = [
        term for term in CUDA_TERMS if term not in held_terms and term not in cuda_terms
    ]
    if kept_terms:
        print(
            f"KEPT CUDA terms of {gpu_model}: {', '.join(kept_terms)}; delete a term's rows in "
            f"{path} to measure it again",
            flush=True,
        )
    if left_out_terms:
        print(
            f"LEFT OUT CUDA terms of {gpu_model}: {', '.join(left_out_terms)}; a simulation of "
            "this experiment does not read them",
            flush=True,
        )
    if missing_terms:
        run_on_cards([card.index for card in cards], measure_cuda_terms, path, missing_terms)
        print(f"MEASURED CUDA terms of {gpu_model}: {', '.join(missing_terms)}", flush=True)


def read_cuda_term_keys(path: Path) -> tuple[tuple[str, str], ...]:
    """The (term, variant) of each row of the CUDA term table `path`, in its order; none when it is
    absent. Raises `ValueError` for a table a simulation refuses (`HostProfile`)."""
    from .frontend.host_cost import HostProfile

    if not path.exists():
        return ()
    return tuple(HostProfile(None, path).cuda_values)


def select_missing_cuda_terms(
    cuda_terms: tuple[str, ...], held_keys: tuple[tuple[str, str], ...]
) -> tuple[str, ...]:
    """Those of `cuda_terms` with a variant (`host_cost.CUDA_TERMS`) not among `held_keys`."""
    from .frontend.host_cost import CUDA_TERMS

    return tuple(
        term
        for term in cuda_terms
        if any((term, variant) not in held_keys for variant in CUDA_TERMS[term][1])
    )


def measure_cuda_terms(path: Path, cuda_terms: tuple[str, ...]) -> None:
    """The microbenchmark of each of `cuda_terms` (`host_cost.CUDA_TERMS`) on the GPUs this process
    sees, a `TERM <term> <variant> <value> <unit>` line a variant as it finishes, then the rows the
    table `path` lacks added to it (`add_cuda_term_rows`). Each benchmark runs once; one several
    terms share returns its readings by term. A benchmark whose variants are not its term's is
    refused, and so is a reading below 0 (`HostProfile` reads no such table): a cost a count that
    does not grow with the count on this device.
    """
    import time

    from .frontend.host_cost import CUDA_TERMS
    from .frontend.host_spans.benchmarks import device_line

    print(f"CUDA {device_line()}", flush=True)
    benchmarks = [benchmark for benchmark, _ in CUDA_TERMS.values()]
    benchmark_to_terms = defaultdict(list)
    for term in cuda_terms:
        benchmark_to_terms[CUDA_TERMS[term][0]].append(term)
    rows = []
    for benchmark, terms in benchmark_to_terms.items():
        started = time.perf_counter()
        readings = benchmark()
        term_to_readings = readings if benchmarks.count(benchmark) > 1 else {terms[0]: readings}
        for term in terms:
            variants = CUDA_TERMS[term][1]
            term_readings = term_to_readings[term]
            if sorted(term_readings) != sorted(variants):
                raise ValueError(
                    f"{term}: the benchmark measured {sorted(term_readings)}, not "
                    f"{sorted(variants)}"
                )
            for variant in variants:
                reading = term_readings[variant]
                print(
                    f"TERM {term} {variant} {reading.value_ns:.6g} {reading.unit} spread "
                    f"{reading.spread:.1%} "
                    f"source {reading.source} wall_s {time.perf_counter() - started:.0f}",
                    flush=True,
                )
                rows.append((term, variant, reading.unit, reading.value_ns, reading.source))
    below_zero = [
        f"{term} {variant} {value_ns:.6g}" for term, variant, _, value_ns, _ in rows if value_ns < 0
    ]
    if below_zero:
        raise ValueError(
            f"readings below 0, which no CUDA term table holds: {', '.join(below_zero)}; their "
            "benchmark's cost a count does not grow with the count on this device"
        )
    add_cuda_term_rows(path, rows)


def add_cuda_term_rows(path: Path, rows: list[tuple]) -> None:
    """Those of `rows` (term, variant, unit, value, source) whose (term, variant) the CUDA term
    table `path` lacks, added after its rows, whose text stays as it is; a new table when it is
    absent. The file is replaced whole or not at all; a WROTE line gives the count of rows added."""
    import csv
    import io

    from .frontend.host_cost import HostProfile

    held_keys = read_cuda_term_keys(path)
    held_bytes = path.read_bytes() if path.exists() else b""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    if not held_bytes:
        writer.writerow(HostProfile.cuda_columns)
    elif not held_bytes.endswith(b"\n"):
        text.write("\n")
    added_rows = [row for row in rows if row[:2] not in held_keys]
    for term, variant, unit, value, source in added_rows:
        writer.writerow((term, variant, unit, repr(value), source))
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f".{path.name}")
    unfinished.write_bytes(held_bytes + text.getvalue().encode("utf-8"))
    unfinished.rename(path)
    print(f"WROTE {path} rows {len(added_rows)}", flush=True)


count_units = {
    "one_per_call": "call",
    "optimizer_parameters": "parameter",
    "param_group_elements": "element",
    "visited_requests": "request running or admitted",
    "batch_requests": "request in batch",
    "scheduled_tokens": "scheduled token",
    "scheduled_requests": "request in batch",
    "kv_read_tensors": "KV tensor read",
    "response_requests": "request in response",
}
engine_roles = (("EngineCore", "engine_host"), ("VllmWorker", "engine_host"))
judged_gap_s = 1.0
# the instrument's cost an instrumented item, the most measured between two
# span edges with no traced code: a gap within items × this is below what the instrument resolves
resolution_s_per_item = 49.7e-6
# the leaves measuring the mechanism a machine benchmark measures, the only pairs PREDICT judges
same_mechanism_pairs = (("pcie_d2h_pinned", ("torch", "tensor_move_d2h", "train_host")),)


def host(experiment, out: Path) -> int:
    """The machine benchmarks, then the experiment's section executed by its driver under the span
    hooks, its closure on the public targets as rows (`closure_units`) merged after the
    benchmarks' and checked and printed by `print_profile`; when every check passes, the rows of a
    target with a host category go into the category table `out/host_costs.csv`
    (`category_rows`, `merge_profile_rows`), with the launch rows of a Megatron step
    (`build_launch_rows`). The execution's files go in a temporary
    directory of its own, so calibrations into one `out` at once each read their own spans. An
    unexited span is refused (`closure.UnexitedSpanError`)."""
    from .frontend.host_spans import closure, drivers, targets
    from .frontend.host_spans.profile_print import print_profile

    section = experiment.kind
    driver = drivers.ENGINE_TO_DRIVER[_get_section(experiment).engine]
    out.mkdir(parents=True, exist_ok=True)
    machine = machine_benchmarks()
    with tempfile.TemporaryDirectory(prefix="ultrasim-calibrate-") as work:
        spans_dir = driver(experiment, Path(work))
        calibration = closure.read(spans_dir)
        empty_ns = sorted(empty_span_ns(spans_dir))
        measured_launch_rows = build_launch_rows(experiment, out, spans_dir)
    roles = (*engine_roles, (drivers.trainer_role, "train_host"))
    rows = [row[:5] for row in closure_units(calibration, targets.targets, roles, count_units)]
    for (engine, mechanism, _role), terms in sorted(calibration.terms.items()):
        if (engine, mechanism) in closure.fixed_and_per_unit_leaves and terms.per_call_ns is None:
            print(
                f"LEFT OUT {engine} {mechanism}_call: its calls resolve no fixed part, so a "
                "simulation reads the default calibration's row",
                flush=True,
            )
    units = merged_units([("machine", machine), (section, rows)])
    spreads = [
        (engine, mechanism, role_resource(role, roles), spread)
        for (engine, mechanism, role), spread in sorted(calibration.spreads.items())
    ]
    overhead = (
        len(calibration.spans),
        empty_ns[len(empty_ns) // 2] if empty_ns else 0,
        max(calibration.overhead.values(), default=0.0),
    )
    failed = print_profile(
        units,
        [],
        gap_rule(section, calibration, frozenset()),
        spreads,
        overhead,
        None,
        predicts=same_mechanism_predicts(units, machine),
    )
    if failed:
        return failed
    merge_profile_rows(
        out / "host_costs.csv", category_rows(units, targets.targets) + measured_launch_rows
    )
    return 0


def build_launch_rows(experiment, out: Path, spans_dir: Path) -> list[tuple]:
    """The launch rows (category, framework, unit, value) of the real Megatron step whose
    measurement the driver left in `spans_dir` (`launch_rows.MEASUREMENT_FILE`), none for another
    engine or an experiment `launch_rows.get_refusal` names:
    the measurement joined with the traced operations of the first micro-batch group of the
    experiment's first training firing, read on the host profile of rank 0's GPU model with the
    calibration `out` first (`launch_rows.build_rows`). Prints a line for each thing left out; an
    experiment with no machine profile has no trace, and leaves the rows out."""
    from .frontend.host_spans import launch_rows
    from .frontend.training.megatron.engine import read_operations

    path = spans_dir / launch_rows.MEASUREMENT_FILE
    if experiment.training is None or experiment.training.engine != "megatron":
        return []
    refusal = launch_rows.get_refusal(experiment.training.options)
    if refusal is not None:
        print(f"LEFT OUT the launch rows: {refusal}", flush=True)
        return []
    if experiment.hardware.machine_profile is None:
        print("LEFT OUT the launch rows: hardware.machine_profile is unset", flush=True)
        return []
    profile = read_machine_profile(experiment, (out,))
    gpu_model = profile.list_rank_gpu_models(experiment.rank_gpus)[0]
    with tempfile.TemporaryDirectory() as work:
        engine, firing = training_firings(experiment, profile, Path(work))[0]
        micro_batch_rows, _ = firing.batch.groups()[0]
        traced = engine.trace(micro_batch_rows)
    _, operations, _ = read_operations(traced, engine, firing.loads)[0]
    rows, lines = launch_rows.build_rows(
        json.loads(path.read_text(encoding="utf-8")), operations, profile.host_profile(gpu_model)
    )
    for line in lines:
        print(line, flush=True)
    return rows


def category_rows(units: list[tuple], targets: tuple) -> list[tuple]:
    """`units` (engine, mechanism, resource, unit, value) as category rows (category, framework,
    unit, value): a leaf's `<m>_call` row in its target's category at the call's unit, its `<m>` row
    at the count's (`targets.Target.category`); the rows of several leaves on one key add, as a step
    pays each. A row of no target with a category is left out, an UNCATEGORIZED line each."""
    keys = {}
    for target in targets:
        for each in (target, *target.calls):
            if each.category is not None and each.mechanism is not None:
                category, call_unit, count_unit = each.category
                keys[(each.engine, f"{each.mechanism}_call")] = (category, each.engine, call_unit)
                keys[(each.engine, each.mechanism)] = (category, each.engine, count_unit)
    values = {}
    for engine, mechanism, resource, _unit, value in units:
        key = keys.get((engine, mechanism))
        if key is None:
            print(f"UNCATEGORIZED {engine} {mechanism} {resource}", flush=True)
            continue
        values[key] = values.get(key, 0.0) + value
    return [(*key, value) for key, value in values.items()]


def role_resource(role: str, roles: tuple) -> str:
    """The resource of a process role: the first (part of a role name, resource) of `roles` whose
    part it holds, else the role."""
    for part, resource in roles:
        if part in role:
            return resource
    return role


def _count_unit(engine: str, mechanism: str, targets: tuple, units: dict) -> str:
    for target in targets:
        for each in (target, *target.calls):
            if (each.engine, each.mechanism) == (engine, mechanism):
                if each.moves_tensors:
                    return "byte"
                return units.get(each.count_reader.__name__, "byte")
    return "byte"


def closure_units(calibration, targets: tuple, roles: tuple, units: dict) -> list[tuple]:
    """A leaf's terms (`closure.Terms`) as profile rows on its role's resource, each beside the role
    that measured it: `<m>_call` ns a call, `<m>` ns a count unit, each when the leaf has it; a
    looped target's call less its loop is its `<m>_call` leaf (`targets.Target.loop`), and its
    loop's fixed part is added to that row. A device-wait leaf (`Calibration.waits`) is never a row.
    `targets`: the hooked real execution's (`host_spans.targets`), `roles` its (`role_resource`),
    `units` its count readers' units by name (`count_units`)."""
    rows = []
    for (engine, mechanism, role), terms in sorted(calibration.terms.items()):
        resource = role_resource(role, roles)
        if terms.per_call_ns is not None:
            name = mechanism if mechanism.endswith("_call") else f"{mechanism}_call"
            per_call_ns = terms.per_call_ns
            earlier = [
                row
                for row in rows
                if row[:4] == (engine, name, resource, "call") and row[5] == role
            ]
            for row in earlier:
                rows.remove(row)
                per_call_ns += row[4]
            rows.append((engine, name, resource, "call", per_call_ns, role))
        if terms.per_unit_ns is not None:
            unit = f"{_count_unit(engine, mechanism, targets, units)}"
            rows.append((engine, mechanism, resource, unit, terms.per_unit_ns, role))
    return rows


def merge_profile_rows(profile: Path, rows: list[tuple]) -> None:
    """`rows` (category, framework, unit, value) written into the category table `profile`, a new
    one when it is absent: a key's row replaced where it stands, a new key appended, every other row
    kept; a ROW line each, then a WROTE line. No row writes no file, and prints so."""
    import csv as csv_module

    if not rows:
        print(
            f"WROTE no row to {profile}: no function that this execution called has a host "
            "category",
            flush=True,
        )
        return
    lines = []
    if Path(profile).exists():
        with open(profile) as handle:
            lines = list(csv_module.DictReader(handle))
    columns = ["category", "framework", "unit", "value"]
    for category, framework, unit, value in rows:
        line = {
            "category": category,
            "framework": framework,
            "unit": unit,
            "value": repr(float(value)),
        }
        keys = [(each["category"], each["framework"], each["unit"]) for each in lines]
        if (category, framework, unit) in keys:
            lines[keys.index((category, framework, unit))] = line
        else:
            lines.append(line)
        print(f"ROW {category},{framework},{unit},{line['value']}", flush=True)
    with open(profile, "w", newline="") as handle:
        writer = csv_module.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    print(f"WROTE {profile} rows {len(rows)}", flush=True)


def merged_units(runs) -> list[tuple]:
    """`runs` [(source, rows)] merged keyed (engine, mechanism, resource): the first source's row of
    a key kept, a MERGE line a dropped one; a key twice in one source (two roles on one resource) is
    refused, both rows kept so `print_profile` fails the duplicate."""
    kept = {}
    duplicates = []
    for source, rows in runs:
        seen = {}
        for row in rows:
            key = row[:3]
            if key in seen:
                print(
                    f"DUPLICATE {' '.join(key)} in {source}: {seen[key]:.6g} and {row[4]:.6g}, "
                    f"refused"
                )
                duplicates.append(row)
                continue
            seen[key] = row[4]
            if key in kept:
                first_source, first = kept[key]
                print(
                    f"MERGE {' '.join(key)} kept {first_source} {first[4]:.6g} dropped {source} "
                    f"{row[4]:.6g}"
                )
                continue
            kept[key] = (source, row)
    return [row for _source, row in kept.values()] + duplicates


def gap_class(gap) -> str:
    """wait: a span that awaits other processes, never a unit; busy_outer: an outer span whose worst
    instance entered with the stream busy and left it idle (its gap is a device wait); host_gap: the
    rest, the one class the GAP rule judges."""
    if gap.kind == "wait":
        return "wait"
    if gap.waited:
        return "busy_outer"
    return "host_gap"


def gap_rule(
    mode: str, calibration, read_targets: frozenset
) -> list[tuple[str, float, float, float, bool]]:
    """The host_gap keys' (name, worst share, gap over every instance, resolution floor, judged):
    judged on a span the simulation reads (`read_targets`) and on a gap over `judged_gap_s` a
    simulation; the floor is the key's instrumented items × `resolution_s_per_item`."""
    rows = []
    for (role, target), gap in sorted(calibration.gaps.items()):
        if gap_class(gap) != "host_gap":
            continue
        judged = target in read_targets or gap.total_gap_s > judged_gap_s
        rows.append(
            (
                f"{mode} {role} {target}",
                gap.share,
                gap.total_gap_s,
                gap.items * resolution_s_per_item,
                judged,
            )
        )
    return rows


def print_classes(mode: str, calibration, counts) -> None:
    """A CLASS line a key that fails, or failed before wait and busy_outer left the GAP rule: its
    class, its seconds over the simulation and their share of the simulation's host seconds (every
    leaf's and every host_gap's)."""
    leaf_ns = defaultdict(int)
    for span in calibration.spans:
        if span.kind == "leaf":
            leaf_ns[(span.engine, span.mechanism, span.role)] += span.ns
    host_s = sum(leaf_ns.values()) / 1e9
    host_s += sum(
        gap.total_gap_s for gap in calibration.gaps.values() if gap_class(gap) == "host_gap"
    )
    for key, kind, seconds in _class_rows(calibration, counts, leaf_ns):
        if seconds is None:
            print(f"CLASS {mode} {key} {kind} seconds none share_of_host none")
            continue
        share = seconds / host_s if host_s else float("inf")
        print(f"CLASS {mode} {key} {kind} seconds {seconds:.6g} share_of_host {share:.3g}")


def _class_rows(calibration, counts, leaf_ns: dict) -> list[tuple]:
    """(key, class, seconds) a failing key: a gap over `max_gap_share`, a waited leaf, a negative
    term, a count mismatch (seconds None), in that order."""
    from .frontend.host_spans.closure import max_gap_share

    rows = []
    for (role, target), gap in sorted(calibration.gaps.items()):
        if gap.share > max_gap_share:
            rows.append((f"{role},{target}", gap_class(gap), gap.total_gap_s))
    waited_ns = defaultdict(int)
    for span in calibration.busy:
        waited_ns[(span.engine, span.mechanism, span.role)] += span.ns
    for key, ns in sorted(waited_ns.items()):
        rows.append((",".join(key), "busy", ns / 1e9))
    for key, terms in sorted(calibration.terms.items()):
        if (terms.per_call_ns or 0) < 0 or (terms.per_unit_ns or 0) < 0:
            rows.append((",".join(key), "negative", leaf_ns[key] / 1e9))
    for engine, name, derived, seen in counts:
        if seen is not None and seen != derived:
            rows.append((f"{engine},{name}", "count", None))
    return rows


def empty_span_ns(spans_dir: Path) -> list[float]:
    """The empty span's ns each hooked process's overhead line measured."""
    import json as json_module

    values = []
    for path in sorted(spans_dir.glob("spans.*.jsonl")):
        with open(path) as handle:
            first = json_module.loads(handle.readline() or "{}")
        if first.get("kind") == "overhead":
            values.append(first["empty_span_ns"])
    return values


def torch_threads(spans_dir: Path) -> dict[str, set[int]]:
    """The torch thread counts the hooked processes' overhead lines carry, by role."""
    threads = {}
    for path in sorted(spans_dir.glob("spans.*.jsonl")):
        with open(path) as handle:
            for text in handle:
                if '"torch_threads"' not in text:
                    continue
                line = json.loads(text)
                threads.setdefault(line["role"], set()).add(line["torch_threads"])
    return threads


def machine_benchmarks() -> list[tuple]:
    """The machine rates in a process of their own on one GPU, so their CUDA context is gone before
    the hooked engine starts."""
    import subprocess

    command = [sys.executable, "-m", "ultrasim.frontend.host_spans.benchmarks"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if process.wait():
        raise ValueError(f"the benchmarks exited {process.returncode}: {''.join(lines)[-3000:]}")
    rows = []
    for line in lines:
        if line.startswith("READING "):
            _, mechanism, resource, unit, value, _spread = line.split()
            rows.append(("machine", mechanism, resource, unit.replace("_", " "), float(value)))
    return rows


def same_mechanism_predicts(units: list[tuple], machine: list[tuple]) -> list[tuple]:
    """PREDICT's pairs: a benchmark against the simulation's leaf of the same mechanism
    (`same_mechanism_pairs`), each (engine, mechanism, resource, error) with error = |leaf −
    benchmark| ÷ benchmark; a pair the simulation lacks is left out."""
    by_key = {row[:3]: row[4] for row in units}
    bench = {row[1]: row[4] for row in machine}
    rows = []
    for mechanism, leaf in same_mechanism_pairs:
        if mechanism in bench and leaf in by_key:
            rows.append((*leaf, abs(by_key[leaf] - bench[mechanism]) / bench[mechanism]))
    return rows


def print_busy(mode: str, calibration, roles: tuple) -> None:
    """A BUSY line, information only, a leaf with calls that may have waited on the device in their
    own time (`Calibration.busy`) and a device-wait leaf (`Calibration.waits`): which calls its unit
    stands on.
    """
    waited = defaultdict(int)
    for span in calibration.busy:
        waited[(span.engine, span.mechanism, span.role)] += 1
    for key in sorted(set(waited) | set(calibration.waits)):
        engine, mechanism, role = key
        basis = "its unit over its calls that did not wait"
        if key in calibration.waits:
            basis = "every call waited: a device wait, no unit"
        print(
            f"BUSY {mode} {engine} {mechanism} {role_resource(role, roles)} waited {waited[key]}: "
            f"{basis}"
        )


def print_shared_resources(mode: str, calibration, roles: tuple) -> None:
    """A ROLES line a key whose leaves ran in processes of two or more roles on one resource
    (`merged_units` refuses such a row the simulation reads)."""
    shared = defaultdict(set)
    for engine, mechanism, role in calibration.terms:
        shared[(engine, mechanism, role_resource(role, roles))].add(role)
    for (engine, mechanism, resource), names in sorted(shared.items()):
        if len(names) > 1:
            print(f"ROLES {mode} {engine} {mechanism} {resource} {' '.join(sorted(names))}")
