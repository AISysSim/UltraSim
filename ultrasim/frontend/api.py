# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving or training `Experiment` run into its output directory: `experiment.resolved.yaml`,
`metrics.json`, `breakdown.md` and, for a serving simulation, `timeline.jsonl` (`run_resolved`, as
`ultrasim.kinds` runs it). A custom torch model traced into a `Traces` (`trace`)."""

from __future__ import annotations

from pathlib import Path

from ultrasim.experiment import Experiment
from ultrasim.machine_profile import (
    CALIBRATE_HINT,
    CALLER_PRICER_HINT,
    MachineProfile,
    build_gpu_model_to_ranks,
)
from ultrasim.result import Result


def run_resolved(experiment: Experiment, out: Path, launcher) -> Result:
    """One resolved serving or training experiment run into `out`, its programs executed by
    `launcher`, its metrics holding `calibrated` and `unmeasured_points`;
    `warn_uncalibrated` prints a line first for each GPU model of its ranks that no calibration run
    holds. Raises `ValueError` for a serving experiment on a machine of several GPU models."""
    from .compute_capability import parse_compute_capability, set_compute_capability
    from .serving.experiment import run_serving
    from .training.experiment import run_training

    profile = machine_profile(experiment)
    if experiment.serving is not None:
        profile.get_rank_gpu_model(range(experiment.hardware.gpus))
    gpu_model_to_ranks = build_gpu_model_to_ranks(
        profile.list_rank_gpu_models(experiment.rank_gpus)
    )
    (out / "experiment.resolved.yaml").write_text(experiment.to_yaml(), encoding="utf-8")
    set_compute_capability(
        parse_compute_capability(profile.accelerator(next(iter(gpu_model_to_ranks)))),
        does_trace_vllm=experiment.serving is not None,
    )
    warn_uncalibrated(profile, gpu_model_to_ranks)
    if experiment.serving is not None:
        return Result(out, run_serving(experiment, profile, out, launcher))
    return Result(out, run_training(experiment, profile, out, launcher))


def machine_profile(experiment: Experiment) -> MachineProfile:
    """The machine profile `hardware` names, with its calibrations."""
    if experiment.hardware.machine_profile is None:
        raise ValueError("hardware.machine_profile is unset; detection is not carried yet")
    return MachineProfile.from_path(
        experiment.hardware.machine_profile, experiment.hardware.calibrations
    )


def kernel_config(experiment: Experiment):
    """The config a resolved experiment's programs execute on less the `serving` section, which no
    cubin reads: the machine whole for serving, cut to `training.gpus` for training. Their cubin
    is built from it alone, so it is read here without a framework. Raises `ValueError` for a
    serving experiment on a machine of several GPU models (`MachineProfile.get_rank_gpu_model`)."""
    from ultrasim.engine.config.sim_config import SimConfig, config_format

    profile = machine_profile(experiment)
    if experiment.serving is None:
        declared = profile.sim_config(experiment.training.gpus)
    else:
        profile.get_rank_gpu_model(range(experiment.hardware.gpus))
        declared = {"format": config_format, **profile.config()}
    return SimConfig.from_dict(declared, profile.path / "machine.json")


def warn_uncalibrated(machine: MachineProfile, gpu_model_to_ranks: dict[str, list[int]]) -> None:
    """One `WARNING` line for each GPU model of a simulation's ranks (`gpu_model_to_ranks`) that no
    calibration run of `machine` holds: its op call times are datasheet estimates, or those of the
    pricer `machine` was given for it."""
    for gpu_model, ranks in gpu_model_to_ranks.items():
        if not machine.is_calibrated(gpu_model):
            hint = CALLER_PRICER_HINT if gpu_model in machine.pricers else CALIBRATE_HINT
            print(f"WARNING {hint.format(gpu_model=gpu_model, rank=ranks[0])}", flush=True)


def trace(
    *,
    machine: MachineProfile,
    world_size: int,
    rank: int = 0,
    model=None,
    device="cpu",
):
    """Record a custom torch model's step as rank `rank` of `world_size` on `machine`'s first
    `world_size` GPUs, as a `with` block (`with ultrasim.trace(...) as traces:`) or a decorator on
    the step (each call returns a `Traces`); `model`, built outside on the meta device, runs on fake
    tensors on `device` (`tracing.record`). Every operation the block runs on the device is
    recorded, in a module or not: the block is the step that is simulated. A `world_size` above the
    machine's GPUs is refused. `warn_uncalibrated` prints a line first for each GPU model of the
    GPUs that no calibration run holds. `rank` is the recorded rank; `device` is the fake tensors'
    device. The pricer of each rank's GPU model (`MachineProfile.build_pricer`) gives each of its
    operations its time on the device, its host time and its scratch bytes. Returns the object that
    is the `with` block or the decorator. Raises `MissingExtraError` (an `ImportError`) when the
    `serving` and `training` extras' frameworks are both absent, and `ValueError` for a `world_size`
    above the machine's GPUs; the end of the block, or the decorated step, raises `ValueError` for a
    value that a caller's pricer may not return (`ultrasim.Pricer`), and `NotImplementedError` for a
    recording with a compiled region."""
    from . import require

    require("serving", "training")
    from .tracing import Tracing

    tracing = Tracing(machine, world_size, rank, model, device, is_block_code_recorded=True)
    warn_uncalibrated(machine, build_gpu_model_to_ranks(tracing.rank_gpu_models))
    return tracing
