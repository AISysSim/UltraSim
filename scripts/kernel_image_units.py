# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The kernel-image units of the serving engine's non-torch memory (`kernel_image_bytes`): the
device bytes the first launch of an op directory's call adds in a fresh process, the load of its GPU
kernels' modules, measured with the profiler's replays and no vLLM engine.

    python -m scripts.kernel_image_units --input examples/<kind>/<name>.yaml \\
        [--input ...] [--skip <op directory>,...]

An experiment's op calls are those its serving engine can reach (`price_reachable_op_calls`, every
call kept by an `UnprofiledOpCallRecorder` over an empty table), each op directory at its first
call.
`--skip` names op directories already on record. Each op directory runs in a fresh process: CUDA
init, its call's replay built (`profiler.build_op_call_replay`), non-torch bytes read (device used
by `cudaMemGetInfo`, as vLLM reads it, less torch's reserved bytes), one call, read again. Each op
directory prints `OP_DIRECTORY <i>/<n> <op directory> <bytes> replay_bytes=<growth while its replay
was built>`, and the last line is `UNITS {op directory: bytes}`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys

from ultrasim.frontend.compute_modeling.profiler import UnprofiledOpCall


def list_first_op_calls(path: str) -> tuple[dict, dict, dict]:
    """({op directory: its first call}, the model's config, the scheduler limits) of the serving
    instance of the experiment at `path`."""
    from ultrasim.experiment import Experiment
    from ultrasim.frontend.compute_modeling import profiler
    from ultrasim.frontend.compute_modeling.pricing import ProfilingTable
    from ultrasim.frontend.serving.experiment import model_config
    from ultrasim.frontend.serving.vllm.engine import VllmEngine
    from ultrasim.frontend.serving.vllm.reachable_calls import price_reachable_op_calls
    from ultrasim.machine_profile import MachineProfile

    experiment = Experiment.from_yaml(path)
    hardware = experiment.hardware
    engine = VllmEngine(
        experiment, MachineProfile.from_path(hardware.machine_profile, hardware.calibrations)
    )
    recorder = profiler.UnprofiledOpCallRecorder(ProfilingTable())
    engine.step_pricer.op_call_pricer = recorder
    price_reachable_op_calls(engine)
    directory_to_call = {}
    for call in recorder.list_unprofiled_op_calls():
        directory_to_call.setdefault(call.op_directory, call)
    model = profiler.hf_config(str(model_config(experiment.model)))
    return directory_to_call, model, profiler.get_scheduler_limits(engine.vllm_config)


def measure_first_launch_bytes(call: UnprofiledOpCall, model: dict, scheduler_limits: dict):
    """(the first call's growth, the replay build's growth) of `call`, in this process."""
    import torch

    from scripts.non_torch_units import non_torch_bytes
    from ultrasim.frontend.compute_modeling import profiler

    profiler.configure_replays(model, scheduler_limits)
    device = torch.device("cuda", 0)
    torch.zeros(1, device=device)
    context = non_torch_bytes(device)
    replay = profiler.build_op_call_replay(call)
    built = non_torch_bytes(device)
    replay()
    launched = non_torch_bytes(device)
    return launched - built, built - context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--skip", default="")
    parser.add_argument("--call", help="one op call's JSON, measured in this process")
    arguments = parser.parse_args()
    if arguments.call:
        held = json.loads(arguments.call)
        call = UnprofiledOpCall(**{**held["call"], "modes": frozenset(held["call"]["modes"])})
        launch, built = measure_first_launch_bytes(call, held["model"], held["scheduler_limits"])
        print(f"BYTES {launch} {built}", flush=True)
        return
    tasks = {}
    for path in arguments.input:
        directory_to_call, model, scheduler_limits = list_first_op_calls(path)
        print(f"INPUT {path} op_directories {sorted(directory_to_call)}", flush=True)
        for directory, call in directory_to_call.items():
            if directory not in arguments.skip.split(","):
                tasks.setdefault(directory, (call, model, scheduler_limits))
    units = {}
    for index, (directory, (call, model, scheduler_limits)) in enumerate(
        sorted(tasks.items()), start=1
    ):
        held = {
            "call": {**dataclasses.asdict(call), "modes": sorted(call.modes)},
            "model": model,
            "scheduler_limits": scheduler_limits,
        }
        command = [sys.executable, "-m", "scripts.kernel_image_units", "--call", json.dumps(held)]
        output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
        launch, built = map(int, output.split("BYTES ")[-1].split())
        units[directory] = launch
        print(
            f"OP_DIRECTORY {index}/{len(tasks)} {directory} {launch} replay_bytes={built}",
            flush=True,
        )
    print(f"UNITS {json.dumps(units, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
