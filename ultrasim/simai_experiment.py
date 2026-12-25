# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A simai experiment: its SimAI workload file, read into the `OpGraph` of its one program
(`ultrasim.frontend.simai`), with a missing file or an `all_gpus` that is not the GPU count of
`hardware.machine.topology` refused before anything is simulated; its `hardware` as the config the
program executes on. Its output directory holds `experiment.resolved.yaml` and what its `Traces`
writes (`ultrasim.engine.run_resolved`). Imports no framework.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from .experiment import Experiment, build_hardware_config
from .result import Result


def kernel_config(experiment: Experiment):
    """The `SimConfig` the experiment's program executes on, which its cubin is built from, read
    after every refusal of `read_workload`."""
    from .engine.config.sim_config import SimConfig

    declared = build_hardware_config(experiment.hardware)
    config = SimConfig.from_dict(declared, Path("hardware.machine"))
    read_workload(experiment, config)
    return config


def read_workload(experiment: Experiment, config):
    """The SimAI workload of `simai.workload`, refused when the file does not exist and when its
    `all_gpus` is not the GPU count of `config`'s topology."""
    from .frontend.simai import parse_workload

    path = experiment.simai.workload
    if not path.is_file():
        raise ValueError(f"simai.workload {path}: no such file")
    workload = parse_workload(path)
    gpu_count = config.physical_topology.gpu_count
    if workload.world_size != gpu_count:
        raise ValueError(
            f"simai.workload {path} declares all_gpus {workload.world_size}, and "
            f"hardware.machine.topology has {gpu_count} GPUs"
        )
    return workload


def read_op_graph(experiment: Experiment, config):
    """The `OpGraph` of the experiment's workload on `config` (`read_workload`)."""
    from .frontend.simai import build_op_graph

    return build_op_graph(read_workload(experiment, config))


def run_resolved(experiment: Experiment, out: Path, launcher, flows: bool = False) -> Result:
    """One resolved simai experiment, its `experiment.resolved.yaml` written and its program
    executed by `launcher` as its `Traces` (`ultrasim.engine.run_resolved`); the config reaches it
    as a file, which a sweep's launcher sends by its path."""
    from .engine import Traces
    from .engine import run_resolved as run_traces
    from .engine.config.sim_config import SimConfig

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiment.resolved.yaml").write_text(experiment.to_yaml(), encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="ultrasim-simai-"))
    try:
        path = work / "config.json"
        path.write_text(json.dumps(build_hardware_config(experiment.hardware)), encoding="utf-8")
        config = SimConfig.from_path(path)
        return run_traces(Traces(read_op_graph(experiment, config), config), out, launcher, flows)
    finally:
        shutil.rmtree(work, ignore_errors=True)
