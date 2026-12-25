# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A chakra_et experiment: its Chakra trace files, `<prefix>.<r>.et` for each GPU r of
`hardware.machine.topology`, read with a missing or an extra one refused before anything is
simulated; its `hardware` as the config its one program executes on. Its output directory holds
`experiment.resolved.yaml` and what its `Traces` writes (`ultrasim.engine.run_resolved`). Imports no
framework.
"""

from __future__ import annotations

import glob
import json
import re
import shutil
import tempfile
from pathlib import Path

from .experiment import Experiment, build_hardware_config
from .result import Result


def trace_paths(experiment: Experiment, config) -> list[Path]:
    """Rank r's file `<prefix>.<r>.et` for each rank of the GPU count of `config`'s topology
    (`kernel_config(experiment)`). Refused, by path, when one is missing, and when a file
    `<prefix>.<n>.et` with n at or above that count lies beside them."""
    prefix = experiment.chakra_et.prefix
    rank_count = config.physical_topology.gpu_count
    paths = [Path(f"{prefix}.{rank}.et") for rank in range(rank_count)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(
            f"chakra_et.prefix {prefix}: hardware.machine.topology has {rank_count} GPUs, and "
            f"no trace file {missing} exists"
        )
    numbered = re.compile(re.escape(prefix) + r"\.(\d+)\.et")
    extra = sorted(
        name
        for name in glob.glob(glob.escape(prefix) + ".*.et")
        if (match := numbered.fullmatch(name)) and int(match.group(1)) >= rank_count
    )
    if extra:
        raise ValueError(
            f"chakra_et.prefix {prefix}: hardware.machine.topology has {rank_count} GPUs, ranks 0 "
            f"to {rank_count - 1}, and the trace files {extra} name a rank beyond them"
        )
    return paths


def kernel_config(experiment: Experiment):
    """The `SimConfig` the experiment's program executes on, which its cubin is built from."""
    from .engine.config.sim_config import SimConfig

    return SimConfig.from_dict(build_hardware_config(experiment.hardware), Path("hardware.machine"))


def run_resolved(experiment: Experiment, out: Path, launcher, flows: bool = False) -> Result:
    """One resolved chakra_et experiment, its `experiment.resolved.yaml` written and its program
    executed by `launcher` as its `Traces` (`ultrasim.engine.run_resolved`); the config reaches it
    as a file, which a sweep's launcher sends by its path."""
    from .engine import Traces
    from .engine import run_resolved as run_traces
    from .engine.config.sim_config import SimConfig
    from .engine.lowering.chakra import read_traces

    workload = read_traces(trace_paths(experiment, kernel_config(experiment)))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiment.resolved.yaml").write_text(experiment.to_yaml(), encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="ultrasim-chakra-et-"))
    try:
        path = work / "config.json"
        path.write_text(json.dumps(build_hardware_config(experiment.hardware)), encoding="utf-8")
        return run_traces(Traces(workload, SimConfig.from_path(path)), out, launcher, flows)
    finally:
        shutil.rmtree(work, ignore_errors=True)
