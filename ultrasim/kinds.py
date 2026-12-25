# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Each kind of input `ultrasim.simulate` simulates, an Experiment by its kind and a `Traces`: how
its kernel config is read, with what it can refuse before anything is simulated; whether it runs in
a spawned process of its own; and how one resolved input runs into its output directory on a
launcher. The entry, the sweep and the command look a kind up here and branch on nothing else.
Imports no framework: a serving or training kind imports `ultrasim.frontend` when it is used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .engine import Traces
from .experiment import Experiment


@dataclass(frozen=True)
class Kind:
    """`kernel_config(item)`: the config the item's programs execute on, which their cubin is
    built from, read once whatever can be refused before a simulation is refused. `run_resolved(
    item, out, launcher, flows)`: one resolved item simulated into `out`, its programs executed by
    `launcher` (`simulate(workload, config, figures, trace_s)`); `flows` writes `flows.csv` where
    `writes_flows`. `own_process`: in a sweep or a list the item runs in a spawned process of its
    own, which its framework's state needs; else in a thread of the parent. `one_program`: the
    item is one program, so alone it takes the whole GPU where no slot count is given."""

    kernel_config: Callable
    run_resolved: Callable
    writes_flows: bool
    own_process: bool
    one_program: bool


def _framework_config(extra: str) -> Callable:
    def kernel_config(experiment: Experiment):
        from .frontend import require
        from .frontend.api import kernel_config as read

        config = read(experiment)
        training = experiment.training
        require("torchtitan" if training and training.engine == "torchtitan" else extra)
        return config

    return kernel_config


def _framework_run(experiment: Experiment, out: Path, launcher, flows: bool = False):
    from .frontend.api import run_resolved

    return run_resolved(experiment, out, launcher)


def _chakra_et_experiment_config(experiment: Experiment):
    from .chakra_et_experiment import kernel_config, trace_paths

    config = kernel_config(experiment)
    trace_paths(experiment, config)
    return config


def _chakra_et_experiment_run(experiment: Experiment, out: Path, launcher, flows: bool = False):
    from .chakra_et_experiment import run_resolved

    return run_resolved(experiment, out, launcher, flows)


def _simai_experiment_config(experiment: Experiment):
    from .simai_experiment import kernel_config

    return kernel_config(experiment)


def _simai_experiment_run(experiment: Experiment, out: Path, launcher, flows: bool = False):
    from .simai_experiment import run_resolved

    return run_resolved(experiment, out, launcher, flows)


def _traces_config(traces: Traces):
    traces.check_filled()
    return traces.config


def _traces_run(traces: Traces, out: Path, launcher, flows: bool = False):
    from .engine import run_resolved

    return run_resolved(traces, out, launcher, flows)


kinds = {
    "serving": Kind(_framework_config("serving"), _framework_run, False, True, False),
    "training": Kind(_framework_config("training"), _framework_run, False, True, False),
    "chakra_et": Kind(_chakra_et_experiment_config, _chakra_et_experiment_run, True, True, True),
    "simai": Kind(_simai_experiment_config, _simai_experiment_run, True, True, True),
}
traces_kind = Kind(_traces_config, _traces_run, True, False, True)


def input_kind(item) -> Kind:
    """The kind of `item`, an Experiment or a `Traces`; anything else is refused."""
    if isinstance(item, Traces):
        return traces_kind
    if isinstance(item, Experiment):
        return kinds[item.kind]
    raise TypeError(
        "ultrasim.simulate takes an Experiment, a Traces or a list of them, "
        f"not {type(item).__name__}"
    )
