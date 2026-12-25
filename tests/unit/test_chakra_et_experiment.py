# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A chakra_et experiment: its rank files `<prefix>.<r>.et` found for each GPU of its topology or
refused, its simulation equal to the same traces simulated directly."""

import json

import pytest

from tests.builders import chakra_et_experiment, mesh_machine, send_pair_nodes
from ultrasim.chakra_et_experiment import kernel_config, run_resolved, trace_paths
from ultrasim.engine import Traces
from ultrasim.engine import run_resolved as run_traces
from ultrasim.engine.flow.engine import FlowLauncher
from ultrasim.experiment import Experiment

pytestmark = pytest.mark.cpu_only


def _experiment(tmp_path, gpu_count: int, rank_count: int) -> Experiment:
    """A chakra_et experiment on `mesh_machine(gpu_count)` whose prefix names the files of
    `rank_count` ranks, `tmp_path`/traces/trace.<r>.et."""
    return chakra_et_experiment(
        tmp_path, mesh_machine(gpu_count), send_pair_nodes(1_000, rank_count=rank_count)
    )


def test_trace_paths_rank_order(tmp_path):
    experiment = _experiment(tmp_path, 3, 3)

    paths = trace_paths(experiment, kernel_config(experiment))

    assert paths == [tmp_path / "traces" / f"trace.{rank}.et" for rank in range(3)]


def test_chakra_et_rejects_missing_file(tmp_path):
    experiment = _experiment(tmp_path, 3, 3)
    (tmp_path / "traces" / "trace.1.et").unlink()

    with pytest.raises(ValueError, match="trace.1.et"):
        Traces.from_experiment(experiment)


def test_chakra_et_rejects_extra_file(tmp_path):
    experiment = _experiment(tmp_path, 3, 3)
    (tmp_path / "traces" / "trace.5.et").write_bytes(b"")

    with pytest.raises(ValueError, match="trace.5.et"):
        Traces.from_experiment(experiment)


@pytest.mark.parametrize(("gpu_count", "rank_count"), [(4, 3), (2, 3)])
def test_chakra_et_rejects_other_rank_count(tmp_path, gpu_count, rank_count):
    experiment = _experiment(tmp_path, gpu_count, rank_count)

    with pytest.raises(ValueError, match=f"has {gpu_count} GPUs"):
        Traces.from_experiment(experiment)


def test_experiment_rejects_traces_section(tmp_path):
    declared = _experiment(tmp_path, 2, 2).to_dict()
    declared["traces"] = declared.pop("chakra_et")

    with pytest.raises(ValueError, match="exactly one of"):
        Experiment.from_dict(declared)


def test_run_resolved_equals_traces_path(tmp_path):
    experiment = _experiment(tmp_path, 2, 2)
    out, direct_out = tmp_path / "out", tmp_path / "direct"

    run_resolved(experiment, out, FlowLauncher())
    run_traces(Traces.from_experiment(experiment), direct_out, FlowLauncher())

    assert Experiment.from_yaml(out / "experiment.resolved.yaml") == experiment
    assert json.loads((out / "metrics.json").read_text()) == json.loads(
        (direct_out / "metrics.json").read_text()
    )
