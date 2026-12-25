# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim.simulate`: a wrong input is refused before `out` is made; one item of a list fails
alone; one program takes the whole GPU unless a slot count is given."""

import pytest

import ultrasim
from tests.builders import chakra_et_experiment, mesh_machine, send_pair_nodes
from ultrasim.engine.simulation import launch_scheduler
from ultrasim.engine.simulation.slot_layout import EqualSlots, whole_gpu_layout

pytestmark = pytest.mark.cpu_only

_sweep = {"grid": {"hardware.network.payload_mtu_bytes": [1000, 2000]}}


def test_simulate_rejects_wrong_input(tmp_path):
    out = tmp_path / "out"
    swept = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000), sweep=_sweep)

    with pytest.raises(TypeError):
        ultrasim.simulate("x.yaml", out=out)
    with pytest.raises(ValueError):
        ultrasim.simulate(swept, out=out, flows=True)

    assert not out.exists()


def test_simulate_list_item_fails_alone(tmp_path):
    plain = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000))
    swept = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000), sweep=_sweep)
    (tmp_path / "traces" / "trace.1.et").unlink()

    result = ultrasim.simulate([plain, swept], out=tmp_path / "out")

    assert sorted(result.failed) == ["000"]
    assert sorted(result.runs) == ["001"]
    assert sorted(result.runs["001"].failed) == [
        "000-payload_mtu_bytes=1000",
        "001-payload_mtu_bytes=2000",
    ]
    assert result.failed_count() == 3


class _SchedulerOpenedError(Exception):
    pass


def _requested_layout(monkeypatch, experiment, out, **settings):
    """The slot layout `ultrasim.simulate` opens its launch scheduler with."""
    requested = []

    def start(_configs, _experiment_processes, layout=None, **_others):
        requested.append(layout)
        raise _SchedulerOpenedError

    monkeypatch.setattr(launch_scheduler, "start_launch_scheduler", start)
    with pytest.raises(_SchedulerOpenedError):
        ultrasim.simulate(experiment, out=out, **settings)
    return requested[0]


def test_one_program_takes_whole_gpu(tmp_path, monkeypatch):
    experiment = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000))

    assert _requested_layout(monkeypatch, experiment, tmp_path / "out") == whole_gpu_layout


def test_slot_count_overrides_whole_gpu(tmp_path, monkeypatch):
    experiment = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000))

    layout = _requested_layout(monkeypatch, experiment, tmp_path / "out", slots_per_gpu=4)

    assert layout == EqualSlots(4)
