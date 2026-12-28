# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tests.builders import config_file, nvswitch_machine
from ultrasim.engine.config.sim_config import SimConfig

pytestmark = pytest.mark.cpu_only


def test_sim_config_loads_machine_file(tmp_path):
    machine = nvswitch_machine(4)
    machine["topology"]["device_directory"] = "devices"

    config = SimConfig.from_path(config_file(tmp_path, machine, payload_mtu_bytes=1_500))
    topology = config.physical_topology

    assert config.payload_mtu_bytes == 1_500
    assert topology.gpu_count == 4
    assert json.loads(topology.text)["topology"]["device_directory"] == str(tmp_path / "devices")
    assert topology.path == tmp_path / "config.json"
    with pytest.raises(ValueError):
        SimConfig.from_path(config_file(tmp_path, machine, format="ultrasim.config.v0"))
    with pytest.raises(ValueError):
        SimConfig.from_path(config_file(tmp_path, machine, transport_profile="fixed_rate"))


def test_config_file_rejects_accelerator(tmp_path):
    machine = nvswitch_machine(2)
    machine["accelerator"] = machine.pop("accelerators")["H20"]

    with pytest.raises(ValueError, match="config.json: machine.accelerator .*accelerators"):
        SimConfig.from_path(config_file(tmp_path, machine))
