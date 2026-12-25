# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A machine profile: the first calibration holding a file serves it and every calibration's runs
make the GPU's profiling table, a server composes and cuts into a config, memory units come from the
default calibration when its own holds none."""

import json

import pytest

from tests.builders import calibration_directory, machine_profile_dir
from tests.fakes import fake_data_dir
from ultrasim.machine_profile import MachineProfile

pytestmark = pytest.mark.cpu_only


def test_machine_profile_first_calibration(tmp_path):
    first = calibration_directory(
        tmp_path,
        "a",
        {
            "operators/h20/20260101T000000Z-aaaaaa/aten.mm/points.csv": "x",
            "non_torch_units.json": {"nccl_connect_bytes": {"2": 100}},
        },
    )
    second = calibration_directory(
        tmp_path,
        "b",
        {
            "operators/h20/20260201T000000Z-bbbbbb/aten.mm/points.csv": "y",
            "operators/h20/20260301T000000Z-cccccc/aten.mm/points.csv": "z",
            "host_costs.csv": "z",
        },
    )
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path), [first, second])

    # each calibration's runs newest first, the calibrations in the order listed
    assert profile.list_profiling_runs("H20")[:3] == (
        first / "operators/h20/20260101T000000Z-aaaaaa",
        second / "operators/h20/20260301T000000Z-cccccc",
        second / "operators/h20/20260201T000000Z-bbbbbb",
    )
    assert profile.calibrated("host_costs.csv") == second / "host_costs.csv"
    assert profile.nccl_connect_bytes == {2: 100}
    measured = machine_profile_dir(tmp_path / "measured", units={"nccl_connect_bytes": {"2": 100}})
    with pytest.raises(ValueError):
        MachineProfile.from_path(measured)


def test_machine_profile_lists_default_runs(tmp_path, monkeypatch):
    default_calibration = fake_data_dir(monkeypatch, tmp_path) / "calibrations" / "h20-node"
    calibration_directory(
        default_calibration.parent, "h20-node", {"operators/h20/converted/aten.mm/points.csv": "x"}
    )
    own = calibration_directory(
        tmp_path, "own", {"operators/h20/20260101T000000Z-aaaaaa/aten.mm/points.csv": "y"}
    )
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path), [own])
    unlisted = MachineProfile.from_path(machine_profile_dir(tmp_path / "bare"))

    assert profile.list_profiling_runs("h20") == (
        own / "operators/h20/20260101T000000Z-aaaaaa",
        default_calibration / "operators/h20/converted",
    )
    # the shipped runs are part of their GPU's table whether a calibration is listed or not, so
    # listing an unrelated calibration never decides whether an H20 reads measured times
    assert unlisted.list_profiling_runs("h20") == (default_calibration / "operators/h20/converted",)
    assert unlisted.is_calibrated
    # no run holds another GPU: each of its calls is priced by estimate
    assert profile.list_profiling_runs("b200") == ()


def test_machine_profile_uncalibrated_without_run(tmp_path, monkeypatch):
    default_calibration = fake_data_dir(monkeypatch, tmp_path) / "calibrations" / "h20-node"
    calibration_directory(
        default_calibration.parent, "h20-node", {"operators/h20/converted/aten.mm/points.csv": "x"}
    )
    other = machine_profile_dir(tmp_path / "b200")
    declared = json.loads((other / "machine.json").read_text(encoding="utf-8"))
    for node in declared["machine"]["topology"]["nodes"]:
        if node["type"] == "gpu":
            node["gpu_type"] = "B200"
    (other / "machine.json").write_text(json.dumps(declared), encoding="utf-8")

    assert not MachineProfile.from_path(other).is_calibrated


def test_sim_config_composes_servers(tmp_path):
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_link_count=2))

    config = profile.sim_config([0, 1, 2, 3])

    machine = config["machine"]
    assert [node["id"] for node in machine["topology"]["nodes"] if node["type"] == "gpu"] == [
        0,
        1,
        2,
        3,
    ]
    assert [node["id"] for node in machine["topology"]["nodes"] if node["type"] != "gpu"] == [4, 5]
    assert machine["metadata"]["num_nodes"] == 2
    assert machine["metadata"]["num_gpus"] == 4
    assert machine["metadata"]["astra_ns3"] == {
        "node_count": 6,
        "switch_count": 2,
        "link_count": 8,
    }
    with pytest.raises(ValueError):
        profile.sim_config([0, 1, 2])


def test_sim_config_renumbers_cut(tmp_path):
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_link_count=2))

    machine = profile.sim_config([1])["machine"]

    assert [(node["id"], node["type"]) for node in machine["topology"]["nodes"]] == [
        (0, "gpu"),
        (1, "nvswitch"),
    ]
    assert [(link["src"], link["dst"]) for link in machine["topology"]["links"]] == [(0, 1), (0, 1)]
    assert machine["metadata"]["astra_ns3"]["link_count"] == 2
    assert machine["metadata"]["num_gpus"] == 1


def test_memory_units_from_default(tmp_path, monkeypatch):
    data = fake_data_dir(monkeypatch, tmp_path)
    units = {"non_torch_units.json": {"nccl_connect_bytes": {"2": 100}}}
    calibration_directory(data, "calibrations/h20-node", units)
    directory = machine_profile_dir(tmp_path)

    uncalibrated, measured = MachineProfile.from_path(directory).non_torch_units()

    assert uncalibrated.nccl_connect_bytes == {2: 100}
    assert measured is False
    own = MachineProfile.from_path(directory, [calibration_directory(tmp_path, "own", units)])
    assert own.non_torch_units() == (own, True)


def test_trainer_memory_from_default(tmp_path, monkeypatch):
    data = fake_data_dir(monkeypatch, tmp_path)
    calibration_directory(
        data,
        "calibrations/h20-node",
        {"non_torch_units.json": {"trainer_non_torch_bytes": 600}},
    )
    own = calibration_directory(
        tmp_path, "own", {"non_torch_units.json": {"trainer_non_torch_bytes": 500}}
    )
    without = calibration_directory(
        tmp_path, "without", {"non_torch_units.json": {"nccl_connect_bytes": {"2": 100}}}
    )
    directory = machine_profile_dir(tmp_path)

    def trainer_bytes(*calibrations):
        return MachineProfile.from_path(directory, calibrations).get_trainer_non_torch_bytes()

    assert trainer_bytes(own) == (500, True)
    assert trainer_bytes(without) == (600, False)
    assert trainer_bytes() == (600, False)
