# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A machine profile: the first calibration holding a file serves it and every calibration's runs
make the GPU's profiling table, each GPU node has the GPU model it names, a server composes and cuts
into a config, memory units come from the default calibration when its own holds none."""

import json

import pytest

from tests.builders import calibration_directory, h20_accelerator, machine_profile_dir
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
    assert unlisted.is_calibrated("H20")
    # no run holds another GPU: each of its calls is priced by estimate
    assert profile.list_profiling_runs("b200") == ()


def test_machine_profile_uncalibrated_without_run(tmp_path, monkeypatch):
    default_calibration = fake_data_dir(monkeypatch, tmp_path) / "calibrations" / "h20-node"
    calibration_directory(
        default_calibration.parent, "h20-node", {"operators/h20/converted/aten.mm/points.csv": "x"}
    )
    machine = machine_profile_dir(
        tmp_path, accelerators={"H20": h20_accelerator, "B200": h20_accelerator}
    )
    profile = MachineProfile.from_path(machine)

    assert profile.is_calibrated("H20")
    assert not profile.is_calibrated("B200")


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


# the machine of two GPU models: GPUs 0 and 1 on server 0 are H20s, 2 and 3 on server 1 H100s
_MIXED = {
    "gpu_count": 4,
    "server_count": 2,
    "accelerators": {
        "H20": h20_accelerator,
        "H100": {**h20_accelerator, "gpu_memory_bytes": 85899345920, "eager_kernel_gap_ns": 900.0},
    },
    "gpu_types": ["H20", "H20", "H100", "H100"],
}


def _rewrite_machine(directory, change) -> None:
    """`directory`/machine.json with `change` applied to its mapping."""
    path = directory / "machine.json"
    declared = json.loads(path.read_text(encoding="utf-8"))
    change(declared)
    path.write_text(json.dumps(declared), encoding="utf-8")


def test_gpu_model_follows_rank_node(tmp_path):
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path, **_MIXED))

    assert profile.list_rank_gpu_models([2, 0, 3, 1]) == ["H100", "H20", "H100", "H20"]
    assert profile.list_rank_gpu_models([0, 2]) == ["H20", "H100"]
    assert profile.get_rank_gpu_model([3, 2]) == "H100"
    h20, h100 = profile.accelerator("H20"), profile.accelerator("H100")
    assert (h20["gpu_memory_bytes"], h100["gpu_memory_bytes"]) == (102010781696, 85899345920)
    assert (h20["eager_kernel_gap_ns"], h100["eager_kernel_gap_ns"]) == (1000.0, 900.0)


def test_one_gpu_model_needs_no_gpu_type(tmp_path):
    directory = machine_profile_dir(tmp_path, gpu_types=[None, None])

    profile = MachineProfile.from_path(directory)

    assert profile.list_rank_gpu_models([1, 0]) == ["H20", "H20"]
    # a machine composed of two copies of the one server
    assert profile.list_rank_gpu_models([0, 1, 2, 3]) == ["H20"] * 4


def test_unnamed_accelerator_is_not_read(tmp_path):
    accelerators = {"H20": h20_accelerator, "H100": {}}

    profile = MachineProfile.from_path(machine_profile_dir(tmp_path, accelerators=accelerators))

    assert profile.get_rank_gpu_model([0, 1]) == "H20"


def test_ranks_reject_several_gpu_models(tmp_path):
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path, **_MIXED))

    with pytest.raises(ValueError, match=r"several GPU models \['H100', 'H20'\]"):
        profile.get_rank_gpu_model([2, 0])


def test_ranks_reject_unknown_gpu(tmp_path):
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path, **_MIXED))

    with pytest.raises(ValueError, match=r"GPUs \[7\]"):
        profile.list_rank_gpu_models([0, 7])


def test_accelerator_rejects_missing_fields(tmp_path):
    accelerator = {**h20_accelerator}
    del accelerator["eager_kernel_gap_ns"], accelerator["peak_tflops_mm"]
    directory = machine_profile_dir(tmp_path, accelerators={"H20": accelerator})

    with pytest.raises(ValueError, match=r"lacks \['peak_tflops_mm', 'eager_kernel_gap_ns'\]"):
        MachineProfile.from_path(directory).accelerator("H20")


@pytest.mark.parametrize(
    ("gpu_types", "message"),
    [
        pytest.param(["H20", "B200"], "GPU node 1.*'B200'.*no entry", id="no-entry"),
        pytest.param(["H20", None], "GPU node 1 has no gpu_type", id="no-gpu-type"),
    ],
)
def test_machine_rejects_unresolved_gpu_node(tmp_path, gpu_types, message):
    accelerators = {"H20": h20_accelerator, "H100": h20_accelerator}
    directory = machine_profile_dir(tmp_path, accelerators=accelerators, gpu_types=gpu_types)

    with pytest.raises(ValueError, match=message):
        MachineProfile.from_path(directory)


def _write_single_accelerator(declared: dict) -> None:
    declared["machine"]["accelerator"] = declared["machine"].pop("accelerators")["H20"]


def _write_top_level_gap(declared: dict) -> None:
    accelerator = declared["machine"]["accelerators"]["H20"]
    declared["eager_kernel_gap_ns"] = accelerator.pop("eager_kernel_gap_ns")


def _remove_accelerators(declared: dict) -> None:
    del declared["machine"]["accelerators"]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        pytest.param(_write_single_accelerator, "machine.accelerator ", id="one-accelerator"),
        pytest.param(_write_top_level_gap, "eager_kernel_gap_ns", id="top-level-gap"),
        pytest.param(_remove_accelerators, "machine.accelerators", id="no-accelerators"),
    ],
)
def test_machine_rejects_other_accelerator_form(tmp_path, change, field):
    directory = machine_profile_dir(tmp_path)
    _rewrite_machine(directory, change)

    with pytest.raises(ValueError, match=field) as refusal:
        MachineProfile.from_path(directory)
    # the message gives the form to write
    assert '"accelerators": {"<gpu_type>": {' in str(refusal.value)
