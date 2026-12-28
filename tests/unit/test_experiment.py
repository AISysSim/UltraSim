# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The Experiment file: its mapping round-trips, an override sets a dotted key, an invalid field is
refused, a chakra_et or simai experiment's hardware is read as config content."""

from pathlib import Path

import pytest

from tests.builders import experiment_yaml, mesh_machine, serving_mapping
from ultrasim.experiment import Experiment, build_hardware_config

pytestmark = pytest.mark.cpu_only

_chakra_et_mapping = {
    "hardware": {"machine": mesh_machine(2), "network": {"payload_mtu_bytes": 1000}},
    "chakra_et": {"prefix": "traces/all_reduce"},
    "sweep": {"grid": {"hardware.network.payload_mtu_bytes": [1000, 4096]}},
}


def test_experiment_chakra_et_round_trip(tmp_path):
    experiment = Experiment.from_dict(_chakra_et_mapping)

    assert experiment.to_dict() == _chakra_et_mapping
    assert experiment.kind == "chakra_et"
    written = tmp_path / "experiment.yaml"
    written.write_text(experiment.to_yaml(), encoding="utf-8")
    assert Experiment.from_yaml(written) == experiment


def test_experiment_override_sets_dotted_key(tmp_path):
    path = experiment_yaml(tmp_path, _chakra_et_mapping)

    experiment = Experiment.from_yaml(
        path, ["chakra_et.prefix=other/trace", "hardware.network.payload_mtu_bytes=4096"]
    )

    assert experiment.chakra_et.prefix == "other/trace"
    assert experiment.hardware.network["payload_mtu_bytes"] == 4096
    with pytest.raises(ValueError):
        Experiment.from_yaml(path, ["ranks"])


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            serving_mapping([{"role": "both", "gpus": [0]}])
            | {"chakra_et": _chakra_et_mapping["chakra_et"]},
            id="serving-and-chakra-et",
        ),
        pytest.param(
            {
                **_chakra_et_mapping,
                "hardware": {"machine": mesh_machine(2), "network": {"not_a_setting": 1}},
            },
            id="unknown-network-setting",
        ),
    ],
)
def test_experiment_rejects_invalid_fields(change):
    with pytest.raises(ValueError):
        Experiment.from_dict(change)


def test_experiment_rejects_hardware_gpu():
    declared = serving_mapping([{"role": "both", "gpus": [0]}])
    declared["hardware"]["gpu"] = "H20"

    with pytest.raises(ValueError, match="hardware.gpu .*remove the line"):
        Experiment.from_dict(declared)


def test_inline_machine_rejects_accelerator():
    machine = mesh_machine(2)
    machine["accelerator"] = machine.pop("accelerators")["H20"]
    hardware = {"machine": machine}

    for section in ({"chakra_et": {"prefix": "trace"}}, {"simai": {"workload": "workload.txt"}}):
        with pytest.raises(ValueError, match='machine.accelerator .*"accelerators": {'):
            Experiment.from_dict({"hardware": hardware, **section})


def test_rank_gpus_follow_experiment_order():
    instances = [{"role": "prefill", "gpus": [2, 3]}, {"role": "decode", "gpus": [1, 0]}]

    assert Experiment.from_dict(serving_mapping(instances)).rank_gpus == (2, 3, 1, 0)


def test_experiment_serving_round_trip():
    declared = serving_mapping(
        [
            {"role": "prefill", "gpus": [0], "options": {"max_num_seqs": 16}},
            {"role": "decode", "gpus": [1], "options": {"max_num_seqs": 16}},
        ],
        options={"max_num_seqs": 8, "enforce_eager": True},
    )

    experiment = Experiment.from_dict(declared)

    assert experiment.to_dict() == declared
    assert experiment.serving.instance_options() == {"max_num_seqs": 16, "enforce_eager": True}
    differing = serving_mapping(
        [
            {"role": "prefill", "gpus": [0], "options": {"max_num_seqs": 16}},
            {"role": "decode", "gpus": [1], "options": {"max_num_seqs": 32}},
        ]
    )
    with pytest.raises(ValueError):
        Experiment.from_dict(differing)


def test_hardware_config_joins_sections():
    machine = mesh_machine(2)
    machine["topology"]["device_directory"] = "rel"
    hardware = {"machine": machine, "network": {"payload_mtu_bytes": 1000}}
    experiment = Experiment.from_dict({"hardware": hardware, "chakra_et": {"prefix": "trace"}})

    declared = build_hardware_config(experiment.hardware)

    assert declared["format"] == "ultrasim.config.v1"
    assert declared["payload_mtu_bytes"] == 1000
    assert declared["machine"]["topology"]["device_directory"] == str(Path("rel").resolve())
