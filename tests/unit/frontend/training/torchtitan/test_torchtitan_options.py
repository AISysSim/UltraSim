# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A torchtitan training experiment as it is read: its options and its model name."""

import pytest

from ultrasim.experiment import Experiment
from ultrasim.frontend.training.torchtitan.options import parse_model_name_and_flavor

pytestmark = pytest.mark.cpu_only


def _build_experiment(options: dict) -> dict:
    return {
        "model": "llama3/8B",
        "hardware": {"gpu": "H20", "gpus": 8, "machine_profile": "data/machine_profiles/h20-node"},
        "training": {"engine": "torchtitan", "options": options, "gpus": list(range(8))},
        "workload": {"file": "examples/workloads/train_1024_4.json"},
    }


def test_torchtitan_options_use_torchtitan_names():
    options = {"parallelism.tensor_parallel_degree": 4, "training.seq_len": 1024}

    experiment = Experiment.from_dict(_build_experiment(options))

    assert experiment.training.engine == "torchtitan"
    assert experiment.training.options == options


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"tensor_model_parallel_size": 4}, id="megatron-name"),
        pytest.param({"parallelism.pipeline_parallel_degree": 2}, id="pipeline-parallel"),
        pytest.param({"parallelism.tensor_parallel_degree": "4"}, id="string-degree"),
    ],
)
def test_torchtitan_options_reject_other_keys(options):
    with pytest.raises(ValueError):
        Experiment.from_dict(_build_experiment(options))


def test_model_names_torchtitan_model_and_flavor():
    assert parse_model_name_and_flavor("llama3/8B") == ("llama3", "8B")
    for model in ("llama3", "data/models/llama_3_1_8b.json", "llama3/"):
        with pytest.raises(ValueError):
            parse_model_name_and_flavor(model)
