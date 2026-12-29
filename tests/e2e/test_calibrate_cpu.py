# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim calibrate --type cpu` on a Megatron training experiment (real Megatron steps, one
process a GPU): it writes the launch rows of the step into the calibration's category table, and a
simulation that names the calibration reads them."""

import csv

import ultrasim
from tests.builders import machine_profile_dir, tiny_hf_config, workload_file
from ultrasim import calibrate
from ultrasim.experiment import Experiment
from ultrasim.frontend.host_cards import list_host_cards


def _build_experiment(tmp_path, calibrations: list[str]) -> Experiment:
    major, minor = list_host_cards()[0].compute_capability
    machine = machine_profile_dir(
        tmp_path / "machine",
        gpu_count=2,
        server_count=1,
        roce_switch=True,
        compute_capability=f"{major}.{minor}",
    )
    sequences = [{"prompt_length": 64, "batch_size": 2}]
    return Experiment.from_dict(
        {
            "model": str(tiny_hf_config(tmp_path, "llama")),
            "hardware": {
                "gpus": 2,
                "machine_profile": str(machine),
                "calibrations": calibrations,
            },
            "training": {
                "engine": "megatron",
                "gpus": [0, 1],
                "options": {
                    "tensor_model_parallel_size": 2,
                    "pipeline_model_parallel_size": 1,
                    "global_batch_size": 2,
                    "micro_batch_size": 1,
                },
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": sequences}]))},
        }
    )


def test_calibrate_cpu_writes_megatron_launch_rows(tmp_path):
    out = tmp_path / "calibration"

    assert calibrate.measure(_build_experiment(tmp_path, []), out, "cpu") == 0

    with open(out / "host_costs.csv", encoding="utf-8", newline="") as handle:
        unit_to_ns = {
            row["unit"]: float(row["value"])
            for row in csv.DictReader(handle)
            if (row["category"], row["framework"]) == ("launch", "megatron")
        }
    measured = {
        "framework_forward call",
        "framework_backward call",
        "autograd_pass_start call",
        "elementwise call",
        "transformer_engine_torch.generic_gemm call",
        "transformer_engine_torch.generic_gemm_nn call",
        "transformer_engine_torch.generic_gemm_nt call",
    }
    assert measured <= set(unit_to_ns)
    assert all(0 < ns < 1e9 for ns in unit_to_ns.values())

    # a simulation that names the calibration estimates fewer values: it reads the measured rows
    estimated = ultrasim.simulate(_build_experiment(tmp_path, []), out=tmp_path / "estimated")
    measured_result = ultrasim.simulate(
        _build_experiment(tmp_path, [str(out)]), out=tmp_path / "measured"
    )
    assert measured_result.metrics["unmeasured_points"] < estimated.metrics["unmeasured_points"]
