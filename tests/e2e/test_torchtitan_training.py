# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A torchtitan training experiment end to end: torchtitan's own train step of its debug model,
traced and simulated on the real kernel launcher, and its op calls calibrated on this host's
GPU."""

import json

import pytest

import ultrasim
from tests.builders import machine_profile_dir
from ultrasim import calibrate
from ultrasim.experiment import Experiment
from ultrasim.frontend.compute_capability import read_host_compute_capability

pytest.importorskip("torchtitan")


def _build_experiment(
    tmp_path,
    options: dict,
    gpu_count: int,
    step_sequence_count: int,
    machine: str = "data/machine_profiles/h20-node",
    calibrations=("data/calibrations/h20-node",),
) -> Experiment:
    workload = tmp_path / f"workload_{step_sequence_count}.json"
    sequences = [{"prompt_length": 256, "batch_size": step_sequence_count}]
    workload.write_text(json.dumps({"steps": [{"step": 0, "sequences": sequences}]}))
    return Experiment.from_dict(
        {
            "model": "llama3/debugmodel",
            "hardware": {
                "gpu": "H20",
                "gpus": gpu_count,
                "machine_profile": str(machine),
                "calibrations": list(calibrations),
            },
            "training": {
                "engine": "torchtitan",
                "options": {"training.seq_len": 256, "training.local_batch_size": 2, **options},
                "gpus": list(range(gpu_count)),
            },
            "workload": {"file": str(workload)},
        }
    )


def test_torchtitan_train_step_issues_torchtitan_collectives(tmp_path):
    options = {
        "parallelism.tensor_parallel_degree": 2,
        "parallelism.data_parallel_shard_degree": 2,
    }
    experiment = _build_experiment(tmp_path, options, gpu_count=4, step_sequence_count=4)

    metrics = ultrasim.simulate(experiment, out=tmp_path / "out").metrics

    names = {collective["name"] for collective in metrics["collectives"]}
    firing = metrics["firings"]["train_step"]
    assert metrics["train_step_s"] > 0
    assert firing["compute_s"] > 0 and firing["collective_s"] > 0
    # tensor parallelism's all-gather and reduce-scatter, and FSDP's own of the parameters
    assert {"all_gather_into_tensor", "reduce_scatter_tensor"} <= names
    assert {"_allgather_base_", "_reduce_scatter_base_"} <= names
    assert (tmp_path / "out/breakdown.md").is_file()
    # only a Megatron training run reports its utilization
    written = json.loads((tmp_path / "out/metrics.json").read_text(encoding="utf-8"))
    megatron_only = {"model_flops", "hardware_flops", "peak_flops_per_s", "mfu", "hfu"}
    assert not megatron_only & set(written)


def test_torchtitan_accumulates_micro_batches(tmp_path):
    options = {"parallelism.data_parallel_shard_degree": 2}
    one = _build_experiment(tmp_path, options, gpu_count=2, step_sequence_count=4)
    two = _build_experiment(tmp_path, options, gpu_count=2, step_sequence_count=8)

    one_step = ultrasim.simulate(one, out=tmp_path / "one").metrics
    two_steps = ultrasim.simulate(two, out=tmp_path / "two").metrics

    # 8 sequences a step are two micro-batches of 2 sequences a rank on 2 ranks
    assert two_steps["compute_ns"] > 1.5 * one_step["compute_ns"]


@pytest.mark.parametrize(
    ("options", "gpu_count", "step_sequence_count"),
    [
        # 6 sequences a step are no whole count of 2 sequences a rank on 2 ranks
        pytest.param({"parallelism.data_parallel_shard_degree": 2}, 2, 6, id="batch"),
        # tensor parallel 3 does not divide 4 GPUs
        pytest.param({"parallelism.tensor_parallel_degree": 3}, 4, 4, id="parallelism"),
    ],
)
def test_torchtitan_rejects_options_torchtitan_refuses(
    tmp_path, options, gpu_count, step_sequence_count
):
    experiment = _build_experiment(tmp_path, options, gpu_count, step_sequence_count)

    with pytest.raises(ValueError, match="torchtitan refuses"):
        ultrasim.simulate(experiment, out=tmp_path / "out")


def test_calibrate_gpu_profiles_torchtitan_op_calls(tmp_path):
    major, minor = read_host_compute_capability()
    machine = machine_profile_dir(
        tmp_path / "machine", gpu_count=2, leaf_switch=True, compute_capability=f"{major}.{minor}"
    )
    options = {"parallelism.data_parallel_shard_degree": 2}
    experiment = _build_experiment(tmp_path, options, 2, 4, machine=machine, calibrations=())
    out = tmp_path / "calibration"

    first = calibrate.calibrate(experiment, out)
    second = calibrate.calibrate(experiment, out)

    assert first.directory_to_profiled_calls
    # every call replays, FSDP's own copy ops included
    assert not first.missing_calls
    # the first command's run holds what the second reads, so it profiles nothing more
    assert not second.directory_to_profiled_calls
