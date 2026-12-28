# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim simulate`: an invalid experiment returns 2 and makes no output; `--summary-only`
rebuilds a sweep's summary from its points."""

import json

import pytest

from tests.builders import (
    chakra_et_experiment,
    experiment_yaml,
    h20_accelerator,
    machine_profile_dir,
    mesh_machine,
    send_pair_nodes,
    serving_mapping,
)
from ultrasim.cli import main, steps_report
from ultrasim.result import Result

pytestmark = pytest.mark.cpu_only


def test_simulate_command_rejects_experiment(tmp_path):
    declared = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000)).to_dict()
    path = experiment_yaml(tmp_path, {**declared, "not_a_field": 1})
    out = tmp_path / "out"

    assert main(["simulate", "--input", str(path), "--out", str(out)]) == 2
    assert not out.exists()


def test_simulate_rejects_serving_several_gpu_models(tmp_path, capsys):
    machine = machine_profile_dir(
        tmp_path,
        accelerators={"H20": h20_accelerator, "H100": h20_accelerator},
        gpu_types=["H20", "H100"],
    )
    declared = serving_mapping([{"role": "both", "gpus": [0]}, {"role": "both", "gpus": [1]}])
    declared["hardware"]["machine_profile"] = str(machine)
    path = experiment_yaml(tmp_path, declared)
    out = tmp_path / "out"

    assert main(["simulate", "--input", str(path), "--out", str(out)]) == 2
    assert "several GPU models ['H20', 'H100']" in capsys.readouterr().out
    assert not list(out.iterdir())


def test_simulate_rejects_serving_on_machine_of_several_gpu_models(tmp_path, capsys):
    machine = machine_profile_dir(
        tmp_path,
        accelerators={"H20": h20_accelerator, "H100": h20_accelerator},
        gpu_types=["H20", "H100"],
    )
    declared = serving_mapping([{"role": "both", "gpus": [0]}])
    declared["hardware"] = {"gpus": 2, "machine_profile": str(machine)}
    path = experiment_yaml(tmp_path, declared)
    out = tmp_path / "out"

    assert main(["simulate", "--input", str(path), "--out", str(out)]) == 2
    assert "several GPU models ['H20', 'H100']" in capsys.readouterr().out
    assert not list(out.iterdir())


def test_summary_only_rebuilds_sweep(tmp_path):
    sweep = {"grid": {"hardware.network.payload_mtu_bytes": [1000, 2000, 4096]}}
    experiment = chakra_et_experiment(
        tmp_path, mesh_machine(2), send_pair_nodes(1_000), sweep=sweep
    )
    path = experiment_yaml(tmp_path, experiment.to_dict())
    out = tmp_path / "out"
    names = [
        "000-payload_mtu_bytes=1000",
        "001-payload_mtu_bytes=2000",
        "002-payload_mtu_bytes=4096",
    ]
    for name in names:
        (out / name).mkdir(parents=True)
    for name in names[:2]:
        (out / name / "metrics.json").write_text(json.dumps({"makespan_s": 1.0}))
    (out / names[2] / "log").write_text("boom\n")
    arguments = ["simulate", "--input", str(path), "--out", str(out), "--summary-only"]

    assert main(arguments) == 1
    result = Result.from_path(out)
    assert sorted(result.runs) == names[:2]
    assert result.failed == {names[2]: "boom"}

    (out / names[2] / "metrics.json").write_text(json.dumps({"makespan_s": 1.0}))
    assert main(arguments) == 0


def test_simulate_command_rejects_missing_input(tmp_path, capsys):
    path = tmp_path / "absent.yaml"

    assert main(["simulate", "--input", str(path), "--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().out == f"REFUSED --input {path}: no such file\n"


def test_simulate_command_rejects_malformed_yaml(tmp_path, capsys):
    path = tmp_path / "malformed.yaml"
    path.write_text("model: [unclosed\n")

    assert main(["simulate", "--input", str(path), "--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().out.startswith(f"REFUSED {path} is not valid YAML: ")


def test_simulate_command_reports_unavailable_kernel(tmp_path, monkeypatch, capsys):
    """A machine with no toolkit and no visible GPU: one line and exit 2, never a traceback."""
    experiment = chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000))
    path = experiment_yaml(tmp_path, experiment.to_dict())
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(tmp_path / "cache"))

    assert main(["simulate", "--input", str(path), "--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().out.startswith("UNAVAILABLE ")


def test_steps_report_training():
    metrics = {
        "train_step_s": 0.17449,
        "peak_memory_bytes": 2**34,
        "memory_fit": "ok",
        "firings": {"train_step": {"compute_s": 0.1393, "collective_s": 0.0, "phases": {}}},
    }

    assert steps_report(metrics).splitlines() == [
        "SimReport(",
        "  train_step_s     = 0.1745",
        "    compute_s      = 0.1393   # rank 0",
        "    collective_s   = 0.0000   # rank 0, simulated packet by packet",
        "  peak_memory_gib  = 16.00   # ok",
        ")",
    ]


def test_steps_report_device_memory():
    devices = {
        "H20": {"memory_fit": "ok"},
        "H100": {
            "peak_memory_bytes": 77 * 2**30,
            "memory_capacity_bytes": 80 * 2**30,
            "memory_fit": "at_risk",
        },
    }

    assert steps_report({"devices": devices}).splitlines() == [
        "SimReport(",
        "  memory_fit       = at_risk   # H100: peak 77.00 of 80.00 GiB",
        ")",
    ]


def test_steps_report_serving():
    metrics = {
        "requests": 16,
        "makespan_s": 4.4607,
        "throughput_tokens_per_s": 570.98,
        "ttft_p50_ms": 880.2,
        "ttft_p95_ms": 881.0,
        "ttft_p99_ms": 882.0,
        "tpot_p50_ms": 7.9,
        "tpot_p95_ms": 16.69,
        "tpot_p99_ms": 18.0,
        "firings": {"serve": {"compute_s": 3.5, "collective_s": 0.25, "phases": {}}},
    }

    assert steps_report(metrics).splitlines() == [
        "SimReport(",
        "  makespan_s       = 4.46   # 16 requests",
        "    compute_s      = 3.5000   # rank 0",
        "    collective_s   = 0.2500   # rank 0, simulated packet by packet",
        "  tokens_per_s     = 571",
        "  ttft_ms          = 880.2 / 881.0 / 882.0   # p50 / p95 / p99",
        "  tpot_ms          = 7.90 / 16.69 / 18.00   # p50 / p95 / p99",
        ")",
    ]
