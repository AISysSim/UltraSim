# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim.trace`: a custom torch model's step as a `with` block and as a decorated step."""

import json

import numpy as np
import torch
import torch.distributed as dist

import ultrasim
from tests.builders import (
    fake_calibration,
    h20_accelerator,
    machine_profile_dir,
    toy_layer_model,
    write_profiling_run,
)
from tests.common import op_graph_records, rank_operations
from tests.fakes import fake_data_dir, fake_modules
from ultrasim.engine import Traces
from ultrasim.frontend import tracing
from ultrasim.frontend.compute_modeling.pricing import ProfiledOpCall
from ultrasim.machine_profile import MachineProfile


def test_trace_forms_give_equal_workloads(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))
    with torch.device("meta"):
        model = toy_layer_model(64, has_all_reduce=True)

    def step():
        model(torch.randn(32, 64))

    with ultrasim.trace(machine=machine, world_size=2, model=model) as block:
        step()
    decorated = ultrasim.trace(machine=machine, world_size=2, model=model)(step)()
    assert isinstance(decorated, Traces)
    assert np.array_equal(block.workload.stream, decorated.workload.stream)


class ConstantPricer:
    """A pricer of one time on the device, no host time and no scratch."""

    def __init__(self, device_ms):
        self.device_ms = device_ms

    def price(self, operation):
        return self.device_ms

    def price_host(self, operation):
        return 0

    def find_scratch_bytes(self, operation):
        return 0


def build_two_model_machine(tmp_path, gpu_types, pricers, **h100_datasheet) -> MachineProfile:
    """A machine of the GPUs `gpu_types`, H20s and H100s, whose datasheets differ in
    `h100_datasheet`, with `pricers`."""
    directory = machine_profile_dir(
        tmp_path,
        gpu_count=len(gpu_types),
        accelerators={"H20": h20_accelerator, "H100": {**h20_accelerator, **h100_datasheet}},
        gpu_types=gpu_types,
    )
    return MachineProfile.from_path(directory, pricers=pricers)


def test_trace_prices_each_gpu_model(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    pricers = {"H20": ConstantPricer(2), "H100": ConstantPricer(5)}
    gpu_types = ["H100", "H20", "H20", "H100"]
    machine = build_two_model_machine(tmp_path, gpu_types, pricers)

    with ultrasim.trace(machine=machine, world_size=4) as traces:
        torch.randn(16, 64)

    records = op_graph_records(traces.workload)
    rank_operation_ns = [
        [operation.compute.duration_ns for operation in rank_operations(records, rank)]
        for rank in range(4)
    ]
    assert rank_operation_ns == [[5_000_000], [2_000_000], [2_000_000], [5_000_000]]
    devices = traces.devices
    assert {name: device["ranks"] for name, device in devices.items()} == {
        "H100": [0, 3],
        "H20": [1, 2],
    }
    assert devices["H100"]["compute_s"] == [0.005, 0.005]
    assert devices["H20"]["compute_s"] == [0.002, 0.002]
    assert devices["H20"]["label_to_time_fraction"] == {"custom": 1.0}


def test_trace_warns_uncalibrated_gpu_model(monkeypatch, tmp_path, capsys):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = build_two_model_machine(tmp_path, ["H20", "H100", "H100"], {})

    with ultrasim.trace(machine=machine, world_size=3) as traces:
        torch.randn(16, 64)

    # a calibration run holds the H20 alone
    (warning,) = capsys.readouterr().out.splitlines()
    assert warning.startswith("WARNING this simulation is uncalibrated: ")
    assert "a run of H100," in warning
    assert "--rank 1 " in warning
    assert not traces.pricing["calibrated"]


def test_trace_one_gpu_model_shares_times(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(
        machine_profile_dir(tmp_path, gpu_count=2), pricers={"H20": ConstantPricer(2)}
    )
    with torch.device("meta"):
        model = torch.nn.Linear(64, 64, bias=False)

    with tracing.record(world_size=2, model=model) as recording:
        model(torch.randn(32, 64))
    with tracing.Tracing(machine, 2, 0, model, "cpu", is_block_code_recorded=False) as traces:
        model(torch.randn(32, 64))

    # one matmul: 2 ms on the device; the pricer gives the host no time to issue it
    expected = recording.op_graph([[2_000_000]] * 2, [[0]] * 2, {})
    assert np.array_equal(traces.workload.stream, expected.stream)


def test_trace_reports_each_gpu_model_memory(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    pricers = {"H20": ConstantPricer(1), "H100": ConstantPricer(1)}
    # the default calibration's process holds 1 GiB beyond PyTorch, more than this GPU has
    machine = build_two_model_machine(tmp_path, ["H20", "H100"], pricers, gpu_memory_bytes=2**20)

    with ultrasim.trace(machine=machine, world_size=2) as traces:
        torch.randn(16, 64)

    fits = {name: device["memory_fit"] for name, device in traces.devices.items()}
    assert fits == {"H20": "ok", "H100": "out_of_memory"}
    assert traces.devices["H100"]["memory_capacity_bytes"] == 2**20
    # rank 0's GPU model
    assert traces.memory["memory_fit"] == "ok"


def test_trace_holds_the_memory_of_the_traced_rank(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1))
    with torch.device("meta"):
        model = torch.nn.Linear(1024, 1024, bias=False)

    with ultrasim.trace(machine=machine, world_size=1, model=model) as traces:
        model(torch.randn(2048, 1024))

    assert traces.memory["holder_to_peak_bytes"] == {
        "parameters": 4 * 1024 * 1024,
        # the input and the output
        "activations": 2 * 4 * 2048 * 1024,
    }
    assert traces.memory["peak_memory_bytes"] == 20 * 2**20
    gpu_memory_bytes = 102010781696  # the H20's
    assert traces.memory["memory_headroom_bytes"] == gpu_memory_bytes - 2**30 - 20 * 2**20
    assert traces.memory["memory_fit"] == "ok"


def test_peak_counts_what_a_kernel_takes_inside_itself(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    data_directory = fake_data_dir(monkeypatch, tmp_path)
    fake_calibration(data_directory)
    mib = 2**20
    calibration = data_directory / "calibrations" / "h20-node"
    key = (
        '["mm.default",[["tensor","float32",[2048,1024],[1024,1]],'
        '["tensor","float32",[1024,1024],[1,1024]]],[]]'
    )
    product = ProfiledOpCall(
        key, 0, 0, 2 * 2048 * 2**20, 20 * mib, {"kernel_only": (0.1, 1)}, scratch_bytes=3 * mib
    )
    write_profiling_run(calibration, "h20", "20260102T000000Z-scratch", {"aten.mm": [product]})
    units = {"trainer_non_torch_bytes": 2**30, "workspace_bytes": 9 * mib}
    (calibration / "non_torch_units.json").write_text(json.dumps(units), encoding="utf-8")
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1), [calibration])
    with torch.device("meta"):
        model = torch.nn.Linear(1024, 1024, bias=False)

    with ultrasim.trace(machine=machine, world_size=1, model=model) as traces:
        model(torch.randn(2048, 1024))

    assert traces.memory["holder_to_peak_bytes"] == {
        "parameters": 4 * mib,
        "activations": 16 * mib,
        "kernel_scratch": 3 * mib,
        "other": 9 * mib,
    }
    assert traces.memory["peak_memory_bytes"] == 32 * mib


def test_step_that_runs_again_frees_the_input_and_its_gradient(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=1))
    with torch.device("meta"):
        model = torch.nn.Linear(1024, 1024, bias=False)

    def trace_steps(step_count):
        with ultrasim.trace(machine=machine, world_size=1, model=model) as traces:
            for _ in range(step_count):
                model(torch.randn(2048, 1024, requires_grad=True)).sum().backward()
        return traces.memory["peak_memory_bytes"]

    assert trace_steps(4) == trace_steps(2)


def run_step_with_block_code(model):
    activations = torch.nn.functional.silu(model(torch.randn(32, 64)))
    dist.all_reduce(activations)


def read_device_operation_names(traces) -> list[str]:
    return [
        operation.name
        for operation in rank_operations(op_graph_records(traces.workload), 0)
        if not operation.name.endswith(":host")
    ]


def test_trace_records_block_code_outside_modules(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))
    with torch.device("meta"):
        model = torch.nn.Linear(64, 64, bias=False)

    with ultrasim.trace(machine=machine, world_size=2, model=model) as traces:
        run_step_with_block_code(model)

    assert read_device_operation_names(traces) == [
        "0_randn.default",
        "1_mm.default",
        "2_silu.default",
        "3_allreduce_",
        "4_allreduce__wait",
    ]


def test_tracing_leaves_adapter_block_code_unrecorded(monkeypatch, tmp_path):
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    machine = MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))
    with torch.device("meta"):
        model = torch.nn.Linear(64, 64, bias=False)

    with tracing.Tracing(machine, 2, 0, model, "cpu", is_block_code_recorded=False) as traces:
        run_step_with_block_code(model)

    assert read_device_operation_names(traces) == ["0_mm.default"]
