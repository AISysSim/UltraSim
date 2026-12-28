# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The shared builders hold: each builder's output is accepted by the product entry it feeds."""

import json

import pytest

from tests import builders
from ultrasim.engine.config.sim_config import SimConfig
from ultrasim.engine.flow.engine import FlowEngine, FlowLauncher
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("workload", "config"),
    [
        pytest.param(builders.compute_chain([5_000, 7_000]), builders.mesh_config(2), id="chain"),
        pytest.param(
            builders.issue_chain([30, 50, 20, 5, 7]),
            builders.mesh_config(2),
            id="issue",
        ),
        pytest.param(builders.send_pair(2_500, 1_000), builders.mesh_config(2), id="send"),
        pytest.param(
            builders.concurrent_sends([(0, 2), (1, 3)], 4 << 20, 1_000, 4),
            builders.clos_dcqcn_config(),
            id="corridor",
        ),
        pytest.param(
            builders.collective(CollectiveKind.ALL_REDUCE, 4, 1 << 20),
            builders.mesh_config(4),
            id="ring",
        ),
        pytest.param(
            builders.collective(CollectiveKind.ALL_REDUCE, 4, 1 << 18, uses_vllm_all_reduce=True),
            builders.mesh_config(4),
            id="direct",
        ),
        pytest.param(
            builders.collective(CollectiveKind.BROADCAST, 4, 1 << 20),
            builders.mesh_config(4),
            id="broadcast",
        ),
        pytest.param(
            builders.collective(CollectiveKind.ALL_GATHER, 8, 1 << 20, group=(1, 5)),
            builders.machine_config(builders.nic_machine()),
            id="nic",
        ),
    ],
)
def test_trace_builders_compile_and_flow(workload, config):
    program = SimProgram.compile(workload, config)
    timeline = FlowEngine().simulate(program)

    assert program.world_size == workload.rank_count
    assert timeline.program_finish_ns > 0


def test_machine_builders_load_as_configs():
    two_servers = builders.mesh_machine(4, gpu_servers=(0, 0, 1, 1))
    loaded = {
        "mesh": builders.machine_config(two_servers).physical_topology,
        "clos": builders.clos_dcqcn_config().physical_topology,
        "nvswitch": builders.machine_config(
            builders.nvswitch_machine(16, server_count=2)
        ).physical_topology,
    }

    assert {name: topology.server_gpu_counts for name, topology in loaded.items()} == {
        "mesh": (2, 2),
        "clos": (2, 2),
        "nvswitch": (8, 8),
    }
    assert builders.clos_dcqcn_config().pfc_enabled


def test_kernel_scenarios_compile():
    assert builders.ack_burst_program(incast_bytes=10_000).flow_count == 3
    assert builders.switch_pause_scenario(bandwidth="200Gbps").flow_count == 4


def test_serve_grid_all_reduce_compiles(tmp_path):
    program = builders.serve_grid_all_reduce(tmp_path, 2, 1 << 20, 12_000.0)

    assert program.world_size == 2


def test_chakra_et_experiment_simulates(tmp_path):
    from ultrasim.chakra_et_experiment import run_resolved
    from ultrasim.experiment import Experiment

    experiment = builders.chakra_et_experiment(
        tmp_path,
        builders.mesh_machine(2),
        builders.send_pair_nodes(2_500),
        network={"payload_mtu_bytes": 1000},
    )
    path = builders.experiment_yaml(tmp_path, experiment.to_dict())
    out = tmp_path / "out"
    out.mkdir()
    run_resolved(Experiment.from_yaml(path), out, FlowLauncher())

    assert Experiment.from_yaml(path) == experiment
    assert "program_finish_ns" in json.loads((out / "metrics.json").read_text())


def test_workload_file_reads(tmp_path):
    from ultrasim.workload import read_workload

    turns = [
        {"prompt_length": 10, "response_length": 5, "tool_ns": 100},
        {"prompt_length": 20, "response_length": 5, "tool_ns": 0},
    ]
    sequences = [{"prompt_length": 10, "batch_size": 2}, {"prompt_length": 10, "turns": turns}]
    path = builders.workload_file(tmp_path, [{"sequences": sequences}, {"sequences": sequences}])

    assert [len(step.sequences) for step in read_workload(path).steps] == [3, 3]


def test_serving_mapping_loads():
    from ultrasim.experiment import Experiment

    mapping = builders.serving_mapping(
        [{"role": "prefill", "gpus": [0, 1]}, {"role": "decode", "gpus": [2, 3]}],
        options={"max_num_seqs": 8},
    )

    assert Experiment.from_dict(mapping).to_dict() == mapping


def test_machine_profile_dir_loads(tmp_path):
    from ultrasim.machine_profile import MachineProfile

    calibration = builders.calibration_directory(
        tmp_path, "a", {"non_torch_units.json": {"nccl_connect_bytes": {"2": 100}}}
    )
    profile = MachineProfile.from_path(builders.machine_profile_dir(tmp_path), [calibration])
    shared = MachineProfile.from_path(
        builders.machine_profile_dir(tmp_path / "c", switch_server=None)
    )
    one_server = SimConfig.from_dict(profile.sim_config([0, 1]), tmp_path / "config.json")
    composed = SimConfig.from_dict(shared.sim_config([0, 1, 2, 3]), tmp_path / "config.json")

    assert profile.nccl_connect_bytes == {2: 100}
    assert profile.accelerator("H20")["compute_capability"] == "9.0"
    assert (one_server.physical_topology.gpu_count, composed.physical_topology.gpu_count) == (2, 4)
    with pytest.raises(ValueError):
        MachineProfile.from_path(
            builders.machine_profile_dir(tmp_path / "b", units={"nccl_connect_bytes": {"2": 1}})
        )


def test_span_lines_read(tmp_path):
    from ultrasim.frontend.host_spans import closure

    spans = [
        {
            "id": index,
            "kind": "leaf",
            "t0_ns": index * 1_000_000,
            "t1_ns": index * 1_000_000 + 100_000,
        }
        for index in range(1, 4)
    ]
    calibration = closure.read(builders.span_lines(tmp_path, 300, spans, measured_at_ns=0))

    assert len(calibration.spans) == 3
