# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import csv
import json

import pytest

from tests.builders import collective, gpu_lane, machine_config, mesh_config, nvswitch_machine
from ultrasim.engine import Traces, run_resolved
from ultrasim.engine.flow.engine import FlowLauncher
from ultrasim.engine.lowering import CollectiveKind, OpGraphBuilder
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.engine.lowering.program_types import ProgramError

pytestmark = pytest.mark.cpu_only


def test_run_resolved_writes_metrics_and_flows(tmp_path):
    builder = OpGraphBuilder(2)
    message = builder.add_message(0, 1, 2_500)
    builder.add_compute(0, "first", gpu_lane(0), 10)
    builder.add_compute(0, "second", gpu_lane(1), 20, after=[0])
    builder.add_send(0, "send", gpu_lane(2), message, launch_latency_ns=1_000)
    builder.add_receive(1, "receive", gpu_lane(0), message)
    workload = builder.build()
    pricing = {"calibrated": True, "unmeasured_points": 3}
    traces = Traces(workload, mesh_config(2, payload_mtu_bytes=1_000), pricing)

    result = run_resolved(traces, tmp_path / "with_flows", FlowLauncher(), flows=True)
    metrics = json.loads((tmp_path / "with_flows" / "metrics.json").read_text())
    rows = list((tmp_path / "with_flows" / "flows.csv").read_text().splitlines())
    links = list((tmp_path / "with_flows" / "links.csv").read_text().splitlines())
    run_resolved(traces, tmp_path / "without_flows", FlowLauncher(), flows=False)

    assert metrics == result.metrics
    assert metrics["compute_ns"] == 30
    assert (metrics["calibrated"], metrics["unmeasured_points"]) == (True, 3)
    assert len(rows) == 2
    # The one flow's 2,500 bytes cross the link from rank 0 to rank 1 and no other.
    carried = {tuple(row.split(",")[:2]): row.split(",")[3:5] for row in links[1:]}
    assert links[0] == "source,destination,rate_bps,flow_count,bytes,utilization_fraction"
    assert carried[("0", "1")] == ["1", "2500"]
    assert carried[("1", "0")] == ["0", "0"]
    assert not (tmp_path / "without_flows" / "flows.csv").exists()
    assert not (tmp_path / "without_flows" / "links.csv").exists()
    with pytest.raises(ValueError):
        run_resolved(Traces(None, None), tmp_path / "unfilled", FlowLauncher())


def test_run_resolved_collectives_forced_env(tmp_path):
    workload = collective(CollectiveKind.ALL_REDUCE, 2, 4_096)
    forced = {"NCCL_ALGO": "Ring", "NCCL_PROTO": "Simple"}
    tuned = machine_config(
        nvswitch_machine(2, compute_capability="9.0"),
        payload_mtu_bytes=1_000,
        nccl_channels=32,
        nccl_env=forced,
    )
    untuned = machine_config(nvswitch_machine(2), payload_mtu_bytes=1_000)
    no_capability = machine_config(
        {"topology": nvswitch_machine(2)["topology"]}, payload_mtu_bytes=1_000, nccl_channels=32
    )

    run_resolved(Traces(workload, tuned), tmp_path / "tuned", FlowLauncher())
    run_resolved(Traces(workload, untuned), tmp_path / "untuned", FlowLauncher())
    with (tmp_path / "tuned" / "collectives.csv").open() as file:
        rows = list(csv.DictReader(file))

    assert [(row["kind"], row["bytes"], row["ranks"], row["nodes"]) for row in rows] == [
        ("all_reduce", "4096", "2", "1")
    ]
    assert [(row["algorithm"], row["protocol"]) for row in rows] == [("ring", "Simple")]
    assert not (tmp_path / "untuned" / "collectives.csv").exists()
    with pytest.raises(ProgramError):
        run_resolved(Traces(workload, no_capability), tmp_path / "bare", FlowLauncher())


def _mixed_machine() -> dict:
    """Two servers of two GPUs: GPUs 0 and 1 name the H20, 2 and 3 the V100."""
    machine = nvswitch_machine(4, server_count=2, compute_capability="9.0")
    machine["accelerators"]["V100"] = {"compute_capability": "7.0"}
    for node in machine["topology"]["nodes"][:4]:
        node["gpu_type"] = "H20" if node["server"] == 0 else "V100"
    return machine


def test_tuner_reads_communicator_ranks():
    workload = collective(CollectiveKind.ALL_REDUCE, 4, 4_096, group=[0, 1])
    settings = {"payload_mtu_bytes": 1_000, "nccl_channels": 32}
    one_gpu_model = nvswitch_machine(4, server_count=2, compute_capability="9.0")

    mixed = SimProgram.compile(workload, machine_config(_mixed_machine(), **settings))
    expected = SimProgram.compile(workload, machine_config(one_gpu_model, **settings))

    # the V100s of the other server are no ranks of the collective
    assert mixed == expected


def _choose_ring_protocol(compute_capabilities: list[str], size: int, **nccl_env) -> str:
    """The protocol NCCL's tuner chooses for a ring all-reduce of `size` bytes over the GPUs of one
    server, one of each of `compute_capabilities`, each the GPU model `V<compute capability>`."""
    machine = nvswitch_machine(len(compute_capabilities))
    machine["accelerators"] = {
        f"V{capability}": {"compute_capability": capability} for capability in compute_capabilities
    }
    for node, capability in zip(machine["topology"]["nodes"], compute_capabilities):
        node["gpu_type"] = f"V{capability}"
    config = machine_config(
        machine,
        payload_mtu_bytes=1_000,
        nccl_channels=32,
        nccl_env={"NCCL_ALGO": "Ring", **nccl_env},
    )
    workload = collective(CollectiveKind.ALL_REDUCE, len(compute_capabilities), size)
    ((_, _, _, algorithm, protocol, *_),) = SimProgram.compile(workload, config).tuner_choices
    assert algorithm == 0
    return ("LL", "LL128", "Simple")[protocol]


def test_tuner_takes_lowest_compute_capability():
    # at 1 MiB the two generations' LL bandwidths choose apart
    assert _choose_ring_protocol(["9.0", "9.0"], 2**20) == "LL"
    assert _choose_ring_protocol(["7.0", "7.0"], 2**20) == "Simple"
    assert _choose_ring_protocol(["9.0", "7.0"], 2**20) == "Simple"
    assert _choose_ring_protocol(["7.0", "9.0"], 2**20) == "Simple"


@pytest.mark.parametrize(
    ("protocols", "chosen"),
    [
        pytest.param(None, "Simple", id="default"),
        pytest.param("LL,LL128,Simple", "LL128", id="named"),
        # NCCL sets every protocol but the listed one, LL128 among them
        pytest.param("^Simple", "LL128", id="excluded_other"),
        # sets no protocol of an all-reduce
        pytest.param("broadcast:LL128", "Simple", id="other_function"),
    ],
)
def test_tuner_leaves_ll128_off(protocols, chosen):
    nccl_env = {} if protocols is None else {"NCCL_PROTO": protocols}

    assert _choose_ring_protocol(["9.0"] * 4, 2**22, **nccl_env) == "LL128"
    assert _choose_ring_protocol(["9.0", "9.0", "9.0", "7.0"], 2**22, **nccl_env) == chosen


def test_tuner_rejects_undeclared_compute_capability():
    workload = collective(CollectiveKind.ALL_REDUCE, 4, 4_096, group=[2, 3])
    machine = _mixed_machine()
    del machine["accelerators"]["V100"]["compute_capability"]
    tuned = machine_config(machine, payload_mtu_bytes=1_000, nccl_channels=32)
    untuned = machine_config(machine, payload_mtu_bytes=1_000)

    with pytest.raises(ProgramError, match="rank 2's declares none"):
        SimProgram.compile(workload, tuned)
    # a machine whose collectives no tuner chooses reads no datasheet
    SimProgram.compile(workload, untuned)


def test_run_resolved_writes_devices(tmp_path):
    device = {
        "ranks": [0, 1],
        "compute_s": [0.5, 0.25],
        "peak_flops_per_s": 1e12,
        "peak_memory_bytes": 3 * 2**29,
        "memory_capacity_bytes": 2**30,
        "memory_fit": "out_of_memory",
        "label_to_time_fraction": {"interpolated": 0.25, "measured": 0.75},
    }
    traces = Traces(
        collective(CollectiveKind.ALL_REDUCE, 2, 4_096),
        mesh_config(2, payload_mtu_bytes=1_000),
        memory_section="memory\n",
        devices={"H20": device},
    )

    result = run_resolved(traces, tmp_path, FlowLauncher())

    assert result.metrics["devices"] == {"H20": device}
    assert (tmp_path / "breakdown.md").read_text(encoding="utf-8") == """memory

## GPU models

| GPU model | ranks | compute_s | peak GiB | memory GiB | memory fit | time by label |
| --- | --- | --- | --- | --- | --- | --- |
| H20 | 0, 1 | 0.5000, 0.2500 | 1.50 | 1.00 | out_of_memory | interpolated 0.250, measured 0.750 |
"""
