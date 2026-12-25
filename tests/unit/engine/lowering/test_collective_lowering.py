# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import itertools

import pytest

from tests.builders import collective, machine_config, mesh_config, mesh_machine
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only


def _flows(workload, machine, **network):
    return list(SimProgram.compile(workload, machine_config(machine, **network)).flows)


def _latencies(flows):
    return [flow.launch_latency_ns for flow in flows]


def test_direct_all_reduce_single_stage():
    # vLLM's one-stage custom all-reduce, below 512 KiB on four GPUs, is the direct realization.
    workload = collective(CollectiveKind.ALL_REDUCE, 4, 1 << 18, uses_vllm_all_reduce=True)

    flows = list(SimProgram.compile(workload, mesh_config(4)).flows)

    assert {(flow.source_rank, flow.destination_rank) for flow in flows} == set(
        itertools.permutations(range(4), 2)
    )
    assert {flow.successor_flow for flow in flows} == {-1}


def test_collective_latency_follows_declared_rows():
    machine = mesh_machine(2)
    ring = collective(CollectiveKind.ALL_REDUCE, 2, 4_096)
    # An all-to-all is realized direct and priced by the direct rows.
    direct = collective(CollectiveKind.ALL_TO_ALL, 2, 4_096)

    ring_fast = _flows(ring, machine, ring_step_same_server_ns=[1_000] * 3)
    ring_slow = _flows(ring, machine, ring_step_same_server_ns=[3_000] * 3)
    base = _flows(ring, machine)
    based = _flows(ring, machine, collective_base_latency_same_server_ns=[5_000] * 3)
    direct_fast = _flows(direct, machine, direct_latency_same_server_ns=[1_000] * 3)
    direct_slow = _flows(direct, machine, direct_latency_same_server_ns=[3_000] * 3)
    ring_with_direct_rows = _flows(ring, machine, direct_latency_same_server_ns=[1_000] * 3)

    assert [slow - fast for slow, fast in zip(_latencies(ring_slow), _latencies(ring_fast))] == [
        2_000
    ] * len(ring_fast)
    successors = {flow.successor_flow for flow in base} - {-1}
    assert successors
    assert [later - earlier for earlier, later in zip(_latencies(base), _latencies(based))] == [
        0 if index in successors else 5_000 for index in range(len(base))
    ]
    assert [flow.successor_flow for flow in based] == [flow.successor_flow for flow in base]
    assert [
        slow - fast for slow, fast in zip(_latencies(direct_slow), _latencies(direct_fast))
    ] == [2_000] * len(direct_fast)
    assert _latencies(ring_with_direct_rows) == _latencies(base)


def test_across_server_rows_price_cross_flows():
    machine = mesh_machine(4, gpu_servers=(0, 0, 1, 1))
    gather = collective(CollectiveKind.ALL_GATHER, 4, 4_096)

    fast = _flows(gather, machine, ring_step_across_servers_ns=[2_000] * 3)
    slow = _flows(gather, machine, ring_step_across_servers_ns=[4_000] * 3)

    shifts = {
        (
            flow.source_rank // 2 != flow.destination_rank // 2,
            later.launch_latency_ns - flow.launch_latency_ns,
        )
        for flow, later in zip(fast, slow)
    }
    assert shifts == {(True, 2_000), (False, 0)}
