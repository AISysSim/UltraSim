# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.builders import collective, machine_config, nic_machine
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.lowering.program import SimProgram

pytestmark = pytest.mark.cpu_only

# The machine's spine, and the leaf each GPU's NIC hangs off: a server's GPUs 0 and 1 on one leaf,
# 2 and 3 on another.
_spine = 14


def _cross_server_routes(group):
    """Each cross-server flow's (source, leaf it leaves by, leaf it enters by, destination); the
    route must run a GPU of the source's server, leaf, spine, leaf, a GPU of the destination's."""
    config = machine_config(nic_machine(), payload_mtu_bytes=4_096)
    program = SimProgram.compile(
        collective(CollectiveKind.ALL_GATHER, 8, 1 << 20, group=group), config
    )
    routes = set()
    for index, flow in enumerate(program.flows):
        if flow.source_rank // 4 == flow.destination_rank // 4:
            continue
        links = [program.directed_links[link] for link in program.route(2 * index)]
        nodes = (links[0].source_node, *(link.destination_node for link in links))
        assert len(nodes) == 5
        assert nodes[2] == _spine
        assert (nodes[0] // 4, nodes[4] // 4) == (flow.source_rank // 4, flow.destination_rank // 4)
        routes.add((flow.source_rank, nodes[1], nodes[3], flow.destination_rank))
    return routes


def test_cross_server_flows_take_declared_nic():
    lone = _cross_server_routes((1, 5))
    proxied = _cross_server_routes((0, 2, 4, 6))
    leaf = {0: 10, 2: 10, 4: 12, 6: 12}

    assert lone == {(1, 11, 13, 5), (5, 13, 11, 1)}
    assert {source for source, _, _, _ in proxied} >= {0, 2, 4, 6}
    assert all(
        (out_leaf, in_leaf) == (leaf[source], leaf[destination])
        for source, out_leaf, in_leaf, destination in proxied
    )
