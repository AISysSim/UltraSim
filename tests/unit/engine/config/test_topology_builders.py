# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from ultrasim.engine.config.physical_topology import (
    ClosTopologyBuilder,
    ExplicitTopologyBuilder,
    PhysicalLink,
    PhysicalNode,
    SingleSwitchBuilder,
    resolve_physical_topology,
)

pytestmark = pytest.mark.cpu_only


def test_topology_builders_declare_ids():
    single = resolve_physical_topology(SingleSwitchBuilder(rank_count=4).build())
    clos = resolve_physical_topology(ClosTopologyBuilder().build())
    explicit = resolve_physical_topology(
        ExplicitTopologyBuilder(
            nodes=(
                PhysicalNode(20, "gpu", 7),
                PhysicalNode(10, "gpu", 8),
                PhysicalNode(30, "leaf_switch"),
            ),
            switch_ids=(30,),
            links=(
                PhysicalLink(20, 30, "gpu-leaf", "100Gbps", "1us"),
                PhysicalLink(10, 30, "gpu-leaf", "100Gbps", "1us"),
            ),
        ).build()
    )

    assert (single.gpu_ids.tolist(), single.switch_ids.tolist(), single.server_count) == (
        [0, 1, 2, 3],
        [4],
        1,
    )
    assert (clos.gpu_ids.tolist(), clos.switch_ids.tolist(), clos.server_gpu_counts) == (
        [0, 1, 2, 3],
        [4, 5, 6],
        (2, 2),
    )
    assert (explicit.gpu_ids.tolist(), explicit.gpu_servers.tolist()) == ([20, 10], [7, 8])
