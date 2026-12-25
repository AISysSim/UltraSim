# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The rank's share of the offloaded optimizer's state."""

import pytest

from ultrasim.frontend.training.megatron.engine import optimizer_shard

pytestmark = pytest.mark.cpu_only

serial = {
    "tensor_parallel": 1,
    "pipeline_parallel": 1,
    "expert_parallel": 1,
    "expert_tensor_parallel": 1,
    "world_size": 4,
}


def test_optimizer_shard_splits_state():
    dense = {"expert": 0, "dense": 1000}

    assert optimizer_shard(dense, serial, 1.0) == (1000, 0)
    assert optimizer_shard(dense, serial, 0.5) == (500, 125)

    # 800 expert elements over world 4 / EP 2 = 2 data-parallel ranks: 400, plus 250 dense
    mixed = {"expert": 800, "dense": 1000}

    assert optimizer_shard(mixed, {**serial, "expert_parallel": 2}, 1.0) == (2600, 0)
    assert optimizer_shard(mixed, {**serial, "expert_parallel": 2}, 0.5) == (1300, 325)
