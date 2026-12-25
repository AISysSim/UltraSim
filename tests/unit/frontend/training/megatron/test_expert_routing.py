# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Measured MoE expert loads become per-peer all-to-all bytes and the hot rank's GEMM tokens."""

import pytest

from tests import builders
from ultrasim.frontend.training.megatron.routing import (
    all_to_all_matrix,
    all_to_all_splits,
    expert_shares,
    hot_tokens_per_expert,
)

pytestmark = pytest.mark.cpu_only


def test_expert_matrix_follows_weight_side():
    shares = expert_shares((1, 1, 2, 4), 2)

    assert shares == (0.25, 0.75)
    assert all_to_all_matrix(1000, shares, "destination") == (250, 750, 250, 750)
    assert all_to_all_matrix(1000, shares, "source") == (250, 250, 750, 750)

    thirds = all_to_all_matrix(100, (1 / 3, 1 / 3, 1 / 3), "destination")

    assert [sum(thirds[row * 3 : row * 3 + 3]) for row in range(3)] == [100, 100, 100]


def test_expert_splits_follow_direction():
    forward = [
        builders.expert_all_to_all(backward=False),
        builders.build_expert_grouped_gemm(is_backward=False),
        builders.build_expert_grouped_gemm(is_backward=False),
        builders.expert_all_to_all(backward=False),
    ]
    backward = [
        builders.expert_all_to_all(backward=True),
        *[builders.build_expert_grouped_gemm(is_backward=True) for _ in range(4)],
        builders.expert_all_to_all(backward=True),
    ]
    operations = forward + forward + backward
    toward_experts = (1024, 3072, 1024, 3072)
    back_from_experts = (1024, 1024, 3072, 3072)

    splits = all_to_all_splits(operations, ((1, 3),), 2)

    assert splits == {
        0: toward_experts,
        3: back_from_experts,
        4: toward_experts,
        7: back_from_experts,
        8: toward_experts,
        13: back_from_experts,
    }
    assert all_to_all_splits(operations, ((2, 2),), 2) == {}
    assert all_to_all_splits(operations, None, 2) == {}


def test_hot_tokens_scale_by_peers():
    operations = [
        builders.expert_all_to_all(backward=False),
        builders.build_expert_grouped_gemm(is_backward=False),
        builders.expert_all_to_all(backward=False),
    ]

    assert hot_tokens_per_expert(operations, ((1, 3),), 2) == {0: {64: 96}}
    assert hot_tokens_per_expert(operations, None, 2) is None


def test_hot_tokens_scale_every_expert():
    # uniform routing puts the remainder rows on the first experts: 66 and 64 rows
    operations = [
        builders.expert_all_to_all(backward=False),
        builders.build_expert_grouped_gemm(is_backward=False, m_splits=(66, 64)),
        builders.expert_all_to_all(backward=False),
    ]

    # 2 peers x the hot peer's share 3/4: each expert's rows x 1.5
    assert hot_tokens_per_expert(operations, ((1, 3),), 2) == {0: {66: 99, 64: 96}}
