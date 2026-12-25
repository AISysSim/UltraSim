# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The framework time an operation issues on the host, by its direction."""

import pytest

from tests.builders import host_tables
from tests.fakes import FakeOperation
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.operator_cost import framework_issue_ns

pytestmark = pytest.mark.cpu_only


def test_framework_issue_follows_direction(tmp_path):
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("launch", "megatron", "framework_forward call", 100),
            ("launch", "megatron", "framework_backward call", 250),
        ],
    )
    operations = [
        FakeOperation("forward", backward=False),
        FakeOperation("backward", backward=True),
    ]
    assert framework_issue_ns(operations, HostProfile(categories, cuda_terms)) == [100, 250]
