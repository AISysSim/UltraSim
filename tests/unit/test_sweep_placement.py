# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A sweep's point processes take the GPU with the fewest live ones."""

import pytest

from ultrasim.sweep import PointPlacement

pytestmark = pytest.mark.cpu_only


def test_point_placement_balances_gpus():
    placement = PointPlacement(["0", "1"])

    assert [placement.take(), placement.take(), placement.take()] == ["0", "1", "0"]
    placement.release("1")
    assert placement.take() == "1"
