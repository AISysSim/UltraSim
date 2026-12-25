# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The launch slots a GPU makes for the experiment processes that share it."""

import pytest

from ultrasim.engine.simulation.slot_layout import (
    EqualPartitions,
    GranuleFallback,
    GranuleSlots,
    SplitRefused,
    partition_choice,
)

pytestmark = pytest.mark.cpu_only


def test_slot_partition_follows_driver_split():
    # The driver makes 2 partitions of 64 SMs, 4 of 32 or 8 of 16.
    made = {64: 2, 32: 4, 16: 8}

    # Four processes take the most SMs a split of four makes.
    assert partition_choice(made, 4, 32) == EqualPartitions(4, 32)
    # The connection limit caps the count, and the driver's split caps it again.
    assert partition_choice({16: 8}, 100, 3) == EqualPartitions(3, 16)
    assert partition_choice({64: 2}, 4, 32) == EqualPartitions(2, 64)
    # One process keeps the default layout.
    assert partition_choice(made, 1, 32) == GranuleSlots()
    # A refused split falls back, naming the reason.
    assert partition_choice(SplitRefused("r"), 4, 32) == GranuleFallback("r")
    # A driver that makes one partition at most falls back too.
    assert isinstance(partition_choice({64: 1}, 4, 32), GranuleFallback)
