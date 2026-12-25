# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A training firing's micro-batches grouped by their rows."""

import pytest

from ultrasim.frontend.training.batch import Batch, Row

pytestmark = pytest.mark.cpu_only


def test_batch_groups_count_envelopes():
    big = (Row(4, 4),)
    small = (Row(1, 1),)
    batch = Batch(rows=big, micro_batches=(3,), sequences=1, envelopes=(big, big, small))

    assert batch.groups() == ((big, (2,)), (small, (1,)))

    plain = Batch(rows=big, micro_batches=(3, 3), sequences=1)

    assert plain.groups() == ((big, (3, 3)),)
