# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.builders import semantic_trace
from ultrasim.engine.lowering.program_types import canonical_trace_hash
from ultrasim.engine.simulation.sim_timeline import SemanticTrace

pytestmark = pytest.mark.cpu_only

# time_ns, insert_uid, transition_ordinal, transition_kind, entity_id, primary_id, before, after.
# The first two rows share their first three columns, so only the later columns order them.
_rows = [
    (10, 1, 0, 2, 7, 3, 0, 5),
    (10, 1, 0, 2, 7, 4, 5, 0),
    (10, 2, 0, 1, 8, 3, 0, 1),
    (20, 3, 1, 1, 9, 3, 1, 2),
]


def test_trace_hash_ignores_row_order():
    hash_in_order = canonical_trace_hash(semantic_trace(_rows))

    assert canonical_trace_hash(semantic_trace(_rows[::-1])) == hash_in_order
    assert canonical_trace_hash(semantic_trace([_rows[1], _rows[3], _rows[0], _rows[2]])) == (
        hash_in_order
    )
    for index, name in enumerate(SemanticTrace.columns):
        changed = [list(row) for row in _rows]
        changed[1][index] += 1
        assert canonical_trace_hash(semantic_trace(changed)) != hash_in_order, name
