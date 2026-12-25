# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The share of an outer span its children leave uncovered, and the refusal of an open span."""

import pytest

from tests import builders
from ultrasim.frontend.host_spans import closure

pytestmark = pytest.mark.cpu_only


def test_span_outer_gap_share(tmp_path):
    spans = [
        {"id": 1, "kind": "outer", "t0_ns": 0, "t1_ns": 1_000, "target": "outer"},
        {"id": 2, "kind": "leaf", "t0_ns": 0, "t1_ns": 400, "parent": 1},
        {"id": 3, "kind": "leaf", "t0_ns": 300, "t1_ns": 700, "parent": 1},
    ]

    gap = closure.read(builders.span_lines(tmp_path, 100, spans)).gaps[("driver", "outer")]

    assert gap.share == pytest.approx(0.3)
    assert gap.instances == 1


def test_span_rejects_open_span(tmp_path):
    entry_only = [{"id": 1, "kind": "entry", "t0_ns": 0, "t1_ns": 0}]

    with pytest.raises(closure.UnexitedSpanError):
        closure.read(builders.span_lines(tmp_path, 100, entry_only))
