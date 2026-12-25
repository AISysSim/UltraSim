# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A leaf's terms read from its calls' counts and times in a span directory."""

import pytest

from tests import builders
from ultrasim.frontend.host_spans import closure

pytestmark = pytest.mark.cpu_only

leaf_key = ("vllm", "probe", "driver")


@pytest.mark.parametrize(
    ("calls", "is_loop", "per_call_ns", "per_unit_ns", "predicted_ns"),
    [
        pytest.param([(1, 100_000)] * 2, False, 100_000, None, 100_000, id="one_count"),
        pytest.param([(2, 200_000), (4, 400_000)], False, None, 100_000, 300_000, id="two_counts"),
        pytest.param([(2, 1_200), (10, 5_200)], True, 200, 500, 1_700, id="loop"),
    ],
)
def test_span_terms_follow_call_counts(
    tmp_path, calls, is_loop, per_call_ns, per_unit_ns, predicted_ns
):
    # the first call of each process is left out of the terms
    spans = builders.leaf_series([(calls[0][0], 50_000), *calls], is_loop=is_loop)

    terms = closure.read(builders.span_lines(tmp_path, 100, spans)).terms[leaf_key]

    assert terms.per_call_ns == per_call_ns
    assert terms.per_unit_ns == per_unit_ns
    assert terms.predict_ns(3) == predicted_ns


def test_span_measured_mark_drops_warmup(tmp_path):
    warm_up = builders.leaf_series([(1, 900_000)] * 4)
    measured = builders.leaf_series([(1, 100_000)] * 2, first_id=5, start_ns=10_000_000)

    spans = warm_up + measured
    marked = tmp_path / "marked"
    unmarked = tmp_path / "unmarked"
    marked.mkdir()
    unmarked.mkdir()
    builders.span_lines(marked, 100, spans, measured_at_ns=5_000_000)
    builders.span_lines(unmarked, 100, spans)

    assert closure.read(marked).terms[leaf_key].per_call_ns == 100_000
    assert closure.read(unmarked).terms[leaf_key].per_call_ns == 900_000


def test_span_waiting_leaf_no_unit(tmp_path):
    spans = builders.leaf_series([(1, 100_000)] * 3, stream_idle=False, stream_idle_exit=True)

    calibration = closure.read(builders.span_lines(tmp_path, 100, spans))

    assert leaf_key in calibration.waits
    assert leaf_key not in calibration.terms
