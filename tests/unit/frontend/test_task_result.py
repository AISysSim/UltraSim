# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A firing's metrics: each launch's seconds weighted by its uses, and each phase's seconds; the
share of the device time at each pricing label, summed over the firings."""

import json

import pytest

from tests.builders import timed_sim_call
from tests.fakes import FakeHostProfile
from ultrasim.frontend.compute_modeling.pricing import DevicePricing
from ultrasim.frontend.host_cost import Phase, Term
from ultrasim.frontend.task import TaskResult, firing_metrics, write_outputs

pytestmark = pytest.mark.cpu_only


def test_firing_metrics_weight_uses():
    result = TaskResult(
        phases=(
            Phase("a", "cpu", (Term("e", "m", 1, 3e-3),)),
            Phase("b", "cpu", (Term("e", "m", 1, 1e-3),)),
        ),
        sim_calls=(
            timed_sim_call(compute_s=1.0, collective_s=0.5, uses=2),
            timed_sim_call(compute_s=0.25, collective_s=0.0, uses=1),
        ),
        gpu_model_to_pricing={},
    )
    assert firing_metrics(result) == {
        "launches": 3,
        "compute_s": 2.25,
        "collective_s": 1.0,
        "phases": {"a": 3e-3, "b": 1e-3},
    }


def build_priced_result(label_to_ms: dict) -> TaskResult:
    """A result priced on rank 0's H20 at `label_to_ms`, and on an H100 at 9 ms of `custom`."""
    host = FakeHostProfile("h20/host_costs.csv", [])
    return TaskResult(
        (),
        (),
        {
            "H20": DevicePricing(set(), host, label_to_ms),
            "H100": DevicePricing(set(), host, {"custom": 9.0}),
        },
    )


def test_outputs_keep_label_summed_below_zero(tmp_path):
    # an excess read on two token lines is kept below 0, since it is data: its label's share too
    results = {
        "prefill": build_priced_result({"measured": 2.0, "interpolated": -0.5}),
        "decode": build_priced_result({"measured": 1.0}),
    }

    write_outputs(tmp_path, {}, results, True, True, "")

    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    # of 3.0 - 0.5 = 2.5 ms
    assert metrics["label_to_time_fraction"] == {
        "interpolated": pytest.approx(-0.2),
        "measured": pytest.approx(1.2),
    }
