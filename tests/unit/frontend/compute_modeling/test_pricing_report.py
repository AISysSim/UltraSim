# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""How a simulation's times were priced: each op call an efficiency model priced and each host row
no calibration measured counted once, and the share of the device time the simulation charged at
each label."""

import pytest

from tests import fakes
from ultrasim.frontend.compute_modeling.pricing import (
    WORKSPACE_POINT,
    DevicePricing,
    OpCallPricer,
    ProfiledOpCall,
    ProfilingTable,
    build_pricing_report,
)

pytestmark = pytest.mark.cpu_only

_ACCELERATOR = {"peak_tflops_mm": 1, "peak_memory_bandwidth_GBps": 1, "multiprocessor_count": 4}
_MEASURED_KEY = '["copy_.default",[],[]]'


def _build_pricer() -> OpCallPricer:
    """A table of one measured call at the floor."""
    measured = ProfiledOpCall(_MEASURED_KEY, 1, 1, 0, 100, {"kernel_only": (0.005, 1)})
    return OpCallPricer(ProfilingTable({"aten.copy_": [measured]}), _ACCELERATOR)


def test_pricing_report_counts_unmeasured_points():
    op_call_pricer = _build_pricer()
    # one measured call, and two calls of no work the table lacks, one of them three times: each
    # is priced at the floor and counts as unmeasured
    op_call_pricer.price("aten.copy_", _MEASURED_KEY, 1, 1, 0, 100, "kernel_only")
    for key in ('["a"]', '["a"]', '["b"]', '["a"]'):
        op_call_pricer.price("aten.copy_", key, 1, 1, 0, 0, "kernel_only")
    points = op_call_pricer.unmeasured_points
    host = fakes.FakeHostProfile("h20/host_costs.csv", ["host a", "host b", "cuda c"])
    # the device ms the simulation charged at each label, each priced call as often as it ran
    label_to_ms = {"measured": 3.0, "fallback_efficiency": 1.0}

    pricing = DevicePricing(points, host, label_to_ms)

    report = build_pricing_report(
        True, [("H20", pricing)], label_to_ms, are_memory_units_measured=False
    )
    report_twice = build_pricing_report(
        True, [("H20", pricing)] * 2, label_to_ms, are_memory_units_measured=False
    )

    # the two estimated calls, the three host rows and the memory units
    assert report == {
        "calibrated": True,
        "unmeasured_points": 6,
        "label_to_time_fraction": {"fallback_efficiency": 0.25, "measured": 0.75},
    }
    assert report_twice == report


def test_pricing_report_counts_a_host_row_once_for_instances_of_one_calibration():
    # two serving instances of one machine each read its table, and miss "host a" both; an
    # instance of another machine misses its own table's "host a"
    instances = [
        fakes.FakeHostProfile("h20/host_costs.csv", ["host a", "host b"]),
        fakes.FakeHostProfile("h20/host_costs.csv", ["host a"]),
        fakes.FakeHostProfile("h100/host_costs.csv", ["host a"]),
    ]

    report = build_pricing_report(
        True,
        [("H20", DevicePricing(set(), instance, {})) for instance in instances],
        {},
        are_memory_units_measured=True,
    )

    assert report["unmeasured_points"] == 3


def test_pricing_report_counts_each_gpu_model():
    host = fakes.FakeHostProfile("node/host_costs.csv", ["host a", "cuda c"])
    points = {("aten.mm", "[1]", "kernel_only"), WORKSPACE_POINT}
    pricings = [
        (gpu_model, DevicePricing(points, host, {"measured": 1.0})) for gpu_model in ("H20", "H100")
    ]

    report = build_pricing_report(True, pricings, {}, are_memory_units_measured=False)

    # the call and the CUDA term on each GPU model; the host's row, the workspaces and the memory
    # units once for the machine
    assert report["unmeasured_points"] == 2 + 2 + 3
