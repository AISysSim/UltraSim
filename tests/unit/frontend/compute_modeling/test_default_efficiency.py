# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""No point an efficiency model learns from the default calibration exceeds efficiency 1: a point
above it has a wrong count or was measured on a warm cache, and every estimate learned from it errs
fast."""

from ultrasim.frontend.compute_modeling.pricing import (
    PROFILING_MODES,
    OpCallPricer,
    ProfilingTable,
    select_learned_points,
)
from ultrasim.machine_profile import (
    list_default_calibration_runs,
    read_default_calibration_accelerator,
)

_CLONE = (
    '["clone.default",[["tensor","bfloat16",["$R",4,37984],[37984,"$(37984 * R)",1]]],'
    '[["memory_format","contiguous_format"]]]'
)
# The points the rule exempts: graph replays of a clone that reread two argument sets from a warm
# L2. The exemption holds only for a point still above 1.
_OPEN = {
    ("graph_replay", "aten.clone", _CLONE, request_count) for request_count in (16, 32, 48, 64)
}


def test_default_efficiency_at_most_one():
    table = ProfilingTable.from_run_directories(list_default_calibration_runs())
    peaks = OpCallPricer(table, read_default_calibration_accelerator()).learning_peaks

    above = {
        (mode, directory, call.key_template, call.request_count): efficiency
        for mode in PROFILING_MODES
        for directory, call, _, efficiency in select_learned_points(table, peaks, mode)
        if efficiency > 1
    }

    new = sorted(set(above) - _OPEN)
    assert not new, "points above efficiency 1:\n" + "\n".join(
        f"{mode} {op} R {request_count} efficiency {above[mode, op, key, request_count]:.3f} {key}"
        for mode, op, key, request_count in new
    )
    assert _OPEN <= set(above), f"re-measured, no longer open: {sorted(_OPEN - set(above))}"
