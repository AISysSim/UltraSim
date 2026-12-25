# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The calibration profile's print: a passing profile writes its CSV, a failing one writes none."""

import pytest

from ultrasim.frontend.host_spans.profile_print import print_profile

pytestmark = pytest.mark.cpu_only

two_units = (
    ("vllm", "schedule", "host", "call", 1500.0),
    ("vllm", "sample", "host", "call", 2500.0),
)
passing = {"units": two_units, "counts": (), "gaps": (), "predicts": (), "absent": ()}
two_rows = (
    "engine,mechanism,resource,unit,value\n"
    "vllm,schedule,host,call,1500.0\n"
    "vllm,sample,host,call,2500.0\n"
)


@pytest.mark.parametrize(
    ("profile", "status", "csv_text"),
    [
        pytest.param(passing, 0, two_rows, id="passes"),
        pytest.param({**passing, "units": (*two_units, two_units[0])}, 1, None, id="duplicate_key"),
        pytest.param(
            {**passing, "units": (("vllm", "schedule", "host", "call", 0.0),)},
            1,
            None,
            id="unit_zero",
        ),
        pytest.param(
            {**passing, "gaps": (("outer", 0.03, 0.5, 0.001, True),)}, 1, None, id="judged_gap"
        ),
        pytest.param(
            {**passing, "predicts": (("vllm", "schedule", "host", 0.11),)},
            1,
            None,
            id="prediction_error",
        ),
        pytest.param(
            {**passing, "counts": (("vllm", "batch", 4, 5),)}, 1, None, id="count_mismatch"
        ),
        pytest.param(
            {**passing, "absent": (("normal", "vllm", "schedule", "host"),)},
            1,
            None,
            id="absent_row",
        ),
    ],
)
def test_profile_print_rejects_failing_check(tmp_path, profile, status, csv_text):
    out = tmp_path / "profile.csv"

    returned = print_profile(spreads=(), overhead=(10, 50.0, 0.001), out=out, **profile)

    assert returned == status
    assert (out.read_text() if out.exists() else None) == csv_text
