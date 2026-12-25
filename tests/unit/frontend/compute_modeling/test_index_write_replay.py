# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""An index write of a 0-dim value is replayed as a step calls it: `target[mask] = 0` passes a
Python scalar, a CPU tensor, which torch fills by one masked-fill GPU kernel. The replay runs on the
GPU, so the module is no `cpu_only` one."""

import json

import pytest

from ultrasim.frontend.compute_modeling.profiler import UnprofiledOpCall, measure_op_call


@pytest.mark.parametrize(
    "overload, kernel_count",
    [
        # the masked fill alone
        ("index_put_", 1),
        # a copy of the target, then the masked fill
        ("index_put", 2),
    ],
)
def test_masked_scalar_write_launches_masked_fill(overload, kernel_count):
    target = ["tensor", "bfloat16", [1, 512, 256], [131072, 256, 1]]
    mask = ["tensor", "bool", [1, 512], [512, 1]]
    key = json.dumps([f"{overload}.default", [target, [mask], ["tensor", "bfloat16", [], []]], []])
    call = UnprofiledOpCall(f"aten.{overload}", key, 0, 0, 0, 0, frozenset({"kernel_only"}), key)

    row = measure_op_call(call, key)["row"]

    assert row["kernel_only_kernel_count"] == kernel_count
