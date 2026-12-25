# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The size DAG over the symbol `T` and the domain that evaluates it and decides its conditions."""

import math

import pytest

from ultrasim.frontend.symbolic import (
    SymbolDomain,
    SymbolicRefusal,
    T,
    abs_,
    ceil,
    floor,
    gt,
    int_,
    lt,
    maximum,
    minimum,
    where,
)

pytestmark = pytest.mark.cpu_only

# each node over `T`, with the Python expression it must equal at every `T`
cases = [
    (T + 5, lambda t: t + 5),
    (3 - T, lambda t: 3 - t),
    (T * T, lambda t: t * t),
    (-17 // T, lambda t: -17 // t),
    (-T % 7, lambda t: -t % 7),
    (T / 4, lambda t: t / 4),
    (T**2, lambda t: t**2),
    (2**T, lambda t: 2**t),
    (ceil(T / 3), lambda t: math.ceil(t / 3)),
    (floor(T / 3), lambda t: math.floor(t / 3)),
    (int_(-T / 3), lambda t: int(-t / 3)),
    (abs_(5 - T), lambda t: abs(5 - t)),
    (minimum(T, 10), lambda t: min(t, 10)),
    (maximum(T, 10), lambda t: max(t, 10)),
    (where(lt(T, 10), T * 2, T - 1), lambda t: t * 2 if t < 10 else t - 1),
    (gt(T, 8), lambda t: t > 8),
]
rows = [
    pytest.param((2, 3, 5, 8, 13, 64, 127, 128, 129, 1000), node, python, id=f"case{index}")
    for index, (node, python) in enumerate(cases)
] + [
    pytest.param((2, 4, 8, 16), (T + 7) // 8 * 8, lambda t: (t + 7) // 8 * 8, id="round-up"),
    pytest.param((3037000500, 1 << 40), T * T, lambda t: t * t, id="past-int64"),
]


@pytest.mark.parametrize(("token_counts", "node", "python"), rows)
def test_size_dag_values_match_python(token_counts, node, python):
    expected = [python(t) for t in token_counts]
    values = SymbolDomain(token_counts).values(node)
    assert values == expected
    assert [type(value) for value in values] == [type(value) for value in expected]


def test_size_domain_decides_condition():
    domain = SymbolDomain((2, 4, 8, 16))
    assert domain.decide(lt(T, 100), "site") is True
    assert domain.decide(gt(T, 100), "site") is False
    with pytest.raises(SymbolicRefusal) as refusal:
        domain.decide(lt(T, 8), "site")
    assert refusal.value.kind == "branch"
    assert refusal.value.witnesses == (2, 8)
