# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The serving metrics of per-request rows, worked out by hand."""

import pytest

from ultrasim.frontend.serving.metrics import metrics, token_gaps_ms

pytestmark = pytest.mark.cpu_only

MS = 1_000_000


def row(arrival: int, scheduled: int, tokens: list[int]) -> dict:
    """A timeline row in ms: queued at its arrival, tokens finishing at `tokens`."""
    return {
        "arrival_ns": arrival * MS,
        "queued_ns": arrival * MS,
        "first_scheduled_ns": scheduled * MS,
        "first_token_ns": tokens[0] * MS,
        "token_finish_ns": [token * MS for token in tokens],
        "finish_ns": tokens[-1] * MS,
        "output_tokens": len(tokens),
    }


# Scheduling delays 10, 100, 0 ms; TTFTs 50, 130, 60 ms; TPOTs 20, 100/3, 10 ms.
ROWS = [row(0, 10, [50, 60, 90]), row(20, 120, [150, 250, 250, 250]), row(40, 40, [100, 110])]


def test_serving_metrics_hand_values():
    values = metrics(ROWS)

    assert values["requests"] == 3
    assert values["makespan_s"] == pytest.approx(0.25)
    assert values["ttft_p50_ms"] == pytest.approx(60)
    assert values["tpot_p50_ms"] == pytest.approx(20)
    assert values["throughput_tokens_per_s"] == pytest.approx(9 / 0.25)
    assert values["scheduling_delay_p99_ms"] == pytest.approx(10 + 0.98 * 90)

    client_fields = ("arrival_ns", "first_token_ns", "finish_ns", "output_tokens")
    client_rows = [{key: full[key] for key in client_fields} for full in ROWS]
    client_values = metrics(client_rows)
    absent = ("tbt_p99_ms", "scheduling_delay_p99_ms")
    assert not set(absent) & set(client_values)
    assert set(absent) <= set(values)
    assert client_values == {key: value for key, value in values.items() if key not in absent}


def test_token_gaps_split_chunks():
    assert token_gaps_ms([token * MS for token in (10, 20, 40, 40, 40, 40)]) == [10, 5, 5, 5, 5]
    assert token_gaps_ms([10 * MS]) == []
