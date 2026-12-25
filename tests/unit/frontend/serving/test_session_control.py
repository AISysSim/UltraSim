# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Pausing a serving session at a weight sync, resuming it, and the engine step shapes its result
counts."""

import pytest

from tests import builders, fakes
from ultrasim.frontend.serving.loop import BatchEntry, Prompt, ServingSession

pytestmark = pytest.mark.cpu_only


def test_serving_session_pause_returns_unfinished(tmp_path):
    scheduler = fakes.FakeScheduler(
        batches=[
            (BatchEntry(0, "prefill", 8), BatchEntry(1, "prefill", 8)),
            (BatchEntry(1, "decode", 1),),
        ]
    )
    session = ServingSession(builders.serving_engine(tmp_path, [scheduler], gpu_count=1))
    session.restart()
    session.submit([Prompt(0, 8, 1), Prompt(1, 8, 3), Prompt(2, 8, 2, arrival_ns=50_000)])
    session.advance(10_000)

    assert session.pause() == [(Prompt(1, 8, 3), 2), (Prompt(2, 8, 2, arrival_ns=50_000), 0)]
    assert session.in_flight_count() == 0

    session.resume(100_000)
    session.submit([Prompt(3, 8, 1)])
    assert session.next_start_ns() == 100_000


def prefill_or_decode(batch) -> tuple:
    return ("prefill",) if batch[0].phase == "prefill" else ("decode",)


def test_serving_session_result_counts_shapes(tmp_path):
    scheduler = fakes.FakeScheduler(
        batches=[
            (BatchEntry(0, "prefill", 8),),
            (BatchEntry(0, "decode", 1),),
            (BatchEntry(0, "decode", 1),),
        ]
    )
    engine = builders.serving_engine(
        tmp_path,
        [scheduler],
        gpu_count=1,
        costs={
            (0, ("prefill",)): builders.step_timing(10_000),
            (0, ("decode",)): builders.step_timing(10_000),
        },
        step_shape=prefill_or_decode,
    )
    session = ServingSession(engine)
    session.restart()
    session.submit([Prompt(0, 8, 3)])
    session.advance(10**9)
    result = session.result("engine", "serve")

    assert [call.uses for call in result.sim_calls] == [1, 2]
    engine_phase = result.phases[0]
    assert len(engine_phase.terms) == 1
    assert engine_phase.seconds == pytest.approx(30e-6)
