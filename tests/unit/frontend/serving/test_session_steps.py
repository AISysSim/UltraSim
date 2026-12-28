# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One serving session's steps: what a step holds, how its GPU and host times combine, and when a
late prompt joins."""

import pytest

from tests import builders, common, fakes
from ultrasim.frontend.serving.loop import BatchEntry, Prompt, ServingSession

pytestmark = pytest.mark.cpu_only


def prefill(prompt_id: int, tokens: int) -> BatchEntry:
    return BatchEntry(prompt_id, "prefill", tokens)


def decode(prompt_id: int) -> BatchEntry:
    return BatchEntry(prompt_id, "decode", 1)


def started_session(engine, *prompts: Prompt) -> ServingSession:
    session = ServingSession(engine)
    session.restart()
    session.submit(prompts)
    return session


def test_serving_session_prefill_then_decode(tmp_path):
    scheduler = fakes.FakeScheduler(batches=[(prefill(0, 8),), (decode(0),), (decode(0),)])
    engine = builders.serving_engine(tmp_path, [scheduler], gpu_count=1)
    session = started_session(engine, Prompt(0, 8, 3))
    steps = session.advance(10**9)

    assert len(steps) == 3
    assert [(step.row.prefill_tokens, step.row.decode_tokens) for step in steps] == [
        (8, 0),
        (0, 1),
        (0, 1),
    ]
    assert [step.completed for step in steps] == [(), (), (0,)]
    result = session.close()
    row = common.timeline_rows(result)[0]
    assert (row["first_token_ns"], row["token_finish_ns"]) == (10_000, [10_000, 20_000, 30_000])
    assert result.makespan_ns == 30_000


def test_serving_session_gpu_time_parts(tmp_path):
    scheduler = fakes.FakeScheduler(batches=[(prefill(0, 8),)])
    engine = builders.serving_engine(
        tmp_path,
        [scheduler],
        gpu_count=1,
        costs={(0, "step"): builders.step_timing(10_000, graph_kernels=5)},
        graph_kernel_gap_ns=100,
        attention_ns=2_500,
        moe_excess_ns=300,
        routing_draw_ns=40,
    )
    (step,) = started_session(engine, Prompt(0, 8, 1)).advance(10**9)

    assert step.row.gpu_ns == 13_340


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize(("unit_ns", "host_is_shorter"), [(100, True), (1_000, False)])
def test_serving_session_async_host_overlap(tmp_path, async_scheduling, unit_ns, host_is_shorter):
    scheduler = fakes.FakeScheduler(batches=[(prefill(0, 8),)])
    engine = builders.serving_engine(
        tmp_path,
        [scheduler],
        gpu_count=1,
        unit_ns=unit_ns,
        async_scheduling=async_scheduling,
    )
    (step,) = started_session(engine, Prompt(0, 8, 1)).advance(10**9)
    row = step.row

    assert row.gpu_ns == 10_000
    assert (row.cpu_ns < row.gpu_ns) == host_is_shorter
    assert sum(row.mechanism_to_host_ns.values()) == row.cpu_ns
    expected_ns = max(row.gpu_ns, row.cpu_ns) if async_scheduling else row.gpu_ns + row.cpu_ns
    assert row.finish_ns - row.start_ns == expected_ns


def test_serving_session_late_prompt_boundary(tmp_path):
    scheduler = fakes.FakeScheduler(
        batches=[(prefill(0, 40),), (decode(0), prefill(1, 8)), (decode(1),)]
    )
    session = started_session(
        builders.serving_engine(tmp_path, [scheduler], gpu_count=1), Prompt(0, 40, 2)
    )
    session.step()
    session.submit([Prompt(1, 8, 2, arrival_ns=5_000)])
    session.advance(10**9)
    row = common.timeline_rows(session.close())[1]

    assert (row["queued_ns"], row["first_scheduled_ns"]) == (10_000, 10_000)
    assert (row["first_token_ns"], row["finish_ns"]) == (20_000, 30_000)


def test_serving_session_label_time_counts_steps(tmp_path):
    # three steps of one cached shape, each charging the shape's priced calls, its own attention,
    # its MoE excess and its routing draw
    scheduler = fakes.FakeScheduler(batches=[(prefill(0, 8),), (decode(0),), (decode(0),)])
    shape_label_to_ms = {"measured": 0.006, "fallback_efficiency": 0.004}
    engine = builders.serving_engine(
        tmp_path,
        [scheduler],
        gpu_count=1,
        costs={(0, "step"): builders.step_timing(10_000, label_to_ms=shape_label_to_ms)},
        attention_ns=2_500,
        moe_excess_ns=300,
        routing_draw_ns=40,
    )
    session = started_session(engine, Prompt(0, 8, 3))
    steps = session.advance(10**9)

    result = session.result("engine", "serve")

    label_to_ms = result.gpu_model_to_pricing[engine.gpu_model].label_to_ms
    assert label_to_ms == pytest.approx(
        {
            "measured": 0.018,
            "fallback_efficiency": 0.012,
            "attention": 0.0075,
            "moe_excess": 0.0009,
            "routing_draw": 0.00012,
        }
    )
    # with no kernel gap, every ns of a step's GPU time is priced at a label
    assert sum(step.row.gpu_ns for step in steps) == 38_520
    assert sum(label_to_ms.values()) * 1e6 == pytest.approx(38_520)
