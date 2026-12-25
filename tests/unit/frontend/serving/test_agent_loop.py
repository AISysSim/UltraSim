# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The agent loop: a session's later turn sent when its earlier one ends, and an aborted request
sent again."""

import pytest

from tests import builders, fakes
from ultrasim.frontend.serving.agent_loop import AgentLoop, Session, ToolTime, TurnRef
from ultrasim.frontend.serving.loop import BatchEntry, Prompt, ServingSession
from ultrasim.workload import Request, Turn

pytestmark = pytest.mark.cpu_only


def agent_loop(tmp_path, scheduler, step_ns: int) -> AgentLoop:
    engine = builders.serving_engine(tmp_path, [scheduler], gpu_count=1, step_ns=step_ns)
    return AgentLoop(ServingSession(engine), ToolTime())


def test_agent_loop_sends_later_turn(tmp_path):
    # Session "b" is the second submitted, so its turn 0 is prompt 1, whose ids (all 1) differ
    # from the 0 that pads a later turn past them.
    scheduler = fakes.FakeScheduler(
        batches=[
            (BatchEntry(0, "prefill", 3), BatchEntry(1, "prefill", 5)),
            (BatchEntry(1, "decode", 1),),
            (BatchEntry(2, "prefill", 9),),
            (BatchEntry(2, "decode", 1),),
        ]
    )
    loop = agent_loop(tmp_path, scheduler, 1_000)
    loop.restart()
    request = Request(5, 4, turns=(Turn(5, 2, 300), Turn(9, 2, 0)))
    loop.submit([Session("a", Request(3, 1), 0), Session("b", request, 0)])
    ended = []
    while (until_ns := loop.next_end_ns()) is not None:
        ended += loop.advance(until_ns)

    assert ended == [(1_000, TurnRef(0, "a", 0)), (4_300, TurnRef(1, "b", 1))]
    assert [prompt.arrival_ns for prompt in scheduler.added] == [0, 0, 2_300]
    assert scheduler.added[2].prompt_token_ids == (1, 1, 1, 1, 1, 0, 0, 0, 0)


def test_agent_loop_resubmit_aborted(tmp_path):
    scheduler = fakes.FakeScheduler(
        batches=[
            (BatchEntry(0, "prefill", 8),),
            (BatchEntry(0, "decode", 1),),
            (BatchEntry(2, "prefill", 10),),
            (BatchEntry(2, "decode", 1),),
            (BatchEntry(1, "prefill", 8),),
        ]
    )
    loop = agent_loop(tmp_path, scheduler, 10_000)
    loop.restart()
    loop.submit([Session("a", Request(8, 4), 0), Session("b", Request(8, 1), 50_000)])
    loop.advance(10_000)
    loop.abort(20_000)
    loop.resubmit(20_000, after_abort_ns=500)
    while (until_ns := loop.next_end_ns()) is not None:
        loop.advance(until_ns)

    assert scheduler.added[1:] == [
        Prompt(2, 10, 2, 20_500, (0,) * 10),
        Prompt(1, 8, 1, 50_000),
    ]
