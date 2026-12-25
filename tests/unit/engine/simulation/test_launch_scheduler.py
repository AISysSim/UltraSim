# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The launch scheduler against launch slots that answer a script. A program is an opaque
workload to the scheduler, so a test passes an integer and the script answers it."""

import threading

import pytest

from tests import fakes
from tests.common import results_within
from ultrasim.engine.simulation.launch_scheduler import LaunchScheduler

pytestmark = pytest.mark.cpu_only

_wait_s = 10.0


def test_launch_scheduler_routes_each_answer():
    lock = threading.Lock()
    in_slot_now = 0
    most_in_slot = 0

    def answer(program):
        nonlocal in_slot_now, most_in_slot
        with lock:
            in_slot_now += 1
            most_in_slot = max(most_in_slot, in_slot_now)
        # Hold the slot briefly, so a second program in it would overlap this one.
        threading.Event().wait(0.01)
        with lock:
            in_slot_now -= 1
        return fakes.FakeTimeline(program_finish_ns=program)

    scheduler = LaunchScheduler([fakes.FakeSlot(0, 1 << 30, answer)])

    def caller(first_program):
        return [
            scheduler.simulate(program, None).program_finish_ns
            for program in (first_program, first_program + 1)
        ]

    answers = results_within(
        _wait_s, *(lambda first=first: caller(first) for first in (10, 20, 30))
    )
    results_within(_wait_s, scheduler.close)

    assert answers == [[10, 11], [20, 21], [30, 31]]
    assert most_in_slot == 1


def test_launch_scheduler_spreads_over_slots():
    started = {program: threading.Event() for program in (1, 2)}
    released = threading.Event()

    def hold(program):
        started[program].set()
        assert released.wait(_wait_s)
        return fakes.FakeTimeline(program_finish_ns=program)

    scheduler = LaunchScheduler(
        [fakes.FakeSlot(slot_index, 1 << 30, hold) for slot_index in (0, 1)]
    )
    figures = {1: {}, 2: {}}
    futures = [scheduler.submit(program, None, figures[program]) for program in (1, 2)]

    # Both programs started while neither has ended.
    assert all(event.wait(_wait_s) for event in started.values())
    assert not any(future.done() for future in futures)
    released.set()
    for future in futures:
        future.result(_wait_s)
    results_within(_wait_s, scheduler.close)

    assert {figures[1]["slot"], figures[2]["slot"]} == {0, 1}
