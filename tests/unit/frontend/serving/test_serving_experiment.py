# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving experiment's sessions from its workload file, and the serving task over them."""

import pytest

from tests import builders, fakes
from ultrasim.experiment import Workload
from ultrasim.frontend.serving.experiment import ServingFiring, VllmServingTask, sessions
from ultrasim.frontend.serving.loop import BatchEntry, RequestPath, ServingSession

pytestmark = pytest.mark.cpu_only

TURNS = [
    {"prompt_length": 5, "response_length": 2, "tool_ns": 300},
    {"prompt_length": 9, "response_length": 2, "tool_ns": 0},
]


def workload_of(tmp_path, sequences: list[dict], clients: int | None = None) -> Workload:
    return Workload(builders.workload_file(tmp_path, [{"sequences": sequences}]), clients=clients)


def test_sessions_workload_arrivals(tmp_path):
    timed = [
        {"prompt_length": 8, "response_length": 1, "arrival_ns": 7_000},
        {"prompt_length": 8, "response_length": 1, "arrival_ns": 12_000},
    ]
    untimed = [{key: value for key, value in item.items() if key != "arrival_ns"} for item in timed]

    assert [item.arrival_ns for item in sessions(workload_of(tmp_path, timed))] == [0, 5_000]
    assert [item.arrival_ns for item in sessions(workload_of(tmp_path, untimed, clients=2))] == [
        0,
        0,
    ]
    with pytest.raises(ValueError):
        sessions(workload_of(tmp_path, [timed[0], untimed[1]]))


def prefill(prompt_id: int, tokens: int) -> BatchEntry:
    return BatchEntry(prompt_id, "prefill", tokens)


def decode(prompt_id: int) -> BatchEntry:
    return BatchEntry(prompt_id, "decode", 1)


OPEN_LOOP = (
    [
        {"prompt_length": 5, "response_length": 4, "arrival_ns": 7_000, "turns": TURNS},
        {"prompt_length": 6, "response_length": 1, "arrival_ns": 7_000},
    ],
    None,
    0,
    [(prefill(0, 5), prefill(1, 6)), (decode(0),), (prefill(2, 9),), (decode(2),)],
    [0, 0, 2_300],
    4_300,
)
CLOSED_LOOP = (
    [
        {"prompt_length": 6, "response_length": 1},
        {"prompt_length": 5, "response_length": 4, "turns": TURNS},
        {"prompt_length": 7, "response_length": 1},
    ],
    2,
    50,
    [
        (prefill(0, 6), prefill(1, 5)),
        (decode(1),),
        (prefill(2, 7),),
        (prefill(3, 9),),
        (decode(3),),
    ],
    [0, 0, 1_050, 2_350],
    None,
)


@pytest.mark.parametrize(
    ("sequences", "clients", "egress_ns", "batches", "arrivals", "makespan_ns"),
    [
        pytest.param(*OPEN_LOOP, id="open_loop"),
        pytest.param(*CLOSED_LOOP, id="closed_loop"),
    ],
)
def test_serving_task_open_and_closed_loop(
    tmp_path, sequences, clients, egress_ns, batches, arrivals, makespan_ns
):
    scheduler = fakes.FakeScheduler(batches=batches)
    engine = builders.serving_engine(tmp_path, [scheduler], gpu_count=1, step_ns=1_000)
    session = ServingSession(engine, RequestPath(egress_ns=egress_ns))
    workload = workload_of(tmp_path, sequences, clients)
    result = VllmServingTask(session).run(ServingFiring(tuple(sessions(workload)), clients))

    assert [prompt.arrival_ns for prompt in scheduler.added] == arrivals
    assert result.phases[0].seconds == pytest.approx(len(batches) * 1e-6)
    if makespan_ns is not None:
        assert session.close().makespan_ns == makespan_ns
