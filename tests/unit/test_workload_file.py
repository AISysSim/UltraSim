# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The workload file: its steps, sequences and turns read as written; a malformed one refused."""

import pytest

from tests.builders import workload_file
from ultrasim.workload import Request, Step, Turn, read_workload

pytestmark = pytest.mark.cpu_only


def test_workload_batch_size_repeats_request(tmp_path):
    batched = workload_file(tmp_path, [{"sequences": [{"prompt_length": 7, "batch_size": 3}]}])
    listed = workload_file(
        tmp_path, [{"sequences": [{"prompt_length": 7}] * 3}], name="listed.json"
    )

    steps = read_workload(batched).steps

    assert steps[0].sequences == (Request(7),) * 3
    assert steps == read_workload(listed).steps
    assert steps[0].sequences[0].response_length == 0


def test_workload_reads_step_fields(tmp_path):
    turns = [
        {"prompt_length": 10, "response_length": 5, "tool_ns": 100},
        {"prompt_length": 20, "response_length": 5, "tool_ns": 0},
    ]
    path = workload_file(
        tmp_path,
        [
            {
                "sequences": [{"prompt_length": 10, "mtp_accepted": 1, "turns": turns}],
                "moe_loads": [[1, 2]],
            },
            {"sequences": [{"prompt_length": 10, "arrival_ns": 7}]},
        ],
    )

    workload = read_workload(path)

    assert workload.steps == (
        Step(
            0,
            (Request(10, mtp_accepted=1, turns=(Turn(10, 5, 100), Turn(20, 5, 0))),),
            ((1, 2),),
        ),
        Step(1, (Request(10, arrival_ns=7),)),
    )


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [
                {
                    "sequences": [
                        {
                            "prompt_length": 10,
                            "turns": [
                                {"prompt_length": 10, "response_length": 5, "tool_ns": 100},
                                {"prompt_length": 14, "response_length": 5, "tool_ns": 0},
                            ],
                        }
                    ]
                }
            ],
            id="turn-prompt-below-history",
        ),
        pytest.param(
            [
                {"sequences": [{"prompt_length": 7}]},
                {"sequences": [{"prompt_length": 7}, {"prompt_length": 7}]},
            ],
            id="sequence-count-changes",
        ),
    ],
)
def test_workload_rejects_invalid_steps(tmp_path, steps):
    with pytest.raises(ValueError):
        read_workload(workload_file(tmp_path, steps))
