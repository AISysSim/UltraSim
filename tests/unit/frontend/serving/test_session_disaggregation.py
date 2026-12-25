# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Requests routed over several instances, and the KV handed from a prefill instance to a decode
instance."""

import pytest

from tests import builders, common, fakes
from ultrasim.frontend.serving.loop import BatchEntry, Parallelism, Prompt, ServingSession

pytestmark = pytest.mark.cpu_only


def prefill(prompt_id: int, tokens: int) -> BatchEntry:
    return BatchEntry(prompt_id, "prefill", tokens)


def decode(prompt_id: int) -> BatchEntry:
    return BatchEntry(prompt_id, "decode", 1)


def added_ids(scheduler) -> list[int]:
    return [prompt.id for prompt in scheduler.added]


def test_serving_session_round_robin(tmp_path):
    instance = builders.serving_instance
    prompts = [Prompt(index, 8, 1, arrival_ns=1_000 * index) for index in (3, 1, 0, 2)]

    both = [
        fakes.FakeScheduler(batches=[(prefill(0, 8),), (prefill(2, 8),)]),
        fakes.FakeScheduler(batches=[(prefill(1, 8),), (prefill(3, 8),)]),
    ]
    session = ServingSession(
        builders.serving_engine(
            tmp_path / "both",
            both,
            serving={"instances": [instance("both", [0, 1, 2, 3]), instance("both", [4, 5, 6, 7])]},
            parallelism=Parallelism(8, 4, 4),
        )
    )
    session.restart()
    session.submit(prompts)
    session.advance(10**9)
    assert [added_ids(scheduler) for scheduler in both] == [[0, 2], [1, 3]]

    named = [
        fakes.FakeScheduler(),
        fakes.FakeScheduler(batches=[(prefill(0, 8),), (prefill(1, 8),)]),
    ]
    session = ServingSession(
        builders.serving_engine(
            tmp_path / "named",
            named,
            serving={"instances": [instance("both", [0, 1, 2, 3]), instance("both", [4, 5, 6, 7])]},
            parallelism=Parallelism(8, 4, 4),
        )
    )
    session.restart()
    session.submit([Prompt(0, 8, 1), Prompt(1, 8, 1)], instance=1)
    session.advance(10**9)
    assert [added_ids(scheduler) for scheduler in named] == [[], [0, 1]]

    layout = [
        fakes.FakeScheduler(batches=[(prefill(0, 8),), (prefill(2, 8),)]),
        fakes.FakeScheduler(batches=[(), (decode(0),), (), (decode(2),)]),
        fakes.FakeScheduler(batches=[(prefill(1, 8),), (prefill(3, 8),)]),
        fakes.FakeScheduler(batches=[(), (decode(1),), (), (decode(3),)]),
    ]
    session = ServingSession(
        builders.serving_engine(
            tmp_path / "disaggregated",
            layout,
            serving={
                "instances": [
                    instance("prefill", [0], tensor_parallel=1),
                    instance("decode", [1], tensor_parallel=1),
                    instance("prefill", [2], tensor_parallel=1),
                    instance("decode", [3], tensor_parallel=1),
                ],
                "kv_transfer_bytes_per_s": 1e9,
            },
            parallelism=Parallelism(4, 1, 1),
            token_count_to_kv_bytes={8: 8_000},
        )
    )
    session.restart()
    session.submit(prompts)
    session.advance(10**9)
    assert [added_ids(scheduler) for scheduler in (layout[0], layout[2])] == [[0, 2], [1, 3]]
    assert [
        [prompt.id for prompt in scheduler.added_prefilled] for scheduler in (layout[1], layout[3])
    ] == [[0, 2], [1, 3]]


def test_serving_session_kv_handover(tmp_path):
    instance = builders.serving_instance
    prefill_scheduler = fakes.FakeScheduler(batches=[(prefill(0, 40),)])
    decode_scheduler = fakes.FakeScheduler(batches=[(), (decode(0),), (decode(0),), (decode(0),)])
    session = ServingSession(
        builders.serving_engine(
            tmp_path,
            [prefill_scheduler, decode_scheduler],
            serving={
                "instances": [instance("prefill", [0, 1, 2, 3]), instance("decode", [4, 5, 6, 7])],
                "kv_transfer_bytes_per_s": 1e9,
            },
            parallelism=Parallelism(8, 4, 4),
            token_count_to_kv_bytes={40: 40_000},
        )
    )
    session.restart()
    session.submit([Prompt(0, 40, 3)])
    session.advance(10**9)
    row = common.timeline_rows(session.close())[0]

    assert (row["prefill_finish_ns"], row["landing_ns"]) == (10_000, 20_000)
    assert row["token_finish_ns"] == [30_000, 40_000, 50_000]


def turn_reads_ns(tmp_path, *, decode_prefix_hits: bool) -> list[int]:
    """Each turn's KV read: turn 0 of 40 prompt tokens and 30 output tokens, then turn 1 of 90
    tokens sent when the client sees turn 0 end, the instances idle at each hand-over."""
    instance = builders.serving_instance
    prefill_scheduler = fakes.FakeScheduler(batches=[(prefill(0, 40),), (prefill(1, 90),)])
    decode_scheduler = fakes.FakeScheduler(
        batches=[(), *[(decode(0),)] * 30, (), (decode(1),)],
        prompt_id_to_cached_tokens={0: 0, 1: 64},
    )
    session = ServingSession(
        builders.serving_engine(
            tmp_path,
            [prefill_scheduler, decode_scheduler],
            serving={
                "instances": [instance("prefill", [0, 1, 2, 3]), instance("decode", [4, 5, 6, 7])],
                "kv_transfer_bytes_per_s": 1e9,
            },
            parallelism=Parallelism(8, 4, 4),
            block_tokens=16,
            token_count_to_kv_bytes={tokens: 1_000 * tokens for tokens in (32, 40, 48, 90)},
        ),
        decode_prefix_hits=decode_prefix_hits,
    )
    session.restart()
    seen_ns = 0
    for prompt in (Prompt(0, 40, 30), Prompt(1, 90, 1)):
        session.submit([Prompt(prompt.id, prompt.prompt_tokens, prompt.output_tokens, seen_ns)])
        while session.next_start_ns() is not None:
            seen_ns = session.step().seen_ns
    rows = common.timeline_rows(session.close())
    return [rows[index]["landing_ns"] - rows[index]["prefill_finish_ns"] for index in (0, 1)]


def test_serving_session_decode_prefix_hits(tmp_path):
    assert turn_reads_ns(tmp_path / "on", decode_prefix_hits=True) == [12_000, 8_000]
    assert turn_reads_ns(tmp_path / "off", decode_prefix_hits=False) == [10_000, 22_500]

    session = ServingSession(
        builders.serving_engine(tmp_path / "none", [fakes.FakeScheduler()]),
        decode_prefix_hits=True,
    )
    with pytest.raises(ValueError):
        session.restart()
