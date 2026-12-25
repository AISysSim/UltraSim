# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A workload file (`workload.json`): one JSON object, `{"steps": [{"step", "sequences": [...],
"moe_loads"?}]}`, `step` from 0 consecutive, each sequence `{"prompt_length", "response_length"?,
"batch_size"?, "arrival_ns"?, "mtp_accepted"?, "turns"?, "prefix_length"?}`; `response_length`
absent is 0 and `batch_size` (default 1) repeats the entry, so a uniform batch is one entry. One
format for training (a step is an iteration's global batch), serving (one step whose sequences carry
arrivals) and a plugin's workload (its steps, a step's sequences in dataloader order). What a kind
of workload refuses beyond the shape is its reader's."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

sequence_keys = (
    "prompt_length",
    "response_length",
    "batch_size",
    "arrival_ns",
    "mtp_accepted",
    "turns",
    "prefix_length",
)
turn_keys = ("prompt_length", "response_length", "tool_ns")
step_keys = ("step", "sequences", "moe_loads")


@dataclass(frozen=True)
class Turn:
    """One generate of a multi-turn request and the tool call after it."""

    prompt_length: int  # the tokens the engine was sent this turn
    response_length: int  # the tokens the engine generated this turn
    tool_ns: int  # the tool call after this generate; 0 when none


@dataclass(frozen=True)
class Request:
    prompt_length: int
    response_length: int = 0
    arrival_ns: int | None = None
    mtp_accepted: int | None = (
        None  # accepted drafts over its decode; only on a simulation with speculative decoding
    )
    turns: tuple[Turn, ...] | None = (
        None  # only on a request that called a tool; response_length is the trainer's
    )
    prefix_length: int | None = None


@dataclass(frozen=True)
class Step:
    step: int
    sequences: tuple[Request, ...]
    moe_loads: tuple[tuple[int, ...], ...] | None = (
        None  # [moe layer][expert] token-expert assignments routed
    )


@dataclass(frozen=True)
class Workload:
    steps: tuple[Step, ...]


def _unknown(where: str, item: dict, known: tuple) -> None:
    unknown = sorted(set(item) - set(known))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")


def _turns(where: str, turns) -> tuple[Turn, ...]:
    if (
        not isinstance(turns, list)
        or not turns
        or not all(isinstance(turn, dict) for turn in turns)
    ):
        raise ValueError(f"{where}: turns {turns!r} is not a list of turn objects")
    read = []
    for number, turn in enumerate(turns):
        turn_where = f"{where} turn {number}"
        _unknown(turn_where, turn, turn_keys)
        for key in turn_keys:
            if key not in turn:
                raise ValueError(f"{turn_where}: no {key}")
            if type(turn[key]) is not int:
                raise ValueError(f"{turn_where}: {key} {turn[key]!r} is not an integer")
        read.append(Turn(**turn))
    return tuple(read)


def _check_turns(where: str, prompt_length: int, turns: tuple[Turn, ...]) -> None:
    if len(turns) == 1 and turns[0].tool_ns == 0:
        raise ValueError(f"{where} is one turn with no tool call")
    if turns[0].prompt_length != prompt_length:
        raise ValueError(
            f"{where} turn 0 prompt_length {turns[0].prompt_length} != {prompt_length}"
        )
    for number in range(len(turns) - 1):
        sent = turns[number].prompt_length + turns[number].response_length
        if turns[number + 1].prompt_length < sent:
            raise ValueError(
                f"{where} turn {number + 1} prompt_length {turns[number + 1].prompt_length} below "
                f"turn "
                f"{number}'s prompt and response, {sent}"
            )


def _read_sequence(sequence_where: str, sequence) -> list[Request]:
    """One sequence entry, repeated `batch_size` times."""
    if not isinstance(sequence, dict):
        raise ValueError(f"{sequence_where} is not an object")
    _unknown(sequence_where, sequence, sequence_keys)
    if "prompt_length" not in sequence:
        raise ValueError(f"{sequence_where}: no prompt_length")
    for key, value in sequence.items():
        if key != "turns" and type(value) is not int:
            raise ValueError(f"{sequence_where}: {key} {value!r} is not an integer")
    sequence = dict(sequence)
    batch_size = sequence.pop("batch_size", 1)
    if batch_size < 1:
        raise ValueError(f"{sequence_where}: batch_size {batch_size} is below 1")
    if "turns" in sequence:
        sequence["turns"] = _turns(sequence_where, sequence["turns"])
    return [Request(**sequence)] * batch_size


def _read_step(path, index: int, step, first: Step | None) -> Step:
    """Step `index` of the file; `first`, step 0 once read, sets the sequence count."""
    if not isinstance(step, dict):
        raise ValueError(f"{path} step {index} is not an object")
    where = f"{path} step {step.get('step')}"
    _unknown(where, step, step_keys)
    if step.get("step") != index:
        raise ValueError(f"{where} where step {index} is next")
    if "sequences" not in step:
        raise ValueError(f"{where}: no sequences")
    sequences = []
    for number, sequence in enumerate(step["sequences"]):
        sequences.extend(_read_sequence(f"{where} sequence {number}", sequence))
    for number, request in enumerate(sequences):
        if request.turns is not None:
            _check_turns(f"{where}: request {number}", request.prompt_length, request.turns)
    if first is not None and len(sequences) != len(first.sequences):
        raise ValueError(
            f"{where} holds {len(sequences)} sequences, step 0 holds {len(first.sequences)}"
        )
    loads = step.get("moe_loads")
    if loads is not None:
        loads = tuple(tuple(layer) for layer in loads)
    return Step(index, tuple(sequences), loads)


def read_workload(path) -> Workload:
    """The file's steps, each entry repeated `batch_size` times. Refuses, naming step and sequence:
    no steps, a step or sequence that is not an object, an unknown key at any level, a missing
    `sequences` or `prompt_length`, a sequence value that is not an integer, a `batch_size` below 1,
    `turns` that is not a non-empty list of objects each holding exactly `turn_keys` as integers,
    `turns` of one turn with no tool call (a plain request's form), whose turn 0 prompt_length !=
    the request's or whose turn k+1 prompt is shorter than turn k's prompt and response, a gap in
    `step`, a sequence count that differs between the steps."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    _unknown(str(path), document, ("steps",))
    if not document.get("steps"):
        raise ValueError(f"{path}: no steps")
    steps = []
    for index, step in enumerate(document["steps"]):
        first = steps[0] if steps else None
        steps.append(_read_step(path, index, step, first))
    return Workload(tuple(steps))
