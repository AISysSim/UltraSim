# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The client side of serving: sessions of turns on one serving session (`ServingSession`), each
later turn sent at its ready time. It joins the serving loop by `session.submit` and
`SessionStep.completed` only."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Protocol

from ultrasim.frontend.serving.loop import Prompt, ServingSession
from ultrasim.frontend.serving.vllm.scheduler import continued_ids, first_ids
from ultrasim.workload import Request, Turn


@dataclass(frozen=True)
class Session:
    """One client's request, its plan `request.turns` or one turn, its first turn sent at
    `arrival_ns`; the loop never reads `tag`."""

    tag: object
    request: Request
    arrival_ns: int


@dataclass(frozen=True)
class TurnRef:
    """Turn `turn` of session `session` (its index in submit order)."""

    session: int
    tag: object
    turn: int


@dataclass(frozen=True)
class Aborted:
    """An abort's tags: one a request that had arrived in the engine, in abort order; each session
    between two turns."""

    arrived: tuple[object, ...]
    between: frozenset[object]


@dataclass(frozen=True)
class _StartedSession:
    session: Session
    plan: tuple[Turn, ...]
    first_ids: tuple[int, ...]
    instance: int | None


@dataclass(frozen=True)
class _AbortedRequest:
    """A request an abort took at `abort_ns`, `sampled` its tokens sampled by then."""

    turn: TurnRef
    prompt: Prompt
    sampled: int
    abort_ns: int


class ReadyTime(Protocol):
    """When a session's next turn is ready."""

    def turn_ended(self, turn: TurnRef, end_ns: int, tool_ns: int, last: bool) -> None:
        """`turn` ended at `end_ns` and calls a tool for `tool_ns`; called at every completion, in
        completed order."""

    def take_ready(self) -> list[tuple[int, TurnRef]]:
        """Each next turn ready since the last call, (ready ns, turn), emptied."""


class ToolTime:
    """Serving's ready time: a turn's end plus its tool call, on no queue."""

    def __init__(self) -> None:
        self.ready: list[tuple[int, TurnRef]] = []

    def turn_ended(self, turn: TurnRef, end_ns: int, tool_ns: int, last: bool) -> None:
        if not last:
            self.ready.append((end_ns + tool_ns, dataclasses.replace(turn, turn=turn.turn + 1)))

    def take_ready(self) -> list[tuple[int, TurnRef]]:
        taken, self.ready = self.ready, []
        return taken


class AgentLoop:
    """Sessions on `session`, one request id sequence over first turns, later turns and resends from
    `restart`. A turn-0 prompt's ids are `first_ids` of its id; a later turn and a resend continue
    them (`continued_ids`), so they hit the prefix cache. `ready` says when each later turn is
    sent."""

    def __init__(self, session: ServingSession, ready: ReadyTime) -> None:
        self.session = session
        self.ready = ready
        self.next_id = 0
        self.prompts: dict[int, TurnRef] = {}
        self.sessions: list[_StartedSession] = []
        self.between: set[object] = set()
        self.aborted: list[_AbortedRequest] = []
        self.unsent: list[tuple[TurnRef, Prompt]] = []

    def restart(self, moe_loads=None) -> None:
        """A fresh opening of the session at `moe_loads`, ids from 0."""
        self.clear()
        self.session.restart(moe_loads)
        self.next_id = 0

    def submit(self, sessions: list[Session], instance: int | None = None) -> None:
        """Each session's first turn, ids in order, in one session submit to `instance`; prompt
        token ids only with a `prefix_length`."""
        prompts = []
        for session in sessions:
            request = session.request
            plan = request.turns or (Turn(request.prompt_length, request.response_length, 0),)
            ids = first_ids(self.next_id, request.prefix_length or 0, plan[0].prompt_length)
            shared_ids = ids if request.prefix_length else ()
            prompt = Prompt(
                self.next_id,
                plan[0].prompt_length,
                plan[0].response_length,
                session.arrival_ns,
                shared_ids,
                accepted_tokens=request.mtp_accepted,
            )
            self.next_id += 1
            self.prompts[prompt.id] = TurnRef(len(self.sessions), session.tag, 0)
            self.sessions.append(_StartedSession(session, plan, ids, instance))
            prompts.append(prompt)
        self.session.submit(prompts, instance)

    def submit_ready(self) -> None:
        """Each ready turn with a new id, one submit an instance in first-ready order."""
        prompts: dict[int | None, list[Prompt]] = {}
        for ready_ns, turn in self.ready.take_ready():
            opened = self.sessions[turn.session]
            planned = opened.plan[turn.turn]
            ids = continued_ids(opened.first_ids, planned.prompt_length)
            prompt = Prompt(
                self.next_id, planned.prompt_length, planned.response_length, ready_ns, ids
            )
            self.next_id += 1
            self.prompts[prompt.id] = turn
            self.between.discard(turn.tag)
            prompts.setdefault(opened.instance, []).append(prompt)
        for instance, sent in prompts.items():
            self.session.submit(sent, instance)

    def advance(self, until_ns: int) -> list[tuple[int, TurnRef]]:
        """Ready turns submitted, then every step started by `until_ns` (a step is atomic); `ready`
        hears each completion when the client sees it. Each session ended: its last turn's end,
        seen, plus its tool call, and that turn."""
        self.submit_ready()
        ended = []
        for step in self.session.advance(until_ns):
            for prompt_id in step.completed:
                turn = self.prompts.pop(prompt_id)
                plan = self.sessions[turn.session].plan
                tool_ns = plan[turn.turn].tool_ns
                last = turn.turn + 1 == len(plan)
                self.ready.turn_ended(turn, step.seen_ns, tool_ns, last)
                if last:
                    ended.append((step.seen_ns + tool_ns, turn))
                else:
                    self.between.add(turn.tag)
        return ended

    def next_end_ns(self) -> int | None:
        """Ready turns submitted, then the session's next step start; None when nothing is open or
        to come."""
        self.submit_ready()
        return self.session.next_start_ns()

    def abort(self, now_ns: int) -> Aborted:
        """Every request in the session aborted; one not arrived by `now_ns` is held under its id
        and resent as it was."""
        between = frozenset(self.between)
        arrived = []
        for prompt, sampled in self.session.pause():
            if prompt.arrival_ns > now_ns:
                self.unsent.append((self.prompts[prompt.id], prompt))
                continue
            turn = self.prompts.pop(prompt.id)
            self.aborted.append(_AbortedRequest(turn, prompt, sampled, now_ns))
            arrived.append(turn.tag)
        return Aborted(tuple(arrived), between)

    def resubmit(self, now_ns: int, after_abort_ns: int) -> None:
        """Each aborted request resent with a new id as its prompt and its sampled tokens, its ids
        continuing turn 0's, at `after_abort_ns` past its abort or now; each held prompt resent as
        it was, at its arrival or now.
        """
        self.session.resume(now_ns)
        for request in self.aborted:
            prompt, sampled = request.prompt, request.sampled
            opened = self.sessions[request.turn.session]
            prompt_tokens = prompt.prompt_tokens + sampled
            arrival_ns = max(request.abort_ns + after_abort_ns, now_ns)
            ids = continued_ids(opened.first_ids, prompt_tokens)
            resent = Prompt(
                self.next_id,
                prompt_tokens,
                prompt.output_tokens - sampled,
                arrival_ns,
                ids,
                accepted_tokens=prompt.accepted_tokens,
            )
            self.next_id += 1
            self.prompts[resent.id] = request.turn
            self.session.submit([resent], opened.instance)
        for turn, prompt in self.unsent:
            held = dataclasses.replace(prompt, arrival_ns=max(prompt.arrival_ns, now_ns))
            self.session.submit([held], self.sessions[turn.session].instance)
        self.aborted.clear()
        self.unsent.clear()

    def clear(self) -> None:
        self.prompts.clear()
        self.sessions.clear()
        self.between.clear()
        self.aborted.clear()
        self.unsent.clear()

    def close(self) -> None:
        """The serving session closed and every session dropped; its phase sums stay
        (`ServingSession.phases`)."""
        self.session.close()
        self.clear()
