# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The work of one training `Task.run` call: its micro-batch's rows and each optimizer step's
micro-batches."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import NamedTuple


class Row(NamedTuple):
    """One sequence of a micro-batch: its prompt and its response tokens."""

    prompt: int
    response: int

    @property
    def tokens(self) -> int:
        return self.prompt + self.response


def equal_rows(count: int, tokens: int, response: int | None = None) -> tuple[Row, ...]:
    """The rows of a caller that declares one scalar length (`count` rows of `tokens`, `response` of
    them responding; None: half)."""
    if response is None:
        response = tokens // 2
    return (Row(tokens - response, response),) * count


@dataclass(frozen=True)
class Batch:
    """`rows` one micro-batch's rows, or `envelopes` each micro-batch's rows as verl packs them,
    each priced as its own micro-batch; `micro_batches` each optimizer step's micro-batch count;
    `sequences` the memory tables' micro-batch."""

    rows: tuple[Row, ...]
    micro_batches: tuple[int, ...]
    sequences: int
    envelopes: tuple[tuple[Row, ...], ...] = ()

    def groups(self) -> tuple[tuple[tuple[Row, ...], tuple[int, ...]], ...]:
        """The micro-batches grouped by their rows, the most tokens first, each group (rows, its
        micro-batch count) and traced once; without envelopes, (`rows`, `micro_batches`)."""
        if not self.envelopes:
            return ((self.rows, self.micro_batches),)
        counted = collections.Counter(self.envelopes)
        ordered = sorted(
            counted.items(),
            key=lambda item: (sum(row.tokens for row in item[0]), item[0]),
            reverse=True,
        )
        return tuple((rows, (count,)) for rows, count in ordered)
