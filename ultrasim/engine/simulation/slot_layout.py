# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The layout request of a GPU's launch slots: the one value the parent and each launching process
compute a GPU's layout from (`ultrasim.engine.simulation.launch`), so both make the same slots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class EqualSlots:
    """`count` launch slots of equal SMs a GPU, the whole GPU for one; a count the driver does not
    make is refused."""

    count: int


@dataclass(frozen=True)
class GranuleSlots:
    """A launch slot for each equal group of one SM granule the GPU's driver makes, and one more
    of the SMs those groups leave."""


@dataclass(frozen=True)
class ProcessSlots:
    """A launch slot for each of the `processes` experiment processes alive at once that the GPU
    takes, its share of those alive over the GPUs, up to the connection limit, each an equal
    partition of the driver's split that ignores SM co-scheduling (`partition_choice`); one
    process keeps `GranuleSlots`."""

    processes: int


SlotLayout = EqualSlots | GranuleSlots | ProcessSlots

# The whole GPU as its one launch slot.
whole_gpu_layout = EqualSlots(1)


@dataclass(frozen=True)
class SplitRefused:
    """What the driver gives for its split that ignores SM co-scheduling when it makes none: the
    reason, a driver without green contexts or one that refuses the split."""

    reason: str


@dataclass(frozen=True)
class EqualPartitions:
    """`count` partitions of `multiprocessors` SMs each, the first the driver's split makes."""

    count: int
    multiprocessors: int


@dataclass(frozen=True)
class GranuleFallback:
    """The default layout (`GranuleSlots`) in place of the partitions a `ProcessSlots` asks for,
    and the `reason` the log prints."""

    reason: str


PartitionChoice = EqualPartitions | GranuleSlots | GranuleFallback


def partition_choice(
    made: Mapping[int, int] | SplitRefused, processes: int, connection_limit: int
) -> PartitionChoice:
    """The launch slots of a GPU that `processes` experiment processes alive at once share, from
    `made`, the partitions the driver's split that ignores SM co-scheduling makes at each
    whole-granule SM count: one a process up to `connection_limit`, so no two slots share a
    hardware connection, each of the most SMs at which the driver makes that many. A driver that
    makes fewer at every count gives the most it makes; one process, or none, keeps the default
    layout, and a split the driver does not make gives it with the reason."""
    wanted = min(processes, connection_limit)
    if wanted <= 1:
        return GranuleSlots()
    if isinstance(made, SplitRefused):
        return GranuleFallback(made.reason)
    count = min(wanted, max(made.values(), default=0))
    if count <= 1:
        return GranuleFallback(
            "the split that ignores SM co-scheduling makes one partition at most"
        )
    multiprocessors = max(sms for sms, partitions in made.items() if partitions >= count)
    return EqualPartitions(count, multiprocessors)
