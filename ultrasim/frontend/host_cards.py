# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The cards of the host a calibration measures on, numbered in bus order, the order of
`nvidia-smi`.

CUDA reads its device order and the devices it may see once, when a process first calls it, and
numbers the cards by speed unless told otherwise. A measurement therefore runs in a process of its
own, which selects its cards before it calls CUDA: `run_on_cards` for a function, and
`build_card_environment` for a command. Inside it, CUDA's device i is the i-th card selected."""

from __future__ import annotations

import functools
import multiprocessing
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

BUS_ORDER = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}


@dataclass(frozen=True)
class HostCard:
    """One card of the host."""

    index: int
    """Its index in bus order."""
    name: str
    """Its name as the driver reports it."""
    uuid: str
    """Its uuid as the driver reports it."""
    compute_capability: tuple[int, int]
    """Its CUDA compute capability, (major, minor)."""


def build_card_environment(card_indices: Iterable[int]) -> dict[str, str]:
    """The environment variables of a process that sees the host's cards `card_indices`, in that
    order, and no other."""
    return {**BUS_ORDER, "CUDA_VISIBLE_DEVICES": ",".join(map(str, card_indices))}


def select_cards(card_indices: Iterable[int]) -> None:
    """From here on this process and its children see the host's cards `card_indices`, in that
    order, and no other. Call it before the process calls CUDA."""
    os.environ.update(build_card_environment(card_indices))


def run_on_cards(card_indices: Iterable[int], function, *arguments):
    """`function(*arguments)` in a new process that sees the host's cards `card_indices` alone."""
    return _run_in_new_process(select_cards, (tuple(card_indices),), function, arguments)


def _run_in_new_process(initializer, initializer_arguments: tuple, function, arguments: tuple):
    with ProcessPoolExecutor(
        1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=initializer_arguments,
    ) as pool:
        return pool.submit(function, *arguments).result()


@functools.cache
def list_host_cards() -> tuple[HostCard, ...]:
    """Every card of this host, in bus order, whatever `CUDA_VISIBLE_DEVICES` hides."""
    return _run_in_new_process(_select_every_card, (), _read_cards, ())


def _select_every_card() -> None:
    os.environ.update(BUS_ORDER)
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)


def _read_cards() -> tuple[HostCard, ...]:
    from ultrasim.engine.simulation.launch import (
        gpu_uuid,
        read_gpu_name_and_capability,
        visible_gpu_count,
    )

    cards = []
    for index in range(visible_gpu_count()):
        name, compute_capability = read_gpu_name_and_capability(index)
        cards.append(HostCard(index, name, gpu_uuid(index), compute_capability))
    return tuple(cards)


def list_visible_uuids() -> set[str]:
    """The uuid of each card this process may use: every card of the host, or those that
    `CUDA_VISIBLE_DEVICES` names where the user set it. Raises `KernelUnavailableError` where there
    is none."""
    from ultrasim.engine.simulation.launch import gpu_uuid, visible_gpu_count

    return {gpu_uuid(ordinal) for ordinal in range(visible_gpu_count())}


def select_measured_cards(
    host_cards: Iterable[HostCard], visible_uuids: set[str], card_indices: Iterable[int]
) -> list[HostCard]:
    """The cards of `host_cards` at `card_indices` that are among `visible_uuids`, in bus order: a
    host may hold fewer cards than the server it stands for, and the user may keep some from this
    process. Raises `ValueError` where there is none."""
    card_indices = sorted(card_indices)
    host_cards = list(host_cards)
    held = [card for card in host_cards if card.index in card_indices]
    if not held:
        raise ValueError(
            f"the machine profile gives the GPUs to measure the local_index {card_indices}, and "
            f"this host has {len(host_cards)} cards, {[card.index for card in host_cards]}: run "
            "the command on a server that holds one of them"
        )
    visible = [card for card in held if card.uuid in visible_uuids]
    if not visible:
        raise ValueError(
            f"CUDA_VISIBLE_DEVICES hides cards {[card.index for card in held]} of this host, the "
            "cards to measure on: unset it, or make it name one of them"
        )
    return visible
