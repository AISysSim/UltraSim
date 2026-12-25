# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A GPU's launching process: one long-lived process that holds its GPU's launch slots, the whole
GPU or green-context partitions of it, and executes the programs sent to it, one at a time in each
slot and the slots at once, each lowered there from its workload and config and answered with its
timeline.

The process is spawned, so CUDA initialises in it after its connection count is set; the
process that sends it programs keeps the count it inherited.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from collections.abc import MutableMapping
from pathlib import Path

from ultrasim.engine.lowering.library import default_launch_mode

from .slot_layout import SlotLayout, whole_gpu_layout

# The hardware connections the CUDA driver gives a process that leaves
# `CUDA_DEVICE_MAX_CONNECTIONS` unset.
_driver_default_connections = 8
# The most hardware connections `CUDA_DEVICE_MAX_CONNECTIONS` gives a process: past them, two
# slots' streams share one, and a launch on one waits in its launch call for the other's kernel.
connection_limit = 32


def raise_connection_count(
    slot_count: int, environment: MutableMapping[str, str] = os.environ
) -> None:
    """Sets `CUDA_DEVICE_MAX_CONNECTIONS` in `environment` to at least `slot_count`, before CUDA
    initialises: with fewer connections than slots, one slot's timing event holds every later
    launch on the GPU until that slot's kernel ends. A count at or above it stays."""
    inherited = environment.get("CUDA_DEVICE_MAX_CONNECTIONS")
    if int(inherited or _driver_default_connections) < slot_count:
        environment["CUDA_DEVICE_MAX_CONNECTIONS"] = str(slot_count)


def _executed(slot, workload, config, mode: str, is_dry_run: bool) -> tuple:
    """The program `workload` lowers to on `config`, executed in `slot` in launch `mode`: its
    timeline, and the lowering's and the launch's wall seconds. A dry run raises the slot's
    `DryRunEndError`."""
    from ultrasim.engine.lowering.program import SimProgram

    lowering = time.perf_counter()
    program = SimProgram.compile(workload, config)
    launching = time.perf_counter()
    timeline = slot.simulate(program, mode=mode, is_dry_run=is_dry_run)
    return timeline, launching - lowering, time.perf_counter() - launching


def _answer(slot, connection, mode: str, is_dry_run: bool) -> None:
    """Each request on `connection` executed in `slot` and answered with its timeline and walls,
    or its error, until the other end closes or the slot takes a device error."""
    from .launch import DeviceError

    with connection:
        while True:
            try:
                workload, config = connection.recv()
            except EOFError:
                return
            try:
                answer = _executed(slot, workload, config, mode, is_dry_run)
            except Exception as error:
                answer = error
            connection.send(answer)
            if isinstance(answer, DeviceError):
                return


def serve_slots(
    connections,
    device: int,
    cubins: list[Path],
    layout: SlotLayout,
    mode: str,
    is_dry_run: bool = False,
) -> None:
    """The launching process: its connection count raised to its launch slots, one a connection;
    the slots `layout` requests opened on `device` with `cubins`, once its GPU's uuid, the bytes it
    reports free with every slot's cubins loaded and its slots' SMs are sent on the first
    connection and each slot's sim image budget and the largest of any are taken back; then each
    slot answering its own connection in its own thread, every program in launch `mode`, or as a
    dry run (`is_dry_run`)."""
    raise_connection_count(len(connections))
    from .launch import create_launch_slots, gpu_uuid

    first = connections[0]

    def sim_image_budget(free_bytes: int, multiprocessors: list[int]) -> tuple[list[int], int]:
        first.send((gpu_uuid(device), free_bytes, multiprocessors))
        return first.recv()

    try:
        slots = create_launch_slots(
            cubins, device=device, layout=layout, sim_image_budget=sim_image_budget
        )
    except Exception as error:
        first.send(error)
        return
    first.send([slot.budget_bytes for slot in slots])
    threads = [
        threading.Thread(
            target=_answer, args=(slot, connection, mode, is_dry_run), name=f"launch slot {index}"
        )
        for index, (slot, connection) in enumerate(zip(slots, connections))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for slot in slots:
        slot.close()


class LaunchSlotEnd:
    """The caller's end of one launch slot of a GPU's launching process, with a launcher's
    `simulate`; `gpu_uuid` names its GPU, `slot_index` the slot on it, `multiprocessors` its SMs,
    `budget_bytes` its sim image budget, and `visible_device` is the GPU's entry in
    `CUDA_VISIBLE_DEVICES` for a process the caller starts. It answers one request at a time:
    concurrent callers wait their turn."""

    def __init__(
        self,
        process,
        connection,
        device: int,
        gpu_uuid: str,
        visible_device: str,
        slot_index: int,
        multiprocessors: int,
        budget_bytes: int,
    ) -> None:
        self._process = process
        self._connection = connection
        self._device = device
        self.gpu_uuid = gpu_uuid
        self.visible_device = visible_device
        self.slot_index = slot_index
        self.multiprocessors = multiprocessors
        self.budget_bytes = budget_bytes
        self._turn = threading.Lock()

    def simulate(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        """`workload` (`OpGraphBytes`) lowered on `config` and executed in the launch slot;
        `figures`, when given, takes the lowering's wall (`lower_s`) and the launch's
        (`launch_s`). `trace_s` is a launcher's, which this one does not report. A `DeviceError`
        names the GPU: its slot took a sticky error, or its process ended. A
        `SlotTooSmallError` leaves the slot free for the next request."""
        from .launch import DeviceError

        with self._turn:
            self._connection.send((workload, config))
            try:
                answer = self._connection.recv()
            except EOFError:
                self._process.join()
                raise DeviceError(
                    f"gpu {self._device} {self.gpu_uuid}: its launching process ended with exit "
                    f"code {self._process.exitcode}"
                ) from None
        if isinstance(answer, DeviceError):
            raise DeviceError(f"gpu {self._device} {self.gpu_uuid}: {answer}") from answer
        if isinstance(answer, Exception):
            raise answer
        timeline, lower_s, launch_s = answer
        if figures is not None:
            figures.update(lower_s=lower_s, launch_s=launch_s)
        return timeline


class LaunchingProcess:
    """The caller's end of one GPU's launching process: `slots`, the end of each of its launch
    slots."""

    def __init__(self, process, slots: list[LaunchSlotEnd]) -> None:
        self._process = process
        self.slots = slots

    def close(self) -> None:
        """Closes the pipes, which ends the process once its slots are released."""
        for slot in self.slots:
            slot._connection.close()
        self._process.join()


def start_launching_processes(
    configs,
    *,
    gpu_count: int,
    margin_bytes: int,
    layout: SlotLayout = whole_gpu_layout,
    mode: str = default_launch_mode,
    is_dry_run: bool = False,
) -> list[LaunchingProcess]:
    """One launching process on each of the first `gpu_count` visible GPUs, with the launch slots
    `create_launch_slots` makes with `layout`; this process reads each GPU's slots from the same
    request before the GPU's process starts, and refuses a GPU whose process opens others. The
    least bytes any GPU reports free with its slots' cubins loaded, less `margin_bytes`, is
    split over each GPU's slots by their SMs (`budgets_by_multiprocessors`), so a program's
    sim image is the same in every slot whose budget holds its whole control pool, and no slot
    executes one whose pool its budget cuts. `configs` names every
    config a program sent to them may have; their cubins are compiled here and loaded once in
    each slot. Every program executes in launch `mode`: `debug` keeps each packet's round trip,
    `normal` keeps the same flow and operation instants without it. A dry run launches
    nothing: each program ends in the `DryRunEndError` of its slot."""
    from .launch import (
        KernelUnavailableError,
        budgets_by_multiprocessors,
        ensure_cubin,
        kernel_spec,
        slot_multiprocessors,
    )

    cubins = list(dict.fromkeys(ensure_cubin(kernel_spec(config))[0] for config in configs))
    spawn = multiprocessing.get_context("spawn")
    started = []
    for device in range(gpu_count):
        # The slots are known before the process starts, so its connection count is set from them
        # before CUDA initialises in it.
        multiprocessors = slot_multiprocessors(device, layout)
        pipes = [spawn.Pipe() for _ in multiprocessors]
        process = spawn.Process(
            target=serve_slots,
            args=(
                [child_end for _own_end, child_end in pipes],
                device,
                cubins,
                layout,
                mode,
                is_dry_run,
            ),
            daemon=True,
        )
        process.start()
        for _own_end, child_end in pipes:
            child_end.close()
        started.append((process, [own_end for own_end, _child_end in pipes], multiprocessors))
    reported = _answers(started)
    for device, ((_process, _connections, read), (_uuid, _free, opened)) in enumerate(
        zip(started, reported)
    ):
        if opened != read:
            _close(started)
            raise KernelUnavailableError(
                f"gpu {device} opened launch slots of {opened} SMs, not the {read} its driver "
                "reported before"
            )
    shared_bytes = min(free_bytes for _uuid, free_bytes, _sms in reported) - margin_bytes
    budgets = [budgets_by_multiprocessors(shared_bytes, read) for _p, _c, read in started]
    largest_bytes = max(max(gpu_budgets) for gpu_budgets in budgets)
    for (_process, connections, _read), gpu_budgets in zip(started, budgets):
        connections[0].send((gpu_budgets, largest_bytes))
    _answers(started)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    # vLLM reads an experiment process's `CUDA_VISIBLE_DEVICES` as integers, so a GPU is named
    # there as this process names it, never by its uuid.
    visible_devices = visible.split(",") if visible else list(map(str, range(gpu_count)))
    launching = []
    for device, ((process, connections, read), (uuid, _free, _sms), gpu_budgets) in enumerate(
        zip(started, reported, budgets)
    ):
        slots = [
            LaunchSlotEnd(
                process,
                connection,
                device,
                uuid,
                visible_devices[device],
                index,
                multiprocessors,
                budget_bytes,
            )
            for index, (connection, multiprocessors, budget_bytes) in enumerate(
                zip(connections, read, gpu_budgets)
            )
        ]
        launching.append(LaunchingProcess(process, slots))
    return launching


def _close(started: list) -> None:
    for process, connections, _read in started:
        for connection in connections:
            connection.close()
        process.join()


def _answers(started: list) -> list:
    """Each started process's next answer on its first connection; where one is an error, every
    process is closed and the first error raised."""
    answers = [connections[0].recv() for _process, connections, _read in started]
    refused = [answer for answer in answers if isinstance(answer, Exception)]
    if refused:
        _close(started)
        raise refused[0]
    return answers
