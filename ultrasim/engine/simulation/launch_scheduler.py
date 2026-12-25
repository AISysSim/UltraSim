# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The launch scheduler: each program a launcher is asked for goes, in arrival order, to any free
launch slot on any GPU whose sim image budget holds it, executes alone there and returns to its
caller as soon as its kernel ends. A program waits for a free launch slot and for nothing else: no
other program, no other caller.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field

from ultrasim.engine.lowering.library import default_launch_mode

from .launch import DeviceError, KernelUnavailableError, SlotTooSmallError, visible_gpu_count
from .launching_process import start_launching_processes
from .slot_layout import ProcessSlots, SlotLayout

# The device bytes a GPU keeps beyond its launch slots' sim image budgets for each experiment
# process alive on it: the process's CUDA context and the few tensors its framework makes real, and
# the same again for the process it spawns to trace a micro-batch off its main thread
# (`MegatronEngine.trace`), with headroom for the experiments its measurement did not cover: a
# CUDA context's bytes differ by GPU. A process that has ended holds none.
experiment_process_bytes = 2 << 30


@dataclass(eq=False)
class _Turn:
    """One program's place in the queue for a launch slot: `slot_given` is set once `launch_slot`
    holds the slot it is given, or the scheduler has stopped with none; `largest_only` when only a
    slot of the largest budget holds the program."""

    largest_only: bool
    launch_slot: object = None
    slot_given: threading.Event = field(default_factory=threading.Event)


class LaunchScheduler:
    """A launcher's `submit` and `simulate` over `launch_slots`, each a launcher of one program at
    a time with the `gpu_uuid` of its GPU, its `slot_index` there, its `multiprocessors`, its
    sim image `budget_bytes` and the GPU's `visible_device`, free at first in their order;
    `visible_devices` holds the GPUs' in order, one a GPU.

    A program a slot refuses as too small for its budget (`SlotTooSmallError`) waits for a slot of
    the largest budget, and a freed slot of the largest budget goes first to a program waiting for
    it, before one any slot holds. A program's error reaches its caller alone and frees its launch
    slot; a `DeviceError` stops the scheduler: every program waiting and every later one raises
    it, and `device_error` holds it."""

    def __init__(self, launch_slots) -> None:
        launch_slots = list(launch_slots)
        self.visible_devices = list(dict.fromkeys(slot.visible_device for slot in launch_slots))
        self.device_error: DeviceError | None = None
        self._slots = launch_slots
        largest_bytes = max(slot.budget_bytes for slot in launch_slots)
        self._largest = {slot for slot in launch_slots if slot.budget_bytes == largest_bytes}
        self._free = list(launch_slots)
        self._waiting: collections.deque[_Turn] = collections.deque()  # in arrival order
        # Each launch slot's [busy seconds, seconds its programs waited for it, programs].
        self._usage = {slot: [0.0, 0.0, 0] for slot in launch_slots}
        self._started = time.perf_counter()
        self._lock = threading.Lock()
        self._launch_threads: set[threading.Thread] = set()  # each program's, until it ends

    def submit(self, workload, config, figures: dict | None = None, trace_s: float = 0.0) -> Future:
        """`workload` lowered on `config` and executed in the next free launch slot that holds it,
        on a thread of its own in a copy of the caller's context; returns at once the `Future` of
        its timeline, with `figures` as that launch slot's `simulate` fills it, and the `gpu` and
        the `slot` index that executed the program, once it is done. It takes its place among the
        waiting programs here, so one caller's programs start in the order it submits them; a
        `DeviceError` the scheduler holds is raised here, and so is a launch thread that fails to
        start, after its turn is given back."""
        arrived = time.perf_counter()
        turn = self._request_slot(largest_only=False)
        timeline = Future()
        context = contextvars.copy_context()
        thread = threading.Thread(
            target=context.run,
            args=(
                self._complete_timeline,
                timeline,
                turn,
                workload,
                config,
                figures,
                trace_s,
                arrived,
            ),
            name="launch",
        )
        with self._lock:
            self._launch_threads.add(thread)
        try:
            thread.start()
        except BaseException:
            self._give_back(turn, thread)
            raise
        return timeline

    def _give_back(self, turn: _Turn, thread: threading.Thread) -> None:
        """A turn whose thread never started: its place in the queue, or the slot it holds."""
        with self._lock:
            self._launch_threads.discard(thread)
            queued = turn in self._waiting
            if queued:
                self._waiting.remove(turn)
        if not queued and turn.launch_slot is not None:
            self._release(turn.launch_slot, 0.0, 0.0, was_executed=False)

    def simulate(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        """`submit` waited for: the timeline, or the program's error."""
        return self.submit(workload, config, figures, trace_s).result()

    def close(self) -> None:
        """Wait until every program submitted has ended."""
        while True:
            with self._lock:
                threads = list(self._launch_threads)
            if not threads:
                return
            for thread in threads:
                thread.join()

    def _complete_timeline(
        self, timeline: Future, turn: _Turn, workload, config, figures, trace_s, arrived
    ) -> None:
        try:
            timeline.set_result(self._launch(turn, workload, config, figures, trace_s, arrived))
        except BaseException as error:
            timeline.set_exception(error)
        finally:
            with self._lock:
                self._launch_threads.discard(threading.current_thread())

    def _launch(self, turn: _Turn, workload, config, figures, trace_s: float, arrived: float):
        """The program executed from its `turn` on (`_request_slot`): a launch slot that refuses it
        as too small sends it back to queue for one of the largest budget."""
        asked = arrived
        while True:
            launch_slot = self._wait_for_slot(turn)
            started = time.perf_counter()
            refused = False
            try:
                timeline = launch_slot.simulate(workload, config, figures)
            except SlotTooSmallError:
                refused = True
            except DeviceError as error:
                self._stop(error)
                raise
            finally:
                self._release(
                    launch_slot,
                    started - asked,
                    time.perf_counter() - started,
                    was_executed=not refused,
                )
            if not refused:
                break
            asked = time.perf_counter()
            turn = self._request_slot(largest_only=True)
        if figures is not None:
            figures.update(gpu=launch_slot.gpu_uuid, slot=launch_slot.slot_index)
        return timeline

    def usage(self) -> dict:
        """The seconds since the scheduler started (`wall_s`), the GPUs it holds (`gpus`) and each
        launch slot's record (`slots`), by GPU and then slot: its GPU, slot index, SMs and sim
        image budget bytes, the programs it executed, the seconds it was busy executing them (a
        program it refused as too small is neither), and the seconds programs waited before it took
        them."""
        gpu_order = {
            uuid: order
            for order, uuid in enumerate(dict.fromkeys(slot.gpu_uuid for slot in self._slots))
        }
        ordered = sorted(self._slots, key=lambda slot: (gpu_order[slot.gpu_uuid], slot.slot_index))
        with self._lock:
            slots = [
                {
                    "gpu": slot.gpu_uuid,
                    "slot": slot.slot_index,
                    "multiprocessors": slot.multiprocessors,
                    "budget_bytes": slot.budget_bytes,
                    "programs": self._usage[slot][2],
                    "busy_s": self._usage[slot][0],
                    "wait_s": self._usage[slot][1],
                }
                for slot in ordered
            ]
        return {
            "wall_s": time.perf_counter() - self._started,
            "gpus": len(self.visible_devices),
            "slots": slots,
        }

    def _request_slot(self, largest_only: bool) -> _Turn:
        """A program's turn: given at once a free slot that may hold it, else queued for the one
        freed for it once every program before it that the slot may hold has its own."""
        with self._lock:
            if self.device_error is not None:
                raise self.device_error
            for at, launch_slot in enumerate(self._free):
                if not largest_only or launch_slot in self._largest:
                    turn = _Turn(largest_only, self._free.pop(at))
                    turn.slot_given.set()
                    return turn
            turn = _Turn(largest_only)
            self._waiting.append(turn)
            return turn

    def _wait_for_slot(self, turn: _Turn):
        """The launch slot this program executes in, once its turn holds one."""
        turn.slot_given.wait()
        if turn.launch_slot is None:
            raise self.device_error
        return turn.launch_slot

    def _release(self, launch_slot, wait_s: float, busy_s: float, was_executed: bool) -> None:
        with self._lock:
            usage = self._usage[launch_slot]
            if was_executed:
                usage[0] += busy_s
                usage[2] += 1
            usage[1] += wait_s
            if self.device_error is not None:
                return
            turn = None
            if launch_slot in self._largest:
                turn = next((turn for turn in self._waiting if turn.largest_only), None)
            if turn is None:
                turn = next((turn for turn in self._waiting if not turn.largest_only), None)
            if turn is None:
                self._free.append(launch_slot)
                return
            self._waiting.remove(turn)
            turn.launch_slot = launch_slot
            turn.slot_given.set()

    def _stop(self, error: DeviceError) -> None:
        with self._lock:
            self.device_error = self.device_error or error
            for turn in self._waiting:
                turn.slot_given.set()
            self._waiting.clear()


@contextlib.contextmanager
def start_launch_scheduler(
    configs,
    experiment_processes: int,
    layout: SlotLayout | None = None,
    mode: str = default_launch_mode,
    is_dry_run: bool = False,
) -> Iterator[LaunchScheduler]:
    """A launch scheduler over one launching process on each visible GPU, each GPU keeping
    `experiment_process_bytes` beyond its launch slots for each of its share,
    ceil(`experiment_processes` / GPUs), of the experiment processes alive at once; the caller
    keeps that share true by placing each process, when it spawns, on a GPU with the fewest live
    ones (`ultrasim.sweep.PointPlacement`). `configs` names every config a program may have. A
    GPU's launch slots are the ones `layout` requests; with no request, a slot for each of that
    share (`ProcessSlots`), since a program goes to a free slot on any GPU: the default layout for
    a share of one. A free program takes the first slot of every GPU before any second, so
    programs spread over the GPUs first, and the slot of the leftover SMs, the last, is taken
    last. On exit it waits for every program submitted to end (`close`), then closes its
    processes; a process that sees no GPU is refused. Every program launches in `mode`, or
    ends as a dry run (`start_launching_processes`)."""
    gpu_count = visible_gpu_count()
    if not gpu_count:
        raise KernelUnavailableError(
            "no GPU is visible to this process (CUDA_VISIBLE_DEVICES); simulations execute only "
            "on GPUs"
        )
    gpu_share = -(-experiment_processes // gpu_count)
    launching = start_launching_processes(
        configs,
        gpu_count=gpu_count,
        margin_bytes=gpu_share * experiment_process_bytes,
        layout=ProcessSlots(gpu_share) if layout is None else layout,
        mode=mode,
        is_dry_run=is_dry_run,
    )
    try:
        slots = [slot for process in launching for slot in process.slots]
        scheduler = LaunchScheduler(sorted(slots, key=lambda slot: slot.slot_index))
        try:
            yield scheduler
        finally:
            scheduler.close()
    finally:
        for process in launching:
            process.close()
