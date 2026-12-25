# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`sweep:` in an experiment: a `zip` block of equal-length value lists advanced together (one
simulation an index) and a `grid` block of lists crossed with every zip index. Each simulation is a
complete resolved experiment run by `ultrasim.simulate` in its own directory; one `summary.md` a
sweep.

    sweep:
      grid:
        workload.file:
        - examples/workloads/burst_256_seed0.json
        - examples/workloads/burst_256_seed1.json
        - examples/workloads/burst_256_seed2.json
        - examples/workloads/burst_256_seed3.json
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import multiprocessing
import os
import pickle
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

from .experiment import Experiment, apply_override, checked
from .result import clear

if TYPE_CHECKING:
    from .engine.simulation.slot_layout import SlotLayout


class SharedLauncher:
    """The parent's launcher for every sweep child: a request keyed on its content — the traces'
    bytes and the config file's text — returns the report of an earlier one, waits on one still in
    flight, or goes to `launcher` and its report is kept, with its lowering and launch walls.
    `counts`: each simulation's [requests that launched nothing of their own, requests].
    """

    def __init__(self, launcher) -> None:
        self.launcher = launcher
        self.reports: dict = (
            {}
        )  # content key → the report or its error, or an event while its launch is in flight
        self.configs: dict = {}  # config text → its SimConfig, one a text
        self.counts: dict = {}
        self._lock = threading.Lock()

    def simulate(self, workload, config_path, run=None, trace_s: float = 0.0):
        """A child's request: the config is the file at `config_path`, keyed on its text."""
        from .engine.config.sim_config import SimConfig

        text = Path(config_path).read_text(encoding="utf-8")
        with self._lock:
            if text not in self.configs:
                self.configs[text] = SimConfig.from_path(config_path)
            config = self.configs[text]
        return self._simulate(workload, text.encode(), config, run, trace_s)

    def parent_launcher(self, run: str) -> InParentLauncher:
        """The launcher of `run`, an item a thread of the parent runs (`Kind.own_process`)."""
        return InParentLauncher(self, run)

    def _simulate(self, workload, config_bytes: bytes, config, run, trace_s: float):
        traces = hashlib.sha256(workload.stream.tobytes() + str(workload.rank_count).encode())
        key = (traces.hexdigest(), hashlib.sha256(config_bytes).hexdigest())
        with self._lock:
            counts = self.counts.setdefault(run, [0, 0])
            counts[1] += 1
            found = self.reports.get(key)
            if found is None:
                self.reports[key] = threading.Event()
            else:
                counts[0] += 1
        if found is None:
            try:
                figures = {}
                timeline = self.launcher.simulate(workload, config, figures, trace_s)
                report = SimpleNamespace(
                    **figures,
                    program_finish_ns=timeline.program_finish_ns,
                    sim_finish_ns=timeline.sim_finish_ns,
                    rank_finish_ns=timeline.rank_finish_ns,
                    trace=timeline.trace,
                    trace_hash=timeline.trace_hash,
                    backend=timeline.backend,
                    counters=dict(timeline.counters),
                    collective_times=dict(timeline.collective_times),
                    compute_times=dict(timeline.compute_times),
                    kernel_device_time_ns=timeline.kernel_device_time_ns,
                )
            except Exception as error:
                report = error
            with self._lock:
                in_flight = self.reports[key]
                self.reports[key] = report
            in_flight.set()
        elif isinstance(found, threading.Event):
            found.wait()
        report = self.reports[key]
        if isinstance(report, Exception):
            raise report
        return report


class InParentLauncher:
    """The launcher (`submit`, `simulate`) of an item a thread of the sweep's parent runs: its
    program goes to the `SharedLauncher` under `run`, keyed on its config's pickled bytes, a
    `SimConfig` it holds rather than a file."""

    def __init__(self, shared: SharedLauncher, run: str) -> None:
        self._shared = shared
        self._run = run

    def submit(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        """`simulate` executed before it returns, held in a done `Future`."""
        from .frontend.task import completed_call

        return completed_call(self.simulate, workload, config, figures, trace_s)

    def simulate(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        shared, run = self._shared, self._run
        report = shared._simulate(workload, pickle.dumps(config), config, run, trace_s)
        if figures is not None:
            figures.update(lower_s=report.lower_s, launch_s=report.launch_s)
        return report


class LauncherProxy:
    """A sweep child's launcher (`submit`, `simulate`): `simulate` sends the step's traces as bytes
    and the config file they run on over the child's pipe, numbered, and blocks for the parent's
    answer to that number. Concurrent callers each send at once; one of them at a time reads the
    pipe and hands each answer to the caller its number names, so their programs execute
    together."""

    def __init__(self, connection) -> None:
        self.connection = connection
        self._numbers = itertools.count()
        self._sending = threading.Lock()
        self._answers: dict = {}  # request number → the parent's answer, until its caller takes it
        self._reading = False
        self._answered = threading.Condition()

    def submit(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        """`simulate` executed before it returns, held in a done `Future`."""
        from .frontend.task import completed_call

        return completed_call(self.simulate, workload, config, figures, trace_s)

    def simulate(self, workload, config, figures: dict | None = None, trace_s: float = 0.0):
        with self._sending:
            number = next(self._numbers)
            self.connection.send((number, workload, config.physical_topology.path, trace_s))
        answer = self._answer(number)
        if isinstance(answer, Exception):
            raise answer
        if figures is not None:
            figures.update(lower_s=answer.lower_s, launch_s=answer.launch_s)
        return answer

    def _answer(self, number: int):
        """The parent's answer to request `number`: read off the pipe by this caller while no other
        reads it, else handed over by the one that does."""
        with self._answered:
            while number not in self._answers:
                if self._reading:
                    self._answered.wait()
                    continue
                self._reading = True
                self._answered.release()
                try:
                    tagged = self.connection.recv()
                except EOFError:
                    tagged = None
                finally:
                    self._answered.acquire()
                    self._reading = False
                    self._answered.notify_all()
                if tagged is None:
                    raise RuntimeError("the sweep's launcher closed this simulation's pipe")
                self._answers[tagged[0]] = tagged[1]
            return self._answers.pop(number)


def serve_child(shared: SharedLauncher, connection, run: str) -> None:
    """The parent's end of one child's pipe until the child exits: each request answered by `shared`
    under `run` in a thread of its own, so a child's concurrent programs execute together, and the
    child sent the report or the error under the request's number."""
    sending = threading.Lock()

    def answer(number, workload, config_path, trace_s):
        try:
            report = shared.simulate(workload, config_path, run, trace_s)
        except Exception as error:
            report = RuntimeError(f"{type(error).__name__}: {error}")
        with sending:
            connection.send((number, report))

    # the pipe is closed on any way out, once every request's answer is sent, so a child never
    # waits on a service that is gone
    with connection, ThreadPoolExecutor(thread_name_prefix=f"serve-{run}") as pool:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            pool.submit(answer, *request)


def run_point(declared: dict, directory: Path, connection, visible_device: str) -> None:
    """One sweep point, run in a child process, its step programs launched by the parent; an error
    goes to its `log`. One torch thread a child, set before torch is first imported: the children
    trace at once on one node's cores; its framework sees the one GPU `visible_device`, set
    before CUDA initialises, so no GPU holds every child's context. The point runs as its kind
    runs one resolved experiment (`ultrasim.kinds`)."""
    from .kinds import input_kind

    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=visible_device)
    try:
        experiment = Experiment.from_dict(declared)
        input_kind(experiment).run_resolved(experiment, directory, LauncherProxy(connection))
    except Exception as error:
        (directory / "log").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise


def swept(experiment: Experiment) -> dict:
    """Every swept key → its values, zip keys first; the block refused when malformed."""
    sweep = checked("sweep", experiment.sweep, required=(), optional=("zip", "grid"))
    zipped = sweep.get("zip") or {}
    grid = sweep.get("grid") or {}
    both = sorted(set(zipped) & set(grid))
    if both:
        raise ValueError(f"sweep keys {both} are in both zip and grid")
    for key, values in {**zipped, **grid}.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"sweep key {key} takes a list of values, not {values!r}")
    lengths = {key: len(values) for key, values in zipped.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"sweep zip lists differ in length: {lengths}")
    return {**zipped, **grid}


def expand(experiment: Experiment) -> list[tuple[str, Experiment]]:
    """`[(name, resolved experiment)]`, the name the zero-padded index and each swept key's last
    segment = value, a value's `/` as `_` so that a path value names one flat directory."""
    keys = swept(experiment)
    zipped = experiment.sweep.get("zip") or {}
    grid = experiment.sweep.get("grid") or {}
    base = experiment.to_dict()
    del base["sweep"]
    for key, values in keys.items():
        try:
            resolved_with_point(base, {key: values[0]})
        except ValueError as error:
            raise ValueError(f"sweep key {key}: {error}") from error
    zip_points = [dict(zip(zipped, values)) for values in zip(*zipped.values())] or [{}]
    grid_points = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    runs = []
    for index, (zip_point, grid_point) in enumerate(itertools.product(zip_points, grid_points)):
        point = {**zip_point, **grid_point}
        segments = [
            f"{key.rsplit('.', 1)[-1]}={value}".replace("/", "_") for key, value in point.items()
        ]
        name = "-".join([f"{index:03d}", *segments])
        runs.append((name, resolved_with_point(base, point)))
    return runs


def resolved_with_point(base: dict, point: dict) -> Experiment:
    declared = copy.deepcopy(base)
    for key, value in point.items():
        apply_override(declared, f"{key}={json.dumps(value)}")
    return Experiment.from_dict(declared)


def run_points(
    points: list[tuple[str, object]],
    out: Path,
    layout: SlotLayout | None = None,
    max_processes: int | None = None,
) -> tuple[SharedLauncher, dict | None, Exception | None]:
    """Each point, an Experiment or a `Traces` named by a path under `out`, in a directory of its
    own and run as its kind runs one (`ultrasim.kinds`): in a process of its own (spawned, so each
    imports vLLM fresh: its parallel state is one a process), its framework on the GPU that
    `PointPlacement` gives it when it spawns, or in a thread of this process; every point's
    programs go to one `SharedLauncher` over a
    launch scheduler on every visible GPU for the point processes alive at once, with the launch
    slots `layout` requests or, unset, the scheduler's (`ProcessSlots`), which loads the cubin of
    each point's kernel config before any starts; the slots' layout is printed once they open, and
    their occupancy (`slot_occupancy`) once every point has ended. A point whose kernel config is
    refused, or that raises, has its error in its directory's `log`, one whose process fails to
    start its traceback, one that dies its exit code.
    Returns the launcher (its `counts` hold each point's [requests that launched nothing of their
    own, requests]), the scheduler's usage and the device error that stopped it, if any; the
    caller raises that once its summaries are written. At most `max_processes` of the point
    processes are alive at once, the next one spawned as one ends; unset, all at once."""
    from .engine.simulation.launch_scheduler import start_launch_scheduler
    from .kinds import input_kind

    started = time.monotonic()
    configs = {}
    for name, resolved in points:
        clear(out / name)
        try:
            configs[name] = input_kind(resolved).kernel_config(resolved)
        except Exception as error:
            (out / name / "log").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            print(f"EXPERIMENT {name} FAILED wall_s {time.monotonic() - started:.1f}", flush=True)
    runnable = [(name, resolved) for name, resolved in points if name in configs]
    shared = SharedLauncher(None)
    usage = device_error = None
    if runnable:
        processes = sum(input_kind(resolved).own_process for _name, resolved in runnable)
        alive = min(processes, max_processes or processes)
        with start_launch_scheduler(list(configs.values()), alive, layout=layout) as scheduler:
            print_slot_layout(scheduler.usage())
            shared = SharedLauncher(scheduler)
            _serve_points(runnable, shared, scheduler.visible_devices, out, started, max_processes)
            usage = scheduler.usage()
            print_slot_occupancy(usage)
        device_error = scheduler.device_error
    hits = sum(count[0] for count in shared.counts.values())
    requests = sum(count[1] for count in shared.counts.values())
    print(
        f"SWEEP shared {hits}/{requests} launches {requests - hits} "
        f"wall_s {time.monotonic() - started:.1f}",
        flush=True,
    )
    return shared, usage, device_error


def run_sweep(
    experiment: Experiment,
    out: Path,
    layout: SlotLayout | None = None,
    max_processes: int | None = None,
    invoked: float | None = None,
) -> None:
    """The points of `experiment`'s sweep through `run_points`, then `summary.md` either way, and
    last the launch record with the invocation's wall from `invoked` (a `time.monotonic()` reading
    of the invocation's start, now when unset); a device error then stops the sweep, raised naming
    its GPU."""
    invoked = time.monotonic() if invoked is None else invoked
    runs = expand(experiment)
    shared, usage, device_error = run_points(runs, out, layout, max_processes)
    write_launch_record(out, shared, usage)  # the summary reads its counts and slots
    write_summary(experiment, runs, out)
    write_launch_record(out, shared, usage, time.monotonic() - invoked)
    if device_error is not None:
        raise device_error


def run_list(
    items: list,
    out: Path,
    layout: SlotLayout | None = None,
    max_processes: int | None = None,
    invoked: float | None = None,
) -> None:
    """`items`, Experiments and `Traces`, through one scheduler: item `i` in `out/<i:03d>` (a
    sweep's points below it, with its own `summary.md`), then `out/summary.md`, one row an item,
    and the launch slots' usage below it, and last the list's launch record `out/shared.json`, its
    invocation's wall from `invoked` as `run_sweep`'s. Each is the simulation it would be alone:
    the only thing they share is dedup."""
    invoked = time.monotonic() if invoked is None else invoked
    named = [(f"{index:03d}", item) for index, item in enumerate(items)]
    expanded = {name: expand(item) if _swept(item) else [(name, item)] for name, item in named}
    points = [
        (f"{name}/{point}" if _swept(item) else name, resolved)
        for name, item in named
        for point, resolved in expanded[name]
    ]
    shared, usage, device_error = run_points(points, out, layout, max_processes)
    rows = []
    for name, experiment in named:
        if not _swept(experiment):
            rows.append((name, _status(out / name)))
            continue
        own = {point: shared.counts.get(f"{name}/{point}", [0, 0]) for point, _ in expanded[name]}
        own_launcher = SharedLauncher(None)
        own_launcher.counts = own
        write_launch_record(out / name, own_launcher, None)
        failed = write_summary(experiment, expanded[name], out / name)
        rows.append((name, f"FAILED {failed} points" if failed else "ok"))
    lines = ["| run | status |", "| --- | --- |"]
    lines += [f"| {name} | {status.replace('|', chr(92) + '|')} |" for name, status in rows]
    if usage and usage.get("slots"):
        lines += ["", *slot_lines(usage["slots"], usage["wall_s"])]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_launch_record(out, shared, usage, time.monotonic() - invoked)
    if device_error is not None:
        raise device_error


def _swept(item) -> bool:
    return isinstance(item, Experiment) and bool(item.sweep)


def _status(directory: Path) -> str:
    if (directory / "metrics.json").exists():
        return "ok"
    log = directory / "log"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return "FAILED " + next((line.strip() for line in reversed(lines) if line.strip()), "no log")


def write_point_wall(directory: Path, started: float) -> None:
    """`directory/wall_s`: the seconds since `started` (a `time.monotonic()` reading), the point's
    wall."""
    (directory / "wall_s").write_text(f"{time.monotonic() - started:.3f}\n", encoding="utf-8")


def write_launch_record(
    out: Path, shared: SharedLauncher, usage: dict | None, wall_s: float | None = None
) -> None:
    """`out/shared.json`: the sweep's launches and each simulation's [hits, requests] from
    `shared`, and the launch scheduler's `usage` where it has one: its wall seconds, the `gpus` it
    holds and each launch slot's record. With `wall_s`, the invocation's wall (one monotonic
    interval) as `invocation_wall_s` and the sweep cost `gpu_hours` = gpus x wall_s / 3600."""
    hits = sum(count[0] for count in shared.counts.values())
    requests = sum(count[1] for count in shared.counts.values())
    record = {"launches": requests - hits, "runs": shared.counts, **(usage or {})}
    if wall_s is not None:
        record["invocation_wall_s"] = wall_s
        if usage is not None:
            record["gpu_hours"] = usage["gpus"] * wall_s / 3600
    (out / "shared.json").write_text(json.dumps(record), encoding="utf-8")


class PointPlacement:
    """The GPUs of a sweep's point processes: one that spawns takes the GPU with the fewest live
    point processes, ties to the one that took the fewest points, then to the first. So no GPU
    holds more than ceil(alive / GPUs) of the processes alive at once, the share the launch
    scheduler's memory margin keeps (`start_launch_scheduler`), however they end."""

    def __init__(self, devices: list[str]) -> None:
        self._live = dict.fromkeys(devices, 0)
        self._taken = dict.fromkeys(devices, 0)
        self._lock = threading.Lock()

    def take(self) -> str:
        with self._lock:
            device = min(self._live, key=lambda gpu: (self._live[gpu], self._taken[gpu]))
            self._live[device] += 1
            self._taken[device] += 1
            return device

    def release(self, device: str) -> None:
        with self._lock:
            self._live[device] -= 1


class PointProcesses:
    """The point processes of a sweep: each spawned in a process of its own, in the order asked,
    on the GPU of `visible_devices` that `PointPlacement` gives it, its pipe served by `shared`,
    at most `max_processes` of them alive at once (`count`, every point, when unset). A process
    that fails to start fails its point alone: its traceback goes to the point's `log` and its
    pipe ends are closed. `started`, a `time.monotonic()` reading, is the sweep's start."""

    def __init__(self, shared, visible_devices, max_processes, count, started) -> None:
        self._spawn = multiprocessing.get_context("spawn")
        self._alive = threading.BoundedSemaphore(max_processes or max(count, 1))
        self._placement = PointPlacement(list(visible_devices))
        self._shared = shared
        self._started = started

    def spawn(self, name, resolved, directory):
        """Once a place among those alive is free, the point's process started on its GPU, as
        `serve`'s arguments after `name` and `directory`; None when it failed to start."""
        self._alive.acquire()
        device = self._placement.take()
        point_started = time.monotonic()
        ends = ()
        try:
            ends = self._spawn.Pipe()
            child = self._spawn.Process(
                target=run_point, args=(resolved.to_dict(), directory, ends[1], device)
            )
            child.start()
        except Exception:
            for end in ends:
                end.close()
            (directory / "log").write_text(traceback.format_exc(), encoding="utf-8")
            write_point_wall(directory, point_started)
            self._report(name, "FAILED")
            self._release(device)
            return None
        ends[1].close()
        return child, ends[0], device, point_started

    def serve(self, name, directory, child, parent_end, device, point_started) -> None:
        """The point's pipe served until its process exits, then its wall, its exit code in its
        `log` when it died without one, and its place freed."""
        try:
            try:
                serve_child(self._shared, parent_end, name)
            finally:
                child.join()
                write_point_wall(directory, point_started)
                log = directory / "log"
                if child.exitcode and not log.exists():
                    log.write_text(f"exit code {child.exitcode}\n", encoding="utf-8")
                self._report(name, "FAILED" if child.exitcode else "done")
        finally:
            self._release(device)

    def _release(self, device: str) -> None:
        self._placement.release(device)
        self._alive.release()

    def _report(self, name: str, status: str) -> None:
        wall_s = time.monotonic() - self._started
        print(f"EXPERIMENT {name} {status} wall_s {wall_s:.1f}", flush=True)


def _serve_points(runs, shared, visible_devices, out, started, max_processes=None) -> None:
    """Each point of a kind that runs in a thread of this process on `shared`'s launcher of its
    name; each other point in a process of its own (`PointProcesses`), in point order, at most
    `max_processes` of them alive at once (all of them when unset), the next spawned as one ends;
    until every point has ended."""
    from .kinds import input_kind

    processes = PointProcesses(shared, visible_devices, max_processes, len(runs), started)

    def run_here(name, resolved, directory):
        point_started = time.monotonic()
        try:
            input_kind(resolved).run_resolved(resolved, directory, shared.parent_launcher(name))
            status = "done"
        except Exception as error:
            (directory / "log").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            status = "FAILED"
        write_point_wall(directory, point_started)
        print(f"EXPERIMENT {name} {status} wall_s {time.monotonic() - started:.1f}", flush=True)

    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        own = []
        for name, resolved in runs:
            if input_kind(resolved).own_process:
                own.append((name, resolved))
            else:
                pool.submit(run_here, name, resolved, out / name)
        for name, resolved in own:
            point_process = processes.spawn(name, resolved, out / name)
            if point_process is not None:
                pool.submit(processes.serve, name, out / name, *point_process)


def write_summary(experiment: Experiment, runs: list[tuple[str, Experiment]], out: Path) -> int:
    """`out/summary.md`, one row a simulation from its directory's `metrics.json`; a simulation
    without one is FAILED with its log's last line. With `out/shared.json` (`run_sweep`'s launches
    and each simulation's [hits, requests]): those counts above the table and each simulation's
    shared requests a column, and, where it holds the launch slots' usage, a second table below of
    each GPU and each of its slots (`slot_lines`). Returns the number of failed simulations."""
    keys = list(swept(experiment))
    rows = []
    for name, resolved in runs:
        declared = resolved.to_dict()
        values = {
            key: reduce(lambda node, part: node[part], key.split("."), declared) for key in keys
        }
        metrics_file = out / name / "metrics.json"
        if metrics_file.exists():
            rows.append(
                (
                    name,
                    values,
                    metric_columns(json.loads(metrics_file.read_text(encoding="utf-8"))),
                    "ok",
                )
            )
            continue
        log = out / name / "log"
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        error = next((line.strip() for line in reversed(lines) if line.strip()), "no log")
        rows.append((name, values, {}, f"FAILED {error}"))
    columns = list(dict.fromkeys(column for row in rows for column in row[2]))
    shared_file = out / "shared.json"
    shared = json.loads(shared_file.read_text(encoding="utf-8")) if shared_file.exists() else None
    counted = ["shared"] if shared else []
    header = ["run", *keys, *counted, *columns, "status"]
    lines = []
    if shared:
        hits = sum(counts[0] for counts in shared["runs"].values())
        requests = sum(counts[1] for counts in shared["runs"].values())
        lines += [
            f"launches {shared['launches']} shared {hits}/{requests}",
            "",
        ]
    lines += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for name, values, metrics, status in rows:
        shared_cells = ["{}/{}".format(*shared["runs"].get(name, [0, 0]))] if shared else []
        cells = [
            name,
            *(str(values[key]) for key in keys),
            *shared_cells,
            *(cell(metrics.get(column)) for column in columns),
            status.replace("|", "\\|"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if shared and shared.get("slots"):
        lines += ["", *slot_lines(shared["slots"], shared["wall_s"])]
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sum(row[3] != "ok" for row in rows)


def print_slot_layout(usage: dict | None) -> None:
    """One `SWEEP slot layout` line a GPU of the launch scheduler's `usage`: its launch slots,
    each group of consecutive equal ones as their count, SMs each and sim image budget each."""
    slots = (usage or {}).get("slots", [])
    for gpu in dict.fromkeys(slot["gpu"] for slot in slots):
        groups = itertools.groupby(
            (slot["multiprocessors"], slot["budget_bytes"]) for slot in slots if slot["gpu"] == gpu
        )
        layout = " + ".join(
            f"{len(list(equal))} x {sms} SMs {budget_bytes / 1e9:.2f} GB"
            for (sms, budget_bytes), equal in groups
        )
        own = sum(slot["gpu"] == gpu for slot in slots)
        print(f"SWEEP slot layout gpu {gpu} slots {own}: {layout}", flush=True)


class SlotOccupancy(NamedTuple):
    """The launches in flight on the launch slots, a mean over the scheduler's wall, and the share
    of the slots' seconds that no launch held."""

    launches_in_flight: float
    idle_share: float


def slot_occupancy(slots: list[dict], wall_s: float) -> SlotOccupancy:
    """The `SlotOccupancy` of the launch slots' records `slots` (`LaunchScheduler.usage`) over the
    scheduler's `wall_s`: their busy seconds summed, over the wall and over every slot's wall."""
    in_flight = sum(slot["busy_s"] for slot in slots) / wall_s
    return SlotOccupancy(in_flight, 1 - in_flight / len(slots))


def print_slot_occupancy(usage: dict | None) -> None:
    """One `SWEEP launches in flight` line: the `slot_occupancy` of the scheduler's `usage`."""
    slots = (usage or {}).get("slots")
    if slots:
        occupancy = slot_occupancy(slots, usage["wall_s"])
        print(
            f"SWEEP launches in flight mean {occupancy.launches_in_flight:.2f} slot idle share "
            f"{occupancy.idle_share:.4f} slots {len(slots)} wall_s {usage['wall_s']:.1f}",
            flush=True,
        )


def slot_lines(slots: list[dict], wall_s: float) -> list[str]:
    """A table of each GPU (slot `all`) and then each of its launch slots: its SMs, the programs
    it executed, its busy share of the sweep's `wall_s` and the seconds programs waited for it. A
    GPU's busy share weighs each slot's by its SMs, so it is the share of the GPU's SM-seconds a
    program held; its wait is its slots' summed."""
    header = ["gpu", "slot", "sms", "programs", "busy_share", "wait_s"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]

    def row(gpu, slot, sms, programs, busy_sm_s, wait_s):
        share = busy_sm_s / (sms * wall_s) if wall_s > 0 else 0.0
        cells = [gpu, slot, str(sms), str(programs), f"{share:.4f}", f"{wait_s:.2f}"]
        return "| " + " | ".join(cells) + " |"

    for gpu in dict.fromkeys(slot["gpu"] for slot in slots):
        own = [slot for slot in slots if slot["gpu"] == gpu]
        lines.append(
            row(
                gpu,
                "all",
                sum(slot["multiprocessors"] for slot in own),
                sum(slot["programs"] for slot in own),
                sum(slot["busy_s"] * slot["multiprocessors"] for slot in own),
                sum(slot["wait_s"] for slot in own),
            )
        )
        lines += [
            row(
                gpu,
                str(slot["slot"]),
                slot["multiprocessors"],
                slot["programs"],
                slot["busy_s"] * slot["multiprocessors"],
                slot["wait_s"],
            )
            for slot in own
        ]
    return lines


def metric_columns(metrics: dict) -> dict:
    """A simulation's scalar and text metrics, each node's seconds as `<node>_s` and each training
    firing's phases' seconds as `<node>_<phase>_s`."""
    columns = {key: value for key, value in metrics.items() if isinstance(value, (int, float, str))}
    columns.update({f"{name}_s": seconds for name, seconds in metrics.get("node_s", {}).items()})
    for name, firing in metrics.get("firings", {}).items():
        columns.update(
            {f"{name}_{phase}_s": seconds for phase, seconds in firing["phases"].items()}
        )
    return columns


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
