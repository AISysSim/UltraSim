# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A log-only record of a serving simulation for the engine-worker gate measurements, and its
reader: every attention pricing call with its inputs and its float64 result, every engine step
with its host wall time, and every push, route, pause and resume. `RECORDER` is a `GateLog` when
the environment variable `ULTRASIM_P2_GATE_LOG` names a directory at import, else None, and then
nothing is installed. A caller hands the recorder only values it already holds, after the work it
records, so no simulated value and no call order changes. The files are streamed: a buffer is
written once it holds `FLUSH_BYTES`, and every file is complete once the process exits
(`atexit`). One process a directory records (`_environment_recorder`).

Files, all little-endian:
- `attention_records.bin`: `ATTENTION_RECORD` a call (call-list index, decodes, prefills, ns);
- `attention_pairs.bin`: int64 (tokens, kv_tokens) pairs, a call's decodes then its prefills;
- `attention_call_lists.pkl`: each call list as a tuple of `AttentionCall`s;
- `pricing.pkl`: the engine's profiling table runs, its accelerator and the default calibration's;
- `worker_inputs.pkl`: what a worker process builds a scheduler from: the pickled `EngineArgs`
  and KV cache groups (or why either did not pickle), the KV blocks, the engine's model directory
  (a temporary one, gone once the engine is) and the shipped model config's bytes, from which a
  worker writes the directory again;
- `steps.bin`: `STEP_RECORD` a session step (`STEP_FIELDS`), its completed prompt ids in
  `completed.bin` (int64);
- `events.jsonl`: one JSON object a line, each with `kind`, `sequence`, `wall_ns` and `opening`;
- `meta.json`: the record counts, the two binary records' fields and the wall time between open
  and close.
`sequence` orders steps and events over every file; wall times are `time.perf_counter_ns`."""

from __future__ import annotations

import atexit
import collections
import json
import os
import pickle
import struct
import threading
import time
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

ENVIRONMENT_VARIABLE = "ULTRASIM_P2_GATE_LOG"
FLUSH_BYTES = 1 << 22
ATTENTION_FIELDS = (("call_list", "i"), ("decodes", "i"), ("prefills", "i"), ("cost_ns", "d"))
ATTENTION_RECORD = struct.Struct("<" + "".join(code for _, code in ATTENTION_FIELDS))
# held_after: the instance's requests open or pushed after the step; open_after: open only;
# begin_wall_ns, instance_end_wall_ns, end_wall_ns: the session step's begin, its instance step's
# end and its own end; traced_wall_ns: the traces and launches inside the instance step;
# attention_wall_ns: its attention pricing
STEP_FIELDS = (
    ("sequence", "q"),
    ("opening", "i"),
    ("instance", "i"),
    ("start_ns", "q"),
    ("finish_ns", "q"),
    ("gpu_ns", "q"),
    ("completed", "i"),
    ("held_after", "i"),
    ("open_after", "i"),
    ("begin_wall_ns", "q"),
    ("instance_end_wall_ns", "q"),
    ("end_wall_ns", "q"),
    ("traced_wall_ns", "q"),
    ("attention_wall_ns", "q"),
)
STEP_RECORD = struct.Struct("<" + "".join(code for _, code in STEP_FIELDS))


class _Stream:
    """One binary file written in `FLUSH_BYTES` pieces."""

    def __init__(self, path: Path) -> None:
        self.handle = path.open("wb")
        self.pending = bytearray()

    def write(self, data: bytes) -> None:
        self.pending += data
        if len(self.pending) >= FLUSH_BYTES:
            self.flush()

    def flush(self) -> None:
        self.handle.write(self.pending)
        self.pending.clear()
        self.handle.flush()

    def close(self) -> None:
        self.flush()
        self.handle.close()


def _pickled(value) -> tuple[bytes | None, str | None]:
    """(`value` pickled, None), or (None, why it did not pickle)."""
    try:
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL), None
    except Exception as error:  # pylint: disable=broad-exception-caught
        return None, repr(error)


class GateLog:
    """The record in `directory` (created). Every write holds `lock`, so a call from a task thread
    is recorded whole; `meta.json` counts the calls from any thread but the one that opened it
    (`other_thread_calls`), since the steps' order is that thread's, and the attention calls of an
    engine other than the first one recorded (`other_engine_calls`)."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.thread = threading.get_ident()
        self.lock = threading.Lock()
        self.opened_wall_ns = time.perf_counter_ns()
        self.sequence = 0
        self.opening = -1
        self.attention_records = _Stream(directory / "attention_records.bin")
        self.attention_pairs = _Stream(directory / "attention_pairs.bin")
        self.steps = _Stream(directory / "steps.bin")
        self.completed = _Stream(directory / "completed.bin")
        self.events = (directory / "events.jsonl").open("w", encoding="utf-8")
        # id(call list) → (the list, held so its id is never reused; its index)
        self.call_lists: dict[int, tuple[object, int]] = {}
        self.call_list_identities: list[tuple] = []
        self.counts = {"attention": 0, "steps": 0, "events": 0}
        self.counts.update(other_thread_calls=0, other_engine_calls=0)
        self.engine = None
        self.step_begin_wall_ns = 0
        self.instance_end_wall_ns = 0
        self.traced_wall_ns = 0
        self.attention_wall_ns = 0
        self.closed = False
        atexit.register(self.close)

    def _count_thread(self) -> None:
        if threading.get_ident() != self.thread:
            self.counts["other_thread_calls"] += 1

    def attention(
        self, engine, calls, decodes: list, prefills: list, cost_ns: float, wall_ns: int
    ) -> None:
        """One `predict_attention_cost` call of `engine` (the first call's engine is the one whose
        pricing inputs and scheduler inputs `close` writes): its call list, the batch's decodes and
        prefills as (tokens, kv_tokens), its result and the wall it took."""
        with self.lock:
            self._count_thread()
            if self.engine is None:
                self.engine = engine
            elif engine is not self.engine:
                self.counts["other_engine_calls"] += 1
            held = self.call_lists.get(id(calls))
            if held is None:
                index = len(self.call_list_identities)
                self.call_list_identities.append(tuple(calls))
                held = self.call_lists[id(calls)] = (calls, index)
            self.attention_records.write(
                ATTENTION_RECORD.pack(held[1], len(decodes), len(prefills), cost_ns)
            )
            pairs = [value for pair in (*decodes, *prefills) for value in pair]
            self.attention_pairs.write(struct.pack(f"<{len(pairs)}q", *pairs))
            self.attention_wall_ns += wall_ns
            self.counts["attention"] += 1

    def traced(self, wall_ns: int) -> None:
        """A step shape traced and launched (a timing miss), `wall_ns` long."""
        with self.lock:
            self._count_thread()
            self.traced_wall_ns += wall_ns

    def step_began(self) -> None:
        """An instance step is about to start."""
        self.step_begin_wall_ns = time.perf_counter_ns()
        self.traced_wall_ns = 0
        self.attention_wall_ns = 0

    def instance_stepped(self) -> None:
        """The instance step that `step_began` opened has returned."""
        self.instance_end_wall_ns = time.perf_counter_ns()

    def step(self, instance, row, completed: tuple[int, ...]) -> None:
        """The session step of `row` on `instance` has ended, `completed` its finished prompts."""
        end_wall_ns = time.perf_counter_ns()
        with self.lock:
            self._count_thread()
            self.steps.write(
                STEP_RECORD.pack(
                    self.sequence,
                    self.opening,
                    row.instance,
                    row.start_ns,
                    row.finish_ns,
                    row.gpu_ns,
                    len(completed),
                    len(instance.open) + len(instance.inputs),
                    len(instance.open),
                    self.step_begin_wall_ns,
                    self.instance_end_wall_ns,
                    end_wall_ns,
                    self.traced_wall_ns,
                    self.attention_wall_ns,
                )
            )
            if completed:
                self.completed.write(struct.pack(f"<{len(completed)}q", *completed))
            self.sequence += 1
            self.counts["steps"] += 1

    def event(self, kind: str, **fields) -> None:
        """One event of `kind` with JSON-serializable `fields`; `restart` opens a new opening."""
        with self.lock:
            self._count_thread()
            if kind == "restart":
                self.opening += 1
            line = {"kind": kind, "sequence": self.sequence, "wall_ns": time.perf_counter_ns()}
            line["opening"] = self.opening
            self.events.write(json.dumps({**line, **fields}) + "\n")
            self.sequence += 1
            self.counts["events"] += 1

    def _write_pricing(self, engine) -> None:
        pricer = engine.step_pricer.op_call_pricer
        held = {
            "table_runs": engine.calibration_run_directories,
            "accelerator": pricer.accelerator,
            "default_accelerator": pricer.default_accelerator,
        }
        with (self.directory / "pricing.pkl").open("wb") as handle:
            pickle.dump(held, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def _write_worker_inputs(self, engine) -> None:
        from ultrasim.frontend.serving.experiment import model_config

        args = engine.engine_args
        engine_args, engine_args_error = _pickled(args)
        kv_cache_groups, kv_cache_groups_error = _pickled(engine.kv_record[0])
        held = {
            "engine_args": engine_args,
            "engine_args_error": engine_args_error,
            "kv_cache_groups": kv_cache_groups,
            "kv_cache_groups_error": kv_cache_groups_error,
            "kv_blocks": engine.kv_blocks,
            "model": args.model,
            "model_config_json": model_config(engine.model).read_bytes(),
        }
        with (self.directory / "worker_inputs.pkl").open("wb") as handle:
            pickle.dump(held, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def close(self) -> None:
        """Every file written and closed; the same on every later call."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for stream in (
                self.attention_records,
                self.attention_pairs,
                self.steps,
                self.completed,
            ):
                stream.close()
            self.events.close()
            with (self.directory / "attention_call_lists.pkl").open("wb") as handle:
                pickle.dump(self.call_list_identities, handle, protocol=pickle.HIGHEST_PROTOCOL)
            # a file that fails to write is named in meta.json; the record is complete either way
            errors = {}
            if self.engine is not None:
                for name, write in (
                    ("pricing", lambda: self._write_pricing(self.engine)),
                    ("worker_inputs", lambda: self._write_worker_inputs(self.engine)),
                ):
                    try:
                        write()
                    except Exception as error:  # pylint: disable=broad-exception-caught
                        errors[name] = repr(error)
            meta = {
                **self.counts,
                "write_errors": errors,
                "call_lists": len(self.call_list_identities),
                "opened_wall_ns": self.opened_wall_ns,
                "closed_wall_ns": time.perf_counter_ns(),
                "attention_fields": ATTENTION_FIELDS,
                "step_fields": STEP_FIELDS,
                "pid": os.getpid(),
            }
            (self.directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _environment_recorder() -> GateLog | None:
    """The record of the first process that imports this module with the variable set: it takes
    `owner.pid` in the directory, and a later process (a spawned helper inheriting the variable)
    records nothing, so it never truncates the owner's files."""
    directory = os.environ.get(ENVIRONMENT_VARIABLE)
    if not directory:
        return None
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    try:
        owner = os.open(path / "owner.pid", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(owner, str(os.getpid()).encode())
    os.close(owner)
    return GateLog(path)


def _forgotten_in_child() -> None:
    """A forked child records nothing and never flushes the parent's buffers."""
    global RECORDER  # pylint: disable=global-statement
    if RECORDER is not None:
        RECORDER.closed = True
    RECORDER = None


RECORDER: GateLog | None = _environment_recorder()
os.register_at_fork(after_in_child=_forgotten_in_child)


# The reader. A replayed batch entry carries what `predict_attention_cost` reads of one.
ReplayEntry = namedtuple("ReplayEntry", ("phase", "tokens", "kv_tokens"))


@dataclass(frozen=True)
class AttentionCorpus:
    """Every recorded `predict_attention_cost` call: `call_lists` each call list rebuilt as
    `AttentionCall`s; per call (numpy arrays) its call-list index, decodes, prefills, recorded
    float64 ns and its first pair in `pairs` (int64 (tokens, kv_tokens) rows)."""

    call_lists: tuple
    call_list: object
    decodes: object
    prefills: object
    recorded_ns: object
    first_pair: object
    pairs: object

    def __len__(self) -> int:
        return len(self.recorded_ns)

    def batch(self, index: int) -> list[ReplayEntry]:
        """Call `index`'s batch: its decodes, then its prefills."""
        decodes = int(self.decodes[index])
        first = int(self.first_pair[index])
        rows = self.pairs[first : first + decodes + int(self.prefills[index])].tolist()
        return [
            ReplayEntry("decode" if row < decodes else "prefill", tokens, kv_tokens)
            for row, (tokens, kv_tokens) in enumerate(rows)
        ]


def read_attention_corpus(directory: Path) -> AttentionCorpus:
    """The attention calls a closed `GateLog` in `directory` recorded."""
    import numpy as np

    dtype = np.dtype([(name, "<" + code) for name, code in ATTENTION_FIELDS])
    records = np.fromfile(directory / "attention_records.bin", dtype=dtype)
    pairs = np.fromfile(directory / "attention_pairs.bin", dtype="<i8").reshape(-1, 2)
    counts = records["decodes"].astype(np.int64) + records["prefills"]
    first_pair = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    if int(counts.sum()) != len(pairs):
        raise ValueError(f"{directory}: {int(counts.sum())} pairs recorded, {len(pairs)} read")
    with (directory / "attention_call_lists.pkl").open("rb") as handle:
        call_lists = tuple(pickle.load(handle))
    return AttentionCorpus(
        call_lists,
        records["call_list"],
        records["decodes"],
        records["prefills"],
        records["cost_ns"].astype(np.float64),
        first_pair[: len(records)],
        pairs,
    )


def replay_attention(step_pricer, corpus: AttentionCorpus, order) -> object:
    """Each call of `corpus` priced again by `VllmEngine.predict_attention_cost` on
    `step_pricer` (`StepOpCallPricer`), in `order` (indices into the corpus): a float64 array in
    corpus order."""
    import numpy as np

    from ultrasim.frontend.serving.vllm.engine import VllmEngine

    holder = VllmEngine.__new__(VllmEngine)
    holder.step_pricer = step_pricer
    priced = np.full(len(corpus), np.nan)
    for index in order:
        calls = corpus.call_lists[int(corpus.call_list[index])]
        priced[index] = VllmEngine.predict_attention_cost(
            holder, calls, corpus.batch(index), collections.Counter()
        )
    return priced


def bit_mismatches(priced, recorded) -> tuple[int, float]:
    """(how many float64 values differ in any bit, the largest relative difference)."""
    import numpy as np

    differ = priced.view(np.int64) != recorded.view(np.int64)
    if not differ.any():
        return 0, 0.0
    scale = np.maximum(np.abs(recorded[differ]), np.finfo(float).tiny)
    return int(differ.sum()), float(np.max(np.abs(priced[differ] - recorded[differ]) / scale))


def rebuild_step_pricer(directory: Path):
    """The engine's `StepOpCallPricer` built again as `VllmEngine` builds it, from the recorded
    profiling table runs, accelerator and default accelerator (`pricing.pkl`), its forests
    learned in this process."""
    from ultrasim.frontend.compute_modeling.pricing import OpCallPricer, ProfilingTable
    from ultrasim.frontend.serving.vllm.step import StepOpCallPricer

    with (directory / "pricing.pkl").open("rb") as handle:
        held = pickle.load(handle)
    table = ProfilingTable.from_run_directories(held["table_runs"])
    return StepOpCallPricer(OpCallPricer(table, held["accelerator"], held["default_accelerator"]))
