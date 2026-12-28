# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ServingSession`: prompts released at their arrivals, to the last completion, over the config's
engine instances (`serving.instances`; absent, one `both` instance), one engine launch a step shape
an instance. An `Instance` holds one instance's scheduler, its clock and its host terms."""

from __future__ import annotations

import collections
import dataclasses
import functools
import heapq
import itertools
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ultrasim.frontend.compute_modeling.pricing import DevicePricing
from ultrasim.frontend.host_cost import Phase, Term
from ultrasim.frontend.serving import gate_log
from ultrasim.frontend.task import SimCall, TaskResult


@dataclass(frozen=True)
class Prompt:
    id: int
    prompt_tokens: int
    output_tokens: int
    arrival_ns: int = 0
    prompt_token_ids: tuple[
        int, ...
    ] = ()  # the real prompt's; empty: distinct ids, no prefix shared
    accepted_tokens: int | None = (
        None  # drafts it accepts over its decode; None = no speculation declared
    )


@dataclass(frozen=True)
class BatchEntry:
    prompt_id: int
    phase: str  # "prefill" | "decode"
    tokens: int
    samples: int = (
        # tokens emitted at the step's end: 0 for an incomplete prefill chunk, 1 + accepted drafts
        1
    )
    kv_tokens: int = (
        # the KV length the step attends over: prompt + decoded tokens for a decode, prior context
        # for a prefill
        0
    )


Batch = tuple[BatchEntry, ...]


@dataclass(frozen=True)
class Parallelism:
    world_size: int
    tensor_parallel: int
    expert_parallel: int


class Scheduler(Protocol):
    def add(self, prompt: Prompt, now_ns: int) -> None: ...
    def add_prefilled(self, prompt: Prompt, kv_tokens: int, now_ns: int) -> None: ...
    def schedule(self, now_ns: int) -> Batch: ...
    def counts(
        self,
    ) -> dict[str, int]: ...  # the last schedule's `visited_requests`: running and admitted
    def update(self, batch: Batch, now_ns: int) -> None: ...
    def abort(self, prompt_ids: list[int]) -> None: ...  # drops them and the prefix cache
    def cached_tokens(
        self, prompt: Prompt
    ) -> int: ...  # its prefix cache's hit on `prompt`, read with no state changed


@dataclass(frozen=True)
class IterationRow:
    index: int
    batch_size: int
    prefill_tokens: int
    decode_tokens: int
    start_ns: int
    finish_ns: int
    # the engine's step: the traced operators and their collectives with each attention call at the
    # batch's
    gpu_ns: int
    # own features, the gap before each graph kernel and the MoE layers at the hottest EP rank's
    # routed tokens
    # the host mechanisms at the step's counts, overlapped with the GPU step under async scheduling
    cpu_ns: int
    mechanism_to_host_ns: dict[
        str, int
    ]  # cpu_ns by leaf row (`<m>_call`, `<m>`): each of host_terms in ns
    host_terms: tuple  # the step's leaf terms (`instance.leaf_terms`), count × unit each
    step_shape: object  # None: a read-start step of no forward
    # of gpu_ns: the device ms priced at each pricing label, each priced term the step charges
    label_to_ms: Mapping[str, float]
    instance: int = 0  # the index of the instance that ran the step, in the config's order
    graph_gap_ns: int = 0  # of gpu_ns: the kernel gap × the shape's graph kernels
    attention_ns: int = 0  # of gpu_ns: the attention calls at the batch's own KV lengths
    moe_excess_ns: int = (
        0  # of gpu_ns: the MoE layers at the hottest EP rank's routed tokens less the uniform share
    )
    routing_draw_ns: int = 0  # of gpu_ns: vLLM's forced-routing draw once a MoE layer


@dataclass(frozen=True)
class LoopResult:
    makespan_ns: int
    iterations: tuple[IterationRow, ...]
    # JSONL, one row a request: arrival_ns, queued_ns, first_scheduled_ns, first_token_ns,
    timeline: Path
    # token_finish_ns[], finish_ns; a request handed from a prefill instance also prefill_finish_ns
    # and landing_ns


@dataclass(frozen=True)
class StepTiming:
    sim_call: SimCall
    timed: list  # (OpCall, ms, pricing label) in the traced order
    gpu_ns: int  # the launch's finish
    # the kernels launched inside the step's CUDA graphs, no collective: its table row holds the gap
    graph_kernels: int
    # gpu_ns less the shape's price of every attention call a step prices at its own features
    base_ns: float
    attention_calls: tuple  # those calls, in the traced order
    # base_ns's priced device ms at each pricing label: every call but those attention calls
    label_to_ms: Mapping[str, float]


def kv_bucket(kv_tokens: int, width: int) -> int:
    """`kv_tokens` rounded up to a multiple of `width` tokens."""
    return -(-kv_tokens // width) * width


@dataclass(frozen=True)
class RequestPath:
    """The way between the client and the engine: a request is `ingress_ns` plus `ingress_token_ns`
    a prompt token of the API server's work (`work_ns`), which the requests sent together share
    (`shared_reach_ns`), plus `latency_ns` and `latency_token_ns` a prompt token that each request
    waits on its own, shared with none; the client sees a step's tokens `egress_ns` after the step
    ends."""

    ingress_ns: int = 0
    ingress_token_ns: float = 0.0
    egress_ns: int = 0
    latency_ns: int = 0
    latency_token_ns: float = 0.0

    def work_ns(self, prompt: Prompt) -> int:
        """The API server's own time on `prompt`'s ingress."""
        return self.ingress_ns + round(self.ingress_token_ns * prompt.prompt_tokens)

    def shared_reach_ns(self, sent: list[Prompt], free_ns: int) -> tuple[list[int], int]:
        """When each of `sent`, sent together, reaches the engine, and when the API server is free
        again: it is one process, so the requests sent together share it equally (processor
        sharing) once it is free of earlier ones (`free_ns`). With works w sorted, request i ends
        at the start plus the sum over all j of min(w_j, w_i), then waits its own latency
        (`own_latency_ns`); a burst of n alike requests reaches the engine n works and one latency
        after it is sent, a lone request one work and one latency."""
        works = [self.work_ns(prompt) for prompt in sent]
        start_ns = max(sent[0].arrival_ns, free_ns)
        reach = [
            start_ns + sum(min(other, work) for other in works) + self.own_latency_ns(prompt)
            for prompt, work in zip(sent, works)
        ]
        return reach, start_ns + sum(works)

    def own_latency_ns(self, prompt: Prompt) -> int:
        """The time `prompt` waits on its way that no other request shares."""
        return self.latency_ns + round(self.latency_token_ns * prompt.prompt_tokens)


@dataclass(frozen=True)
class SessionStep:
    row: IterationRow
    completed: tuple[int, ...]  # the prompts done at the step's end
    seen_ns: int  # when the client sees the step's tokens


@dataclass(frozen=True)
class StepEnd:
    row: IterationRow
    sampled: tuple[
        int, ...
    ]  # the prompts that sampled at the step's end, in batch order, an id once a token
    finished: tuple[int, ...]  # those that sampled their last token here
    scheduled: tuple[int, ...]  # the prompts in the step's batch, in batch order
    admitted: tuple[int, ...]  # the prompts the step's start added to the scheduler's waiting queue


leaf_categories = {
    "schedule": ("request", "visited_requests"),
    "prepare_inputs": ("token", "scheduled_tokens"),
    "sample": ("request", "batched_requests"),
    "process_outputs": ("request", "batched_requests"),
}
# a category's second counted unit, its term `<category>_<unit>`: the input preparation's loop over
# the batch's requests (`_update_states`, targets.py) beside its work over the batch's tokens
# (`_prepare_inputs`)
leaf_extra_units = {"prepare_inputs": (("request", "batched_requests"),)}


def leaf_terms(profile, counts) -> dict[str, Term]:
    """A step's host, vLLM's categories on `engine_host`: for each its step's part,
    `<category>_call` once a step, and its loop, `<category>` × its count, and each of its
    `leaf_extra_units`, `<category>_<unit>` × that unit's count; a call of count 0 is the idle path,
    never charged."""
    terms = {}
    for category, (unit, count) in leaf_categories.items():
        terms[f"{category}_call"] = profile.category(category, "vllm", "step", 1, "engine_host")
        terms[category] = profile.category(category, "vllm", unit, counts[count], "engine_host")
        for extra_unit, extra_count in leaf_extra_units.get(category, ()):
            terms[f"{category}_{extra_unit}"] = profile.category(
                category, "vllm", extra_unit, counts[extra_count], "engine_host"
            )
    return terms


class Instance:
    """`role`: `prefill` (takes arrivals, a request done here at its first sample), `decode` (takes
    landed requests) or `both`; `gpus` the GPUs it runs on. Its step is lowered on the whole fabric,
    its tensor-parallel groups side by side, one group's time read. `read_start`: what a step pays
    to start its KV reads (`engine.read_start`), on every instance of a session with a decode
    instance; None in any other session, whose steps carry no read-start term. `output_read`: what
    a step pays to read its workers' responses (`engine.output_read`), None at one rank."""

    def __init__(
        self,
        index: int,
        engine,
        role: str,
        gpus: tuple[int, ...],
        read_start=None,
        output_read=None,
    ) -> None:
        self.index = index
        self.engine = engine
        self.role = role
        self.gpus = gpus
        self.read_start = read_start
        self.output_read = output_read
        self.scheduler = engine.scheduler(role, index)
        self.clock_ns = 0
        self.open: dict[int, Prompt] = {}
        self.sampled: dict[int, int] = {}
        self.inputs: list = []  # (time_ns, order pushed, prompt, kv_tokens or None, read): a heap
        self.pushed = 0
        self.landed_ns: dict[int, int] = {}  # a handed-over request's: when its KV read ended

    def push(
        self,
        time_ns: int,
        prompt: Prompt,
        kv_tokens: int | None = None,
        read_ns: int | Callable[[int], int] | None = None,
    ) -> None:
        """`prompt` reaches this instance at `time_ns`, with `kv_tokens` of it already in KV (None:
        none); `read_ns`, a KV this instance still reads: the engine admits the request at its first
        step boundary (at once when idle), the read starts when that read-start step's host part
        ends, and the request is schedulable at the first boundary after the read ends. A callable
        `read_ns` prices the read at the admission, from the prompt tokens the scheduler's prefix
        cache lacks then, in whole blocks (`engine.block_tokens`), as the decode loads them.
        """
        heapq.heappush(self.inputs, (time_ns, self.pushed, prompt, kv_tokens, read_ns))
        self.pushed += 1

    def ready_ns(self, time_ns: int, read_ns: int | None) -> int:
        """When an input opens a step on an idle instance: on arrival, a KV still to read at the
        clock if it arrived during the last step, its read-start step's."""
        return time_ns if read_ns is None else max(time_ns, self.clock_ns)

    def next_start_ns(self) -> int | None:
        """When this instance's next step starts: now with a request open, else when its first input
        becomes schedulable; None with neither."""
        if self.open:
            return self.clock_ns
        if self.inputs:
            return max(self.clock_ns, min(self.ready_ns(item[0], item[4]) for item in self.inputs))
        return None

    def step(self, index: int) -> StepEnd:
        """The inputs arrived by the step's start added, a KV still to read admitted to start its
        read here; batch = scheduler.schedule(now); its shape timed once an instance
        (`engine.timing`); CPU = the leaf terms at the step's counts (`leaf_terms`), the read
        start at its reads (`read_start`) and its workers' responses (`output_read`); GPU = the
        shape's launch less its attention calls + each attention call at the batch's own KV lengths
        + the kernel gap × its graph kernels + the MoE excess + the routing draw; step =
        the read start, serial before the forward as vLLM starts its reads under either scheduling
        mode, + max(GPU, the rest of CPU) under async scheduling or GPU + the rest without; clock +=
        step; scheduler.update(batch, clock). A step that starts reads with no batch is a read-start
        step of no forward (GPU 0); a read lands its CPU's end + its time after the step's start."""
        engine = self.engine
        self.clock_ns = self.next_start_ns()
        reading, admitted = self._admit()
        batch = self.scheduler.schedule(self.clock_ns)
        if not batch and not reading:
            raise RuntimeError(f"the scheduler gave no batch with {len(self.open)} prompts open")
        # Built directly, not by `replace`: every decode entry of every step passes here.
        batch = tuple(
            (
                BatchEntry(
                    entry.prompt_id,
                    entry.phase,
                    entry.tokens,
                    entry.samples,
                    self.open[entry.prompt_id].prompt_tokens
                    + self.sampled[entry.prompt_id]
                    + entry.tokens
                    - 1,
                )
                if entry.phase == "decode" and entry.kv_tokens == 0
                else entry
            )
            for entry in batch
        )
        step, graph_gap_ns, attention_ns, moe_excess_ns, routing_draw_ns, gpu_ns, label_to_ms = (
            self._gpu(batch)
        )
        scheduled_tokens = sum(entry.tokens for entry in batch)
        counts = {
            **self.scheduler.counts(),
            "batched_requests": len(batch),
            "scheduled_tokens": scheduled_tokens,
        }
        host_terms = leaf_terms(engine.host_profile, counts)
        read_start_ns = 0
        if self.read_start is not None:
            host_terms |= self.read_start.terms(len(reading))
            read_start_ns = self.read_start.ns(len(reading))
        if self.output_read is not None:
            # a forward's two RPCs, execute_model and sample_tokens; a read-start step's one
            host_terms |= self.output_read.terms(len(batch), 2 if batch else 1)
        mechanism_to_host_ns = {
            name: round(term.seconds * 1e9) for name, term in host_terms.items()
        }
        cpu_ns = sum(mechanism_to_host_ns.values())
        rest_ns = cpu_ns - read_start_ns
        overlapped_ns = max(gpu_ns, rest_ns) if engine.async_scheduling else gpu_ns + rest_ns
        step_ns = read_start_ns + overlapped_ns
        start_ns = self.clock_ns
        for prompt, kv_tokens, read_ns in reading:
            landing_ns = start_ns + cpu_ns + read_ns
            self.push(landing_ns, prompt, kv_tokens)
            self.landed_ns[prompt.id] = landing_ns
        self.clock_ns += step_ns
        self.scheduler.update(batch, self.clock_ns)
        sampled = tuple(entry.prompt_id for entry in batch for _ in range(entry.samples))
        finished = self._sample(batch)
        row = IterationRow(
            index=index,
            batch_size=len(batch),
            prefill_tokens=sum(e.tokens for e in batch if e.phase == "prefill"),
            decode_tokens=sum(e.tokens for e in batch if e.phase == "decode"),
            start_ns=start_ns,
            finish_ns=self.clock_ns,
            gpu_ns=gpu_ns,
            cpu_ns=cpu_ns,
            mechanism_to_host_ns=mechanism_to_host_ns,
            host_terms=tuple(host_terms.values()),
            step_shape=step,
            label_to_ms=label_to_ms,
            instance=self.index,
            graph_gap_ns=graph_gap_ns,
            attention_ns=round(attention_ns),
            moe_excess_ns=moe_excess_ns,
            routing_draw_ns=routing_draw_ns,
        )
        return StepEnd(
            row, sampled, tuple(finished), tuple(entry.prompt_id for entry in batch), admitted
        )

    def _admit(self) -> tuple[list[tuple[Prompt, int | None, int]], tuple[int, ...]]:
        """The inputs arrived by the clock added to the scheduler, their ids returned second; those
        with a KV still to read returned first as (prompt, kv_tokens, read_ns), their reads to start
        in this step."""
        reading = []
        admitted = []
        while self.inputs and self.inputs[0][0] <= self.clock_ns:
            time_ns, _, prompt, kv_tokens, read_ns = heapq.heappop(self.inputs)
            if callable(read_ns):
                missing_tokens = prompt.prompt_tokens - self.scheduler.cached_tokens(prompt)
                read_ns = read_ns(kv_bucket(missing_tokens, self.engine.block_tokens))
            if read_ns is not None:
                reading.append((prompt, kv_tokens, read_ns))
                continue
            if kv_tokens is None:
                self.scheduler.add(prompt, time_ns)
            else:
                self.scheduler.add_prefilled(prompt, kv_tokens, time_ns)
            self.open[prompt.id] = prompt
            self.sampled[prompt.id] = 0
            admitted.append(prompt.id)
        return reading, tuple(admitted)

    def _gpu(self, batch: Batch) -> tuple:
        """(step shape, kernel gap ns, attention ns, MoE excess ns, routing draw ns, GPU ns, the
        device ms priced at each label) of `batch`: each priced term the GPU time sums adds its
        priced ms here, so a shape every step reuses counts once a step; an empty batch launches
        nothing: (None, 0, 0, 0, 0, 0, {})."""
        if not batch:
            return None, 0, 0.0, 0, 0, 0, {}
        engine = self.engine
        step = engine.step_shape(batch)
        timing = engine.timing(self.index, step)
        label_to_ms = collections.Counter(timing.label_to_ms)
        graph_gap_ns = round(engine.graph_kernel_gap_ns * timing.graph_kernels)
        attention_ns = engine.predict_attention_cost(timing.attention_calls, batch, label_to_ms)
        moe_excess_ns = engine.moe_excess_ns(batch, step, timing, label_to_ms)
        routing_draw_ns = engine.routing_draw_ns(step, timing, label_to_ms)
        gpu_ns = (
            round(timing.base_ns + attention_ns) + graph_gap_ns + moe_excess_ns + routing_draw_ns
        )
        return step, graph_gap_ns, attention_ns, moe_excess_ns, routing_draw_ns, gpu_ns, label_to_ms

    def _sample(self, batch: Batch) -> list[int]:
        """Each entry's samples counted; the prompts that sampled their last token here closed and
        returned."""
        finished = []
        for entry in batch:
            prompt_id = entry.prompt_id
            if not entry.samples:
                continue
            self.sampled[prompt_id] += entry.samples
            if self.sampled[prompt_id] == self.open[prompt_id].output_tokens:
                del self.open[prompt_id], self.sampled[prompt_id]
                finished.append(prompt_id)
        return finished


instance_keys = ("engine", "role", "tensor_parallel", "gpus")


@dataclass(frozen=True)
class Declared:
    engine: str
    role: str
    tensor_parallel: int
    gpus: tuple[int, ...]


@dataclass(frozen=True)
class Transfer:
    """A KV handed between two GPU sets as a measured row: the bytes split evenly over the
    destination's GPUs, each GPU's share at `bytes_per_s`."""

    bytes_per_s: float

    def time_ns(self, kv_bytes: int, src_gpus: tuple[int, ...], dst_gpus: tuple[int, ...]) -> int:
        if kv_bytes <= 0:
            raise ValueError(f"a KV transfer of {kv_bytes} bytes")
        if set(src_gpus) & set(dst_gpus):
            raise ValueError(
                f"a KV transfer from GPUs {src_gpus} to GPUs {dst_gpus} that share a GPU"
            )
        return round(kv_bytes / len(dst_gpus) / self.bytes_per_s * 1e9)


def declarations(config, engine) -> tuple[Declared, ...]:
    """The instances `config` declares over its machine's GPUs, each naming `engine`. The config's
    `serving` section: `instances`, one `{"engine", "role", "tensor_parallel", "gpus"}` an engine
    instance, and `kv_transfer_bytes_per_s`, the measured rate of a KV handed from the prefill
    instance to its decode instance; refused at load. Absent, one `both` instance of the engine
    over every GPU."""
    from ultrasim.engine.config.physical_topology import resolve_physical_topology

    gpu_count = resolve_physical_topology(config.physical_topology).gpu_count
    serving = config.serving
    if serving is None:
        return (
            Declared(
                engine.name, "both", engine.parallelism.tensor_parallel, tuple(range(gpu_count))
            ),
        )
    unknown = sorted(set(serving) - {"instances", "kv_transfer_bytes_per_s"})
    if unknown:
        raise ValueError(f"serving has no keys {unknown}")
    taken: set[int] = set()
    declared = [_declared_instance(item, engine, gpu_count, taken) for item in serving["instances"]]
    roles = tuple(sorted(instance.role for instance in declared))
    if not is_routed(roles):
        raise ValueError(
            f"the loop routes the roles ['both', ...] or ['decode', ..., 'prefill', ...], not "
            f"{list(roles)}"
        )
    return tuple(declared)


def _declared_instance(item, engine, gpu_count: int, taken: set[int]) -> Declared:
    """One instance of the `serving.instances` list, refused as `declarations` says; its GPUs are
    added to `taken`, the GPUs of the instances before it."""
    if sorted(item) != sorted(instance_keys):
        raise ValueError(
            f"a serving instance has the keys {list(instance_keys)}, not {sorted(item)}"
        )
    name, role, tensor_parallel, gpus = (
        item["engine"],
        item["role"],
        item["tensor_parallel"],
        tuple(item["gpus"]),
    )
    if name != engine.name:
        raise ValueError(f"no engine {name!r}; the engine is {engine.name!r}")
    outside = sorted(gpu for gpu in gpus if not 0 <= gpu < gpu_count)
    if outside or len(set(gpus)) != len(gpus):
        raise ValueError(
            f"the {role} instance's GPUs {list(gpus)} are not distinct GPUs of the machine's "
            f"{gpu_count}"
        )
    if taken & set(gpus):
        raise ValueError(
            f"the {role} instance's GPUs {sorted(taken & set(gpus))} belong to another instance"
        )
    taken.update(gpus)
    if tensor_parallel < 1 or len(gpus) % tensor_parallel:
        raise ValueError(
            f"the {role} instance's tensor parallel {tensor_parallel} does not divide its "
            f"{len(gpus)} GPUs"
        )
    traced = engine.parallelism.tensor_parallel
    if tensor_parallel != traced:
        raise ValueError(
            f"the {role} instance runs tensor parallel {tensor_parallel}, its engine's model "
            f"is "
            f"traced at {traced}"
        )
    return Declared(name, role, tensor_parallel, gpus)


def is_routed(roles: tuple[str, ...]) -> bool:
    """The layouts the loop routes, of instance roles: one or more `both` instances, or a
    disaggregation of one or more `prefill` and one or more `decode` instances."""
    return set(roles) in ({"both"}, {"prefill", "decode"})


def transfer(config) -> Transfer | None:
    """The config's KV transfer: needed by, and only by, a layout with a decode instance."""
    serving = config.serving or {}
    has_decode = any(item["role"] == "decode" for item in serving.get("instances", ()))
    rate = serving.get("kv_transfer_bytes_per_s")
    if has_decode != (rate is not None):
        raise ValueError("kv_transfer_bytes_per_s is declared exactly when an instance decodes")
    if rate is None:
        return None
    if rate <= 0:
        raise ValueError(f"kv_transfer_bytes_per_s {rate} is not positive")
    return Transfer(rate)


class ServingSession:
    """The serving event loop on `engine` (`VllmEngine`), driven from outside: each `restart` starts
    fresh instances over the engine's config (`engine.config_path`, `declarations`); prompts are
    submitted at any time and the caller takes one step at a time, so a prompt submitted while a
    step runs joins at the next step boundary (the engine's steps are atomic). Each opening's
    timeline is the JSONL `LoopResult.timeline`, in the client's times over `path`; prompt ids are
    unique over an opening. The phase sums (`phases`) run over every opening's steps that
    `advance` takes. `decode_prefix_hits`: a hand-over's KV read is the prompt blocks the decode
    instance's prefix cache lacks when it admits the request, not the whole prompt."""

    def __init__(
        self, engine, path: RequestPath = RequestPath(), decode_prefix_hits: bool = False
    ) -> None:
        self.engine = engine
        self.path = path
        self.decode_prefix_hits = decode_prefix_hits
        self.instances: list[Instance] = []
        self.timeline_file = None
        self.loop_result: LoopResult | None = None
        self.gpu_ns: dict[int, int] = {}
        # Σ the steps' device ms priced at each pricing label (`IterationRow.label_to_ms`)
        self.label_to_ms: collections.Counter = collections.Counter()
        # leaf mechanism → (its last step's term, Σ the steps' counts)
        self.host_counts: dict[str, tuple[Term, int]] = {}

    def restart(self, moe_loads=None) -> None:
        """Closes the session, then starts a fresh one at `moe_loads` (`engine.route_loads`)."""
        from ultrasim.engine.config.sim_config import SimConfig

        self.close()
        engine = self.engine
        engine.route_loads(moe_loads)
        loaded = SimConfig.from_path(engine.config_path)
        self.kv_transfer = transfer(loaded)
        read_start = engine.read_start() if self.kv_transfer is not None else None
        output_read = engine.output_read(self.kv_transfer is not None)
        self.instances = [
            Instance(index, engine, declared.role, declared.gpus, read_start, output_read)
            for index, declared in enumerate(declarations(loaded, engine))
        ]
        self.entries = [
            instance for instance in self.instances if instance.role in ("prefill", "both")
        ]
        self.decodes = [instance for instance in self.instances if instance.role == "decode"]
        if self.decode_prefix_hits and not self.decodes:
            raise ValueError("decode_prefix_hits needs a decode instance; the layout has none")
        self.by_id: dict[int, Prompt] = {}
        self.last_sent = (0, 0)  # the latest send submitted, and when it reached the session
        # When the API server is free of the latest-sent requests submitted so far, and when they
        # were sent: a later submit of requests sent earlier (an agent's next turn, submitted
        # after the open sessions' future first turns) never waits behind them.
        self.ingress_free = (0, 0)
        self.sent_count = 0  # the prompts submitted: the next one's index in arrival order
        self.id_to_decode: dict[int, Instance] = {}  # a handed request's decode instance
        self.token_finish_ns: dict[int, list[int]] = {}
        # the step boundary at which the request entered an engine's waiting queue first
        self.queued_ns: dict[int, int] = {}
        self.first_scheduled_ns: dict[int, int] = {}  # the start of the first step with the request
        self.handed: dict[int, dict] = {}
        self.iterations: list[IterationRow] = []
        self.timeline = Path(engine.work.name) / "timeline.jsonl"
        self.timeline_file = self.timeline.open("w", encoding="utf-8")
        if gate_log.RECORDER is not None:
            gate_log.RECORDER.event("restart", instances=len(self.instances))

    def submit(self, prompts: Iterable[Prompt], instance: int | None = None) -> None:
        """Each prompt sent at its `arrival_ns` reaches the session at the path's `shared_reach_ns`
        (the prompts sent at one time share the API server), no earlier than a prompt sent before
        it (the API server hands requests on in the order they were sent) nor the last step's
        start, on `instance` (an index), or None on the instances that take arrivals: request i, in
        arrival order from 0 over the opening, on the i mod N-th of the N `both` or prefill
        instances, numbered in the config's order. In a disaggregation it then decodes on decode
        instance i mod D, as vLLM's P/D proxy routes them."""
        ordered = sorted(prompts, key=lambda prompt: prompt.arrival_ns)
        id_to_reach = {}
        for _, group in itertools.groupby(ordered, key=lambda prompt: prompt.arrival_ns):
            sent = list(group)
            sent_ns, free_ns = self.ingress_free
            later = sent[0].arrival_ns >= sent_ns
            reach, freed_ns = self.path.shared_reach_ns(sent, free_ns if later else 0)
            if later:
                self.ingress_free = (sent[0].arrival_ns, freed_ns)
            id_to_reach |= {prompt.id: ns for prompt, ns in zip(sent, reach)}
        for prompt in ordered:
            index, self.sent_count = self.sent_count, self.sent_count + 1
            entry = self.entries[index % len(self.entries)]
            if instance is not None:
                entry = self.instances[instance]
            if self.decodes:
                self.id_to_decode[prompt.id] = self.decodes[index % len(self.decodes)]
            self.by_id[prompt.id] = prompt
            self.token_finish_ns[prompt.id] = []
            # The prefill copy samples its first token and never verifies a draft.
            prefill_copy = replace(
                prompt,
                output_tokens=1,
                accepted_tokens=None if prompt.accepted_tokens is None else 0,
            )
            reach_ns = id_to_reach[prompt.id]
            if prompt.arrival_ns >= self.last_sent[0]:
                reach_ns = max(reach_ns, self.last_sent[1])
                self.last_sent = (prompt.arrival_ns, reach_ns)
            entry.push(reach_ns, prefill_copy if self.decodes else prompt)
            if gate_log.RECORDER is not None:
                gate_log.RECORDER.event(
                    "push",
                    prompt=prompt.id,
                    arrival_ns=prompt.arrival_ns,
                    reach_ns=reach_ns,
                    instance=entry.index,
                )

    def _read_ns(self, src_gpus: tuple[int, ...], dst_gpus: tuple[int, ...], tokens: int) -> int:
        """The KV read of `tokens` from `src_gpus` to `dst_gpus`."""
        return self.kv_transfer.time_ns(self.engine.kv_bytes(tokens), src_gpus, dst_gpus)

    def next_start_ns(self) -> int | None:
        """When the next step starts; None with no session open, or nothing open or to come."""
        starts = [
            start_ns
            for instance in self.instances
            if (start_ns := instance.next_start_ns()) is not None
        ]
        return min(starts, default=None)

    def step(self) -> SessionStep:
        """The instance whose next step starts first steps, ties by instance: an arrival goes to the
        instance `submit` routed it to; a request a prefill instance has sampled once lands on its
        decode instance at that step's end plus its KV read, which starts when the host part of the
        decode instance's read-start step ends, and enters its scheduler with every prompt token
        but the last computed at the first boundary after the read; a request is done when the
        instance holding it has sampled its output tokens."""
        ready = [
            (start_ns, instance.index)
            for instance in self.instances
            if (start_ns := instance.next_start_ns()) is not None
        ]
        instance = self.instances[min(ready)[1]]
        recorder = gate_log.RECORDER
        if recorder is not None:
            recorder.step_began()
        end = instance.step(len(self.iterations))
        if recorder is not None:
            recorder.instance_stepped()
        self._note_scheduled(end)
        finish_ns = end.row.finish_ns
        seen_ns = finish_ns + self.path.egress_ns
        for prompt_id in end.finished:
            if instance.role == "prefill":
                prompt = self.by_id[prompt_id]
                decode = self.id_to_decode.pop(prompt_id)
                read = functools.partial(self._read_ns, instance.gpus, decode.gpus)
                if not self.decode_prefix_hits:
                    read = read(prompt.prompt_tokens)
                decode.push(finish_ns, prompt, kv_tokens=prompt.prompt_tokens - 1, read_ns=read)
                self.handed[prompt_id] = {"prefill_finish_ns": finish_ns}
        completed = []
        for prompt_id in end.sampled:
            if instance.role == "prefill":
                continue
            finishes = self.token_finish_ns[prompt_id]
            finishes.append(seen_ns)
            prompt = self.by_id[prompt_id]
            if len(finishes) == prompt.output_tokens:
                completed.append(prompt_id)
                self.timeline_file.write(
                    json.dumps(
                        {
                            "id": prompt.id,
                            "prompt_tokens": prompt.prompt_tokens,
                            "output_tokens": prompt.output_tokens,
                            "arrival_ns": prompt.arrival_ns,
                            "queued_ns": self.queued_ns[prompt_id],
                            "first_scheduled_ns": self.first_scheduled_ns[prompt_id],
                            "first_token_ns": finishes[0],
                            "token_finish_ns": finishes,
                            "finish_ns": seen_ns,
                            **self.handed.get(prompt_id, {}),
                            **(
                                {"landing_ns": instance.landed_ns[prompt_id]}
                                if prompt_id in self.handed
                                else {}
                            ),
                        }
                    )
                    + "\n"
                )
                self.timeline_file.flush()
        self.iterations.append(end.row)
        if recorder is not None:
            recorder.step(instance, end.row, tuple(completed))
        return SessionStep(end.row, tuple(completed), seen_ns)

    def _note_scheduled(self, end: StepEnd) -> None:
        """The step's start is the queued time of each prompt it admitted, and the first-scheduled
        time of each prompt in its batch, not seen yet: vLLM's engine core queues a request that
        reaches it during a step at that step's end, its next boundary."""
        for prompt_id in end.admitted:
            self.queued_ns.setdefault(prompt_id, end.row.start_ns)
        for prompt_id in end.scheduled:
            self.first_scheduled_ns.setdefault(prompt_id, end.row.start_ns)

    def advance(self, now_ns: int) -> list[SessionStep]:
        """Every step started by `now_ns`, in step order, each added to the phase sums."""
        steps = []
        while (start_ns := self.next_start_ns()) is not None and start_ns <= now_ns:
            step = self.step()
            self.add_step(step.row)
            steps.append(step)
        return steps

    def pause(self) -> list[tuple[Prompt, int]]:
        """Every request not done leaves the engine where it stands, with the prefix cache, as
        vLLM's abort at a weight sync: each one's prompt and the tokens it sampled."""
        aborted = []
        for prompt_id, prompt in self.by_id.items():
            sampled = len(self.token_finish_ns[prompt_id])
            if sampled < prompt.output_tokens:
                aborted.append((prompt, sampled))
        for instance in self.instances:
            instance.scheduler.abort(list(instance.open))
            instance.open.clear()
            instance.sampled.clear()
            instance.inputs.clear()
        for prompt, _ in aborted:
            del self.by_id[prompt.id], self.token_finish_ns[prompt.id]
            self.queued_ns.pop(prompt.id, None)
            self.first_scheduled_ns.pop(prompt.id, None)
            self.handed.pop(prompt.id, None)
            self.id_to_decode.pop(prompt.id, None)
        return aborted

    def resume(self, now_ns: int) -> None:
        """No step starts before `now_ns`."""
        if gate_log.RECORDER is not None:
            gate_log.RECORDER.event("resume", now_ns=now_ns)
        for instance in self.instances:
            instance.clock_ns = max(instance.clock_ns, now_ns)

    def in_flight_count(self) -> int:
        return sum(len(instance.open) for instance in self.instances)

    def close(self) -> LoopResult | None:
        """The last opening's `LoopResult`, the same on every call until the next `restart`; None
        before the first."""
        if self.timeline_file is not None:
            self.timeline_file.close()
            self.timeline_file = None
            self.loop_result = LoopResult(
                makespan_ns=max(instance.clock_ns for instance in self.instances),
                iterations=tuple(self.iterations),
                timeline=self.timeline,
            )
            self.instances = []
        return self.loop_result

    def add_step(self, row) -> None:
        """The step's GPU time, its priced device ms at each label and its host terms summed: each
        mechanism's last term and its summed count kept (`host_counts`), its Term built once when
        read (`phases`)."""
        self.gpu_ns[row.instance] = self.gpu_ns.get(row.instance, 0) + row.gpu_ns
        self.label_to_ms.update(row.label_to_ms)
        counts = self.host_counts
        for term in row.host_terms:
            held = counts.get(term.mechanism)
            counts[term.mechanism] = (term, term.count if held is None else held[1] + term.count)

    def phases(self, name: str, gpu_set: str) -> tuple[Phase, Phase]:
        """`name` on `gpu_set`, Σ an engine's gpu_ns as one ultrasim term an engine; `engine_host`,
        Σ cpu_ns as one term a leaf mechanism, its count Σ the steps' counts and its unit the
        row's."""
        engine = tuple(
            Term("ultrasim", f"{name}_engine_{instance}", 1, gpu_ns / 1e9)
            for instance, gpu_ns in sorted(self.gpu_ns.items())
            if gpu_ns
        )
        return Phase(name, gpu_set, engine), Phase(
            "engine_host",
            "engine_host",
            tuple(
                dataclasses.replace(term, count=count) for term, count in self.host_counts.values()
            ),
        )

    def result(self, name: str, gpu_set: str) -> TaskResult:
        """The last opening's work, the session closed: its phases (`phases`), one `SimCall` an
        (instance, step shape) that ran, in first-run order, used by the steps that ran at it (a
        read-start step of no forward launches none), and the device ms priced at each label over
        the steps the phases sum (`label_to_ms`)."""
        loop_result = self.close()
        uses: dict[tuple, int] = {}
        for row in loop_result.iterations:
            if row.step_shape is None:
                continue
            key = (row.instance, row.step_shape)
            uses[key] = uses.get(key, 0) + 1
        sim_calls = tuple(
            dataclasses.replace(self.engine.costs[key].sim_call, uses=count)
            for key, count in uses.items()
        )
        return TaskResult(
            self.phases(name, gpu_set),
            sim_calls,
            {
                self.engine.gpu_model: DevicePricing(
                    self.engine.step_pricer.op_call_pricer.unmeasured_points,
                    self.engine.host_profile,
                    dict(self.label_to_ms),
                )
            },
        )
