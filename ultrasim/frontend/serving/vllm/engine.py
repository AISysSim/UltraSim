# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""vLLM 0.18 as a framework engine (`VllmEngine`): built once from an Experiment's serving section,
the hardware, the model and the machine profile; it traces vLLM's model at a step shape and launches
the step once a shape, for every instance at it (`timing`), every op call priced from the GPU's
profiling table (`OpCallPricer`) in the mode vLLM's CUDA-graph policy launches it in. Also the
closed table of the `EngineArgs` options a serving section sets (`vllm_options`), and the step
shapes a launch can reach at its limits (`reachable_shapes`).
No vLLM or torch import at module top: loading an Experiment imports neither."""

from __future__ import annotations

import collections
import dataclasses
import functools
import json
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ultrasim.frontend.compute_modeling.pricing import (
    OpCallPricer,
    ProfilingTable,
    format_op_call_key,
    get_op_directory_name,
)
from ultrasim.frontend.host_cost import OutputRead, ReadStart
from ultrasim.frontend.serving import gate_log
from ultrasim.frontend.serving.loop import Batch, BatchEntry, Parallelism, StepTiming
from ultrasim.frontend.task import launched
from ultrasim.machine_profile import (
    list_default_calibration_runs,
    read_default_calibration_accelerator,
)

from . import step as vllm_step
from .ops import ROUTING_DRAW_OP, FusedMoe, calculate_routing_draw_bytes, get_routing_draw_key

kv_bin_tokens = 64

# The `EngineArgs` fields `serving.options` and an instance's `options` may set (name to type, as
# vLLM 0.18 types the field); a user adds an option by adding its row.
vllm_options: dict[str, type] = {
    "tensor_parallel_size": int,
    "data_parallel_size": int,
    "enable_expert_parallel": bool,
    "max_model_len": int | None,
    "max_num_seqs": int | None,
    "max_num_batched_tokens": int | None,
    "enable_chunked_prefill": bool | None,
    "enable_prefix_caching": bool | None,
    "async_scheduling": bool | None,
    "num_gpu_blocks_override": int | None,
    "gpu_memory_utilization": float,
    "enforce_eager": bool,
    "logprobs_mode": str,
    "compilation_config": dict,
    "speculative_config": dict | None,
}


def hot_loads(moe_loads, ep: int, experts: int) -> tuple[tuple[float, int], ...] | None:
    """Per MoE layer, (F_hot, experts hit): the hottest EP rank's share of the layer's routed tokens
    and the count of its experts routed to, each rank holding a contiguous block of `experts / ep`
    experts (spec Design :146); None in, None out."""
    if moe_loads is None:
        return None
    block = experts // ep
    found = []
    for loads in moe_loads:
        blocks = [loads[rank * block : (rank + 1) * block] for rank in range(ep)]
        hottest = max(blocks, key=sum)
        found.append((sum(hottest) / sum(loads), sum(1 for load in hottest if load)))
    return tuple(found)


# The multinomial draws `expected_hottest_slots` averages.
hottest_draws = 4096


@functools.cache
def expected_hottest_slots(slots: int, blocks: int) -> float:
    """The expected largest of `blocks` counts when `slots` routing slots each land on one of
    `blocks` equal expert blocks uniformly at random, as vLLM's `uniform_random` draws every slot:
    the mean over `hottest_draws` multinomial draws of a fixed seed, so every simulation reads the
    same value."""
    draws = np.random.default_rng(0).multinomial(slots, [1 / blocks] * blocks, size=hottest_draws)
    return float(draws.max(axis=1).mean())


# The op directories of vLLM's fused MoE calls
MOE_DIRECTORIES = ("vllm.moe_forward", "vllm.moe_forward_shared")


def get_layer_features(item) -> dict:
    """A vLLM layer op call's layer features, its key's `layer` part."""
    return dict(dict(item.key[3:])["layer"])


def get_moe_tokens(item) -> int:
    """The tokens a fused MoE call routes: its hidden states' rows, off its key."""
    _, _, shape, _ = dict(item.key[2])["hidden_states"]
    return shape[0]


def uniform_hot(shape: dict, ep: int) -> tuple[float, int]:
    """(F_hot, experts hit) of a fused MoE call under uniform routing: the even share, and the
    distinct experts of its block that the hottest EP rank's expected slots hit
    (`expected_hottest_slots` of the call's tokens × top-k). An engine step's MoE layer ends at an
    all-reduce that waits for the hottest rank, so the expected hits under-price every draw. Every
    rank runs the call over the same tokens (vLLM's EP group is its TP group, the hidden states
    whole on each rank), so the hot rank is read at the call's own tokens."""
    hottest = expected_hottest_slots(shape["tokens"] * shape["topk"], ep)
    local = shape["local_experts"]
    return 1 / ep, max(1, round(local * (1 - (1 - 1 / local) ** hottest)))


def is_drafted(operator) -> bool:
    """Whether the speculative drafter ran the operator: its attention reads the shape's binned KV,
    in the base."""
    return operator.module.split(".", 1)[-1].startswith("drafter.")


def is_priced_at_batch(item) -> bool:
    """Whether a step prices the traced call `item` at its batch's own work, not at its shape's: a
    target-layer attention call (`VllmEngine.attention_calls`)."""
    return vllm_step.is_attention_op_call(item) and not is_drafted(item)


# Each distinct (op directory, key less its step's work, mode, split bound) of an attention call →
# its index: a step prices its calls by the index, an int, so a lookup a call a step hashes no
# tuple. Calls are built on the task threads too, so a new index is taken under the lock.
_ATTENTION_KEYS: dict[tuple, int] = {}
_ATTENTION_KEYS_LOCK = threading.Lock()


@dataclass(frozen=True)
class AttentionCall:
    """A target-layer attention call of a step shape (`vllm_step.OpCall`), the CUDA-graph mode the
    shape runs it in and the split bound it launches at (0: the kernel's heuristic); a batch prices
    it at its own work (`vllm_step.get_attention_call_at`)."""

    op_call: vllm_step.OpCall
    mode: str
    max_splits: int = 0
    # The index of the (op directory, key less its work, mode, split bound) a step prices once over
    # the calls sharing it, built with the call since every step of its shape reads it.
    key: int = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self):
        identity = (
            self.op_call.op_directory,
            format_op_call_key(self.op_call.key[:-1]),
            self.mode,
            self.max_splits,
        )
        with _ATTENTION_KEYS_LOCK:
            index = _ATTENTION_KEYS.setdefault(identity, len(_ATTENTION_KEYS))
        object.__setattr__(self, "key", index)


def _get_attention_call_at(
    call: AttentionCall, decodes: list, prefills: list
) -> tuple[str, int, int, float, float]:
    """(key, tokens, requests, flops, bytes) the pricer reads of the attention call `call` at a
    batch of `decodes` (query tokens, KV length) and `prefills` (new tokens, context)."""
    key, flops, moved = vllm_step.get_attention_call_at(
        call.op_call, decodes, prefills, call.max_splits
    )
    tokens = sum(q for q, _ in decodes) + sum(chunk for chunk, _ in prefills)
    return format_op_call_key(key), tokens, len(decodes) + len(prefills), flops, moved


def price_attention_batch(
    step_pricer: vllm_step.StepOpCallPricer,
    calls: list[AttentionCall],
    decodes: list,
    prefills: list,
    label_to_ms: collections.Counter,
) -> float:
    """Nanoseconds of the attention calls `calls` at a batch of `decodes` (query tokens, KV length)
    and `prefills` (new tokens, context) on `step_pricer`: the calls sharing one key priced once,
    and each call's milliseconds added to `label_to_ms` at its pricing label."""
    priced = {}
    ms = 0.0
    for call in calls:
        if call.key not in priced:
            priced[call.key] = step_pricer.op_call_pricer.price(
                call.op_call.op_directory,
                *_get_attention_call_at(call, decodes, prefills),
                call.mode,
            )
        found_ms, _, label = priced[call.key]
        label_to_ms[label] += found_ms
        ms += found_ms
    return ms * 1e6


def _trace_settings(experiment, vllm_config, capture_sizes: list) -> dict:
    """Every request's sampling, printed with whether the engine's fusion runs and its scheduler
    limits on the RUN engine line."""
    import vllm
    from vllm import SamplingParams

    scheduler = vllm_config.scheduler_config
    fusion_enabled = bool(vllm_config.compilation_config.pass_config.fuse_allreduce_rms)
    params = SamplingParams(**experiment.workload.sampling)
    sampling = {
        name: getattr(params, name) for name in ("temperature", "top_p", "top_k", "logprobs")
    }
    print(
        f"RUN engine vllm {vllm.__version__} fusion_enabled "
        f"{fusion_enabled} "
        f"max_num_seqs {scheduler.max_num_seqs} max_num_batched_tokens "
        f"{scheduler.max_num_batched_tokens} "
        f"max_model_len {vllm_config.model_config.max_model_len} "
        f"capture_sizes_max {max(capture_sizes or [0])} sampling {sampling}",
        flush=True,
    )
    return sampling


def _memory_units(profile):
    """The memory units (NCCL connect, kernel image, expert parallel and CUDA graph bytes) the
    non-torch term is priced at, and whether a calibration measured them: the default
    calibration's when none holds them (`MachineProfile.non_torch_units`)."""
    units_profile, measured = profile.non_torch_units()
    units, images = units_profile.nccl_connect_bytes, units_profile.kernel_image_bytes or {}
    expert, graph_units = units_profile.expert_parallel_bytes, units_profile.cuda_graph_bytes
    return (units, images, expert, graph_units), measured


def _read_table_runs(runs: tuple) -> tuple[tuple, dict | None]:
    """(the runs a step's profiling table reads, the accelerator their points were measured at):
    `runs` at the machine's own peaks (None), else, when `runs` is empty, the default calibration's
    runs at its own GPU's peaks."""
    if runs:
        return runs, None
    return list_default_calibration_runs(), read_default_calibration_accelerator()


def trace_arguments(args, sampling: dict, serving) -> tuple:
    """`TracedModel`'s arguments for the launch's `args` at every request's `sampling` under the
    serving section `serving`: its expert routing and whether the model traces its forward
    symbolically."""
    return (
        args,
        sampling,
        serving.expert_routing,
        serving.enable_symbolic_tracing,
    )


class VllmEngine:
    """One vLLM engine of an Experiment's serving section, its instances' sessions opened by
    `ServingSession`.
    `framework_terms`: the framework constants (name → bytes an engine, engines a GPU holds) an
    engine rank holds beyond vLLM's non-torch rule; none for a standalone vLLM. `peak_memory` is
    the most an engine rank holds while it serves (`PeakMemory`), `non_torch_bytes` what its process
    holds beyond PyTorch's bytes, and `kv_blocks` the KV cache's blocks. `costs` holds each
    (instance, step shape) timed, in first-run order and kept for the engine's life, each entry its
    shape's one `StepTiming` (`shape_timings`); `moe_hot` per MoE layer, F_hot and
    the hot rank's experts hit (`hot_loads`), None for uniform routing (`uniform_hot`). Its host is
    the leaf rows of the machine profile's host profile."""

    name = "vllm"

    def __init__(
        self,
        experiment,
        profile,
        launcher=None,
        framework_terms: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        from ultrasim.frontend.serving.experiment import sim_config

        serving = experiment.serving
        if serving.engine != "vllm":
            raise ValueError(f"serving.engine {serving.engine!r}: the loop carries vllm")
        self.launcher = launcher
        self.model = experiment.model
        self.work = tempfile.TemporaryDirectory(prefix="ultrasim-engine-")
        work = Path(self.work.name)
        args, self.vllm_config = engine_config(experiment, work, profile)
        scheduler = self.vllm_config.scheduler_config
        capture_sizes = list(self.vllm_config.compilation_config.cudagraph_capture_sizes or [])
        tensor_parallel, expert_parallel = parallelism(self.vllm_config)
        sampling = _trace_settings(experiment, self.vllm_config, capture_sizes)

        self.config_path = work / "config.json"
        self.config_path.write_text(
            json.dumps(sim_config(experiment, profile, tensor_parallel)), encoding="utf-8"
        )
        self.gpu_model = profile.get_rank_gpu_model(experiment.rank_gpus)
        runs = profile.list_profiling_runs(self.gpu_model)
        accelerator = profile.accelerator(self.gpu_model)
        traced_arguments = trace_arguments(args, sampling, serving)

        # A model of its own for the memory profile and the coverage traces. Under
        # `enable_symbolic_tracing` it is the engine's model after them (`traced_model`): its
        # symbolic step (the body, the heads a request count) serves every later step. Without, the
        # first trace builds the engine's own (`trace`).
        probe = vllm_step.TracedModel(*traced_arguments)
        try:
            declared = args.num_gpu_blocks_override
            units, units_measured = _memory_units(profile)
            steps = reachable_shapes(
                scheduler.max_num_seqs,
                scheduler.max_num_batched_tokens,
                self.vllm_config.model_config.max_model_len,
                capture_sizes,
                kv_bin_tokens,
            )
            # the launch's step of the most tokens, so of the most collective bytes: `timing` prices
            # it before the first step
            self.largest_step = max(steps, key=lambda shape: shape.tokens)
            sequence = functools.cache(probe.sequence)
            self.calibration_run_directories, default_accelerator = _read_table_runs(runs)
            table = ProfilingTable.from_run_directories(self.calibration_run_directories)
            step_pricer = vllm_step.StepOpCallPricer(
                OpCallPricer(table, accelerator, default_accelerator)
            )
            directories = get_traced_op_directories(sequence, steps)
            self.non_torch_bytes = self._price_non_torch_bytes(
                probe, table, directories, units, framework_terms or {}
            )
            derived = self._record_memory(probe, declared, profile, step_pricer.op_call_pricer)
            self.are_memory_units_measured = units_measured and not self.memory_unmeasured
            print(f"RUN kv_blocks derived {derived} declared {declared}", flush=True)
        finally:
            probe.close()
        # After the probe is closed: vLLM's parallel groups are one a process, so a later model is
        # built, or the probe reentered, only once it has left them.
        self._read_served(args)
        self.engine_args = args
        self.trace_arguments = traced_arguments
        self.step_pricer = step_pricer
        self.parallelism = Parallelism(experiment.hardware.gpus, tensor_parallel, expert_parallel)
        self.graph_kernel_gap_ns, self.eager_kernel_gap_ns = (
            accelerator["graph_kernel_gap_ns"],
            accelerator["eager_kernel_gap_ns"],
        )
        self.batch_tables = work
        self.moe_hot = None
        self.routing_draw = serving.routing_draw
        self.host_profile = profile.host_profile(self.gpu_model)
        step_pricer.host_profile = self.host_profile
        self.costs: dict[tuple[int, vllm_step.StepShape], StepTiming] = {}
        # the vLLM model `trace` traces on: the probe under `enable_symbolic_tracing`, else none
        # until the first trace builds it
        self.traced_model: vllm_step.TracedModel | None = (
            probe if serving.enable_symbolic_tracing else None
        )

    def _read_served(self, args) -> None:
        """What the served launch of `args` fixes for a step: its scheduling, its CUDA graph sizes
        and FA3's split bound."""
        from vllm.usage.usage_lib import UsageContext

        served = args.create_engine_config(UsageContext.OPENAI_API_SERVER)
        self.async_scheduling = served.scheduler_config.async_scheduling
        self.capture_sizes = vllm_step.capture_sizes(served)
        self.graph_max_splits = graph_split_bound(served)

    def _price_non_torch_bytes(self, probe, table, directories, units, framework_terms) -> int:
        """The bytes an engine rank's process holds beyond PyTorch's, from the memory `units`
        (`_memory_units`): what vLLM's rule counts, `framework_terms` and what vLLM's CUDA graph
        memory profile leaves. `directories` are the op directories the launch's steps trace, whose
        kernel images it loads; `table` gives each call's graph kernels."""
        from ultrasim.frontend.memory import formulas

        units_bytes, images, expert, graph_units = units
        self.memory_unmeasured: set[str] = set()
        graphs = probe.profiled_graphs(table)
        non_torch_bytes = formulas.runtime_non_torch_bytes(
            units_bytes,
            images,
            expert,
            graph_units,
            self.vllm_config,
            directories,
            graphs,
            self.memory_unmeasured,
        )
        non_torch_bytes += sum(
            engine_bytes * engines for engine_bytes, engines in framework_terms.values()
        )
        # the end step of vLLM's CUDA graph memory profile, as read
        return non_torch_bytes + (graph_units["profile_end"] if graphs[0] else 0)

    def _record_memory(self, probe, declared: int | None, profile, pricer: OpCallPricer) -> int:
        """Sets `kv_blocks`, `peak_memory` and `does_vllm_launch` from `probe`'s recordings on the
        machine `profile`, and returns the KV blocks vLLM would derive; `declared` is the launch's
        own count. A KV cache of no block leaves the profile run's peak."""
        from ultrasim.frontend.memory.scratch import calculate_peak_with_scratch

        self.gpu_memory_bytes = pricer.accelerator["gpu_memory_bytes"]
        available_bytes = probe.available_kv_bytes(self.gpu_memory_bytes, self.non_torch_bytes)
        self.does_vllm_launch = probe.does_vllm_launch(available_bytes)
        derived = probe.build_kv_cache_config(available_bytes).num_blocks
        self.kv_blocks = declared or max(derived, 0)
        kv_cache_config = None
        if self.kv_blocks:
            kv_cache_config = probe.build_kv_cache_config(available_bytes, self.kv_blocks)
        recording, passes = probe.record_served_memory(kv_cache_config)
        step = probe.profile_step()
        self.peak_memory = calculate_peak_with_scratch(
            recording,
            pricer,
            profile.workspace_bytes,
            functools.partial(probe.build_operation_op_calls, passes=passes),
            (step.tokens, len(step.prefills)),
        )
        return derived

    def report_memory(self, other_process_bytes: int = 0) -> dict:
        """The memory metrics of an engine rank (`memory.report_memory`) and its KV blocks, on a GPU
        that also holds `other_process_bytes`; a launch vLLM refuses is out of memory whatever its
        GPU has left."""
        from ultrasim.frontend.memory import MemoryFit, report_memory

        metrics = report_memory(
            self.peak_memory, self.non_torch_bytes + other_process_bytes, self.gpu_memory_bytes
        )
        if not self.does_vllm_launch:
            metrics["memory_fit"] = MemoryFit.OUT_OF_MEMORY
        return {**metrics, "kv_block_count": self.kv_blocks}

    @functools.cached_property
    def experts(self) -> int:
        """The model's routed experts, 0 for a dense model."""
        from ultrasim.frontend.serving.experiment import model_config
        from ultrasim.frontend.training.megatron.model import megatron_provider

        hf_config = json.loads(model_config(self.model).read_text(encoding="utf-8"))
        return megatron_provider({"config": hf_config}).num_moe_experts or 0

    @functools.cached_property
    def kv_record(self) -> tuple[list, int]:
        """vLLM's KV cache groups and one token's KV bytes a rank (`TracedModel.kv_cache_groups`,
        `.kv_token_bytes`), read from one opening."""
        model = vllm_step.TracedModel(*self.trace_arguments)
        try:
            return model.kv_cache_groups, model.kv_token_bytes()
        finally:
            model.close()

    def route_loads(self, moe_loads) -> None:
        """Each step from the next on routes `moe_loads` (each MoE layer's routed tokens an expert;
        None for uniform routing): a step reads them at its start, and `costs` holds uniform timing
        only."""
        moe_hot = None
        # the expert count is read only for loads: a dense serving model needs no Megatron provider
        if moe_loads is not None:
            moe_hot = hot_loads(moe_loads, self.parallelism.expert_parallel, self.experts)
        self.moe_hot = moe_hot

    def scheduler(self, role: str, index: int):
        """A fresh scheduler for the instance `index`, its batch table
        `batches_<role>_<index>.jsonl` in `batch_tables`."""
        from .scheduler import VllmScheduler

        kv_cache_groups, _ = self.kv_record
        return VllmScheduler(
            self.engine_args,
            self.kv_blocks,
            kv_cache_groups,
            self.batch_tables / f"batches_{role}_{index}.jsonl",
        )

    def step_shape(self, batch: Batch):
        """The batch's step shape: what the traced step depends on."""
        return vllm_step.step_shape(batch, self.capture_sizes, kv_bin_tokens)

    def trace(self, step):
        """vLLM's model traced at `step`, its global state entered for the trace and left after it:
        vLLM's parallel state is global (`TracedModel`), and a training firing may trace Megatron
        while the sessions are open. The model (`traced_model`) is the probe under
        `enable_symbolic_tracing`, else built at the first trace; a model built before a trace is
        reentered for it."""
        model = self.traced_model
        if model is None:
            model = self.traced_model = vllm_step.TracedModel(*self.trace_arguments)
        else:
            model.reenter()
        try:
            return model.sequence(step)
        finally:
            model.close()

    @functools.cached_property
    def shape_timings(self) -> dict[vllm_step.StepShape, StepTiming]:
        """Each step shape's `StepTiming`, which every instance at the shape shares: the trace, the
        tables and the launch read no instance."""
        return {}

    @functools.cached_property
    def shape_hot_to_moe_excess(self) -> dict[tuple, tuple[int, dict[str, float]]]:
        """(`moe_excess_ns`, its priced ms at each label) at each (step shape, `moe_hot`)."""
        return {}

    @functools.cached_property
    def shape_to_routing_draw(self) -> dict[vllm_step.StepShape, tuple[int, dict[str, float]]]:
        """(`routing_draw_ns`, its priced ms at each label) at each step shape."""
        return {}

    def timing(self, instance: int, step) -> StepTiming:
        """The step shape's `StepTiming` on `instance`, kept in `costs`: the shape's one
        `StepTiming` (`shape_timings`). The first call prices the launch's largest step first
        (`largest_step`): a program of it that no launch slot holds then fails at the first
        step, not hours on at the step that first reaches it."""
        largest, self.largest_step = self.largest_step, None
        if largest is not None and largest != step:
            self.timing(instance, largest)
            print(
                f"RUN largest_step tokens {largest.tokens} prefills {len(largest.prefills)} "
                f"decodes {largest.decodes} priced",
                flush=True,
            )
        key = (instance, step)
        if key in self.costs:
            return self.costs[key]
        if step in self.shape_timings:
            self.costs[key] = self.shape_timings[step]
            return self.costs[key]
        started = time.perf_counter()
        rows, timed, graph_kernels, copy_label_to_ms = vllm_step.traced_rows(
            self.trace(step),
            self.step_pricer,
            step,
            step.eager(self.capture_sizes),
            self.parallelism,
            eager_kernel_gap_ns=self.eager_kernel_gap_ns,
        )
        op_graph = vllm_step.build_op_graph(rows, self.parallelism)
        trace_s = time.perf_counter() - started
        report, _, sim_call = launched(op_graph, self.config_path, self.launcher, trace_s)
        launch_ns = report.program_finish_ns
        attention = self.attention_calls(step, timed)
        base_ns = launch_ns - sum(ms * 1e6 for _, ms in attention)
        # the shape's calls a step charges as priced here, its attention calls priced at each batch
        label_to_ms = collections.Counter(copy_label_to_ms)
        for item, ms, label in timed:
            if not is_priced_at_batch(item):
                label_to_ms[label] += ms
        self.shape_timings[step] = self.costs[key] = StepTiming(
            dataclasses.replace(sim_call, workload=None),
            timed,
            launch_ns,
            graph_kernels,
            base_ns,
            tuple(call for call, _ in attention),
            dict(label_to_ms),
        )
        if gate_log.RECORDER is not None:
            gate_log.RECORDER.traced(round((time.perf_counter() - started) * 1e9))
        return self.costs[key]

    def attention_calls(self, step, timed: list) -> list[tuple[AttentionCall, float]]:
        """Each target-layer attention call of the shape's traced step with its milliseconds in the
        shape's rows; an FA3 call at vLLM's graph split bound on a decode-only graph step, else at
        FA3's heuristic."""
        eager = step.eager(self.capture_sizes)
        max_splits = self.graph_max_splits if step.decode_only and not eager else 0
        calls = []
        for item, ms, _ in timed:
            if not is_priced_at_batch(item):
                continue
            mode = vllm_step.get_op_call_mode(item, step.decode_only, eager)
            calls.append(
                (AttentionCall(vllm_step.build_concrete_op_call(item), mode, max_splits), ms)
            )
        return calls

    def predict_attention_cost(
        self, calls: list[AttentionCall], batch: Batch, label_to_ms: collections.Counter
    ) -> float:
        """Nanoseconds of the step's attention calls at the batch's own work (its decodes' KV
        lengths and its prefill chunks), `price_attention_batch` on the step's pricer, their
        milliseconds added to `label_to_ms` at each pricing label, recorded to the gate log."""
        recorder = gate_log.RECORDER
        started_ns = time.perf_counter_ns() if recorder is not None else 0
        decodes = [(entry.tokens, entry.kv_tokens) for entry in batch if entry.phase == "decode"]
        prefills = [(entry.tokens, entry.kv_tokens) for entry in batch if entry.phase == "prefill"]
        cost_ns = price_attention_batch(self.step_pricer, calls, decodes, prefills, label_to_ms)
        if recorder is not None:
            wall_ns = time.perf_counter_ns() - started_ns
            recorder.attention(self, calls, decodes, prefills, cost_ns, wall_ns)
        return cost_ns

    def moe_excess_ns(
        self, batch: Batch, step, timing: StepTiming, label_to_ms: collections.Counter
    ) -> int:
        """Σ over MoE layers of the fused MoE call at tokens·ep·F_hot and the hot rank's experts hit
        less the traced call (its tokens, its routing's expected hits), each priced on the step's
        pricer; F_hot and the hits from `moe_hot`, else each layer's uniform draw (`uniform_hot`);
        each layer's excess below 0 only when the table holds both calls, and 0 when EP is 1.
        Priced once a (step shape, `moe_hot`) (`shape_hot_to_moe_excess`): `timing` is the shape's
        one `StepTiming`. Its priced ms are added to `label_to_ms` at each label on every call, so
        a step adds them once."""
        ep = self.parallelism.expert_parallel
        if ep == 1:
            return 0
        key = (step, self.moe_hot)
        if key not in self.shape_hot_to_moe_excess:
            self.shape_hot_to_moe_excess[key] = self.price_moe_excess(step, timing.timed, ep)
        excess_ns, excess_label_to_ms = self.shape_hot_to_moe_excess[key]
        label_to_ms.update(excess_label_to_ms)
        return excess_ns

    def price_moe_excess(self, step, timed: list, ep: int) -> tuple[int, dict[str, float]]:
        """`moe_excess_ns` of the step shape's priced calls `timed` on the step's pricer, with its
        priced ms at each label: each fused MoE call at its hot rank's tokens and experts hit
        (`FusedMoe.get_call_key_at`) less the traced call (`OpCallPricer.price_excess`)."""
        eager = step.eager(self.capture_sizes)
        layers = [item for item, _, _ in timed if item.op_directory in MOE_DIRECTORIES]
        features = [get_layer_features(item) for item in layers]
        # under balanced routing the measured call is the hottest rank's (rank 0's experts)
        if any(found["routing"] == "balanced" for found in features):
            return 0, {}
        tokens = [get_moe_tokens(item) for item in layers]
        hot_layers = (
            self.moe_hot
            if self.moe_hot is not None
            else tuple(
                uniform_hot({**found, "tokens": count}, ep)
                for found, count in zip(features, tokens, strict=True)
            )
        )
        pricer = self.step_pricer.op_call_pricer
        request_count = step.decodes + len(step.prefills)
        excess_ms = 0.0
        label_to_ms = collections.Counter()
        for item, found, count, (share, experts_hit) in zip(
            layers, features, tokens, hot_layers, strict=True
        ):
            hot_tokens = round(count * ep * share)
            hot_key = format_op_call_key(
                FusedMoe.get_call_key_at(item.key, hot_tokens, experts_hit)
            )
            flops, moved = FusedMoe.calculate_flops_and_bytes(found, hot_tokens, experts_hit)
            mode = vllm_step.get_op_call_mode(item, step.decode_only, eager)
            # the traced call as the step priced it (`StepOpCallPricer.price_device_ms`)
            uniform = (
                format_op_call_key(item.key),
                step.tokens,
                request_count,
                item.flops,
                item.moved_bytes,
            )
            hot = (hot_key, hot_tokens, request_count, flops, moved)
            # A hot key no calibration holds runs the traced call's GPU kernels on more work, at
            # the traced call's measured efficiency (`price_excess`).
            layer_excess_ms, label = pricer.price_excess(item.op_directory, mode, hot, uniform)
            label_to_ms[label] += layer_excess_ms
            excess_ms += layer_excess_ms
        return round(excess_ms * 1e6), dict(label_to_ms)

    def routing_draw_ns(self, step, timing: StepTiming, label_to_ms: collections.Counter) -> int:
        """Σ over MoE layers of vLLM's forced-routing draw (`ops.ROUTING_DRAW_OP`) at the layer's
        `fused_moe` tokens, global experts and top-k, in the layer's mode; 0 when the launch sets
        no strategy (`routing_draw`). The trace runs no draw: its price is its own op's.
        Priced once a step shape (`shape_to_routing_draw`): `timing` is the shape's one
        `StepTiming`. Its priced ms are added to `label_to_ms` at each label on every call, so a
        step adds them once."""
        if self.routing_draw is None:
            return 0
        if step not in self.shape_to_routing_draw:
            self.shape_to_routing_draw[step] = self.price_routing_draw(step, timing.timed)
        draw_ns, draw_label_to_ms = self.shape_to_routing_draw[step]
        label_to_ms.update(draw_label_to_ms)
        return draw_ns

    def price_routing_draw(self, step, timed: list) -> tuple[int, dict[str, float]]:
        """`routing_draw_ns` of the step shape's priced calls `timed` on the step's pricer, with
        its priced ms at each label, each draw at its layer's fused MoE call's tokens and mode
        (`ops.get_routing_draw_key`)."""
        eager = step.eager(self.capture_sizes)
        request_count = step.decodes + len(step.prefills)
        draw_ms = 0.0
        label_to_ms = collections.Counter()
        for item, _, _ in timed:
            if item.op_directory not in MOE_DIRECTORIES:
                continue
            found = get_layer_features(item)
            tokens = get_moe_tokens(item)
            key = get_routing_draw_key(tokens, found["global_experts"], found["topk"])
            ms, _, label = self.step_pricer.op_call_pricer.price(
                get_op_directory_name(ROUTING_DRAW_OP),
                format_op_call_key(key),
                step.tokens,
                request_count,
                0,
                calculate_routing_draw_bytes(tokens, found["topk"]),
                vllm_step.get_op_call_mode(item, step.decode_only, eager),
            )
            label_to_ms[label] += ms
            draw_ms += ms
        return round(draw_ms * 1e6), dict(label_to_ms)

    @functools.cached_property
    def kv_layers(self) -> int:
        """The layers vLLM's KV cache groups hold (`kv_record`)."""
        groups, _ = self.kv_record
        return sum(len(group.layer_names) for group in groups)

    @functools.cached_property
    def block_tokens(self) -> int:
        """The tokens one KV block holds, vLLM's one block size over the model's layers
        (`kv_record`)."""
        groups, _ = self.kv_record
        return groups[0].kv_cache_spec.block_size

    def read_start(self) -> ReadStart:
        """What a decode instance's step pays on its host to start its KV reads, NixlConnector's
        `start_load_kv`: the `hand_off` rows on `engine_host`, `kv_read_start_call step` once a step
        that starts any and `kv_read_start tensor` once a KV-cache layer of each read
        (`kv_layers`), as the connector posts a read's transfer layer by layer."""
        profile = self.host_profile
        return ReadStart(
            profile.category("hand_off", self.name, "kv_read_start_call step", 1, "engine_host"),
            profile.category("hand_off", self.name, "kv_read_start tensor", 1, "engine_host"),
            tensors_per_read=self.kv_layers,
        )

    def output_read(self, has_connector: bool) -> OutputRead | None:
        """What a step pays on the engine core's host to read its workers' responses, the
        `process_outputs` rows `worker_output_read_call step` once a response and
        `worker_output_read request` once a request a response carries, from every rank
        (`answering_ranks`); None at one rank, whose executor runs in the engine core's process."""
        ranks = answering_ranks(self.parallelism.tensor_parallel, has_connector)
        if not ranks:
            return None
        profile = self.host_profile
        return OutputRead(
            profile.category(
                "process_outputs", self.name, "worker_output_read_call step", 1, "engine_host"
            ),
            profile.category(
                "process_outputs", self.name, "worker_output_read request", 1, "engine_host"
            ),
            ranks,
        )

    def kv_bytes(self, tokens: int) -> int:
        """The KV bytes of `tokens` over the instance's tensor-parallel ranks (`kv_record`'s bytes a
        rank)."""
        _, token_bytes = self.kv_record
        return self.parallelism.tensor_parallel * token_bytes * tokens


def engine_config(experiment, work: Path, profile):
    """vLLM's `EngineArgs` from the section's options over the experiment's model config (copied
    into `work`), and the `VllmConfig` vLLM resolves from them at the compute capability of
    the ranks' GPU model on `profile`'s machine, which vLLM reports from here on. Needs vLLM and a
    GPU."""
    from ultrasim.frontend.compute_capability import (
        parse_compute_capability,
        set_compute_capability,
    )

    accelerator = profile.accelerator(profile.get_rank_gpu_model(experiment.rank_gpus))
    set_compute_capability(parse_compute_capability(accelerator), does_trace_vllm=True)
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext

    from ultrasim.frontend.serving.experiment import model_config

    (work / "model").mkdir()
    shutil.copyfile(model_config(experiment.model), work / "model" / "config.json")
    args = EngineArgs(
        model=str(work / "model"),
        skip_tokenizer_init=True,
        distributed_executor_backend="external_launcher",
        **experiment.serving.instance_options(),
    )
    return args, args.create_engine_config(UsageContext.OPENAI_API_SERVER)


def parallelism(vllm_config) -> tuple[int, int]:
    """(tensor parallel, expert parallel) of a resolved vLLM launch."""
    parallel = vllm_config.parallel_config
    tensor_parallel = parallel.tensor_parallel_size
    expert_parallel = (
        tensor_parallel * parallel.data_parallel_size if parallel.enable_expert_parallel else 1
    )
    return tensor_parallel, expert_parallel


def reachable_shapes(
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_model_len: int,
    capture_sizes: list[int],
    kv_bin: int,
) -> list:
    """The step shapes at the launch's limits: `max_num_seqs` decodes at `max_model_len`, and a
    `max_num_batched_tokens` prefill in chunks of at most `max_model_len`."""
    decode = tuple(
        BatchEntry(index, "decode", 1, kv_tokens=max_model_len) for index in range(max_num_seqs)
    )
    chunks = [max_model_len] * (max_num_batched_tokens // max_model_len)
    if max_num_batched_tokens % max_model_len:
        chunks.append(max_num_batched_tokens % max_model_len)
    prefill = tuple(BatchEntry(index, "prefill", chunk) for index, chunk in enumerate(chunks))
    return [
        vllm_step.step_shape(decode, capture_sizes, kv_bin),
        vllm_step.step_shape(prefill, capture_sizes, kv_bin),
    ]


def get_traced_op_directories(sequence, steps: list) -> set[str]:
    """The op directories of every op call `steps` trace to."""
    return {
        item.op_directory
        for step in steps
        for item in sequence(step)
        if isinstance(item, vllm_step.OpCall)
    }


def answering_ranks(tensor_parallel: int, has_connector: bool) -> int:
    """The workers that answer each RPC vLLM's engine core sends
    (`MultiprocExecutor.collective_rpc`): every rank with a KV connector, whose transfer state the
    core aggregates, else the output rank; none at one rank, whose executor runs in the engine
    core's process."""
    if tensor_parallel == 1:
        return 0
    return tensor_parallel if has_connector else 1


def graph_split_bound(vllm_config) -> int:
    """FA3's split bound in a launch's full CUDA graph (vLLM's flash_attn.py:393-403); a call
    outside it runs at 0, FA3's heuristic."""
    return vllm_config.attention_config.flash_attn_max_num_splits_for_cuda_graph
