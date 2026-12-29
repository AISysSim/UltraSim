# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A training `Experiment` (no `serving`, no `rl`) as Megatron's one firing on the experiment's
GPUs, its train step (`train_step`): a `MegatronTrainingTask` run of Megatron's own step
(`megatron.step.megatron_record`) on an engine derived from the model's Hugging Face config, the
`training` section's Megatron options (an unset one takes megatron-core's default, refused where it
has none) and the workload. The firing is Megatron's chain (`mini_batch_chain`): its host phases,
the engine's launches and its optimizer's copies and steps."""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

from ultrasim.engine.simulation.report import format_device_section
from ultrasim.frontend.compute_capability import parse_compute_capability
from ultrasim.frontend.compute_modeling.pricing import DevicePricing
from ultrasim.frontend.serving.experiment import model_config
from ultrasim.frontend.task import (
    TaskResult,
    calculate_rank_compute_s,
    report_device,
    write_outputs,
)
from ultrasim.machine_profile import build_gpu_model_to_ranks
from ultrasim.workload import read_workload

from .batch import Batch, equal_rows
from .megatron.engine import (
    MegatronDevice,
    MegatronEngine,
    build_megatron_parallelism,
    copy_term,
    does_step_locally,
    gradient_bucket_bytes,
    host_counts,
    main_element_bytes,
    offloaded_step_term,
    optimizer_shard,
)
from .megatron.model import megatron_overrides

training_mode = "kernel_only"
firings = {"train_step": True}  # firing → whether it trains
# Read by the derivation, with no megatron-core field: Megatron-LM's batch arguments
# (`micro_batch_size` sequences a micro-batch).
own_options = ("global_batch_size", "micro_batch_size")
MAX_OPERATOR_ROWS = 5  # the rows of `breakdown.md`'s operator table, which its text states


def megatron_fields() -> dict:
    """Every field of megatron-core's TransformerConfig, DistributedDataParallelConfig and
    OptimizerConfig, by name."""
    from megatron.core.distributed.distributed_data_parallel_config import (
        DistributedDataParallelConfig,
    )
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    fields = {}
    for config in (TransformerConfig, DistributedDataParallelConfig, OptimizerConfig):
        fields.update({field.name: field for field in dataclasses.fields(config)})
    return fields


def option(options: dict, name: str, fields: dict):
    """The declared value, else megatron-core's default; refused where it has none. A null is
    unset."""
    if options.get(name) is not None:
        return options[name]
    field = (
        None if name in own_options else fields.get(name)
    )  # a megatron-core default is not the trainer's choice
    if field is None or field.default is dataclasses.MISSING:
        raise ValueError(
            f"training.options.{name} is unset and megatron-core has no default for it"
        )
    return field.default


class TrainingFiring(NamedTuple):
    """One firing of a training task: its work and its MoE loads ([MoE layer][expert] tokens;
    None: uniform routing)."""

    batch: Batch
    loads: object


class MegatronTrainingTask:
    """Megatron's training step: a firing's micro-batch groups costed on `engine`
    (`MegatronEngine.cost`), in the mini-batch chain (`mini_batch_chain`)."""

    def __init__(self, engine: MegatronEngine):
        self.engine = engine

    def run(self, firing: TrainingFiring) -> TaskResult:
        engine = self.engine
        report = engine.cost(firing.batch, firing.loads)
        phases = mini_batch_chain(report, engine, firing.batch)
        counts = host_counts(engine.train, engine.optimizer_steps, firing.batch.micro_batches)
        return task_result(report, phases, engine.rank_devices, counts["mini_batches"])


def task_result(
    report: dict, phases: tuple, devices: Iterable[MegatronDevice], mini_batch_count: int
) -> TaskResult:
    """A firing's result from its merged report (`MegatronEngine.cost`): each micro-batch launch
    used as many times as its engine launch entry counts; how each of the ranks' `devices` priced
    it, rank 0's first; the device ms priced at each label of a GPU model and of each operator of
    rank 0, the micro-batches' and each mini-batch scope's run `mini_batch_count` times, as the
    chain charges them (`mini_batch_chain`); and the traced rank's FLOPs, the micro-batches'
    alone."""
    charged = zip(report["sim_calls"], report["engine_launches"], strict=True)
    sim_calls = tuple(dataclasses.replace(call, uses=count) for call, (count, _) in charged)
    gpu_model_to_pricing = {}
    for device in dict.fromkeys(devices):
        label_to_ms = Counter(report["micro_batch_gpu_model_to_label_to_ms"][device.gpu_model])
        mini_batch_label_to_ms = report["mini_batch_gpu_model_to_label_to_ms"][device.gpu_model]
        for label, ms in mini_batch_label_to_ms.items():
            label_to_ms[label] += ms * mini_batch_count
        gpu_model_to_pricing[device.gpu_model] = DevicePricing(
            device.pricer.op_call_pricer.unmeasured_points, device.host_profile, dict(label_to_ms)
        )
    operator_to_ms = Counter(report["micro_batch_operator_to_ms"])
    for operator, ms in report["mini_batch_operator_to_ms"].items():
        operator_to_ms[operator] += ms * mini_batch_count
    return TaskResult(
        phases,
        sim_calls,
        gpu_model_to_pricing,
        rank_hardware_flops=report["micro_batch_hardware_flops"],
        rank_model_flops=report["micro_batch_model_flops"],
        operator_to_ms=dict(operator_to_ms),
    )


def list_busiest_servers(config: Path, world_size: int) -> list[list[int]]:
    """The ranks of each server of the config's machine that holds the most of the `world_size`
    training ranks: the ranks that share that server's host and PCIe. Rank r is on the config's r-th
    GPU, so a job of fewer ranks than the config's GPUs counts only the GPUs its ranks hold. Every
    server's ranks copy and step their equal shards at once, so of servers of the same GPU models
    one with the most of them finishes last; servers may hold unequal counts."""
    from ultrasim.engine.config.physical_topology import resolve_physical_topology
    from ultrasim.engine.config.sim_config import SimConfig

    topology = SimConfig.from_path(config).physical_topology
    servers = resolve_physical_topology(topology).gpu_servers[:world_size].tolist()
    server_to_ranks: dict[int, list[int]] = {}
    for rank, server in enumerate(servers):
        server_to_ranks.setdefault(server, []).append(rank)
    most_ranks = max(len(ranks) for ranks in server_to_ranks.values())
    return [ranks for ranks in server_to_ranks.values() if len(ranks) == most_ranks]


def list_host_step_terms(
    device: MegatronDevice, server_ranks: int, offloaded_bytes: int, mini_batches: int
) -> tuple:
    """The (gradient_copy, cpu_adam, parameter_copy) terms of an optimizer whose host steps
    `offloaded_bytes` of fp32 shard a mini-batch, `server_ranks` ranks of the server at once, at
    `device`'s CUDA terms."""
    profile = device.host_profile
    copied_bytes = offloaded_bytes * mini_batches
    shard_elements = offloaded_bytes // main_element_bytes
    local = does_step_locally(server_ranks, shard_elements, profile)
    adam_term = offloaded_step_term("cpu_adam_step", server_ranks, local)
    copy_back_term = offloaded_step_term("h2d_pageable_under_adam", server_ranks, local)
    return (
        profile.cuda(*copy_term("d2h_pinned", server_ranks), copied_bytes, "train_pcie"),
        profile.cuda(*adam_term, shard_elements * mini_batches, "train_host"),
        profile.cuda(*copy_back_term, copied_bytes, "train_pcie"),
    )


def mini_batch_chain(report: dict, engine, batch) -> tuple:
    """Megatron's chain of a training firing (`train_step`) of `engine` on `batch`, each phase
    Σ count × unit (the `HostProfile` of `engine.rank_devices`) over the firing's counts
    (`host_counts`, `optimizer_shard`): prepare (each buffer's bucket issue over its gradient bytes,
    none under `overlap_grad_reduce`, whose bucket launches the trace holds with their host time) →
    forward_backward (the engine's launches, `report`'s, an `ultrasim` term) → gradient_copy (the
    host share's fp32 gradients to pinned memory, at the rate of every training GPU of the node
    copying at once, `copy_term`) → cpu_adam (the host share's elements)
    → gpu_optimizer_step (the traced optimizer step a mini-batch, without the calls the host takes
    over when it steps the whole shard, `engine.read_operations`) → parameter_copy (the fp32
    parameters back from pageable memory), cpu_adam and parameter_copy at the rates of every
    training rank of the node stepping at once, at the local arm when the node's NUMA node holds
    the ranks' state and the remote arm when not (`does_step_locally`, `offloaded_step_term`), the
    node being the server of `engine.config` that holds the most of its ranks
    (`list_busiest_servers`), each of the three at the slowest unit over the GPU models of its
    ranks, since the mini-batch ends when the last rank does, a term with no count and a phase with
    no work left out, and the CUDA terms of an offloaded optimizer
    (`list_offloaded_optimizer_terms`) read only where the host steps a share; gradient_zeroing
    before prepare and gradient_sync after forward_backward, each a mini-batch (megatron-core 0.16.1
    training.py:1612-1619). The three mini-batch parts are the engine's launches of their traced
    scopes (`report["mini_batch"]`); a training firing whose report holds no gradient zeroing,
    gradient sync or optimizer step raises `KeyError`. Host phases are on `train_host`, copies on
    `train_pcie`, the engine's on its `gpu_set`. An optimizer split between the host and the GPU is
    refused. Returns `tuple[Phase, ...]`."""
    from ultrasim.frontend.host_cost import Phase, Term

    fraction = engine.optimizer_offload_fraction
    counts = host_counts(engine.train, engine.optimizer_steps, batch.micro_batches)
    offloaded_bytes, _ = optimizer_shard(report["parameters"], engine.parallelism, fraction)
    mini_batches = counts["mini_batches"]
    host, pcie, gpus = "train_host", "train_pcie", engine.gpu_set
    # the bucket issue is a category row, which every GPU model of the machine shares
    profile = engine.rank_devices[0].host_profile
    if engine.train and 0 < fraction < 1:
        raise NotImplementedError(
            f"optimizer_offload_fraction {fraction}: HybridDeviceOptimizer's split between the "
            f"host and the GPU is not traced (its CPU sub-optimizers' ops would trace as GPU ops)"
        )
    mini_batch_s = {
        name: launch["finish_ns"] / 1e9 for name, launch in report["mini_batch"].items()
    }
    gradient_copy, cpu_adam, parameter_copy = (), (), ()
    if offloaded_bytes * mini_batches:
        servers = list_busiest_servers(engine.config, engine.parallelism["world_size"])
        devices = dict.fromkeys(engine.rank_devices[rank] for ranks in servers for rank in ranks)
        device_terms = [
            list_host_step_terms(device, len(servers[0]), offloaded_bytes, mini_batches)
            for device in devices
        ]
        gradient_copy, cpu_adam, parameter_copy = (
            (max(terms, key=lambda term: term.unit_s),) for terms in zip(*device_terms, strict=True)
        )
    # under `overlap_grad_reduce` the bucket reduces are launches of the closing micro-batch, each
    # issued at its own host time: the trace owns their issue
    gradient_bytes = 0
    if not engine.parallelism.get("overlap_grad_reduce", False):
        gradient_bytes = (
            gradient_bucket_bytes(report["parameters"], engine.parallelism) * mini_batches
        )
    # a training pass traces all three parts: a part missing from the report is a renamed or
    # dropped scope, and a forward pass has none
    gradient_zeroing_s = mini_batch_s["gradient_zeroing"] if mini_batches else 0.0
    gradient_sync_s = mini_batch_s["gradient_sync"] if mini_batches else 0.0
    optimizer_step_s = mini_batch_s["optimizer_step"] if mini_batches else 0.0
    chain = [
        Phase(
            "gradient_zeroing",
            gpus,
            (
                Term(
                    "ultrasim",
                    "engine_launch",
                    mini_batches,
                    gradient_zeroing_s,
                ),
            ),
        ),
        Phase(
            "prepare", host, (profile.category("launch", "megatron", "byte", gradient_bytes, host),)
        ),
        Phase(
            "forward_backward",
            gpus,
            tuple(
                Term("ultrasim", "engine_launch", launches, unit_s)
                for launches, unit_s in report["engine_launches"]
            ),
        ),
        Phase(
            "gradient_sync",
            gpus,
            (
                Term(
                    "ultrasim",
                    "engine_launch",
                    mini_batches,
                    gradient_sync_s,
                ),
            ),
        ),
        Phase("gradient_copy", pcie, gradient_copy),
        Phase("cpu_adam", host, cpu_adam),
        Phase(
            "gpu_optimizer_step",
            gpus,
            (
                Term(
                    "ultrasim",
                    "engine_launch",
                    mini_batches,
                    optimizer_step_s,
                ),
            ),
        ),
        Phase("parameter_copy", pcie, parameter_copy),
    ]
    phases = []
    for phase in chain:
        terms = tuple(term for term in phase.terms if term.count)
        if terms:
            phases.append(Phase(phase.name, phase.resource, terms))
    return tuple(phases)


def list_offloaded_optimizer_terms(server_ranks: int) -> tuple[str, ...]:
    """The CUDA terms (`host_cost.CUDA_TERMS`) the chain of an offloaded optimizer reads with
    `server_ranks` ranks on one server (`mini_batch_chain`), and the NUMA capacity that chooses
    the arm of its step (`does_step_locally`)."""
    copy, _ = copy_term("d2h_pinned", server_ranks)
    step, _ = offloaded_step_term("cpu_adam_step", server_ranks)
    return copy, step, "numa_capacity"


def list_cuda_terms(experiment, profile) -> tuple[str, ...]:
    """The CUDA terms (`host_cost.CUDA_TERMS`) a simulation of the experiment's training section
    reads: those of the recorded step (`operator_cost.RECORDING_CUDA_TERMS`), and, where Megatron's
    optimizer offloads a share, those of its host step (`list_offloaded_optimizer_terms`), at the
    ranks a server of the machine `profile` holds. Raises `ValueError` for more ranks on a server
    than those terms are measured at."""
    from ultrasim.frontend.operator_cost import RECORDING_CUDA_TERMS

    training = experiment.training
    if training.engine != "megatron":
        return RECORDING_CUDA_TERMS
    offload_fraction, _ = optimizer_placement(training.options, megatron_fields())
    if not offload_fraction:
        return RECORDING_CUDA_TERMS
    with tempfile.TemporaryDirectory() as work:
        config = Path(work) / "config.json"
        config.write_text(json.dumps(sim_config(experiment, profile)), encoding="utf-8")
        server_ranks = len(list_busiest_servers(config, len(training.gpus))[0])
    return (*RECORDING_CUDA_TERMS, *list_offloaded_optimizer_terms(server_ranks))


def optimizer_placement(options: dict, fields: dict) -> tuple[float, bool]:
    """The share of the optimizer the options step on the host, and whether the optimizer is
    precision-aware: unset, it is where a share is offloaded, as the calibration's driver runs an
    offloaded optimizer."""
    offload_fraction = 0.0
    if option(options, "optimizer_cpu_offload", fields):
        offload_fraction = option(options, "optimizer_offload_fraction", fields)
    if not 0 <= offload_fraction <= 1:
        raise ValueError(
            f"training.options.optimizer_offload_fraction is {offload_fraction}, outside [0, 1]"
        )
    is_precision_aware = options.get("use_precision_aware_optimizer")
    if is_precision_aware is None:
        is_precision_aware = offload_fraction > 0
    return offload_fraction, is_precision_aware


def training_firing(
    experiment,
    config: Path,
    train: bool,
    compute_capability: tuple[int, int] | None,
    rank_devices: tuple[MegatronDevice, ...] = (),
    launcher=None,
) -> tuple[MegatronEngine, TrainingFiring]:
    """A firing's engine (`train` or not) on Megatron's own step (`megatron.step.megatron_record`),
    traced at `compute_capability`, that of rank 0's GPU model, and costed on `rank_devices` (empty:
    an engine that only traces) with its programs on `launcher`, and its firing at uniform routing:
    one micro-batch's rows and each optimizer step's micro-batches."""
    from .megatron.step import megatron_record

    training = experiment.training
    if training.engine != "megatron":
        raise ValueError(f"training.engine {training.engine!r}: the firing carries megatron")
    fields = megatron_fields()
    options = training.options
    tensor_parallel = option(options, "tensor_model_parallel_size", fields)
    pipeline_parallel = option(options, "pipeline_model_parallel_size", fields)
    expert_parallel = option(options, "expert_model_parallel_size", fields)
    expert_tensor_parallel = option(options, "expert_tensor_parallel_size", fields)
    if expert_tensor_parallel is None:
        expert_tensor_parallel = tensor_parallel  # ModelParallelConfig.__post_init__'s rule
    world_size = len(training.gpus)
    if world_size % (tensor_parallel * pipeline_parallel):
        raise ValueError(
            f"{world_size} GPUs are not a whole number of TP {tensor_parallel} x PP "
            f"{pipeline_parallel}"
        )
    data_parallel = world_size // (tensor_parallel * pipeline_parallel)
    global_batch_size = option(options, "global_batch_size", fields)
    steps = read_workload(experiment.workload.file).steps
    step_sequences = len(steps[0].sequences)
    if step_sequences != global_batch_size:
        raise ValueError(
            f"{experiment.workload.file}: a step holds {step_sequences} sequences, not "
            f"training.options.global_batch_size {global_batch_size}"
        )
    lengths = {
        sequence.prompt_length + sequence.response_length
        for step in steps
        for sequence in step.sequences
    }
    if len(lengths) != 1:
        raise ValueError(
            f"{experiment.workload.file}: sequences of {len(lengths)} lengths; the training firing "
            f"carries one"
        )
    sequence_tokens = lengths.pop()
    if global_batch_size % data_parallel:
        raise ValueError(
            f"training.options.global_batch_size {global_batch_size} does not split over data "
            f"parallel {data_parallel}"
        )
    optimizer_steps = len(steps)
    offload_fraction, is_optimizer_precision_aware = optimizer_placement(options, fields)
    rank_sequences = global_batch_size // data_parallel
    sequences = option(options, "micro_batch_size", fields)
    if rank_sequences % sequences:
        raise ValueError(
            f"training.options.global_batch_size {global_batch_size} is not "
            f"training.options.micro_batch_size {sequences} x data parallel {data_parallel} x a "
            f"whole number of micro-batches"
        )
    micro_batches = rank_sequences // sequences
    hf_config = json.loads(model_config(experiment.model).read_text(encoding="utf-8"))
    parallelism = build_megatron_parallelism(
        tensor_parallel_size=tensor_parallel,
        pipeline_parallel_size=pipeline_parallel,
        expert_parallel_size=expert_parallel,
        expert_tensor_parallel_size=expert_tensor_parallel,
        world_size=world_size,
        overlap_grad_reduce=option(options, "overlap_grad_reduce", fields),
        gradient_bucket_element_count=options.get("bucket_size"),
    )
    model = {"config": hf_config, "overrides": megatron_overrides(options)}
    engine = MegatronEngine(
        model,
        parallelism,
        train,
        training_mode,
        config,
        optimizer_steps,
        offload_fraction,
        "train",
        megatron_record,
        compute_capability=compute_capability,
        rank_devices=rank_devices,
        launcher=launcher,
        is_optimizer_precision_aware=is_optimizer_precision_aware,
    )
    rows = equal_rows(sequences, sequence_tokens)
    batch = Batch(rows, (micro_batches,) * optimizer_steps, sequences)
    return engine, TrainingFiring(batch, None)


def sim_config(experiment, profile) -> dict:
    """The `ultrasim.config.v1` config of the training GPUs (`MachineProfile.sim_config`)."""
    gpus = list(experiment.training.gpus)
    if experiment.hardware.gpus != len(gpus):
        raise ValueError(
            f"hardware.gpus {experiment.hardware.gpus}; training.gpus names {len(gpus)}"
        )
    return profile.sim_config(gpus)


def calculate_utilization(result: TaskResult, rank_peak_flops_per_s: list[float]) -> dict:
    """The FLOPs of `result`'s forward and backward passes on the ranks, which each run the traced
    rank's work, and their fractions of what the ranks' accelerators compute at their peaks,
    `rank_peak_flops_per_s`, in the result's time, host phases included; `peak_flops_per_s` is rank
    0's. A fraction above 1 is a calibration defect, reported as it is."""
    world_size = len(rank_peak_flops_per_s)
    hardware_flops = result.rank_hardware_flops * world_size
    model_flops = result.rank_model_flops * world_size
    capacity_flops = sum(rank_peak_flops_per_s) * result.seconds
    return {
        "model_flops": model_flops,
        "hardware_flops": hardware_flops,
        "peak_flops_per_s": rank_peak_flops_per_s[0],
        "mfu": model_flops / capacity_flops,
        "hfu": hardware_flops / capacity_flops,
    }


def format_operator_section(operator_to_ms: Mapping[str, float]) -> str:
    """The `breakdown.md` section of the traced rank's operators with the most device time, equal
    times in name order; a share is of every operator's time, the unlisted ones' included."""
    total_ms = sum(operator_to_ms.values())
    rows = sorted(operator_to_ms.items(), key=lambda row: (-row[1], row[0]))[:MAX_OPERATOR_ROWS]
    lines = [
        "",
        "## Operators",
        "",
        "The five operators with the most device time on the traced rank.",
        "",
        "| operator | device_s | share |",
        "| --- | --- | --- |",
    ]
    lines += [f"| `{operator}` | {ms / 1e3:.4f} | {ms / total_ms:.3f} |" for operator, ms in rows]
    return "\n".join(lines) + "\n"


def run_training(experiment, profile, out: Path, launcher) -> dict:
    """The firing, its programs on `launcher`; `out` gets `metrics.json` and `breakdown.md`. Needs
    megatron-core, torch and a GPU."""
    from ultrasim.frontend import require
    from ultrasim.frontend.memory import format_memory_section, report_memory
    from ultrasim.frontend.memory.scratch import calculate_peak_with_scratch
    from ultrasim.frontend.operator_cost import build_recording_pricer

    if experiment.training.engine == "torchtitan":
        from .torchtitan.experiment import run_torchtitan_training

        return run_torchtitan_training(experiment, profile, out, launcher)
    require("training")
    rank_gpu_models = profile.list_rank_gpu_models(experiment.rank_gpus)
    gpu_model_to_ranks = build_gpu_model_to_ranks(rank_gpu_models)
    gpu_model_to_accelerator = {
        gpu_model: profile.accelerator(gpu_model) for gpu_model in gpu_model_to_ranks
    }
    gpu_model_to_device = {
        gpu_model: MegatronDevice(
            gpu_model,
            build_recording_pricer(profile, gpu_model),
            profile.host_profile(gpu_model),
            accelerator["eager_kernel_gap_ns"],
        )
        for gpu_model, accelerator in gpu_model_to_accelerator.items()
    }
    work = Path(tempfile.mkdtemp(prefix="ultrasim-train-"))
    try:
        config = work / "config.json"
        config.write_text(json.dumps(sim_config(experiment, profile)), encoding="utf-8")
        results = {}
        for name, train in firings.items():
            engine, firing = training_firing(
                experiment,
                config,
                train,
                parse_compute_capability(gpu_model_to_accelerator[rank_gpu_models[0]]),
                tuple(gpu_model_to_device[gpu_model] for gpu_model in rank_gpu_models),
                launcher,
            )
            batch = firing.batch
            print(
                f"RUN firing {name} sequences {batch.sequences} micro_batches "
                f"{batch.micro_batches} "
                f"optimizer_steps {engine.optimizer_steps}",
                flush=True,
            )
            results[name] = MegatronTrainingTask(engine).run(firing)
            recording = engine.record_memory(batch.rows, max(batch.micro_batches))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    non_torch_bytes, is_non_torch_measured = experiment.memory.trainer_non_torch_bytes, True
    if non_torch_bytes is None:
        non_torch_bytes, is_non_torch_measured = profile.get_trainer_non_torch_bytes()
    train_step = results["train_step"]
    rank_compute_s = calculate_rank_compute_s(train_step, len(rank_gpu_models))
    gpu_model_to_peak_memory, gpu_model_to_memory, devices = {}, {}, {}
    for gpu_model, ranks in gpu_model_to_ranks.items():
        accelerator = gpu_model_to_accelerator[gpu_model]
        gpu_model_to_peak_memory[gpu_model] = calculate_peak_with_scratch(
            recording,
            gpu_model_to_device[gpu_model].pricer.op_call_pricer,
            profile.workspace_bytes,
        )
        gpu_model_to_memory[gpu_model] = report_memory(
            gpu_model_to_peak_memory[gpu_model], non_torch_bytes, accelerator["gpu_memory_bytes"]
        )
        devices[gpu_model] = report_device(
            ranks,
            [rank_compute_s[rank] for rank in ranks],
            accelerator,
            gpu_model_to_memory[gpu_model],
            train_step.gpu_model_to_pricing[gpu_model].label_to_ms,
        )
    metrics = {f"{name}_s": result.seconds for name, result in results.items()}
    metrics |= calculate_utilization(
        train_step, [devices[gpu_model]["peak_flops_per_s"] for gpu_model in rank_gpu_models]
    )
    metrics |= gpu_model_to_memory[rank_gpu_models[0]]
    metrics["devices"] = devices
    return write_outputs(
        out,
        metrics,
        results,
        all(profile.is_calibrated(gpu_model) for gpu_model in gpu_model_to_ranks),
        is_non_torch_measured,
        format_operator_section(train_step.operator_to_ms)
        + format_memory_section(gpu_model_to_peak_memory[rank_gpu_models[0]], non_torch_bytes)
        + format_device_section(devices),
    )
