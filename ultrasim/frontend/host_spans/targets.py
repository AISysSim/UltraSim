# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The one table of hooked functions: a leaf's mechanism is a unit cost, None an outer span
that is never a unit and whose children must close over it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


def one_per_call(*args, **kwargs) -> int:
    """The count of a target that handles one thing a call."""
    return 1


def tensor_bytes(tensors) -> int:
    """Bytes of a tensor or of a nested list of tensors."""
    if isinstance(tensors, (list, tuple)):
        return sum(tensor_bytes(tensor) for tensor in tensors)
    return tensors.numel() * tensors.element_size()


def optimizer_parameters(self, *args, **kwargs) -> int:
    """The parameters of a Megatron optimizer's torch optimizer."""
    return sum(len(group["params"]) for group in self.optimizer.param_groups)


def bucket_bytes(self, *args, **kwargs) -> int:
    """The gradient bytes of a `_ParamAndGradBucketGroup`'s buckets."""
    return sum(tensor_bytes(bucket.grad_data) for bucket in self.buckets)


def main_param_bytes(self, *args, **kwargs) -> int:
    """The fp32 main-parameter shard bytes a `DistributedOptimizer` holds. A precision-aware
    optimizer holds the main parameters itself and leaves None in the shard's place: Megatron then
    copies no gradient to it and no parameter from it, so such a shard counts no byte."""
    return sum(
        tensor_bytes([shard for shard in group if shard is not None])
        for group in self.shard_fp32_from_float16_groups
    )


def normed_gradient_bytes(self, *args, **kwargs) -> int:
    """The bytes of the gradient shards whose norm a `ChainedOptimizer` takes: those of the fp32
    main parameters, or, where a precision-aware optimizer holds these (`main_param_bytes`), the
    model gradient's own shards (Megatron's `decoupled_grad`)."""
    return sum(
        tensor_bytes(model_shard.decoupled_grad if main_shard is None else main_shard)
        for optimizer in self.chained_optimizers
        for model_group, main_group in zip(
            optimizer.shard_float16_groups, optimizer.shard_fp32_from_float16_groups, strict=True
        )
        for model_shard, main_shard in zip(model_group, main_group, strict=True)
    )


def param_group_bytes(self, *args, **kwargs) -> int:
    """The bytes of a torch optimizer's parameters."""
    return sum(tensor_bytes(group["params"]) for group in self.param_groups)


def clipped_bytes(parameters, *args, **kwargs) -> int:
    return tensor_bytes(parameters)


def param_group_elements(self, *args, **kwargs) -> int:
    """The elements of a torch optimizer's parameters."""
    return sum(param.numel() for group in self.param_groups for param in group["params"])


def visited_requests(self, *args, **kwargs) -> int:
    """The requests a schedule visits: the running and waiting ones, at most `max_num_seqs`; the
    waiting loop stops once the running requests reach it, so a full batch visits no waiting
    one."""
    return min(len(self.running) + len(self.waiting), self.max_num_running_reqs)


def batch_requests(self, *args, **kwargs) -> int:
    return self.input_batch.num_reqs


def scheduled_requests(self, scheduler_output, *args, **kwargs) -> int:
    return len(scheduler_output.num_scheduled_tokens)


def scheduled_tokens(self, scheduler_output, *args, **kwargs) -> int:
    return scheduler_output.total_num_scheduled_tokens


def kv_read_tensors(self, metadata, *args, **kwargs) -> int:
    """The KV tensors a NixlConnector worker's `start_load_kv` reads: its reads × the layers of its
    KV cache groups."""
    layers = sum(len(group.layer_names) for group in self.kv_cache_config.kv_cache_groups)
    return len(metadata.reqs_to_recv) * layers


def response_requests(data, *args, buffers=(), **kwargs) -> int:
    """The requests of one worker response vLLM's engine core reads (`MessageQueue.dequeue`'s
    `pickle.loads`): its `ModelRunnerOutput`'s, 0 for a response of none; decoded once more, outside
    the span, by `_pickle`, since `pickle.loads` is the span's wrapper while it reads."""
    import _pickle

    _, result = _pickle.loads(data, buffers=buffers)
    return len(getattr(result, "req_ids", None) or ())


@dataclass(frozen=True)
class Loop:
    """A per-item loop inside a target's call: the statements of `function` ("module:qualname", the
    target's own or one it calls) from the first whose source line is `first` to the first whose
    source line is `after`, each line stripped, its first occurrence in the function."""

    function: str
    first: str
    after: str


@dataclass(frozen=True)
class Target:
    """`function` is "module:qualname"; `count_reader` reads the call's count from its arguments;
    `wait`: an outer span that awaits other processes, covered by their spans inside it;
    `moves_tensors`: while it is open in a thread, that thread's `Tensor.to` and `Tensor.copy_`
    across devices, pinned `torch.empty` and storage `resize_` are leaves, or, on a leaf, its count
    is the bytes they move and they write no span (one leaf over the loop); `per_item`: a generator,
    sync or async, one span over the loop that consumes it (a leaf, or with `wait` a wait), from its
    first pull to its end, its count the sum of `count_reader` over the items; `calls`: functions
    spanned only when called directly in this target's body, patched only while it is open; `roles`:
    a function spanned only in a process of one of these roles (a function every process calls), an
    async one's coroutine returned untouched elsewhere; `loop`: a leaf whose call holds a per-item
    loop, two leaves, the loop `<mechanism>` with the call's count and the rest of the call
    `<mechanism>_call`, its count 1 (0 a call with no item); `fixed_and_per_unit`: a leaf with no
    loop whose call is a fixed part and a part a count unit, fitted as a line through its calls, two
    rows `<mechanism>_call` and `<mechanism>`; `category`: the host category a leaf's rows price in
    (`host_cost.CATEGORIES`), (category, the unit its call row is counted in, its count reader's
    unit), each a unit of the category; None: its rows are no category's."""

    function: str
    engine: str
    mechanism: str | None
    count_reader: Callable[..., int] = one_per_call
    wait: bool = False
    moves_tensors: bool = False
    per_item: bool = False
    calls: tuple[Target, ...] = ()
    roles: tuple[str, ...] = ()
    loop: Loop | None = None
    fixed_and_per_unit: bool = False
    category: tuple[str, str, str] | None = None

    @property
    def kind(self) -> str:
        if self.wait:
            return "wait"
        return "outer" if self.mechanism is None else "leaf"


def extra_targets(paths: str | None) -> tuple[Target, ...]:
    """The `targets` of each target file in `paths` (`os.pathsep`-separated, `HOST_SPANS_TARGETS`),
    each loaded by its path and registered under its stem before the next, so a later file imports
    an earlier one by its stem; a file with no `targets` adds none, and a file imports this module's
    names from `_host_spans_targets`. None adds no target."""
    import importlib.util
    import os
    import sys
    from pathlib import Path

    sys.modules.setdefault("_host_spans_targets", sys.modules[__name__])
    found = []
    for path in paths.split(os.pathsep) if paths else ():
        name = Path(path).stem
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        found.extend(getattr(module, "targets", ()))
    return tuple(found)


targets = (
    Target(
        "megatron.core.pipeline_parallel.schedules:forward_backward_no_pipelining", "megatron", None
    ),
    Target("megatron.core.pipeline_parallel.schedules:forward_step", "megatron", "forward_step"),
    Target("megatron.core.pipeline_parallel.schedules:backward_step", "megatron", "backward_step"),
    Target("megatron.core.distributed:finalize_model_grads", "megatron", "finalize_model_grads"),
    Target(
        "megatron.core.distributed.param_and_grad_buffer:_ParamAndGradBucketGroup.start_grad_sync",
        "megatron",
        "gradient_bucket_issue",
        bucket_bytes,
    ),
    Target("megatron.core.optimizer.distrib_optimizer:DistributedOptimizer.step", "megatron", None),
    Target(
        "megatron.core.optimizer.optimizer:ChainedOptimizer.step",
        "megatron",
        None,
        calls=(
            Target(
                "megatron.core.optimizer.optimizer:MegatronOptimizer.get_parameters",
                "megatron",
                "parameter_list",
                optimizer_parameters,
            ),
        ),
    ),
    Target("megatron.core.optimizer.optimizer:ChainedOptimizer.prepare_grads", "megatron", None),
    Target(
        "megatron.core.optimizer.optimizer:ChainedOptimizer.step_with_ready_grads", "megatron", None
    ),
    Target(
        "megatron.core.optimizer.optimizer:ChainedOptimizer.get_grad_norm",
        "megatron",
        "grad_norm",
        normed_gradient_bytes,
    ),
    Target(
        "megatron.core.optimizer.clip_grads:clip_grad_by_total_norm_fp32",
        "megatron",
        "grad_clip",
        clipped_bytes,
    ),
    Target(
        "megatron.core.optimizer.distrib_optimizer:DistributedOptimizer.step_with_ready_grads",
        "megatron",
        None,
    ),
    Target(
        "megatron.core.optimizer.optimizer:MixedPrecisionOptimizer.step_with_ready_grads",
        "megatron",
        None,
    ),
    Target(
        "transformer_engine.pytorch.optimizers.fused_adam:FusedAdam.step",
        "megatron",
        "adam_step",
        param_group_bytes,
    ),
    # its CPU optimizer's step post-hook (hybrid_optimizer.py:117-127, run by torch outside the
    # AdamW.step span) copies every CPU parameter back to the GPU in a loop over `_param_generator`:
    # one leaf over it, count = the bytes
    Target(
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:HybridDeviceOptimizer.step",
        "megatron",
        None,
        calls=(
            Target("torch.cuda.streams:Event.synchronize", "megatron", None, wait=True),
            Target(
                "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:_param_generator",
                "megatron",
                "parameter_copy_to_device",
                tensor_bytes,
                per_item=True,
            ),
        ),
    ),
    # a CPU sub-optimizer's step: a fixed part and a part an element of its shard
    Target(
        "torch.optim.adamw:AdamW.step",
        "megatron",
        "cpu_adam_step",
        param_group_elements,
        fixed_and_per_unit=True,
        category=("optimizer_host", "cpu_adam_step_call call", "cpu_adam_step element"),
    ),
    Target(
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:HybridDeviceOptimizer._set_sub_optimizer_grads",
        "megatron",
        "gradient_copy_to_host",
    ),
    Target(
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:"
        "HybridDeviceOptimizer._sync_hdo_param_groups_to_sub_optimizers",
        "megatron",
        "param_group_sync",
    ),
    Target(
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer:"
        "HybridDeviceOptimizer._sync_sub_optimizers_state_to_hdo",
        "megatron",
        "optimizer_state_sync",
    ),
    Target(
        "megatron.core.optimizer.distrib_optimizer:DistributedOptimizer.prepare_grads",
        "megatron",
        "prepare_grads",
        main_param_bytes,
    ),
    Target(
        "megatron.core.optimizer.distrib_optimizer:DistributedOptimizer._copy_main_params_to_model_params",
        "megatron",
        "copy_main_params_to_model_params",
        main_param_bytes,
    ),
    Target("vllm.v1.engine.core:EngineCore.step", "vllm", None, wait=True),
    Target("vllm.v1.engine.core:EngineCore.step_with_batch_queue", "vllm", None, wait=True),
    # each step's leaves: the per-request loops and the rest of the call; the running and waiting
    # queues' loops to the scheduler output's bookkeeping (scheduler.py:372-927)
    Target(
        "vllm.v1.core.sched.scheduler:Scheduler.schedule",
        "vllm",
        "scheduling",
        visited_requests,
        category=("schedule", "step", "request"),
        loop=Loop(
            "vllm.v1.core.sched.scheduler:Scheduler.schedule",
            "req_index = 0",
            "return scheduler_output",
        ),
    ),
    Target(
        "vllm.v1.core.sched.scheduler:Scheduler.update_from_output",
        "vllm",
        "output_processing",
        scheduled_requests,
        category=("process_outputs", "step", "request"),
        loop=Loop(
            "vllm.v1.core.sched.scheduler:Scheduler.update_from_output",
            "stopped_preempted_reqs: set[Request] = set()",
            "if stopped_running_reqs:",
        ),
    ),
    # no loop: numpy and torch over the batch's tokens (gpu_model_runner.py:1667-1874), its call one
    # piece
    Target(
        "vllm.v1.worker.gpu_model_runner:GPUModelRunner._prepare_inputs",
        "vllm",
        "batch_input_preparation",
        scheduled_tokens,
        category=("prepare_inputs", "step", "token"),
        fixed_and_per_unit=True,
    ),
    # the finished, new and cached requests' loops, before the batch's condense and metadata refresh
    # (:1029-1305)
    Target(
        "vllm.v1.worker.gpu_model_runner:GPUModelRunner._update_states",
        "vllm",
        "state_update",
        scheduled_requests,
        category=("prepare_inputs", "step", "request"),
        loop=Loop(
            "vllm.v1.worker.gpu_model_runner:GPUModelRunner._update_states",
            "for req_id in scheduler_output.finished_req_ids:",
            "self.input_batch.condense()",
        ),
    ),
    # a decode worker's start of its KV reads, before the forward: one NIXL read posted for each
    # request, its descriptors layer by layer; a call of no read is the idle path
    Target(
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector:"
        "NixlConnectorWorker.start_load_kv",
        "vllm",
        "kv_read_start",
        kv_read_tensors,
        category=("hand_off", "kv_read_start_call step", "kv_read_start tensor"),
        fixed_and_per_unit=True,
    ),
    # the engine core's read of each worker's response to an RPC, the wait for it apart: every rank
    # answers when a KV connector's transfer state is aggregated, else the output rank
    # (multiproc_executor.py:350-385)
    Target(
        "vllm.distributed.device_communicators.shm_broadcast:MessageQueue.dequeue",
        "vllm",
        None,
        wait=True,
        roles=("EngineCore", "EngineCore_DP"),
        calls=(
            Target(
                "pickle:loads",
                "vllm",
                "worker_output_read",
                response_requests,
                category=(
                    "process_outputs",
                    "worker_output_read_call step",
                    "worker_output_read request",
                ),
                fixed_and_per_unit=True,
            ),
        ),
    ),
    # the sampled tokens' bookkeeping a request (_bookkeeping_sync, :3156-3222), apart from the
    # sampler's launch
    Target(
        "vllm.v1.worker.gpu_model_runner:GPUModelRunner.sample_tokens",
        "vllm",
        "sampled_token_handling",
        batch_requests,
        category=("sample", "step", "request"),
        loop=Loop(
            "vllm.v1.worker.gpu_model_runner:GPUModelRunner._bookkeeping_sync",
            "req_ids_output_copy = self.input_batch.req_ids.copy()",
            "prompt_logprobs_dict = self._get_prompt_logprobs_dict(",
        ),
    ),
)
