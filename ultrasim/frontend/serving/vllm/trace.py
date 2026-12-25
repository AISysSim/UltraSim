# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A vLLM model class under `tracing.record`.

    with tracing.record(world_size=4, device="cuda") as workload, \\
            set_current_vllm_config(config), \\
            ultrasim.frontend.vllm_adapter(tensor_parallel=4, expert_parallel=4):
        model = Qwen3MoeForCausalLM(vllm_config=config, prefix="")
        with set_forward_context(None, config, num_tokens=16):
            model.compute_logits(model(input_ids=tokens, positions=positions))

vLLM's own model code runs (its layers, linear layers, embedding, logits processor and
tensor-parallel collectives) at the config's custom ops: an enabled CustomOp calls its kernel, a
disabled one its `forward_native`. The adapter gives the forward what it needs under the trace:

- vLLM's process groups on the trace's fake process group, built without a device communicator or a
  shared memory broadcaster, one node, their all-reduce and all-gather as c10d collectives on that
  group.
- No attention metadata of the runner's: an attention op's work is its step's `AttentionShape`,
  which the step reads at use. The attention, KV-cache-update and fused-MoE custom ops are recorded
  as one call each, on the fakes vLLM ships.
- No log line of the expert map under expert parallel, which reads its values.
"""

from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import unset_fake_temporarily
from vllm.config import get_current_vllm_config
from vllm.distributed import parallel_state

# The two attention modules register their custom ops on import, before the trace begins.
from vllm.model_executor.layers.attention import (  # noqa: F401  # pylint: disable=unused-import
    attention,
    mla_attention,
)
from vllm.model_executor.layers.fused_moe import layer as fused_moe_layer

from ultrasim.frontend import tracing
from ultrasim.frontend.serving.vllm import fused_operators


@dataclass(frozen=True)
class AttentionShape:
    """What a step's attention reads: `decodes` requests over `kv_tokens` each,
    `decode_query_tokens` query tokens each (1 + speculation's drafts), then each prefill chunk as
    (new tokens, tokens already in its context). It is the step's description, not the attention
    op's tensors: the step hands it to `classify` for an attention call's KV features
    (`s1c`, `kv_sum`, `requests`); a later drafter pass has its own, one query a request.
    """

    decodes: int
    kv_tokens: int
    prefills: tuple[tuple[int, int], ...] = ()
    decode_query_tokens: int = 1


def _patch(stack: contextlib.ExitStack, owner, name: str, value) -> None:
    stack.callback(setattr, owner, name, getattr(owner, name))
    setattr(owner, name, value)


def _process_groups(stack: contextlib.ExitStack) -> None:
    new_group = dist.new_group
    _patch(
        stack,
        dist,
        "new_group",
        lambda ranks=None, *args, backend=None, **kwargs: new_group(ranks, **kwargs),
    )
    # vLLM counts nodes by exchanging hostnames over the CPU group.
    _patch(stack, parallel_state, "_node_count", lambda group: 1)
    init = parallel_state.GroupCoordinator.__init__

    def coordinator(self, *args, **kwargs):
        bound = inspect.signature(init).bind(self, *args, **kwargs)
        bound.arguments["use_device_communicator"] = False
        bound.arguments.pop("use_message_queue_broadcaster", None)
        init(*bound.args, **bound.kwargs)

    def all_reduce(self, tensor):
        if self.world_size > 1:
            dist.all_reduce(tensor, group=self.device_group)
        return tensor

    def all_gather(self, tensor, dim=-1):
        if self.world_size == 1:
            return tensor
        dim = dim % tensor.dim()
        out = torch.empty(
            (self.world_size, *tensor.shape), dtype=tensor.dtype, device=tensor.device
        )
        dist.all_gather_into_tensor(out, tensor, group=self.device_group)
        shape = list(tensor.shape)
        shape[dim] *= self.world_size
        return out.movedim(0, dim).reshape(shape)

    _patch(stack, parallel_state.GroupCoordinator, "__init__", coordinator)
    _patch(stack, parallel_state.GroupCoordinator, "all_reduce", all_reduce)
    _patch(stack, parallel_state.GroupCoordinator, "all_gather", all_gather)


@contextlib.contextmanager
def vllm_adapter(tensor_parallel: int = 1, expert_parallel: int = 1) -> Iterator[None]:
    """vLLM's parallel state at these sizes on the trace's process group, and what its model's
    forward needs under the trace; entered inside `tracing.record` and `set_current_vllm_config`,
    whose config says the same sizes. vLLM's expert parallel at data parallel 1 spans the
    tensor-parallel group."""
    if not dist.is_initialized():
        raise RuntimeError(
            "vllm_adapter is entered inside tracing.record, which sets up the process group"
        )
    parallel = get_current_vllm_config().parallel_config
    if parallel.tensor_parallel_size != tensor_parallel:
        raise ValueError(
            f"the current vLLM config is at tensor parallel {parallel.tensor_parallel_size}, not "
            f"{tensor_parallel}: enter set_current_vllm_config(config) first"
        )
    configured_expert_parallel = (
        tensor_parallel * parallel.data_parallel_size if parallel.enable_expert_parallel else 1
    )
    if configured_expert_parallel != expert_parallel:
        raise ValueError(
            f"the current vLLM config's expert parallel is {configured_expert_parallel}, not "
            f"{expert_parallel}"
        )
    with contextlib.ExitStack() as stack:
        _process_groups(stack)
        # Expert parallel logs its expert map through `torch.where`, whose output shape a fake
        # tensor cannot know.
        _patch(stack, fused_moe_layer, "get_compressed_expert_map", lambda expert_map: "(traced)")
        # vLLM's compiled regions traced eagerly
        stack.enter_context(tracing.compiled_regions(fused_operators.regions))
        with unset_fake_temporarily():
            parallel_state.init_distributed_environment(
                world_size=dist.get_world_size(),
                rank=dist.get_rank(),
                local_rank=dist.get_rank(),
                backend="fake",
            )
            parallel_state.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel)
        stack.callback(_destroy_parallel_state)
        stack.enter_context(torch.device("cuda"))
        yield


def _destroy_parallel_state() -> None:
    # vLLM's own `destroy_distributed_environment` would also destroy the trace's process group.
    parallel_state.destroy_model_parallel()
    if parallel_state._WORLD is not None:
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
