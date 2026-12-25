# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""One serving step from vLLM's model traced once a step shape.

A step's shape (`step_shape`) is what its calls' shapes depend on: its tokens as vLLM pads them
to a captured CUDA-graph size, its decode requests, their mean KV length rounded up to
`kv_bin_tokens`, and its prefill chunks. `TracedModel` builds the model once from its Hugging Face
config under `ultrasim.frontend.vllm_adapter` and records its forward, logits and sampling a shape.
Each traced dispatcher call that launches a kernel is one op call (`OpCall`), keyed by its op and
recorded arguments, priced on its GPU (`StepOpCallPricer`) under vLLM's CUDA-graph policy; the
compute between two collectives is one row ending in the collective, which the engine times.
vLLM's custom all-reduce is one-stage: its rows ask for `direct`. On a compiled engine (the
served launch's compilation mode) Inductor's rule applies (`fused_runs`), each run of the compiled
forward between two extern calls one kernel keyed by the bytes crossing the fused group's boundary.
A fusion the compile pass makes is priced as the traced code it replaces."""

from __future__ import annotations

import bisect
import collections
import contextlib
import copy
import dataclasses
import functools
import math
from dataclasses import dataclass

from ultrasim.engine.lowering.op_graph import (
    CollectiveKind,
    HardwareKind,
    HardwareResource,
    OpGraphBuilder,
    OpGraphBytes,
)
from ultrasim.frontend.compute_modeling import inductor
from ultrasim.frontend.compute_modeling.op_registry import get_op_class, get_op_class_in_directory
from ultrasim.frontend.compute_modeling.pricing import (
    GRAPH_MODE,
    OpCall,
    OpCallPricer,
    ProfilingTable,
    does_launch_gpu_kernel,
    format_op_call_key,
    get_op_call_key,
    get_op_directory_name,
    get_recorded_op_name,
)
from ultrasim.frontend.serving.loop import Batch, Parallelism, kv_bucket

# The ops that read of their first tensor (a table) only the rows they output.
gathers = ("embedding", "index_select", "index", "gather")
# A collective smaller than this is issued at this size (SimAI's `Workload.cc`).
issue_floor_bytes = 4096


@dataclass(frozen=True)
class Row:
    """The step's compute up to one collective and that collective; the tail row has none (`kind`
    None). `custom_input_copy_ns` is an eager step's all-reduce's input copy (`input_copy_ns`),
    which the lowering adds only where vLLM's dispatch takes the custom all-reduce; 0 elsewhere."""

    name: str
    compute_ns: int
    kind: CollectiveKind | None = None
    bytes: int = 0
    uses_vllm_all_reduce: bool = False
    custom_input_copy_ns: int = 0


@dataclass(frozen=True)
class StepShape:
    tokens: int
    decodes: int
    kv_tokens: int
    prefills: tuple[tuple[int, int], ...] = ()  # (chunk tokens, context tokens) a prefill entry
    decode_query_tokens: int = (
        1  # every decode's query tokens, 1 + its drafts; 1 keeps today's shape hash and trace
    )

    @property
    def decode_only(self) -> bool:
        return not self.prefills

    def eager(self, capture_sizes: list[int]) -> bool:
        """vLLM runs a step past its largest captured size without a CUDA graph."""
        return not capture_sizes or self.tokens > max(capture_sizes)


def step_shape(batch: Batch, capture_sizes: list[int], kv_bin_tokens: int) -> StepShape:
    """The batch's shape: tokens padded to the smallest captured CUDA-graph size holding them (none
    past the largest: vLLM runs that step eager), the decode requests, their mean KV length rounded
    up to `kv_bin_tokens`, and each prefill chunk exact with the context before it. Under
    speculation every decode verifies one query length, 1 + its mean drafts rounded up, so the
    shape's attention reads one decode line."""
    decodes = [entry for entry in batch if entry.phase == "decode"]
    prefills = tuple(
        sorted((entry.tokens, entry.kv_tokens) for entry in batch if entry.phase == "prefill")
    )
    kv_tokens = 0
    query = 1
    if decodes:
        mean_kv = math.ceil(sum(entry.kv_tokens for entry in decodes) / len(decodes))
        kv_tokens = kv_bucket(mean_kv, kv_bin_tokens)
        drafts = sum(entry.tokens - 1 for entry in decodes)
        query = 1 + math.ceil(drafts / len(decodes))
    tokens = padded(len(decodes) * query + sum(tokens for tokens, _ in prefills), capture_sizes)
    return StepShape(tokens, len(decodes), kv_tokens, prefills, query)


def padded(tokens: int, capture_sizes: list[int]) -> int:
    """`tokens` padded to the smallest captured CUDA-graph size holding them, unpadded past the
    largest."""
    sizes = sorted(capture_sizes)
    if sizes and tokens <= sizes[-1]:
        return sizes[bisect.bisect_left(sizes, tokens)]
    return tokens


def capture_sizes(vllm_config) -> list[int]:
    """vLLM's captured CUDA-graph sizes; under speculation each rounded up to a multiple of 1 + k,
    those past the largest such multiple dropped, as the runner's
    `adjust_cudagraph_sizes_for_spec_decode` does."""
    sizes = list(vllm_config.compilation_config.cudagraph_capture_sizes or [])
    speculative = vllm_config.speculative_config
    if speculative is None or not sizes:
        return sizes
    multiple = 1 + speculative.num_speculative_tokens
    largest = max(sizes) // multiple * multiple
    return sorted(
        {
            -(-size // multiple) * multiple
            for size in sizes
            if -(-size // multiple) * multiple <= largest
        }
    )


@dataclass(frozen=True)
class Collective:
    kind: CollectiveKind
    bytes: int
    module: str
    reads: tuple[tuple[int, int, int], ...] = ()


def _evaluate_concretely(function, *arguments):
    """`function(*arguments)`: a concrete trace's parts computed as they are."""
    return function(*arguments)


def call_elements(call) -> int:
    """The elements of the widest output of a module call's operations (`OpCall.output_elements`),
    0 for a call of no tensor."""
    return max(
        (math.prod(operation.shapes[-1]) for operation in call if operation.shapes), default=0
    )


def is_attention_call(operation) -> bool:
    """Whether `operation` is a vLLM attention call, whose work is the step's `AttentionShape`
    (its op class's `build_attention_batch`)."""
    return hasattr(get_op_class(get_recorded_op_name(operation)), "build_attention_batch")


def build_concrete_op_call(item: OpCall) -> OpCall:
    """`item` as a plain `OpCall`: a symbolic trace's read (`symbolic_step`) with each field read
    once."""
    return OpCall(**{field.name: getattr(item, field.name) for field in dataclasses.fields(OpCall)})


def is_attention_op_call(item: OpCall) -> bool:
    """Whether the op call `item` is a vLLM attention call (its op class's
    `build_attention_batch`)."""
    return hasattr(get_op_class_in_directory(item.op_directory), "build_attention_batch")


def build_attention_batch(op, attention_shape, max_splits: int = 0) -> dict:
    """The step's attention work as the attention op `op` keys it (`attention_batch`), at the
    split bound `max_splits` (0: the kernel's heuristic)."""
    decodes = [
        (attention_shape.decode_query_tokens, attention_shape.kv_tokens)
    ] * attention_shape.decodes
    return op.build_attention_batch(
        decodes, list(attention_shape.prefills), attention_shape.decode_query_tokens, max_splits
    )


def get_attention_call_at(
    item: OpCall, decodes: list, prefills: list, max_splits: int = 0
) -> tuple[tuple, float, float]:
    """(key, flops, bytes) of the attention call `item` at another step's work: `decodes` each
    (query tokens, KV length with them), `prefills` each (new tokens, context before them), at the
    split bound `max_splits`. Its key's last part is its own step's work."""
    op = get_op_class_in_directory(item.op_directory)
    key = item.key[:-1]
    layer_features = dict(dict(key[3:])["layer"])
    query_tokens = decodes[0][0] if decodes else 1
    batch = op.build_attention_batch(decodes, prefills, query_tokens, max_splits)
    flops, moved = op.calculate_flops_and_bytes(layer_features, batch)
    return key + (("attention_batch", tuple(sorted(batch.items()))),), flops, moved


def build_layer_call_key(key: tuple, layer_features: dict, batch: dict | None = None) -> tuple:
    """A vLLM layer op's key: its call's (`get_op_call_key`), its layer's features and, for an
    attention call, the step's attention work."""
    key += (("layer", tuple(sorted(layer_features.items()))),)
    if batch is not None:
        key += (("attention_batch", tuple(sorted(batch.items()))),)
    return key


# The modules whose calls vLLM launches outside the step's CUDA graph.
outside_graph_modules = (
    "LogitsProcessor",
    "Sampler",
    "TopKTopPSampler",
    "RejectionSampler",
    "DraftArgmax",
)


class TracedModel:
    """The model of vLLM `engine_args` (its Hugging Face config, no weights) built once on fake
    tensors, traced a step shape at a time; `sampling` is every request's `temperature`, `top_p`,
    `top_k` and
    `logprobs`, which vLLM's sampler runs after the logits; `expert_routing` the launch's
    (`Serving.expert_routing`), a fused MoE call's; under `enable_symbolic_tracing` a step its
    symbolic region serves is read at its `T` from one symbolic trace
    (`symbolic_step.SymbolicStep`), and a model that speculates is refused. One at a time in a
    process: vLLM's parallel state is global."""

    def __init__(
        self,
        engine_args,
        sampling: dict,
        expert_routing="uniform",
        enable_symbolic_tracing: bool = False,
    ) -> None:
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        from vllm.model_executor.custom_op import CustomOp
        from vllm.model_executor.layers import rotary_embedding
        from vllm.model_executor.model_loader.utils import get_model_architecture
        from vllm.v1.sample.sampler import Sampler

        served = self._read_served(engine_args)
        # The trace runs eager at the served launch's resolved custom ops: an enabled CustomOp
        # calls its kernel (`forward_cuda`), one custom op call; a disabled one its aten ops.
        trace_args = dataclasses.replace(
            engine_args,
            enforce_eager=True,
            async_scheduling=False,
            load_format="dummy",
            distributed_executor_backend="external_launcher",
            compilation_config={"custom_ops": list(served.compilation_config.custom_ops)},
        )
        self.config = trace_args.create_engine_config()
        # vLLM's profile run (`enter_served_state`); None before the model's first trace
        self.profile_run = None
        self.symbolic_step = self._symbolic_step() if enable_symbolic_tracing else None
        self.sampling = sampling
        self.expert_routing = expert_routing
        parallel = self.config.parallel_config
        self.tensor_parallel = parallel.tensor_parallel_size
        self.expert_parallel = (
            self.tensor_parallel * parallel.data_parallel_size
            if parallel.enable_expert_parallel
            else 1
        )
        self.fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        self.stack = contextlib.ExitStack()
        model_class, _ = get_model_architecture(self.config.model_config)
        drafter_class = self._drafter_class()
        default_dtype = torch.get_default_dtype()
        # each CustomOp the model builds with its `compile_native` (a disabled one passes through
        # `maybe_compile`, which the eager trace config makes return `forward_native` as is)
        compile_native = {}
        maybe_compile = CustomOp.maybe_compile

        def recorded(op, fn, *, enable=True):
            compile_native[op] = enable
            return maybe_compile(op, fn, enable=enable)

        try:
            self.stack = self._entered()
            torch.set_default_dtype(self.config.model_config.dtype)
            CustomOp.maybe_compile = recorded
            # vLLM's `get_rope` keeps one rotary module a set of arguments for the process, its
            # dispatch fixed at the custom ops it was built at; the model builds its own at its own
            # (shared among its layers as vLLM shares them).
            rotary_embedding._ROPE_DICT.clear()
            with self.fake_mode:
                self.model = model_class(vllm_config=self.config, prefix="")
                # Children of the model, so the trace names their calls under it.
                self.model.sampler = Sampler(self.config.model_config.logprobs_mode)
                if drafter_class is not None:
                    from vllm.v1.sample.rejection_sampler import RejectionSampler

                    self.model.drafter = drafter_class(vllm_config=self.config, prefix="")
                    self.model.rejection_sampler = RejectionSampler(self.model.sampler)
            self._read_model(served, compile_native)
        except BaseException:
            self.stack.close()
            raise
        finally:
            CustomOp.maybe_compile = maybe_compile
            torch.set_default_dtype(default_dtype)

    def _read_served(self, engine_args):
        """The served launch: its compilation mode is the cell's engine mode (the trace itself runs
        eager), and its graph sizes pad the drafter's later passes."""
        from vllm.config import CompilationMode
        from vllm.usage.usage_lib import UsageContext

        served = engine_args.create_engine_config(UsageContext.OPENAI_API_SERVER)
        self.compiled = served.compilation_config.mode == CompilationMode.VLLM_COMPILE
        self.capture_sizes = capture_sizes(served)
        self.cudagraph_mode = served.compilation_config.cudagraph_mode
        return served

    def _symbolic_step(self):
        """The model's `SymbolicStep`; a model that speculates refuses `speculation`."""
        from ultrasim.frontend.symbolic import SymbolicRefusal, T

        from .symbolic_step import SymbolicStep

        speculative = self.config.speculative_config
        if speculative is not None:
            raise SymbolicRefusal(
                "speculation",
                T,
                "TracedModel",
                detail=f"{speculative.num_speculative_tokens} drafts a step",
            )
        return SymbolicStep(self)

    def _drafter_class(self):
        """The speculative drafter's model class, None without one; `drafts` its tokens a step."""
        from vllm.model_executor.model_loader.utils import get_model_architecture

        speculative = self.config.speculative_config
        self.drafts = speculative.num_speculative_tokens if speculative is not None else 0
        if not self.drafts:
            return None
        drafter_class, _ = get_model_architecture(speculative.draft_model_config)
        return drafter_class

    def _read_model(self, served, compile_native: dict) -> None:
        """What the trace reads off the built model: its compiled modules, its KV record, its MLA
        wrappers and the CustomOps the served engine compiles of their own."""
        from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
        from vllm.config import get_layers_from_vllm_config, set_current_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        from vllm.v1.core.kv_cache_utils import get_kv_cache_groups

        # The modules `support_torch_compile` decorated, by their path under the model: the
        # compiled forward.
        self.compiled_prefixes = tuple(
            path
            for path, module in self.model.named_modules()
            if isinstance(module, TorchCompileWithNoGuardsWrapper)
        )
        # vLLM's own KV record: each attention layer's spec, by the layer's name, and the groups
        # vLLM makes of them.
        layers = get_layers_from_vllm_config(self.config, AttentionLayerBase)
        self.kv_cache_specs = {
            name: layer.get_kv_cache_spec(self.config) for name, layer in layers.items()
        }
        self.kv_cache_groups = get_kv_cache_groups(self.config, self.kv_cache_specs)
        # what a vLLM layer op's `layer_features` read besides its layer
        self.step_facts = {
            "kv_cache_specs": self.kv_cache_specs,
            "expert_routing": self.expert_routing,
        }
        # Each MLA wrapper's path, keyed by it and by its attention layer's, and the wrappers'
        # rotary modules by id: vLLM shares one rotary module among the layers, so its calls'
        # recorded path names one layer (the drafter's) for all.
        wrappers = [
            path
            for path, module in self.model.named_modules()
            if type(module).__name__ == "MultiHeadLatentAttentionWrapper"
        ]
        self.mla_wrappers = {
            **{path.rpartition(".")[0]: path for path in wrappers},
            **{path: path for path in wrappers},
        }
        self.mla_rotaries = {id(self.model.get_submodule(path).rotary_emb) for path in wrappers}
        # The CustomOps the served engine runs as `torch.compile(forward_native)` of their own
        # (vLLM `CustomOp.dispatch_forward`, `maybe_compile`): disabled under its custom_ops and
        # built with compile_native.
        self.compiled_native = set()
        # The paths of the operators traced inside an opaque op (the shared expert's), which
        # Inductor never fuses with the compiled forward's, and of those among them a natively
        # compiled CustomOp runs, one compiled graph of their own (`shared_expert_calls`).
        self.opaque_modules = set()
        self.native_modules = set()
        # the last storage id `shared_expert_calls` numbered, below zero
        self.opaque_storages = 0
        if self.compiled and served.compilation_config.backend != "eager":
            with set_current_vllm_config(served):
                self.compiled_native = {
                    op for op, enable in compile_native.items() if enable and not type(op).enabled()
                }

    def _entered(self) -> contextlib.ExitStack:
        """The global state the model is built and traced in, entered: the fake process group,
        the model's vLLM config and vLLM's parallel state (`vllm_adapter`)."""
        from vllm.config import set_current_vllm_config

        from ultrasim.frontend import fake_collectives

        from .trace import vllm_adapter

        stack = contextlib.ExitStack()
        try:
            stack.enter_context(fake_collectives.fake_process_group(self.tensor_parallel, 0))
            stack.enter_context(set_current_vllm_config(self.config))
            stack.enter_context(vllm_adapter(self.tensor_parallel, self.expert_parallel))
        except BaseException:
            stack.close()
            raise
        return stack

    def close(self) -> None:
        """The global state left; `reenter` enters it again for another trace."""
        self.stack.close()

    def reenter(self) -> None:
        """The closed model's global state entered again, and the paths a trace records afresh,
        so a trace of the reopened model is the trace of a model built for it."""
        self.opaque_modules = set()
        self.native_modules = set()
        self.stack = self._entered()

    def available_kv_bytes(self, gpu_memory_bytes: int, non_torch_bytes: int) -> int:
        """The bytes vLLM gives the KV cache on an empty GPU of `gpu_memory_bytes`: what its
        `request_memory` asks for, less the profile run's peak and the `non_torch_bytes` grown
        during it. `Worker.determine_available_memory` (vLLM 0.18, gpu_worker.py:405-441) takes that
        difference between two snapshots of a real device, so it cannot run on a trace."""
        from vllm.utils.mem_utils import MemorySnapshot
        from vllm.v1.worker.utils import request_memory

        self.enter_served_state()
        empty_gpu = MemorySnapshot(
            free_memory=gpu_memory_bytes,
            total_memory=gpu_memory_bytes,
            device="cuda",
            auto_measure=False,
        )
        requested_bytes = request_memory(empty_gpu, self.config.cache_config)
        return requested_bytes - non_torch_bytes - self.profile_run.peak_memory.total_bytes

    def build_kv_cache_config(self, available_bytes: int, block_count: int | None = None):
        """vLLM's `KVCacheConfig` over the model's KV groups: the blocks `available_bytes` admit, or
        `block_count` of them (a launch's `num_gpu_blocks_override`)."""
        from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups

        return get_kv_cache_config_from_groups(
            self._config_at_block_count(block_count), self.kv_cache_groups, available_bytes
        )

    def does_vllm_launch(self, available_bytes: int) -> bool:
        """Whether vLLM starts with `available_bytes` for its KV cache: its `get_kv_cache_configs`
        refuses none at all, and too few for one request of `max_model_len`, whatever count of
        blocks the launch declares."""
        from vllm.v1.core.kv_cache_utils import get_kv_cache_configs

        try:
            get_kv_cache_configs(
                self._config_at_block_count(None), [self.kv_cache_specs], [available_bytes]
            )
        except ValueError:
            return False
        return True

    def _config_at_block_count(self, block_count: int | None):
        config = copy.copy(self.config)
        # vLLM fits `max_model_len` to the memory in place
        config.model_config = copy.copy(self.config.model_config)
        config.cache_config = dataclasses.replace(
            self.config.cache_config, num_gpu_blocks_override=block_count
        )
        return config

    def kv_token_bytes(self) -> int:
        """One token's KV bytes on this rank over every attention layer: each layer's
        `page_size_bytes / block_size`."""
        return sum(spec.page_size_bytes // spec.block_size for spec in self.kv_cache_specs.values())

    def trace(self, step: StepShape):
        """The forward of `step.tokens` tokens, the logits of each request and their sampling, as
        `tracing.record` records them."""
        return self.traced(step, self.sampling)[0].operations

    def traced(self, step: StepShape, sampling: dict):
        """`trace`'s workload at `sampling` and its passes: the index of the first operation of each
        with its `AttentionShape` — the step's, then one a later drafter pass, whose requests are
        one query each over their context.
        A step the symbolic region serves (`SymbolicStep.does_serve`) is bound from the symbolic
        forward."""
        symbolic = self.symbolic_step
        if symbolic is not None and symbolic.does_serve(step, sampling):
            return symbolic.traced(step)
        self.enter_served_state()
        return self._recorded(step, sampling)

    def enter_served_state(self) -> None:
        """The model as vLLM serves it: its profile run recorded once (`profile_run`) before its
        first trace. A forward's first call changes state the model keeps (a rotary module of an
        fp32 cos/sin cache casts it to the query's dtype and keeps the cast, vLLM
        `_match_cos_sin_cache_dtype`), which vLLM's profile run settles, and holds, before its first
        step; so no trace, concrete or symbolic, depends on the traces before it."""
        if self.profile_run is None:
            self.profile_run, _ = self._record_profile_run({})

    def record_served_memory(self, kv_cache_config):
        """vLLM's profile run recorded with the KV cache it allocates for `kv_cache_config`
        resident (`GPUModelRunner._allocate_kv_cache_tensors`; None for none): the most an engine
        rank holds while it serves, and its passes as `traced` gives them."""
        from types import SimpleNamespace

        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        from ultrasim.frontend.memory.tracker import StorageType

        if kv_cache_config is None:
            return self._record_profile_run({})
        # the two attributes vLLM's allocation reads of its runner
        runner = SimpleNamespace(device="cuda", runner_only_attn_layers=set())
        with self.fake_mode:
            kv_cache = GPUModelRunner._allocate_kv_cache_tensors(runner, kv_cache_config)
        return self._record_profile_run({StorageType.KV_CACHE: kv_cache})

    def _record_profile_run(self, storage_type_to_held: dict):
        """`profile_step` recorded with the model's weights and `storage_type_to_held` resident
        from its start; the sampler runs at `sampling`, not vLLM's dummy top-k/top-p metadata: its
        Triton kernel (`apply_top_k_top_p_triton`) cannot run on fake tensors. A greedy
        `sampling` leaves out the logits-sized temporaries of vLLM's random draw."""
        import torch

        from ultrasim.frontend.memory.tracker import StorageType

        held = {
            StorageType.PARAMETER: list(self.model.parameters()),
            StorageType.BUFFER: list(self.model.buffers()),
            StorageType.OTHER: self._build_moe_workspaces(self.profile_step().tokens),
            **storage_type_to_held,
        }
        # vLLM profiles under inference mode: no autograd graph keeps a layer's tensors past the
        # layer.
        with torch.no_grad():
            return self._recorded(self.profile_step(), self.sampling, held)

    def _build_moe_workspaces(self, tokens: int) -> list:
        """The buffers vLLM's MoE kernels share and keep for the process (`WorkspaceManager`), at a
        step of `tokens` tokens: a fused MoE call is recorded as one op, so the recording does not
        see them. vLLM's own kernel sizes them, its experts not run; a monolithic kernel takes
        none."""
        import torch
        from vllm.model_executor.layers.fused_moe import FusedMoE
        from vllm.v1.worker import workspace

        ubatches = 2 if self.config.parallel_config.enable_dbo else 1
        manager = workspace.WorkspaceManager(torch.device("cuda"), ubatches)
        with contextlib.ExitStack() as stack:
            stack.enter_context(self.fake_mode)
            stack.enter_context(torch.no_grad())
            # restored: a calibration in this process keeps a manager of real buffers
            stack.callback(setattr, workspace, "_manager", workspace._manager)
            workspace._manager = manager
            for module in self.model.modules():
                if not isinstance(module, FusedMoE) or module.quant_method.is_monolithic:
                    continue
                layer = _build_loaded_moe_layer(module)
                quant_method = layer.quant_method
                kernel = getattr(quant_method, "kernel", None) or quant_method.moe_kernel
                if kernel is None:
                    continue
                hidden = torch.empty(
                    (tokens, layer.moe_config.hidden_dim),
                    dtype=layer.moe_config.in_dtype,
                    device="cuda",
                )
                topk_shape = (tokens, layer.top_k)
                kernel.impl.fused_experts.apply = lambda *args, **kwargs: None
                kernel.impl._fused_experts(
                    in_dtype=hidden.dtype,
                    a1q=hidden,
                    a1q_scale=None,
                    w1=layer.w13_weight,
                    w2=layer.w2_weight,
                    topk_weights=torch.empty(topk_shape, device="cuda"),
                    topk_ids=torch.empty(topk_shape, dtype=torch.int32, device="cuda"),
                    activation=layer.activation,
                    global_num_experts=layer.global_num_experts,
                    local_num_experts=layer.local_num_experts,
                    expert_map=None,
                    apply_router_weight_on_input=layer.apply_router_weight_on_input,
                    expert_tokens_meta=None,
                )
        return [buffer for buffer in manager._current_workspaces if buffer is not None]

    def _recorded(self, step: StepShape, sampling: dict, storage_type_to_held: dict | None = None):
        """`traced`'s concrete trace of `step`, the tensors of `storage_type_to_held` counted from
        its start."""
        import torch
        from vllm.forward_context import set_forward_context

        from ultrasim.frontend import tracing

        from .trace import AttentionShape

        requests = step.decodes + len(step.prefills)
        passes = [
            (
                0,
                AttentionShape(
                    step.decodes, step.kv_tokens, step.prefills, step.decode_query_tokens
                ),
            )
        ]
        with (
            self.fake_mode,
            tracing.record(world_size=self.tensor_parallel, device="cuda") as workload,
            set_forward_context(None, self.config, num_tokens=step.tokens),
        ):
            for storage_type, tensors in (storage_type_to_held or {}).items():
                tracing.track_as(storage_type, tensors)
            # vLLM's runner hands the token ids over as int32, which its embedding casts to int64
            input_ids = torch.zeros(step.tokens, dtype=torch.int32, device="cuda")
            positions = torch.zeros(step.tokens, dtype=torch.long, device="cuda")
            hidden = self.model(input_ids=input_ids, positions=positions)
            if not self.drafts:
                logits = self.model.compute_logits(hidden[:requests])
                self.model.sampler(logits, sampling_metadata(requests, sampling, self._vocab()))
                return workload, passes
            # vLLM's order: the rejection sampler over the bonus and draft rows (its sampler on the
            # bonus rows, its Triton kernels recorded), then the drafter's first pass over the
            # step's tokens and k − 1 more over its requests. The drafter's greedy pick is eagle's
            # own `argmax`, outside any module as in vLLM, so the recorder drops it on both sides of
            # the reference.
            from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

            draft_tokens = step.decodes * (step.decode_query_tokens - 1)
            logits = self.model.compute_logits(hidden[: requests + draft_tokens])
            if draft_tokens:
                drafts = [[0] * (step.decode_query_tokens - 1)] * step.decodes + [[]] * len(
                    step.prefills
                )
                metadata = SpecDecodeMetadata.make_dummy(drafts, torch.device("cuda"))
                self.model.rejection_sampler(
                    metadata, None, logits, sampling_metadata(requests, sampling, self._vocab())
                )
            else:
                self.model.sampler(logits, sampling_metadata(requests, sampling, self._vocab()))
            drafter = self.model.drafter
            is_drafted = drafter(input_ids=input_ids, positions=positions, hidden_states=hidden)
            drafter.compute_logits(is_drafted[:requests]).argmax(-1)
            rows = padded(requests, self.capture_sizes)
            contexts = tuple((1, context + tokens) for tokens, context in step.prefills)
            for _ in range(self.drafts - 1):
                passes.append(
                    (
                        len(workload.operations),
                        AttentionShape(step.decodes, step.kv_tokens, contexts),
                    )
                )
                with set_forward_context(None, self.config, num_tokens=rows):
                    is_drafted = drafter(
                        input_ids=input_ids[:rows],
                        positions=positions[:rows],
                        hidden_states=is_drafted[:rows],
                    )
                    drafter.compute_logits(is_drafted[:requests]).argmax(-1)
        return workload, passes

    def profile_step(self) -> StepShape:
        """vLLM's `profile_run`: `max_num_batched_tokens` prefilled over `min(max_num_seqs, tokens)`
        requests, an even share each and the remainder on the last, with no KV context."""
        scheduler = self.config.scheduler_config
        tokens = scheduler.max_num_batched_tokens
        requests = min(scheduler.max_num_seqs, tokens)
        chunks = [tokens // requests] * requests
        chunks[-1] += tokens % requests
        return StepShape(tokens, 0, 0, tuple(sorted((chunk, 0) for chunk in chunks)))

    def profiled_graphs(self, table: ProfilingTable) -> tuple[int, int]:
        """The CUDA graphs vLLM's `profile_cudagraph_memory` instantiates and their kernel nodes:
        each graph mode the served launch captures, at its two largest capture sizes; a full capture
        one graph of the compiled forward's kernels, a piecewise capture one graph a run of them
        between splitting ops. A call's kernels are the ones its nearest profiled point launched
        in a graph replay (`ProfilingTable.get_nearest_kernel_count`); a collective one. The forward
        is traced once, at the largest size, as vLLM captures it: size // (1 + drafts) decodes of 1
        + drafts query tokens each, each decode's context its own query tokens. Its kernel count
        does not depend on the size.
        """
        from vllm.config import CUDAGraphMode

        sizes = sorted(self.capture_sizes, reverse=True)[:2]
        if not sizes:
            return 0, 0
        query_tokens = 1 + self.drafts
        step = StepShape(
            sizes[0], sizes[0] // query_tokens, query_tokens, decode_query_tokens=query_tokens
        )
        forward = [
            item
            for item in self.sequence(step)
            if not getattr(item, "is_eager", False)
            and _is_compiled_module(item.module, self.compiled_prefixes)
        ]
        pieces = 0
        piece_kernels = 0
        forward_kernels = 0
        is_after_split = True
        for item in forward:
            kernels = 1
            if isinstance(item, OpCall):
                kernels = table.get_nearest_kernel_count(
                    item.op_directory,
                    format_op_call_key(item.key),
                    step.tokens,
                    step.decodes,
                    GRAPH_MODE,
                )
            forward_kernels += kernels
            split = getattr(item, "op_directory", None) in SPLITTING_OP_DIRECTORIES
            if not split:
                piece_kernels += kernels
                if is_after_split:
                    pieces += 1
            is_after_split = split
        graphs = 0
        kernel_nodes = 0
        if self.cudagraph_mode.has_mode(CUDAGraphMode.PIECEWISE):
            graphs += len(sizes) * pieces
            kernel_nodes += len(sizes) * piece_kernels
        if self.cudagraph_mode.has_mode(CUDAGraphMode.FULL):
            graphs += len(sizes)
            kernel_nodes += len(sizes) * forward_kernels
        return graphs, kernel_nodes

    def build_operation_op_calls(self, operations, passes) -> dict[int, OpCall]:
        """Each compute operation's op call as recorded, by its index, `passes` as `traced` gives
        them: none for a call that launches no kernel."""
        starts = [start for start, _ in passes]
        index_to_op_call = {}
        for index, operation in enumerate(operations):
            is_launch_or_wait = (
                operation.collective is not None or operation.waited_launch_id is not None
            )
            if is_launch_or_wait or operation.host_sync:
                continue
            _, attention_shape = passes[bisect.bisect_right(starts, index) - 1]
            module = self._module(operation.module)
            unit = self._unit(operation, operation.module, module, False, attention_shape, False, 0)
            if unit is not None:
                index_to_op_call[index] = unit
        return index_to_op_call

    def _vocab(self) -> int:
        return self.config.model_config.get_vocab_size()

    def classified(self, step: StepShape) -> list[OpCall | Collective]:
        """The traced step in order, as recorded (`classified_operations`); a step the symbolic
        region serves read at its `T` from the symbolic trace (`SymbolicStep.classified`)."""
        symbolic = self.symbolic_step
        if symbolic is not None and symbolic.does_serve(step, self.sampling):
            return symbolic.classified(step)
        workload, passes = self.traced(step, self.sampling)
        return self.classified_operations(workload.operations, passes)

    def classified_operations(
        self, operations, passes, evaluate=_evaluate_concretely
    ) -> list[OpCall | Collective]:
        """`operations` in order, as recorded: an op call each dispatcher call that launches a
        kernel (`_unit`, its pass's `AttentionShape` handed to it for an attention call; the
        sampler's launched outside the CUDA graph), the shared expert's calls before their
        `moe_forward_shared` (`shared_expert_calls`), and each collective launch. `passes` as
        `traced` gives them; `evaluate(function, *arguments)` computes each pure part of a call
        (the symbolic trace's decides its comparisons over the domain)."""
        self.opaque_storages = 0
        starts = [start for start, _ in passes]
        sequence = []
        call = []
        for index, operation in enumerate([*operations, None]):
            if call and (
                operation is None
                or operation.collective is not None
                or operation.waited_launch_id is not None
                or operation.module != call[-1].module
                or index in starts
            ):
                attention_shape = passes[bisect.bisect_right(starts, index - 1) - 1][1]
                preceding = operations[index - len(call) - 1].module if index > len(call) else None
                sequence += self._operators(call, attention_shape, preceding, evaluate)
                call = []
            # serving's host time is its own model, so a host sync is not an operator here
            if operation is None or operation.waited_launch_id is not None or operation.host_sync:
                continue
            if operation.collective is not None:
                sequence.append(
                    Collective(
                        operation.collective, operation.bytes, operation.module, operation.reads
                    )
                )
            else:
                call.append(operation)
        return sequence

    def sequence(self, step: StepShape) -> list[OpCall | Collective]:
        """`classified` as the engine runs it: eager, as traced; compiled, each fused group of its
        compiled forward between two extern calls one kernel (`fused_runs`). A step the symbolic
        region serves is read at its `T` from the symbolic trace, fused once
        (`SymbolicStep.sequence`).
        """
        symbolic = self.symbolic_step
        if symbolic is not None and symbolic.does_serve(step, self.sampling):
            return symbolic.sequence(step)
        sequence = self.classified(step)
        if not self.compiled:
            return sequence
        return fused_runs(
            sequence, self.compiled_prefixes, self.native_modules, self.opaque_modules
        )

    def _module(self, name: str):
        """The model's module a traced path (`<root>.<path>`) names."""
        return self.model.get_submodule(name.split(".", 1)[1]) if "." in name else self.model

    def _operators(
        self, call, attention_shape, preceding: str | None, evaluate=_evaluate_concretely
    ) -> list[OpCall]:
        """`call`'s operators; `preceding` the recorded module of the operation ahead of it, whose
        MLA layer a shared rotary call is issued by."""
        name = call[0].module
        module = self._module(name)
        if id(module) in self.mla_rotaries and preceding is not None:
            root, _, path = preceding.partition(".")
            while path and path not in self.mla_wrappers:
                path = path.rpartition(".")[0]
            if path:
                name = f"{root}.{self.mla_wrappers[path]}.rotary_emb"
        return self._units(call, name, module, attention_shape, evaluate)

    def _units(
        self, call, name: str, module, attention_shape, evaluate=_evaluate_concretely
    ) -> list[OpCall]:
        """The op calls of one module call's dispatcher calls (`_unit`), each a reduction call when
        the module call holds a reduction (`inductor.is_reduction_op`: an RMSNorm's mean, not a
        rotary's gather), so Inductor's rule keeps the call's ops in one reduction, each carrying
        the element count of its call's widest output (`call_elements`); a `moe_forward_shared`
        call's shared expert before it (`_shared_expert_units`)."""
        is_outside_graph = any(
            cls.__name__ in outside_graph_modules for cls in type(module).__mro__
        )
        is_reduction = any(inductor.is_reduction_op(operation.name) for operation in call)
        elements = evaluate(call_elements, call)
        units = []
        for operation in call:
            if operation.name == "moe_forward_shared.default":
                units += self._shared_expert_units(operation, attention_shape, evaluate)
            unit = evaluate(
                self._unit,
                operation,
                name,
                module,
                is_outside_graph,
                attention_shape,
                is_reduction,
                elements,
            )
            if unit is not None:
                units.append(unit)
        return units

    def _unit(
        self,
        operation,
        name: str,
        module,
        is_outside_graph: bool,
        attention_shape,
        is_reduction: bool,
        elements,
    ) -> OpCall | None:
        """One dispatcher call's op call, None for a call that launches no kernel
        (`does_launch_gpu_kernel`): its op's directory, its key (`get_op_call_key`; a vLLM layer
        op's with its layer's features and an attention call's with the step's work,
        `build_layer_call_key`), and its flops and bytes, the recorded ones or, for an op that gives
        its own, its op class's (`calculate_moved_bytes`, `calculate_counts_at_key`). With no
        `attention_shape` (the symbolic trace's), an attention call's work is read at use from the
        step's (`symbolic_step.attention_unit`)."""
        if attention_shape is None and is_attention_call(operation):
            from .symbolic_step import attention_unit

            return attention_unit(
                self, operation, name, module, is_outside_graph, is_reduction, elements
            )
        if not does_launch_gpu_kernel(operation):
            return None
        op_name = get_recorded_op_name(operation)
        op = get_op_class(op_name)
        key = get_op_call_key(operation)
        flops, moved = operation.flops, operation.bytes
        if hasattr(op, "calculate_moved_bytes"):
            positional, keywords = operation.arguments
            moved = op.calculate_moved_bytes(*positional, **keywords)
        if hasattr(op, "get_layer_features"):
            layer_features = op.get_layer_features(module, self.step_facts)
            batch = None
            if hasattr(op, "build_attention_batch"):
                batch = build_attention_batch(op, attention_shape)
            key = build_layer_call_key(key, layer_features, batch)
        counts = op.calculate_counts_at_key(key)
        if counts is not None:
            flops, moved = counts
        reads, writes = call_tensors((operation,))
        return OpCall(
            get_op_directory_name(op_name),
            key,
            flops,
            moved,
            name,
            is_outside_graph,
            reads,
            writes,
            pointwise_sources=inductor.pointwise_sources((operation,)),
            is_reduction=is_reduction,
            output_elements=elements,
        )

    def shared_expert_calls(self, operation) -> list:
        """The calls a `moe_forward_shared` call `operation` makes for its layer's shared expert,
        which the trace never sees inside the op: the layer's `_shared_experts` traced on its own
        over the op's shared input (its hidden states when it passes none), each call's module its
        path under the layer, each storage renumbered below zero apart from the trace's but the
        input, the op's own. A collective among them is refused. An input of symbolic rows is
        traced symbolically (`symbolic_step.shared_expert_operations`)."""
        layer = self._module(operation.module)
        _, keywords = operation.arguments
        own_input = keywords["shared_experts_input"] is not None
        source = keywords["shared_experts_input" if own_input else "hidden_states"]
        # the op's tensors in argument order: hidden states, router logits, shared input
        outer_input = operation.reads[2 if own_input else 0][0]
        if all(isinstance(size, int) for size in source.shape):
            operations, input_storage = self._shared_expert_operations(layer, source)
        else:
            from .symbolic_step import shared_expert_operations

            operations, input_storage = shared_expert_operations(self, layer, source)
        if any(call.collective is not None for call in operations):
            raise ValueError(
                f"{operation.module}: the shared expert inside moe_forward_shared launches a "
                f"collective, which its traced calls do not place"
            )
        renumbered = {input_storage: outer_input}

        def storage(tensors):
            placed = []
            for found, offset, size in tensors:
                if found not in renumbered:
                    self.opaque_storages -= 1
                    renumbered[found] = self.opaque_storages
                placed.append((renumbered[found], offset, size))
            return tuple(placed)

        calls = []
        for call in operations:
            path = call.module.partition(".")[2]
            calls.append(
                dataclasses.replace(
                    call,
                    module=f"{operation.module}._shared_experts" + (f".{path}" if path else ""),
                    reads=storage(call.reads),
                    writes=storage(call.writes),
                )
            )
        return calls

    def _shared_expert_operations(self, layer, source) -> tuple[list, int]:
        """`layer`'s shared expert traced on a tensor of `source`'s shape and dtype: its
        operations and the input's storage id."""
        import torch

        from ultrasim.frontend import tracing

        with (
            self.fake_mode,
            tracing.record(world_size=self.tensor_parallel, device="cuda") as nested,
        ):
            hidden = torch.empty(source.shape, dtype=source.dtype, device="cuda")
            ((input_storage, _, _),) = tracing._active_recorder().tensors(hidden)
            layer._shared_experts(hidden)
        return nested.operations, input_storage

    def _shared_expert_units(
        self, operation, attention_shape, evaluate=_evaluate_concretely
    ) -> list[OpCall]:
        """The operators of the shared expert's calls inside a `moe_forward_shared` call
        (`shared_expert_calls`), each module call's as `_units` makes them, recorded as traced
        inside an opaque op (`opaque_modules`) and, for a CustomOp the served engine compiles of its
        own (`TracedModel.compiled_native`), as one compiled graph (`native_modules`)."""
        units = []
        call = []
        for found in [*self.shared_expert_calls(operation), None]:
            if call and (found is None or found.module != call[-1].module):
                module = self._module(call[0].module)
                self.opaque_modules.add(call[0].module)
                if module in self.compiled_native:
                    self.native_modules.add(call[0].module)
                units += self._units(call, call[0].module, module, attention_shape, evaluate)
                call = []
            if found is not None:
                call.append(found)
        return units


def _build_loaded_moe_layer(layer):
    """A copy of the fused MoE `layer` as vLLM has it once its weights are loaded: the weights in
    its kernel's format and the kernel built. `layer` keeps the weights the trace reads."""
    loaded = copy.copy(layer)
    for registry in ("_parameters", "_buffers", "_modules"):
        loaded.__dict__[registry] = dict(layer.__dict__[registry])
    loaded.quant_method = copy.copy(layer.quant_method)
    loaded.quant_method.process_weights_after_loading(loaded)
    return loaded


def call_tensors(call) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]]:
    """A call's reads of tensors from outside it and its writes, one (storage, offset, bytes) a
    tensor: a read of a storage the call wrote before is internal, and a gather (`gathers`) reads of
    its table only the bytes it outputs.
    """
    written = set()
    reads = {}
    writes = {}
    for operation in call:
        operation_reads = list(operation.reads)
        if operation.name.split(".")[0] in gathers and operation_reads and operation.writes:
            storage, offset, _ = operation_reads[0]
            operation_reads[0] = (storage, offset, operation.writes[0][2])
        for storage, offset, size in operation_reads:
            if storage not in written:
                reads[storage, offset] = max(size, reads.get((storage, offset), 0))
        for storage, offset, size in operation.writes:
            written.add(storage)
            writes[storage, offset] = max(size, writes.get((storage, offset), 0))
    return (
        tuple((storage, offset, size) for (storage, offset), size in reads.items()),
        tuple((storage, offset, size) for (storage, offset), size in writes.items()),
    )


# vLLM's splitting ops (`CompilationConfig.splitting_ops`): each ends a compiled piece, so no fused
# run spans one, and a step with prefills runs each outside its piecewise CUDA graphs
SPLITTING_OP_DIRECTORIES = (
    "vllm.unified_attention_with_output",
    "vllm.unified_mla_attention_with_output",
    "vllm.unified_kv_cache_update",
    "vllm.unified_mla_kv_cache_update",
)


def _fused_run_key(
    item: OpCall | Collective,
    prefixes: tuple[str, ...],
    native: set[str] | frozenset = frozenset(),
    opaque: set[str] | frozenset = frozenset(),
):
    """The fused group Inductor may fuse `item` into: None for a boundary (a collective, a call
    launched outside the step's graph, outside a compiled module (its traced path `<root>.<path>`)
    or a splitting op), its module for a call of a CustomOp compiled on its own (`native`: one fused
    group of its own), `extern_kernel` for another extern call (`is_extern`, a kernel already
    compiled on its own, or a call inside an opaque op, `opaque`), which a fused group may span,
    True for a fusible call."""
    if (
        not isinstance(item, OpCall)
        or item.is_eager
        or item.op_directory in SPLITTING_OP_DIRECTORIES
    ):
        return None
    if not _is_compiled_module(item.module, prefixes):
        return None
    if item.module in native:
        return item.module
    if item.is_compiled or item.module in opaque or inductor.is_extern(item):
        return inductor.extern_kernel
    return True


def _is_compiled_module(module: str, prefixes: tuple[str, ...]) -> bool:
    """Whether the traced module `<root>.<path>` lies inside a compiled module
    (`TracedModel.compiled_prefixes`)."""
    path = module.split(".", 1)[-1]
    return any(path == prefix or path.startswith(prefix + ".") for prefix in prefixes)


def fused_runs(
    sequence: list[OpCall | Collective],
    prefixes: tuple[str, ...],
    native: set[str] | frozenset = frozenset(),
    opaque: set[str] | frozenset = frozenset(),
) -> list[OpCall | Collective]:
    """Inductor's fusion rule (`inductor.fused_runs`) over the compiled forward, each item's run by
    `_fused_run_key`; every other item passes through."""
    return inductor.fused_runs(
        sequence, lambda item: _fused_run_key(item, prefixes, native, opaque)
    )


def sampling_metadata(requests: int, sampling: dict, vocab: int):
    """vLLM's sampling metadata of `requests` requests at `sampling`, as its input batch builds it:
    top-p below 1 and top-k inside the vocabulary turn their filters on; no seed, no penalty, no
    logits processor. The trace's sampler and the profiler's rejection sweeps call vLLM's samplers
    on it alike."""
    import torch
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.sample.metadata import SamplingMetadata

    greedy = sampling["temperature"] < 1e-5
    top_p = None
    if sampling["top_p"] < 1:
        top_p = torch.full((requests,), sampling["top_p"], dtype=torch.float32, device="cuda")
    top_k = None
    if 0 < sampling["top_k"] < vocab:
        top_k = torch.full((requests,), sampling["top_k"], dtype=torch.int32, device="cuda")
    penalties = torch.ones(requests, dtype=torch.float32, device="cuda")
    return SamplingMetadata(
        temperature=(
            None
            if greedy
            else torch.full(
                (requests,), sampling["temperature"], dtype=torch.float32, device="cuda"
            )
        ),
        all_greedy=greedy,
        all_random=not greedy,
        top_p=top_p,
        top_k=top_k,
        generators={},
        max_num_logprobs=sampling["logprobs"],
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=penalties,
        presence_penalties=penalties,
        repetition_penalties=penalties,
        output_token_ids=[[] for _ in range(requests)],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


def get_directory_to_launch_ms(host_profile) -> dict[str, float]:
    """Each launch kind's host-issue milliseconds (an op directory, or `inductor_kernel`), from the
    `launch,vllm,<kind> call` rows of the host profile, the default calibration's where it lacks
    one.
    """
    from ultrasim.frontend.host_cost import launch_kind

    default_host_profile = host_profile.default_host_profile
    rows = {}
    for values in (
        default_host_profile.values if default_host_profile is not None else {},
        host_profile.values,
    ):
        for (category, framework, unit), value_ns in values.items():
            kind = launch_kind(unit)
            if (category, framework) == ("launch", "vllm") and kind is not None:
                rows[kind] = value_ns / 1e6
    return rows


def get_op_call_mode(item: OpCall, is_decode_only: bool, is_eager: bool) -> str:
    """The column a call's device time reads under vLLM's CUDA-graph policy: kernel-only for each
    call launched outside a graph, the host's issue charged by `issue_bound_ms` (every call of an
    eager step, a graph step's call outside its graph such as vLLM's sampler, and a splitting op
    of a graph step with prefills, which vLLM's piecewise graphs leave outside); graph-replay for
    every other call."""
    is_outside_graph = not is_decode_only and item.op_directory in SPLITTING_OP_DIRECTORIES
    if is_eager or item.is_eager or is_outside_graph:
        return "kernel_only"
    return GRAPH_MODE


@dataclass
class StepOpCallPricer:
    """Prices a serving step's op calls: each call's device time on its GPU (`OpCallPricer`) in its
    mode (`get_op_call_mode`), and the host's time to issue it (`issue_ms`), from the launch rows of
    `host_profile` (`get_directory_to_launch_ms`) a directory, a fused Inductor kernel's
    `inductor_kernel` row a kernel."""

    op_call_pricer: OpCallPricer
    # the engine's `HostProfile`, bound before the first issue is priced
    host_profile: object = None

    @functools.cached_property
    def _launch_rows(self) -> dict[str, float]:
        return get_directory_to_launch_ms(self.host_profile)

    def price_device_ms(
        self, item: OpCall, tokens: int, request_count: int, is_decode_only: bool, is_eager: bool
    ) -> tuple[float, int, str, str]:
        """(ms, kernels, mode, pricing label) of the call `item` at a step of `tokens` and
        `requests`."""
        mode = get_op_call_mode(item, is_decode_only, is_eager)
        ms, kernels, label = self.op_call_pricer.price(
            item.op_directory,
            format_op_call_key(item.key),
            tokens,
            request_count,
            item.flops,
            item.moved_bytes,
            mode,
        )
        return ms, kernels, mode, label

    def issue_ms(self, item: OpCall, kernels: int) -> float:
        """The host's time to issue the call `item` of `kernels` kernels: a fused Inductor kernel's
        `inductor_kernel` row a kernel, another call its directory's row; a call no row times the
        highest row of one call, erring slow. A row the host profile does not measure, its
        the default calibration's or none, is recorded in its `unmeasured` (`HostProfile.row_ns`).
        """
        rows = self._launch_rows
        is_compiled = item.is_compiled and "inductor_kernel" in rows
        kind = "inductor_kernel" if is_compiled else item.op_directory
        key = ("launch", "vllm", f"{kind} call")
        if not self.host_profile.calibrated or key not in self.host_profile.values:
            self.host_profile.unmeasured.add("host " + " ".join(key))
        if is_compiled:
            return rows["inductor_kernel"] * kernels
        if item.op_directory in rows:
            return rows[item.op_directory]
        call_rows = [ms for row, ms in rows.items() if row != "inductor_kernel"]
        return max(call_rows) * (kernels if item.is_compiled else 1)


def issue_bound_ms(issue_device_ms: list[tuple[float, float]]) -> list[float]:
    """Each operator's charge in one in-order stream that the host issues call by call from a synced
    start (sync scheduling): its device time plus the device's wait for the host. The host-issue
    law, a kernel at max(its issue, its device predecessor), applied before the rows aggregate."""
    host_ms = device_end_ms = 0.0
    charges = []
    for issue_ms, device_ms in issue_device_ms:
        host_ms += issue_ms
        start_ms = max(host_ms, device_end_ms)
        charges.append(start_ms + device_ms - device_end_ms)
        device_end_ms = start_ms + device_ms
    return charges


def traced_rows(
    sequence: list[OpCall | Collective],
    pricer: StepOpCallPricer,
    step: StepShape,
    is_eager: bool,
    parallelism: Parallelism,
    *,
    eager_kernel_gap_ns: float,
) -> tuple[list[Row], list[tuple[OpCall, float, str]], int, dict[str, float]]:
    """The step `step` as rows: the calls' time up to each collective in one row with that
    collective, each call launched outside a graph (its mode kernel-only, `get_op_call_mode`) its
    device time plus the device's wait for the host's issue (`issue_bound_ms`; a graph replay's
    calls issued at no host cost, so the host issues the rest while the graph runs); with each
    call's priced milliseconds and pricing label, the kernels the step launches inside its CUDA
    graphs, which the caller charges the graph gap on, and the priced milliseconds at each label of
    the all-reduce input copies (`input_copy_ns`). A kernel-only point times its kernels back to
    back, so each kernel launched outside a graph also waits `eager_kernel_gap_ns` on the device,
    inside its call's device time."""
    rows = []
    timed = []
    copy_label_to_ms: dict[str, float] = collections.Counter()
    graph_kernels = 0
    compute_ms = 0.0
    request_count = step.decodes + len(step.prefills)
    calls = [item for item in sequence if isinstance(item, OpCall)]
    reads = [
        pricer.price_device_ms(item, step.tokens, request_count, step.decode_only, is_eager)
        for item in calls
    ]
    device_ms = [
        _gapped_ms(ms, mode, kernels, eager_kernel_gap_ns) for ms, kernels, mode, _ in reads
    ]
    charges_ms = device_ms
    if any(mode == "kernel_only" for _, _, mode, _ in reads):
        issued = [
            (pricer.issue_ms(item, kernels) if mode == "kernel_only" else 0.0, ms)
            for item, (_, kernels, mode, _), ms in zip(calls, reads, device_ms)
        ]
        charges_ms = issue_bound_ms(issued)
    position = 0
    for item in sequence:
        if isinstance(item, OpCall):
            ms, kernels, mode, label = reads[position]
            if mode == GRAPH_MODE:
                graph_kernels += kernels
            timed.append((item, ms, label))
            compute_ms += charges_ms[position]
            position += 1
            continue
        all_reduce = item.kind == CollectiveKind.ALL_REDUCE
        rows.append(
            Row(
                item.module.rsplit(".", 1)[-1],
                round(compute_ms * 1e6),
                item.kind,
                item.bytes,
                all_reduce,
                (
                    input_copy_ns(
                        pricer,
                        item.bytes,
                        step.tokens,
                        request_count,
                        eager_kernel_gap_ns,
                        copy_label_to_ms,
                    )
                    if all_reduce and is_eager
                    else 0
                ),
            )
        )
        compute_ms = 0.0
    if compute_ms:
        rows.append(Row("tail", round(compute_ms * 1e6)))
    return rows, timed, graph_kernels, dict(copy_label_to_ms)


def _gapped_ms(ms: float, mode: str, kernels: int, eager_kernel_gap_ns: float) -> float:
    """A table read's device milliseconds: a kernel-only point's with `eager_kernel_gap_ns` before
    each of its `kernels` (`traced_rows`), any other's as read."""
    return ms + eager_kernel_gap_ns * kernels / 1e6 if mode == "kernel_only" else ms


def input_copy_ns(
    pricer: StepOpCallPricer,
    all_reduce_bytes: int,
    tokens: int,
    request_count: int,
    eager_kernel_gap_ns: float,
    label_to_ms: collections.Counter,
) -> int:
    """The device time of the copy vLLM's custom all-reduce makes of its input into its IPC buffer
    outside a CUDA graph (`CustomAllreduce.all_reduce(registered=False)`, one `cudaMemcpyAsync`),
    which its table row, taken in a CUDA graph on registered buffers, does not hold: torch's
    `copy_` between two dense byte tensors of the call's bytes, which torch runs as that same
    memcpy, priced kernel-only at the step of `tokens` and `request_count`, so its points are one
    line over the tokens, with the eager gap before it; its priced milliseconds are added to
    `label_to_ms` at its label."""
    tensor = ("tensor", "uint8", (all_reduce_bytes,), (1,))
    ms, kernels, label = pricer.op_call_pricer.price(
        "aten.copy_",
        format_op_call_key(("copy_.default", (tensor, tensor), ())),
        tokens,
        request_count,
        0,
        2 * all_reduce_bytes,
        "kernel_only",
    )
    label_to_ms[label] += ms
    return round(_gapped_ms(ms, "kernel_only", kernels, eager_kernel_gap_ns) * 1e6)


# A step's lanes: its compute on the stream, which a wait rejoins; its collectives on the
# tensor-parallel communicator's lane.
_STREAM = HardwareResource(HardwareKind.GPU, 0)
_COMMUNICATOR = HardwareResource(HardwareKind.GPU, 1)


def build_op_graph(rows: list[Row], parallelism: Parallelism) -> OpGraphBytes:
    """Every rank's operations: each row's compute, then its collective over the rank's
    tensor-parallel group, launched and waited for before the next row; a collective of no bytes or
    over one rank is none."""
    tensor_parallel, world_size = parallelism.tensor_parallel, parallelism.world_size
    builder = OpGraphBuilder(world_size)
    for first in range(0, world_size, tensor_parallel):
        group = tuple(range(first, min(first + tensor_parallel, world_size)))
        calls = {
            index: builder.add_collective(
                row.kind,
                max(row.bytes, issue_floor_bytes),
                group,
                uses_vllm_all_reduce=row.uses_vllm_all_reduce,
                custom_input_copy_ns=row.custom_input_copy_ns or None,
            )
            for index, row in enumerate(rows)
            if row.kind is not None and row.bytes >= 1 and len(group) >= 2
        }
        for rank in group:
            stream: list[int] = []
            for index, row in enumerate(rows):
                name = f"{row.name}_{index}_forward_step0"
                stream = [builder.add_compute(rank, name, _STREAM, row.compute_ns, after=stream)]
                if index not in calls:
                    continue
                launch = builder.add_launch(
                    rank, f"{name}_comm", _COMMUNICATOR, calls[index], after=stream
                )
                stream = [builder.add_wait(rank, f"{name}_wait", _STREAM, [launch], after=[launch])]
    return builder.build()
