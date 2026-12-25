# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""vLLM's serving step recorded once at a symbolic token count `T`, over the `T` a symbolic
region serves, and its head once a batch size; classified and fused once, and read at a step's
`T` where a reader asks (lazy concretization).

    symbol_domain = symbolic_domain(model)
    guard_evaluator = GuardEvaluator(symbol_domain)
    body = symbolic_body(model, guard_evaluator, DispatchCache())
    at_129 = symbolic_tracing.bind(body, symbol_domain, 129)  # `traced`'s forward at T=129

    step = SymbolicStep(model)      # what `TracedModel(..., enable_symbolic_tracing=True)` holds
    sequence = step.sequence(StepShape(129, 1, 64, ((128, 0),)))  # `sequence` at T=129, R=2

The symbolic body is the forward of `TracedModel.traced` (before the logits) under the symbolic
recorder: `T` enters only at the two `torch.zeros(T)` inputs and at
`set_forward_context(num_tokens=T)`, and the guard evaluator decides every guard over the domain.
The head is the logits and the sampler of `traced` at R requests, R = decodes + prefills: recorded
concretely at R by a recorder continuing the body's (`symbolic_tracing.Cut`), on a fresh (R, H)
tensor standing for the body's hidden states `hidden[:R]`, so its storage ids, waits and live bytes
go on from the body's. Each reads the traced model's model, fake mode, config and capture sizes,
and changes none of them.

The symbolic trace is the body's operators, classified once (`TracedModel.classified_operations`),
and each head's after them, fused once a request count (`fused_runs`): every size in it a node of
`T` or a plain number. Its classify and fuse compare sizes as decided sizes (`_DecidedSize`): each
comparison decided over the domain, or, inside one operator's classify or one fuse, forked into
the two sub-domains it splits, the results joined into one value (`where`) a field; an op, a
flag or a fused group that differs between the two is refused `branch`. An op call's key holds its
recorded arguments' sizes as nodes, read at the step's `T`; an attention call's key, flops and
bytes are the step's `AttentionShape`'s, read at use (`attention_unit`).
"""

from __future__ import annotations

import dataclasses
import operator
import sys
import time
from typing import TYPE_CHECKING, Callable, NamedTuple, TypeVar

from ultrasim.frontend import symbolic, symbolic_tracing, tracing
from ultrasim.frontend.compute_modeling import inductor
from ultrasim.frontend.compute_modeling.op_registry import get_op_class
from ultrasim.frontend.compute_modeling.pricing import (
    OpCall,
    get_op_call_key,
    get_op_directory_name,
    get_recorded_op_name,
)
from ultrasim.frontend.size_node import DispatchCache, GuardEvaluator, symbolic_sizes
from ultrasim.frontend.symbolic import Node, SymbolDomain, SymbolicRefusal, T

from . import step as vllm_step

if TYPE_CHECKING:
    from .step import StepShape, TracedModel

HiddenRead = TypeVar("HiddenRead")
# the most paths one forked evaluation (`_Forking`) takes before it refuses
forked_paths_limit = 256


def symbolic_domain(model: TracedModel) -> SymbolDomain:
    """The `T` a symbolic region serves: every captured size of at least 2, then every `T` past the
    largest captured size up to the scheduler's `max_num_batched_tokens`. These are the token
    counts `step_shape` pads a step of at least 2 tokens to."""
    captures = model.capture_sizes
    largest = max(captures, default=1)
    most = model.config.scheduler_config.max_num_batched_tokens
    return SymbolDomain(
        sorted({size for size in captures if size >= 2} | set(range(largest + 1, most + 1)))
    )


def _symbolic_forward(
    model: TracedModel,
    guard_evaluator: GuardEvaluator,
    read_hidden: Callable[..., HiddenRead],
    dispatch_cache: DispatchCache,
) -> tuple[tracing.Trace, HiddenRead]:
    """The symbolic recording of `model`'s forward at `T`, and `read_hidden` of its hidden
    states, taken inside the recording where the forward returns, torch's fake dispatch cache on
    `dispatch_cache`. Duplicates the forward of `TracedModel.traced`."""
    import torch
    from vllm.forward_context import set_forward_context

    with (
        model.fake_mode,
        symbolic_tracing.record(world_size=model.tensor_parallel, device="cuda") as recording,
        symbolic_sizes(model.fake_mode, guard_evaluator, dispatch_cache) as tokens,
        set_forward_context(None, model.config, num_tokens=tokens),
    ):
        # vLLM's runner hands the token ids over as int32, which its embedding casts to int64
        input_ids = torch.zeros(tokens, dtype=torch.int32, device="cuda")
        positions = torch.zeros(tokens, dtype=torch.long, device="cuda")
        hidden_read = read_hidden(model.model(input_ids=input_ids, positions=positions))
    return recording, hidden_read


def symbolic_body(
    model: TracedModel, guard_evaluator: GuardEvaluator, dispatch_cache: DispatchCache
) -> tracing.Trace:
    """The symbolic recording of `model`'s forward at `T`, every guard decided by
    `guard_evaluator` over its symbol domain, torch's fake dispatch cache on `dispatch_cache`."""
    recording, _ = _symbolic_forward(model, guard_evaluator, lambda hidden: None, dispatch_cache)
    return recording


def symbolic_head(model: TracedModel, cut: symbolic_tracing.Cut, requests: int) -> list:
    """The head's operations at `requests` requests, continuing the body's recording at `cut`.
    Duplicates the head of `TracedModel.traced` without drafts."""
    from vllm.forward_context import set_forward_context

    from .step import sampling_metadata

    with (
        model.fake_mode,
        symbolic_tracing.record(
            world_size=model.tensor_parallel, device="cuda", cut=cut
        ) as recording,
        set_forward_context(None, model.config, num_tokens=requests),
    ):
        hidden = symbolic_tracing.head_input_stand_in(cut, requests)
        logits = model.model.compute_logits(hidden)
        model.model.sampler(logits, sampling_metadata(requests, model.sampling, model._vocab()))
    return recording.operations[len(cut.operations) :]


class _DomainWork(NamedTuple):
    """A symbol domain's work counters (`SymbolDomain`), or the work between two readings of
    them."""

    decide_calls: int
    decided_conditions: int
    decide_memo_hits: int
    evaluated_nodes: int

    @classmethod
    def read(cls, symbol_domain: SymbolDomain) -> _DomainWork:
        """`symbol_domain`'s counters now."""
        return cls(
            symbol_domain.decide_calls,
            symbol_domain.decided_conditions,
            symbol_domain.decide_memo_hits,
            symbol_domain.evaluated_nodes,
        )

    def since(self, before: _DomainWork) -> _DomainWork:
        """The work done from `before` to this reading."""
        return _DomainWork(*(now - then for now, then in zip(self, before)))


def _node_count(operations) -> int:
    """The nodes of the size DAG under `operations`, each counted once."""
    found: dict[int, Node] = {}

    def collect(value):
        if isinstance(value, Node):
            found[value.serial] = value
        return value

    for operation in operations:
        symbolic_tracing._sizes_mapped(operation, collect)
    stack = list(found.values())
    while stack:
        for operand in stack.pop().operands:
            if isinstance(operand, Node) and operand.serial not in found:
                found[operand.serial] = operand
                stack.append(operand)
    return len(found)


def _site() -> str:
    """The first frame outside this file, as `path:line function`."""
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename == __file__:
        frame = frame.f_back
    if frame is None:
        return "symbolic_step"
    return f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno} {frame.f_code.co_name}"


class _Mixed(BaseException):
    """A comparison mixed over a forked evaluation's sub-domain: the evaluation forks on it. A
    `BaseException`, so the classify code's own handlers never catch it."""

    def __init__(self, condition: Node) -> None:
        super().__init__()
        self.condition = condition


class _Decider:
    """How the decided sizes compare: over `symbol_domain`, inside the sub-domain where each
    outcome `script` assumes holds; a comparison mixed there forks (`_Mixed`) when `is_forking`,
    else refuses `branch`."""

    def __init__(
        self,
        symbol_domain: SymbolDomain,
        is_forking: bool,
        script: tuple[tuple[Node, bool], ...] = (),
    ) -> None:
        self.symbol_domain = symbol_domain
        self.is_forking = is_forking
        self.script = script
        self.depth = 0
        # where the sub-domain does not hold (None: it is the whole domain)
        self.outside: Node | None = None
        # the first position of the sub-domain, at which a decided size hashes
        self.first_position = 0

    def decide(self, condition) -> bool:
        if not isinstance(condition, Node):
            return bool(condition)
        outcome = self._outcome(condition)
        if outcome is not None:
            return outcome
        if self.depth < len(self.script):
            scripted, outcome = self.script[self.depth]
            if scripted is not condition:
                raise RuntimeError(
                    f"a forked evaluation asked {condition} where it asked {scripted}"
                )
            self.depth += 1
            self._assume(condition if outcome else symbolic.not_(condition))
            return outcome
        if self.is_forking:
            raise _Mixed(condition)
        return self.symbol_domain.decide(condition, _site())

    def _outcome(self, condition: Node) -> bool | None:
        """`condition`'s one outcome inside the sub-domain, None when it is mixed there."""
        claims = ((condition, True), (symbolic.not_(condition), False))
        for claim, outcome in claims:
            asked = claim if self.outside is None else symbolic.or_(self.outside, claim)
            try:
                if self.symbol_domain.decide(asked, "symbolic_step"):
                    return outcome
            except SymbolicRefusal:
                if self.outside is None:
                    return None
        return None

    def _assume(self, claim: Node) -> None:
        missed = symbolic.not_(claim)
        self.outside = missed if self.outside is None else symbolic.or_(self.outside, missed)
        self.first_position = self.symbol_domain.values(self.outside).index(False)


# the deciders of the decided sizes, innermost last
_deciders: list[_Decider] = []


class _Deciding:
    """`decider` the decided sizes compare by while the block runs."""

    def __init__(self, decider: _Decider) -> None:
        self.decider = decider

    def __enter__(self) -> _Decider:
        _deciders.append(self.decider)
        return self.decider

    def __exit__(self, *exception) -> None:
        _deciders.pop()


def _decider() -> _Decider:
    if not _deciders:
        raise TypeError("a decided size is compared outside the symbolic trace's classify")
    return _deciders[-1]


def _operand(value):
    if isinstance(value, _DecidedSize):
        return value.node
    if isinstance(value, (Node, int, float)):
        return value
    return NotImplemented


def _is_decided(value):
    return _DecidedSize(value) if isinstance(value, Node) else value


def _binary(function: Callable, is_reflected: bool = False) -> Callable:
    def method(self, other):
        operand = _operand(other)
        if operand is NotImplemented:
            return NotImplemented
        if is_reflected:
            return _is_decided(function(operand, self.node))
        return _is_decided(function(self.node, operand))

    return method


def _comparison(function: Callable) -> Callable:
    def method(self, other):
        operand = _operand(other)
        if operand is NotImplemented:
            return NotImplemented
        return _decider().decide(function(self.node, operand))

    return method


class _DecidedSize:
    """A size node of the symbolic trace as its classify and fuse read it: its arithmetic builds
    nodes, its truth value and each comparison are decided by the innermost decider
    (`_Decider`), a decided size hashes at the decider's first `T` (so two sizes equal over its
    sub-domain hash alike), and a conversion to a plain number refuses `specialization` unless it
    has one value over the domain."""

    __slots__ = ("node",)

    def __init__(self, node: Node) -> None:
        self.node = node

    def __repr__(self) -> str:
        return f"_DecidedSize({self.node!r})"

    def __bool__(self) -> bool:
        return _decider().decide(symbolic.ne(self.node, 0))

    def __hash__(self) -> int:
        decider = _decider()
        return hash(decider.symbol_domain.value_at_position(self.node, decider.first_position))

    def __neg__(self):
        return _is_decided(-self.node)

    def __abs__(self):
        return _is_decided(symbolic.abs_(self.node))

    def __ceil__(self):
        return _is_decided(symbolic.ceil(self.node))

    def __floor__(self):
        return _is_decided(symbolic.floor(self.node))

    def __trunc__(self):
        return _is_decided(symbolic.int_(self.node))

    def __round__(self, ndigits=None):
        """Python's `round` to an integer: half to even."""
        if ndigits is not None:
            raise SymbolicRefusal("unsupported", self.node, _site(), detail="round to digits")
        whole = symbolic.floor(self.node)
        fraction = self.node - whole
        half_up = symbolic.where(symbolic.eq(fraction, 0.5), whole % 2, 0)
        return _is_decided(whole + symbolic.where(symbolic.gt(fraction, 0.5), 1, half_up))

    def _plain(self, convert: Callable):
        symbol_domain = _decider().symbol_domain
        value = symbol_domain.constant(self.node)
        if value is None:
            raise SymbolicRefusal(
                "specialization",
                self.node,
                _site(),
                witnesses=symbol_domain.change_witnesses(self.node),
            )
        return convert(value)

    def __int__(self) -> int:
        return self._plain(int)

    def __index__(self) -> int:
        return self._plain(operator.index)

    def __float__(self) -> float:
        return self._plain(float)


for _name, _function in (
    ("add", operator.add),
    ("sub", operator.sub),
    ("mul", operator.mul),
    ("floordiv", operator.floordiv),
    ("mod", operator.mod),
    ("truediv", operator.truediv),
    ("pow", operator.pow),
):
    setattr(_DecidedSize, f"__{_name}__", _binary(_function))
    setattr(_DecidedSize, f"__r{_name}__", _binary(_function, is_reflected=True))
for _name, _function in (
    ("lt", symbolic.lt),
    ("le", symbolic.le),
    ("gt", symbolic.gt),
    ("ge", symbolic.ge),
    ("eq", symbolic.eq),
    ("ne", symbolic.ne),
):
    setattr(_DecidedSize, f"__{_name}__", _comparison(_function))


def _node_value(value):
    return value.node if isinstance(value, _DecidedSize) else value


def _wrapped(operation: tracing.Operation) -> tracing.Operation:
    """`operation` with each node in it a decided size."""
    return symbolic_tracing._sizes_mapped(operation, _is_decided)


class _Forking:
    """The symbolic trace's `evaluate` (`TracedModel.classified_operations`): `function(*arguments)`
    over `symbol_domain`, run again on each side of a comparison mixed inside its sub-domain, the
    two results joined (`joined`). `forks` counts the comparisons it forked on."""

    def __init__(self, symbol_domain: SymbolDomain) -> None:
        self.symbol_domain = symbol_domain
        self.forks = 0

    def __call__(self, function: Callable, *arguments):
        paths = []

        def evaluated(script):
            paths.append(script)
            if len(paths) > forked_paths_limit:
                raise SymbolicRefusal(
                    "branch",
                    script[-1][0],
                    _site(),
                    detail=f"{getattr(function, '__name__', function)} forks past "
                    f"{forked_paths_limit} paths",
                )
            with _Deciding(_Decider(self.symbol_domain, True, script)):
                try:
                    return function(*arguments)
                except _Mixed as mixed:
                    condition = mixed.condition
            self.forks += 1
            on = evaluated((*script, (condition, True)))
            off = evaluated((*script, (condition, False)))
            return self.joined(condition, on, off)

        return evaluated(())

    def joined(self, condition: Node, on, off):
        """`on` where `condition` holds and `off` where it does not, as one value: each number a
        `where` node; a tuple, list, dict or dataclass part by part; anything else equal on both
        sides, else refused `branch`."""
        if on is off or _node_value(on) is _node_value(off):
            return on
        if _is_numeric(on) and _is_numeric(off):
            return _is_decided(symbolic.where(condition, _node_value(on), _node_value(off)))
        if type(on) is not type(off):
            raise self._changed(condition, on, off)
        if isinstance(on, (tuple, list, dict)) or dataclasses.is_dataclass(on):
            return self._joined_parts(condition, on, off)
        if on == off:
            return on
        raise self._changed(condition, on, off)

    def _joined_parts(self, condition: Node, on, off):
        kind = type(on)
        if dataclasses.is_dataclass(on):
            names = [field.name for field in dataclasses.fields(kind) if field.init]
            parts = {
                name: self.joined(condition, getattr(on, name), getattr(off, name))
                for name in names
            }
            return dataclasses.replace(on, **parts)
        if len(on) != len(off) or (kind is dict and list(on) != list(off)):
            raise self._changed(condition, on, off)
        if kind is dict:
            return {key: self.joined(condition, on[key], off[key]) for key in on}
        items = [self.joined(condition, one, other) for one, other in zip(on, off)]
        if kind is list:
            return items
        return kind(*items) if hasattr(kind, "_fields") else tuple(items)

    def _changed(self, condition: Node, on, off) -> SymbolicRefusal:
        return SymbolicRefusal(
            "branch",
            condition,
            _site(),
            witnesses=self.symbol_domain.change_witnesses(condition) or (),
            detail=f"{on!r} where it holds, {off!r} where it does not",
        )


def _is_numeric(value) -> bool:
    return isinstance(value, (_DecidedSize, Node)) or type(value) in (int, float)


@dataclasses.dataclass(frozen=True)
class _AttentionAtUse:
    """An attention call's key in the symbolic trace: its op class (`attention_batch`,
    `calculate_flops_and_bytes`), its key less the step's attention work
    (`step.build_layer_call_key`) and its layer's features; its work, flops and bytes are read at
    use from the step's `AttentionShape`."""

    op: type
    key: tuple
    layer_features: tuple


def attention_unit(
    model: TracedModel,
    operation,
    name: str,
    module,
    is_outside_graph: bool,
    is_reduction: bool,
    elements,
) -> OpCall:
    """`TracedModel._unit` of an attention call in the symbolic trace: its key, flops and bytes
    read at use (`_AttentionAtUse`), its tensors and flags as traced. Every attention op is a
    splitting op (`step.SPLITTING_OP_DIRECTORIES`), so a fused group ends at it at every step."""
    op_name = get_recorded_op_name(operation)
    op = get_op_class(op_name)
    layer_features = op.get_layer_features(module, model.step_facts)
    at_use = _AttentionAtUse(
        op,
        vllm_step.build_layer_call_key(get_op_call_key(operation), layer_features),
        tuple(sorted(layer_features.items())),
    )
    reads, writes = vllm_step.call_tensors((operation,))
    return OpCall(
        get_op_directory_name(op_name),
        at_use,
        0,
        0,
        name,
        is_outside_graph,
        reads,
        writes,
        pointwise_sources=inductor.pointwise_sources((operation,)),
        is_reduction=is_reduction,
        output_elements=elements,
    )


def shared_expert_operations(model: TracedModel, layer, source) -> tuple[list, int]:
    """`TracedModel._shared_expert_operations` of an input of `T` rows: the shared expert traced
    under the symbolic recorder, each size a decided size. An input of other symbolic sizes
    refuses `unsupported`."""
    import torch

    rows, *inner = source.shape
    if not (isinstance(rows, _DecidedSize) and rows.node is T) or not all(
        isinstance(size, int) for size in inner
    ):
        raise SymbolicRefusal(
            "unsupported",
            _node_value(rows),
            _site(),
            detail=f"a shared expert input of shape {source.shape}",
        )
    symbol_domain = model.symbolic_step.symbol_domain
    with (
        model.fake_mode,
        symbolic_tracing.record(world_size=model.tensor_parallel, device="cuda") as nested,
        symbolic_sizes(model.fake_mode, GuardEvaluator(symbol_domain), DispatchCache()) as tokens,
    ):
        hidden = torch.empty((tokens, *inner), dtype=source.dtype, device="cuda")
        ((input_storage, _, _),) = tracing._active_recorder().tensors(hidden)
        layer._shared_experts(hidden)
    return [_wrapped(operation) for operation in nested.operations], input_storage


class _StepReading:
    """One step's reads of the symbolic trace (lazy concretization): a node at the step's `T`, an
    attention call's key, flops and bytes once a call from the step's `AttentionShape`."""

    def __init__(self, symbolic_step: SymbolicStep, step: StepShape) -> None:
        from .trace import AttentionShape

        self.symbol_domain = symbolic_step.symbol_domain
        self.position = self.symbol_domain.position(step.tokens)
        self.attention_shape = AttentionShape(
            step.decodes, step.kv_tokens, step.prefills, step.decode_query_tokens
        )
        self.attention_reads: dict[int, tuple] = {}

    def value(self, operand):
        return self.symbol_domain.value_at_position(operand, self.position)

    def read(self, value):
        return symbolic_tracing._sizes_mapped(value, self.value)

    def attention(self, at_use: _AttentionAtUse) -> tuple:
        """(key, flops, bytes) of the attention call `at_use` at the step."""
        found = self.attention_reads.get(id(at_use))
        if found is None:
            batch = vllm_step.build_attention_batch(at_use.op, self.attention_shape)
            flops, moved = at_use.op.calculate_flops_and_bytes(dict(at_use.layer_features), batch)
            key = self.read(at_use.key) + (("attention_batch", tuple(sorted(batch.items()))),)
            found = self.attention_reads[id(at_use)] = (key, flops, moved)
        return found


def _template_field(name: str) -> property:
    return property(lambda self: getattr(self._template, name))


def _read_field(name: str) -> property:
    return property(lambda self: self._reading.read(getattr(self._template, name)))


def _build_attention_or_read_field(name: str, position: int) -> property:
    """A field of an op call read at the step: an attention call's from the step's work
    (`_StepReading.attention`, its `position`), another's at the step's `T`."""

    def read(self):
        key = self._template.key
        if isinstance(key, _AttentionAtUse):
            return self._reading.attention(key)[position]
        return self._reading.read(getattr(self._template, name))

    return property(read)


class _Read:
    """An item of the symbolic trace read at one step: each field at the step's `T` when a reader
    asks for it, equal to the concrete item of equal fields."""

    def __init__(self, template, reading: _StepReading) -> None:
        object.__setattr__(self, "_template", template)
        object.__setattr__(self, "_reading", reading)

    def __eq__(self, other) -> bool:
        kind = self._kind
        if not isinstance(other, kind):
            return NotImplemented
        return all(
            getattr(self, field.name) == getattr(other, field.name)
            for field in dataclasses.fields(kind)
        )

    __hash__ = None


class _OpCallRead(_Read, OpCall):
    _kind = OpCall
    op_directory = _template_field("op_directory")
    key = _build_attention_or_read_field("key", 0)
    flops = _build_attention_or_read_field("flops", 1)
    moved_bytes = _build_attention_or_read_field("moved_bytes", 2)
    module = _template_field("module")
    is_eager = _template_field("is_eager")
    is_compiled = _template_field("is_compiled")
    is_reduction = _template_field("is_reduction")
    reads = _read_field("reads")
    writes = _read_field("writes")
    pointwise_sources = _read_field("pointwise_sources")
    output_elements = _read_field("output_elements")


class _CollectiveRead(_Read, vllm_step.Collective):
    _kind = vllm_step.Collective
    kind = _template_field("kind")
    module = _template_field("module")
    bytes = _read_field("bytes")
    reads = _read_field("reads")


def _templates(items: list) -> list:
    """`items` with each decided size its node."""
    return [symbolic_tracing._sizes_mapped(item, _node_value) for item in items]


class SymbolicStep:
    """A traced model's steps from one symbolic forward: the body, recorded and classified at the
    first step it serves, a head a request count, and the symbolic trace of each request count
    (`classified`, `sequence`), each kept for the model's life (no store outlives it).

    Its region (`does_serve`) is a step of at least 2 tokens at the model's own sampling without the
    memory table; a step of 1 token (vLLM's embedding decides on `T == 1`), the memory table and
    any other sampling are the concrete trace's. A served step whose `T` is outside the domain
    refuses `domain`.

    The head runs under `set_forward_context(num_tokens=R)`, the concrete head under the step's
    `T`. vLLM 0.18.1's `set_forward_context` reads `num_tokens` into its data-parallel metadata
    when data parallel is above 1 (for a model not known dense), into a default `BatchDescriptor`
    only when given a CUDA-graph runtime mode, and into its batch-size timing only with attention
    metadata. The head passes neither, so at data parallel 1 it records the same at R as at `T`;
    data parallel above 1 refuses `unsupported` here."""

    def __init__(self, model: TracedModel) -> None:
        data_parallel = model.config.parallel_config.data_parallel_size
        if data_parallel > 1:
            raise SymbolicRefusal(
                "unsupported",
                T,
                "SymbolicStep",
                detail=f"data parallel {data_parallel}: the forward context reads num_tokens",
            )
        self.model = model
        self.symbol_domain = symbolic_domain(model)
        self._body: tuple[tracing.Trace, symbolic_tracing.Cut] | None = None
        self.heads: dict[int, list] = {}
        self._head_seconds: dict[int, float] = {}
        # the body's operators, each size a decided size, and the shared expert's module paths
        # (`TracedModel.opaque_modules`, `native_modules`) they hold
        self._body_operators: list | None = None
        self.opaque_modules: frozenset[str] = frozenset()
        self.native_modules: frozenset[str] = frozenset()
        # (classified, fused) symbolic trace a request count
        self._traces: dict[int, tuple[list, list]] = {}

    def does_serve(self, step: StepShape, sampling: dict) -> bool:
        return step.tokens >= 2 and sampling is self.model.sampling

    def _traced_body(self) -> tuple[tracing.Trace, symbolic_tracing.Cut]:
        if self._body is None:
            self.model.enter_served_state()
            symbol_domain = self.symbol_domain
            before = _DomainWork.read(symbol_domain)
            dispatch_cache = DispatchCache()
            guard_evaluator = GuardEvaluator(symbol_domain)
            start = time.perf_counter()

            def trace_counters_line() -> str:
                work = _DomainWork.read(symbol_domain).since(before)
                return (
                    f"RUN symbolic trace seconds {time.perf_counter() - start:.2f} decisions "
                    f"{work.decide_calls} decided_conditions {work.decided_conditions} "
                    f"decide_memo_hits {work.decide_memo_hits} evaluated_nodes "
                    f"{work.evaluated_nodes} dispatch_cache_hits {dispatch_cache.hits} "
                    f"dispatch_cache_misses {dispatch_cache.misses} dispatch_cache_bypasses "
                    f"{dispatch_cache.bypasses} folded_sizes {guard_evaluator.folded_sizes}"
                )

            try:
                self._body = _symbolic_forward(
                    self.model, guard_evaluator, symbolic_tracing.cut, dispatch_cache
                )
            except SymbolicRefusal as refusal:
                print(
                    f"{trace_counters_line()} domain {len(symbol_domain.token_counts)} refusals 1 "
                    f"refusal {refusal}",
                    flush=True,
                )
                raise
            body, _ = self._body
            print(
                f"{trace_counters_line()} nodes {_node_count(body.operations)} operations "
                f"{len(body.operations)} domain {len(symbol_domain.token_counts)} refusals 0",
                flush=True,
            )
        return self._body

    def _head(self, requests: int) -> list:
        """The head's operations at `requests` requests, traced once."""
        head = self.heads.get(requests)
        if head is None:
            _, cut = self._traced_body()
            start = time.perf_counter()
            head = self.heads[requests] = symbolic_head(self.model, cut, requests)
            self._head_seconds[requests] = time.perf_counter() - start
        return head

    def traced(self, step: StepShape):
        """`TracedModel.traced` of `step` at the model's sampling without the memory table: the
        body and the head at its request count, bound at its tokens."""
        from .trace import AttentionShape

        body, _ = self._traced_body()
        head = self._head(step.decodes + len(step.prefills))
        workload = symbolic_tracing.bind(
            tracing.Trace(body.world_size, [*body.operations, *head]),
            self.symbol_domain,
            step.tokens,
        )
        attention_shape = AttentionShape(
            step.decodes, step.kv_tokens, step.prefills, step.decode_query_tokens
        )
        return workload, [(0, attention_shape)]

    def _classified(self, operations: list, evaluate: _Forking) -> list:
        """`TracedModel.classified_operations` of symbolic `operations`, each size decided."""
        with _Deciding(_Decider(self.symbol_domain, False)):
            return self.model.classified_operations(
                [_wrapped(operation) for operation in operations], [(0, None)], evaluate
            )

    def _body_classified(self) -> list:
        """The body's operators, classified once; the shared expert's module paths kept apart from
        the model's, which a concrete trace records afresh."""
        if self._body_operators is None:
            body, _ = self._traced_body()
            model = self.model
            start = time.perf_counter()
            evaluate = _Forking(self.symbol_domain)
            held = model.opaque_modules, model.native_modules
            model.opaque_modules, model.native_modules = set(), set()
            try:
                self._body_operators = self._classified(body.operations, evaluate)
                self.opaque_modules = frozenset(model.opaque_modules)
                self.native_modules = frozenset(model.native_modules)
            finally:
                model.opaque_modules, model.native_modules = held
            print(
                f"RUN symbolic classify seconds {time.perf_counter() - start:.2f} operators "
                f"{len(self._body_operators)} forks {evaluate.forks}",
                flush=True,
            )
        return self._body_operators

    def _trace(self, requests: int) -> tuple[list, list]:
        """The symbolic trace at `requests` requests: (classified, fused), built once."""
        found = self._traces.get(requests)
        if found is not None:
            return found
        body_operators = self._body_classified()
        body, _ = self._traced_body()
        head = self._head(requests)
        if body.operations[-1].module == head[0].module:
            raise SymbolicRefusal(
                "head-cut",
                T,
                "SymbolicStep",
                detail=f"the head's first call continues the body's {head[0].module} call",
            )
        model = self.model
        start = time.perf_counter()
        evaluate = _Forking(self.symbol_domain)
        classified = [*body_operators, *self._classified(head, evaluate)]
        classify_s = time.perf_counter() - start
        fused = classified
        if model.compiled:
            with _Deciding(_Decider(self.symbol_domain, False)):
                fused = evaluate(
                    vllm_step.fused_runs,
                    classified,
                    model.compiled_prefixes,
                    self.native_modules,
                    self.opaque_modules,
                )
        fuse_s = time.perf_counter() - start - classify_s
        found = self._traces[requests] = (_templates(classified), _templates(fused))
        print(
            f"RUN symbolic head requests {requests} seconds "
            f"{self._head_seconds[requests]:.2f} operations {len(head)} classify_ms "
            f"{classify_s * 1000:.1f} fuse_ms {fuse_s * 1000:.1f} "
            f"forks {evaluate.forks}",
            flush=True,
        )
        return found

    def _read(self, step: StepShape, fused: bool) -> list:
        reading = _StepReading(self, step)
        templates = self._trace(step.decodes + len(step.prefills))[fused]
        return [
            (
                _OpCallRead(item, reading)
                if isinstance(item, OpCall)
                else _CollectiveRead(item, reading)
            )
            for item in templates
        ]

    def classified(self, step: StepShape) -> list:
        """`TracedModel.classified` of `step`: the symbolic trace at its request count, read at its
        `T` (lazy concretization)."""
        return self._read(step, fused=False)

    def sequence(self, step: StepShape) -> list:
        """`TracedModel.sequence` of `step`: the fused symbolic trace at its request count, read
        at its `T` (lazy concretization)."""
        return self._read(step, fused=True)
