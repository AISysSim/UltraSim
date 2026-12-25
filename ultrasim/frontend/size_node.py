# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""torch's SymNode protocol over the symbolic size DAG (`symbolic`), and the symbolic size
scope a symbolic forward runs in.

    guard_evaluator = GuardEvaluator(symbolic.SymbolDomain(domain))
    with fake_mode, symbolic_sizes(fake_mode, guard_evaluator, DispatchCache()) as tokens:
        ids = torch.zeros(tokens, dtype=torch.int32, device="cuda")

A `SizeNode` is what a `torch.SymInt`, `SymFloat` or `SymBool` carries: one `symbolic` operand and
its Python type. It stores no value at any `T`. torch's arithmetic on it builds the DAG; every
question torch asks of it goes to the guard evaluator's symbol domain, which answers over the
whole domain or refuses (`SymbolicRefusal`), loud:

- a decision (`bool_`, the guards, `expect_true`, `statically_known_true`, the size-oblivious
  guard) is the condition's truth at every `T`; a condition mixed over the domain refuses `branch`;
- an integer, float, index or format conversion and `guard_int` answer a value that is one over
  the domain, and otherwise refuse `specialization`; hashing refuses `hash`, a hint read `hint`;
- `has_hint()` is True, so torch's C++ takes its guarded paths, which ask the symbol domain;
- `shape_env` is a shim that routes `_maybe_evaluate_static` and `evaluate_sym_node` to the
  symbol domain; a size's `expr` answers only its free symbols (`T`, a backed size, so torch's
  unbacked-symbol checks find none); any other attribute of these, or of the node, refuses
  `attribute` by name.

torch's `statically_known_true` reads `node.expr` and then calls the shape env inside an
`except Exception` that answers False: a refusal raised there is lost. So the decision is made where
torch reads a SymBool's `expr`, outside that handler, and `expr` is the decided bool.

The symbolic size scope turns torch's Python dispatcher on (symbolic sizes take torch's Python
decompositions) and runs torch's fake dispatch cache on a `DispatchCache` the scope owns, only for
the symbolic forward, and restores both after it. torch's cache logic stays torch's (its bypass
rules, its validation, its entry building and its output synthesis); the scope replaces three
things in it (pinned to torch 2.10.0's `fake_tensor.py` and `_fake_tensor_utils.py`):

- the key conversion of a SymInt (`_CacheKeyState.convert_sym_int`): a `SizeNode`'s SymInt enters
  the key as its expression's identity (`SizeKey`), with no ShapeEnv; nodes are hash-consed, so
  equal expressions are one key;
- the output conversion (`_CacheKeyState.convert_output`): an output size that is a `SizeNode`'s
  SymInt is stored in the entry as that SymInt and returned as is on a hit, an immutable
  expression of `T`;
- the cache's owner: `FakeTensorMode.cache` is the scope's `DispatchCache` while it is open, so
  no entry outlives the scope and no entry is shared with a concrete trace.

A hit is correct because every guard is a pure function of its expressions over the fixed symbol
domain: the same op on the same key expressions makes the same decisions with the same answers.
"""

import contextlib
import dataclasses
import os
import sys
from collections.abc import Iterator

import sympy
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._subclasses._fake_tensor_utils import _CacheKeyState
from torch._subclasses.fake_tensor import FakeTensorMode, _DispatchCacheBypassEntry

from ultrasim.frontend import symbolic
from ultrasim.frontend.symbolic import Node, Operand, SymbolDomain, SymbolicRefusal

_TORCH_DIRECTORY = os.path.dirname(torch.__file__) + os.sep
_STANDARD_DIRECTORY = os.path.dirname(os.__file__) + os.sep
_ADAPTER_FILES = frozenset(os.path.abspath(path) for path in (__file__, symbolic.__file__))


# Frames of the dispatch machinery outside torch: any mode's dispatch hook, and the recorder's call
# of the op, below which every question is torch's own on behalf of the op's caller.
_DISPATCH_FUNCTIONS = frozenset(("__torch_dispatch__", "__torch_function__"))
_RECORDER_CALL = (os.path.join("ultrasim", "frontend", "tracing.py"), "_run")


def _is_skipped(code) -> bool:
    filename = code.co_filename
    if filename.startswith(_TORCH_DIRECTORY) or filename.startswith("<"):
        return True
    if code.co_name in _DISPATCH_FUNCTIONS:
        return True
    if code.co_name == _RECORDER_CALL[1] and filename.endswith(_RECORDER_CALL[0]):
        return True
    if filename.startswith(_STANDARD_DIRECTORY) and "site-packages" not in filename:
        return True
    return os.path.abspath(filename) in _ADAPTER_FILES


def _short(filename: str) -> str:
    for marker in ("site-packages/", "dist-packages/"):
        index = filename.rfind(marker)
        if index >= 0:
            return filename[index + len(marker) :]
    for marker in ("/ultrasim/", "/tests/"):
        index = filename.rfind(marker)
        if index >= 0:
            return filename[index + 1 :]
    return os.path.basename(filename)


def call_site() -> str:
    """Where the asking code is: the first frame outside torch, the standard library, the dispatch
    machinery and this adapter, as `path:line function`."""
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if not _is_skipped(code):
            return f"{_short(code.co_filename)}:{frame.f_lineno} {code.co_name}"
        frame = frame.f_back
    return "<torch>"


class GuardEvaluator:
    """Evaluates every guard torch asks of a `SizeNode` (a decision or a conversion of a symbolic
    size) over the domain of one symbolic forward, with its symbol domain; open only inside its
    `symbolic_sizes` scope, outside which a guard refuses `escape`.

    `refused` raises each refusal; a census overrides it, and sets `does_count_calls` to have
    `called` see every node method and shim attribute asked, by name and site."""

    does_count_calls = False

    def __init__(self, symbol_domain: SymbolDomain) -> None:
        self.symbol_domain = symbol_domain
        self.open = False
        self.shape_env = ShapeEnvShim(self)
        self.folded_sizes = 0

    def called(self, name: str, site: str) -> None:
        """One node method or shim attribute asked at `site`; seen only with `does_count_calls`."""

    def refused(self, refusal: SymbolicRefusal):
        raise refusal

    def asked(self, name: str) -> None:
        if self.does_count_calls:
            self.called(name, call_site())
        if not self.open:
            self.refused(
                SymbolicRefusal(
                    "escape",
                    symbolic.T,
                    call_site(),
                    detail=f"{name} outside the symbolic size scope",
                )
            )

    def refuse(self, kind, expression: Operand, detail: str = "", witnesses=()):
        return self.refused(SymbolicRefusal(kind, expression, call_site(), witnesses, detail))

    def decide(self, condition: Operand, name: str) -> bool:
        if not isinstance(condition, Node):
            return bool(condition)
        try:
            return self.symbol_domain.decide(condition, "")
        except SymbolicRefusal as mixed:
            return self.refuse("branch", condition, name, mixed.witnesses)

    def single_value(self, value: Operand):
        """`value` when it is one over the domain, else None."""
        return self.symbol_domain.constant(value)


class ShapeEnvShim:
    """What a `SizeNode` answers as its `shape_env`: torch's static evaluation and node evaluation
    asked of the symbol domain; any other attribute refuses by name."""

    __slots__ = ("_guard_evaluator",)

    def __init__(self, guard_evaluator: GuardEvaluator) -> None:
        object.__setattr__(self, "_guard_evaluator", guard_evaluator)

    def _maybe_evaluate_static(self, expr, *args, **kwargs):
        """The expression's one value over the domain; a condition mixed over it refuses `branch`;
        a size of more than one value is not static (None)."""
        guard_evaluator = self._guard_evaluator
        guard_evaluator.asked("shape_env._maybe_evaluate_static")
        if isinstance(expr, (SizeNode, SizeExpression)):
            expr = expr.value
        value = guard_evaluator.single_value(expr)
        if value is None and all(
            type(v) is bool for v in guard_evaluator.symbol_domain.values(expr)
        ):
            return guard_evaluator.decide(expr, "shape_env._maybe_evaluate_static")
        return value

    def evaluate_sym_node(self, sym_node, size_oblivious=False, fallback_value=None):
        """A condition's decision; a size's specialization."""
        guard_evaluator = self._guard_evaluator
        guard_evaluator.asked("shape_env.evaluate_sym_node")
        if sym_node.pytype is bool:
            return guard_evaluator.decide(sym_node.value, "shape_env.evaluate_sym_node")
        return sym_node._specialized("shape_env.evaluate_sym_node")

    def __getattr__(self, name):
        guard_evaluator = self._guard_evaluator
        guard_evaluator.asked(f"shape_env.{name}")
        return guard_evaluator.refuse("attribute", symbolic.T, f"shape_env.{name}")

    def __setattr__(self, name, value):
        self._guard_evaluator.refuse("attribute", symbolic.T, f"shape_env.{name} = ...")


# The sympy symbol torch's free-symbol queries see for `T`: a backed size (prefix "s"), never an
# unbacked one, since every size here is a function of T alone.
_T_SYMBOL = sympy.Symbol("s0", integer=True, positive=True)


class SizeExpression:
    """What torch reads as a size node's `expr`: its free symbols (`T`, a backed size); any other
    attribute refuses by name."""

    __slots__ = ("value", "_guard_evaluator")

    def __init__(self, value: Node, guard_evaluator: GuardEvaluator) -> None:
        self.value = value
        self._guard_evaluator = guard_evaluator

    def __repr__(self) -> str:
        return repr(self.value)

    @property
    def free_symbols(self) -> frozenset:
        self._guard_evaluator.asked("expr.free_symbols")
        return frozenset((_T_SYMBOL,))

    def __getattr__(self, name):
        guard_evaluator = object.__getattribute__(self, "_guard_evaluator")
        guard_evaluator.asked(f"expr.{name}")
        return guard_evaluator.refuse(
            "attribute", object.__getattribute__(self, "value"), f"expr.{name}"
        )


class SizeNode:
    """torch's SymNode protocol on one `symbolic` operand of Python type `pytype`."""

    __slots__ = ("value", "pytype", "guard_evaluator")

    def __init__(self, value: Operand, pytype: type, guard_evaluator: GuardEvaluator) -> None:
        self.value = value
        self.pytype = pytype
        self.guard_evaluator = guard_evaluator

    def __repr__(self) -> str:
        return f"SizeNode({self.value!r})"

    def __getattr__(self, name):
        guard_evaluator = object.__getattribute__(self, "guard_evaluator")
        guard_evaluator.asked(name)
        return guard_evaluator.refuse("attribute", object.__getattribute__(self, "value"), name)

    def _new(self, value: Operand, pytype: type) -> "SizeNode":
        """The node torch receives for a new size: an int or bool size's plain value when it is
        one value of `pytype` at every `T` of the domain, which every step binds at, so it is
        that value at every bound `T`. A float size stays its expression, since torch takes a
        constant back from a size node only as an int or a bool. So does a size whose evaluation
        raises at some `T`: never at the trace, it raises at every bind and every decision that
        reads it, at any `T`, since a node is evaluated at every `T` together (`SymbolDomain`)."""
        guard_evaluator = self.guard_evaluator
        if isinstance(value, Node) and pytype is not float:
            try:
                constant = guard_evaluator.single_value(value)
            except Exception:  # any error: not one value (see the docstring)
                constant = None
            if type(constant) is pytype:
                guard_evaluator.folded_sizes += 1
                value = constant
        return SizeNode(value, pytype, guard_evaluator)

    def _specialized(self, name: str):
        """The value, when it is one over the domain; else a `specialization` refusal, with two
        `T` at which the value differs."""
        value = self.guard_evaluator.single_value(self.value)
        if value is None:
            return self.guard_evaluator.refuse(
                "specialization",
                self.value,
                name,
                self.guard_evaluator.symbol_domain.change_witnesses(self.value),
            )
        return self.pytype(value)

    def _is_decided(self, name: str) -> bool:
        return self.guard_evaluator.decide(self.value, name)

    # what kind of node it is
    def is_int(self) -> bool:
        self.guard_evaluator.asked("is_int")
        return self.pytype is int

    def is_float(self) -> bool:
        self.guard_evaluator.asked("is_float")
        return self.pytype is float

    def is_bool(self) -> bool:
        self.guard_evaluator.asked("is_bool")
        return self.pytype is bool

    def is_nested_int(self) -> bool:
        self.guard_evaluator.asked("is_nested_int")
        return False

    def nested_int(self):
        self.guard_evaluator.asked("nested_int")
        return None

    def nested_int_coeff(self):
        self.guard_evaluator.asked("nested_int_coeff")
        return None

    def is_symbolic(self) -> bool:
        self.guard_evaluator.asked("is_symbolic")
        return isinstance(self.value, Node)

    def is_constant(self) -> bool:
        self.guard_evaluator.asked("is_constant")
        return not isinstance(self.value, Node)

    def maybe_as_int(self):
        self.guard_evaluator.asked("maybe_as_int")
        return None if isinstance(self.value, Node) or self.pytype is not int else self.value

    def maybe_as_float(self):
        self.guard_evaluator.asked("maybe_as_float")
        return None if isinstance(self.value, Node) or self.pytype is not float else self.value

    def maybe_as_bool(self):
        self.guard_evaluator.asked("maybe_as_bool")
        return None if isinstance(self.value, Node) or self.pytype is not bool else self.value

    def has_hint(self) -> bool:
        self.guard_evaluator.asked("has_hint")
        return True

    @property
    def hint(self):
        self.guard_evaluator.asked("hint")
        return self.guard_evaluator.refuse("hint", self.value, "hint")

    def require_hint(self, fallback=None):
        self.guard_evaluator.asked("require_hint")
        return self.guard_evaluator.refuse("hint", self.value, "require_hint")

    @property
    def shape_env(self) -> ShapeEnvShim:
        self.guard_evaluator.asked("shape_env")
        return self.guard_evaluator.shape_env

    @property
    def expr(self):
        """A SymBool's decision (see the module docstring); a size's `SizeExpression`."""
        self.guard_evaluator.asked("expr")
        if self.pytype is bool:
            return self._is_decided("expr")
        if isinstance(self.value, Node):
            return SizeExpression(self.value, self.guard_evaluator)
        return self.value

    def wrap_int(self, number: int) -> "SizeNode":
        self.guard_evaluator.asked("wrap_int")
        return self._new(number, int)

    def wrap_float(self, number: float) -> "SizeNode":
        self.guard_evaluator.asked("wrap_float")
        return self._new(number, float)

    def wrap_bool(self, value: bool) -> "SizeNode":
        self.guard_evaluator.asked("wrap_bool")
        return self._new(value, bool)

    def clone(self) -> "SizeNode":
        self.guard_evaluator.asked("clone")
        return self

    def str(self) -> str:
        if self.guard_evaluator.open:  # a closed node still prints, for an error message
            self.guard_evaluator.asked("str")
        return repr(self.value)

    def _graph_repr(self) -> str:
        if self.guard_evaluator.open:
            self.guard_evaluator.asked("_graph_repr")
        return repr(self.value)

    # decisions
    def bool_(self) -> bool:
        self.guard_evaluator.asked("bool_")
        return self._is_decided("bool_")

    def guard_bool(self, file, line) -> bool:
        self.guard_evaluator.asked("guard_bool")
        return self._is_decided("guard_bool")

    def expect_true(self, file, line) -> bool:
        self.guard_evaluator.asked("expect_true")
        return self._is_decided("expect_true")

    def guard_size_oblivious(self, file, line) -> bool:
        self.guard_evaluator.asked("guard_size_oblivious")
        return self._is_decided("guard_size_oblivious")

    def statically_known_true(self, file, line) -> bool:
        self.guard_evaluator.asked("statically_known_true")
        return self._is_decided("statically_known_true")

    def guard_or_false(self, file, line) -> bool:
        self.guard_evaluator.asked("guard_or_false")
        return self._is_decided("guard_or_false")

    def guard_or_true(self, file, line) -> bool:
        self.guard_evaluator.asked("guard_or_true")
        return self._is_decided("guard_or_true")

    # specializations
    def int_(self) -> int:
        self.guard_evaluator.asked("int_")
        return self._specialized("int_")

    def guard_int(self, file, line) -> int:
        self.guard_evaluator.asked("guard_int")
        return self._specialized("guard_int")

    def guard_float(self, file, line) -> float:
        self.guard_evaluator.asked("guard_float")
        return self._specialized("guard_float")

    def hashed(self) -> int:
        """`hash()` of the SymInt carrying this node (`symbolic_sizes` installs it)."""
        self.guard_evaluator.asked("__hash__")
        return self.guard_evaluator.refuse("hash", self.value, "__hash__")

    def formatted(self, spec: str) -> str:
        """`format()` of the SymInt or SymFloat carrying this node (installed by
        `symbolic_sizes`)."""
        self.guard_evaluator.asked("__format__")
        return format(self._specialized("__format__"), spec)

    # arithmetic, comparisons and logic: each a new node over the operands
    def _binary(self, name: str, op: str, other: "SizeNode", pytype: type) -> "SizeNode":
        self.guard_evaluator.asked(name)
        return self._new(symbolic._make(op, self.value, other.value), pytype)

    def _unary(self, name: str, op: str, pytype: type) -> "SizeNode":
        self.guard_evaluator.asked(name)
        return self._new(symbolic._make(op, self.value), pytype)

    def add(self, other):
        return self._binary("add", "add", other, self.pytype)

    def sub(self, other):
        return self._binary("sub", "sub", other, self.pytype)

    def mul(self, other):
        return self._binary("mul", "mul", other, self.pytype)

    def mod(self, other):
        return self._binary("mod", "mod", other, self.pytype)

    def floordiv(self, other):
        return self._binary("floordiv", "floordiv", other, self.pytype)

    def int_floordiv(self, other):
        return self._binary("int_floordiv", "floordiv", other, int)

    def truediv(self, other):
        return self._binary("truediv", "truediv", other, float)

    def int_truediv(self, other):
        return self._binary("int_truediv", "truediv", other, float)

    def float_truediv(self, other):
        return self._binary("float_truediv", "truediv", other, float)

    def pow(self, other):
        return self._binary("pow", "pow", other, self.pytype)

    def pow_by_natural(self, other):
        return self._binary("pow_by_natural", "pow", other, int)

    def float_pow(self, other):
        return self._binary("float_pow", "pow", other, float)

    def sym_min(self, other):
        return self._binary("sym_min", "min", other, self.pytype)

    def sym_max(self, other):
        return self._binary("sym_max", "max", other, self.pytype)

    def eq(self, other):
        return self._binary("eq", "eq", other, bool)

    def ne(self, other):
        return self._binary("ne", "ne", other, bool)

    def lt(self, other):
        return self._binary("lt", "lt", other, bool)

    def le(self, other):
        return self._binary("le", "le", other, bool)

    def gt(self, other):
        return self._binary("gt", "gt", other, bool)

    def ge(self, other):
        return self._binary("ge", "ge", other, bool)

    def sym_and(self, other):
        return self._binary("sym_and", "and", other, bool)

    def sym_or(self, other):
        return self._binary("sym_or", "or", other, bool)

    def and_(self, other):
        return self._binary("and_", "and", other, bool)

    def or_(self, other):
        return self._binary("or_", "or", other, bool)

    def sym_not(self):
        return self._unary("sym_not", "not", bool)

    def neg(self):
        return self._unary("neg", "neg", self.pytype)

    def pos(self):
        self.guard_evaluator.asked("pos")
        return self

    def abs(self):
        return self._unary("abs", "abs", self.pytype)

    def sym_float(self):
        return self._unary("sym_float", "float", float)

    def sym_int(self):
        return self._unary("sym_int", "int", int)

    def trunc(self):
        return self._unary("trunc", "int", int)

    def ceil(self):
        return self._unary("ceil", "ceil", int)

    def floor(self):
        return self._unary("floor", "floor", int)

    def sym_ite(self, then, otherwise):
        self.guard_evaluator.asked("sym_ite")
        return self._new(symbolic.where(self.value, then.value, otherwise.value), then.pytype)

    def sym_sum(self, terms):
        """The sum of `terms`, every term of torch's `sym_sum` (this node among them)."""
        self.guard_evaluator.asked("sym_sum")
        total = terms[0].value
        for term in terms[1:]:
            total = total + term.value
        return self._new(total, self.pytype)


def _installed_dunders() -> list[tuple[type, str, object]]:
    """The SymInt and SymFloat dunders the symbolic size scope replaces: hashing and formatting of a
    `SizeNode` ask the node, any other node keeps torch's."""
    replaced = []
    for owner, name, ours in (
        (torch.SymInt, "__hash__", lambda node, *_: node.hashed()),
        (torch.SymInt, "__format__", lambda node, spec: node.formatted(spec)),
        (torch.SymFloat, "__format__", lambda node, spec: node.formatted(spec)),
    ):
        original = owner.__dict__.get(name, getattr(owner, name))

        def dunder(self, *arguments, _original=original, _ours=ours):
            if isinstance(self.node, SizeNode):
                return _ours(self.node, *arguments)
            return _original(self, *arguments)

        replaced.append((owner, name, dunder))
    return replaced


@dataclasses.dataclass(frozen=True, slots=True)
class SizeKey:
    """What a `SizeNode`'s SymInt enters a fake dispatch cache key as: its Python type and its
    expression, a `Node` compared by identity (one node a hash-consed expression) or a plain
    number."""

    pytype: type
    expression: Operand


class DispatchCache(dict):
    """torch's fake dispatch cache for one symbolic size scope: the scope's `FakeTensorMode.cache`,
    emptied when the scope closes. It counts torch's lookups in it: a hit (an entry served), a
    miss (no entry: the op is dispatched in full) and a bypass (a stored mark that the op's
    output is not cacheable: dispatched in full)."""

    def __init__(self) -> None:
        super().__init__()
        self.hits = 0
        self.misses = 0
        self.bypasses = 0

    def get(self, key, default=None):
        entry = super().get(key, default)
        if entry is None:
            self.misses += 1
        elif isinstance(entry, _DispatchCacheBypassEntry):
            self.bypasses += 1
        else:
            self.hits += 1
        return entry


def _key_conversions() -> list[tuple[str, object]]:
    """The `_CacheKeyState` conversions the symbolic size scope replaces: a `SizeNode`'s SymInt
    converts as described in the module docstring, any other value as torch converts it."""
    convert_sym_int = _CacheKeyState.convert_sym_int
    convert_output = _CacheKeyState.convert_output

    def size_convert_sym_int(state, result, arg):
        node = arg.node
        if not isinstance(node, SizeNode):
            return convert_sym_int(state, result, arg)
        if isinstance(node.value, Node):
            # torch bypasses an output whose free symbols no input had
            state.known_symbols.add(_T_SYMBOL)
        result.append(SizeKey(node.pytype, node.value))
        return None

    def size_convert_output(state, arg):
        if isinstance(arg, torch.SymInt) and isinstance(arg.node, SizeNode):
            return arg
        return convert_output(state, arg)

    return [("convert_sym_int", size_convert_sym_int), ("convert_output", size_convert_output)]


@contextlib.contextmanager
def symbolic_dispatch(fake_mode, dispatch_cache: DispatchCache) -> Iterator[None]:
    """`fake_mode`'s dispatch cache on, on `dispatch_cache` with the `SizeNode` key and output
    conversions, and torch's Python dispatcher on; everything restored and `dispatch_cache`
    emptied after."""
    cache_enabled = fake_mode.cache_enabled
    process_cache = FakeTensorMode.cache
    conversions = [(name, _CacheKeyState.__dict__[name]) for name, _ in _key_conversions()]
    try:
        for name, conversion in _key_conversions():
            setattr(_CacheKeyState, name, conversion)
        FakeTensorMode.cache = dispatch_cache
        fake_mode.cache_enabled = True
        with enable_python_dispatcher():
            yield
    finally:
        fake_mode.cache_enabled = cache_enabled
        FakeTensorMode.cache = process_cache
        for name, conversion in conversions:
            setattr(_CacheKeyState, name, conversion)
        dispatch_cache.clear()


@contextlib.contextmanager
def symbolic_sizes(
    fake_mode, guard_evaluator: GuardEvaluator, dispatch_cache: DispatchCache
) -> Iterator[torch.SymInt]:
    """`symbolic_dispatch` on `dispatch_cache`, `guard_evaluator` open and the SymInt hashing and
    formatting of a `SizeNode` installed; yields `T`, a `torch.SymInt`. Everything is restored
    after."""
    if guard_evaluator.open:
        raise RuntimeError("a guard evaluator is open in one scope at a time")
    replaced = _installed_dunders()
    originals = [(owner, name, owner.__dict__.get(name)) for owner, name, _ in replaced]
    with symbolic_dispatch(fake_mode, dispatch_cache):
        try:
            for owner, name, dunder in replaced:
                setattr(owner, name, dunder)
            guard_evaluator.open = True
            yield torch.SymInt(SizeNode(symbolic.T, int, guard_evaluator))
        finally:
            guard_evaluator.open = False
            for owner, name, original in originals:
                if original is None:
                    delattr(owner, name)
                else:
                    setattr(owner, name, original)
