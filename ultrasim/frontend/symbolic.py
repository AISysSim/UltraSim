# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A torch-free size expression DAG over one symbol, `T`, and the symbol domain that
evaluates it and settles its conditions.

    n = (T + 7) // 8 * 8                         # a Node; every equal sub-expression is one Node
    symbol_domain = SymbolDomain((2, 4, 8, 16))  # a finite, sorted tuple of ints
    symbol_domain.values(n)                      # [8, 8, 8, 16], Python's own arithmetic at each T
    symbol_domain.decide(lt(T, 100), "site")     # True: it holds at every T of the domain
    symbol_domain.decide(lt(T, 8), "site")       # raises SymbolicRefusal(kind="branch")

A `Node` is immutable and hash-consed: building the same operation on the same operands returns the
same object. An operation whose operands are all plain numbers folds to a plain number (Python's
own), so a `Node` always depends on `T`. Evaluation replays Python exactly (`//`, `%`, `/`, `**`,
`math.ceil`, `math.floor`, `int`, `float`, `abs`, `min`, `max`, `&`, `|`, `not`, a conditional
expression and the comparisons) at every T: domain values whose integers leave int64 are computed
again as Python's own numbers, and so are all domain values computed from them.

A `Node` hashes and compares by identity only; `Node.key` is the hash-cons key (the operation and
its operands' keys) that two nodes share exactly when they are one node. A `Node` has no truth
value. It lives while a handle, a parent node or a symbol domain that evaluated it holds it; the
hash-cons table does not hold it.

The DAG and its evaluation are C++ (`_pybind_bindings.symbolic_dag`, built from `symbolic_dag.cc`
beside this file); this module states their contract. It imports no torch: the adapter that
carries a `Node` as a `torch.SymInt` sits in its own file and imports this one.
"""

from collections.abc import Iterable
from typing import Literal

from ultrasim._pybind_bindings import symbolic_dag as _symbolic_dag

Number = int | float
"""A plain constant: a `bool` is an `int`."""

RefusalKind = Literal[
    "branch",
    "specialization",
    "hint",
    "hash",
    "unsupported",
    "head-cut",
    "domain",
    "speculation",
    "escape",
    "attribute",
]


class SymbolicRefusal(RuntimeError):  # noqa: N818
    """A symbolic trace that cannot be served, said loud. `kind` names the cause, `expression` the
    expression involved, `site` where the recorder was (a string, never a frame), and `detail`
    what was asked when the expression alone does not (the attribute of an `attribute` refusal,
    the method of an `unsupported` one).

    `witnesses` are the values of `T` that show the cause, held only where the cause is a fact of
    `T`: for a `branch`, a `T` where the condition holds then one where it does not; for a
    `specialization`, two `T` at which the converted value differs; for a `domain`, the refused
    `T`. A `hint`, `hash`, `attribute`, `escape`, `unsupported`, `head-cut` or `speculation`
    refusal depends on no value of `T` and holds none."""

    def __init__(
        self,
        kind: RefusalKind,
        expression: "Operand",
        site: str,
        witnesses: tuple[int, ...] = (),
        detail: str = "",
    ):
        if not isinstance(site, str):
            raise TypeError(f"a refusal's site is a string, not {type(site).__name__}")
        self.kind = kind
        self.expression = expression
        self.site = site
        self.witnesses = tuple(witnesses)
        self.detail = detail
        asked = f" ({detail})" if detail else ""
        at = f" at T={', '.join(map(str, self.witnesses))}" if self.witnesses else ""
        super().__init__(f"symbolic refusal [{kind}] at {site}: {expression}{asked}{at}")


class SymbolicMismatch(AssertionError):  # noqa: N818
    """A symbolic result that differs from its concrete reference, in a later in-model gate."""


Node = _symbolic_dag.Node
T = _symbolic_dag.T
"""The one symbol: the token count."""

_make = _symbolic_dag.make
ceil = _symbolic_dag.ceil
floor = _symbolic_dag.floor
float_ = _symbolic_dag.float_
abs_ = _symbolic_dag.abs_
and_ = _symbolic_dag.and_
or_ = _symbolic_dag.or_
not_ = _symbolic_dag.not_
int_ = _symbolic_dag.int_
minimum = _symbolic_dag.minimum
maximum = _symbolic_dag.maximum
where = _symbolic_dag.where
lt = _symbolic_dag.lt
le = _symbolic_dag.le
gt = _symbolic_dag.gt
ge = _symbolic_dag.ge
eq = _symbolic_dag.eq
ne = _symbolic_dag.ne

Operand = Node | int | float


def _check_constant(operand) -> None:
    if not isinstance(operand, (int, float)):
        raise TypeError(
            f"a symbolic operand is a Node, an int or a float, not {type(operand).__name__}"
        )


class SymbolDomain:
    """The finite set of values the symbol takes: it evaluates nodes over it and decides conditions
    on it.

    `token_counts` is the domain, a sorted tuple of distinct ints. Each node is evaluated once, at
    every `T` of the domain together, children first, and memoized (an evaluation that raises at
    one `T` raises at every read of the node): a later ask, from this node or from a node built on
    it, reads its stored domain values. The memo holds each node it evaluated, so the node stays
    interned for the domain's life: the same expression built again, after every other holder
    dropped it, is that node and is not evaluated again. Each condition is
    decided once, and its answer (or its witnesses) memoized. With one symbol and a finite domain
    the decision is complete.

    `decide_calls`, `decide_memo_hits`, `decided_conditions`, `evaluated_nodes`,
    `element_evaluations` and `domain_values_bytes` count the work done so far."""

    def __init__(self, token_counts: Iterable[int]):
        token_counts = tuple(token_counts)
        if not token_counts:
            raise ValueError("a domain holds at least one T")
        if not all(type(t) is int for t in token_counts):
            raise TypeError("a domain holds ints")
        if any(left >= right for left, right in zip(token_counts, token_counts[1:])):
            raise ValueError("a domain is sorted and has no duplicate")
        self.token_counts = token_counts
        self._positions = {t: i for i, t in enumerate(token_counts)}
        # the one memo: each node evaluated, held with its domain values, and each decision, for
        # this domain's life
        self._memo = _symbolic_dag.DomainMemo(token_counts)

    @property
    def decide_calls(self) -> int:
        """The decisions asked."""
        return self._memo.decide_calls

    @property
    def decide_memo_hits(self) -> int:
        """The decisions the decision memo answered."""
        return self._memo.decide_memo_hits

    @property
    def decided_conditions(self) -> int:
        """The distinct condition nodes decided."""
        return self._memo.decided_conditions

    @property
    def evaluated_nodes(self) -> int:
        """The distinct nodes evaluated, each at every `T` of the domain."""
        return len(self._memo)

    @property
    def element_evaluations(self) -> int:
        """The values computed: the domain's size for each node evaluated."""
        return self._memo.element_evaluations

    @property
    def domain_values_bytes(self) -> int:
        """The bytes the evaluated nodes' domain values hold."""
        return self._memo.domain_values_bytes

    def values(self, operand: Operand) -> list:
        """The value of `operand` at every `T` of the domain, in domain order: one list a node,
        built once. Do not mutate it."""
        if not isinstance(operand, Node):
            _check_constant(operand)
            return [operand] * len(self.token_counts)
        return self._memo.values(operand)

    def value_at(self, operand: Operand, t: int):
        """The value of `operand` at `t`, which must be in the domain."""
        if t not in self._positions:
            raise KeyError(f"T={t} is not in the domain")
        if not isinstance(operand, Node):
            _check_constant(operand)
            return operand
        return self._memo.value_at_index(operand, self._positions[t])

    def position(self, t: int) -> int:
        """The index of `t` in `token_counts`; a `t` outside the domain refuses `domain`."""
        found = self._positions.get(t)
        if found is None:
            raise SymbolicRefusal("domain", T, "SymbolDomain.position", witnesses=(t,))
        return found

    def value_at_position(self, operand: Operand, position: int):
        """`operand`'s domain value at `position` (`position`): a node's read from the memo, a
        plain number as it is."""
        if not isinstance(operand, Node):
            return operand
        return self._memo.value_at_index(operand, position)

    def change_witnesses(self, operand: Operand) -> tuple[int, int] | None:
        """None when `operand` is one value at every `T` of the domain: one type and, for a
        float, one bit pattern, so that 0.0 and -0.0 are two values and a NaN is its own value.
        Else the first `T` and the first `T` at which its value is not the first's."""
        if not isinstance(operand, Node):
            _check_constant(operand)
            return None
        return self._memo.change_witnesses(operand)

    def constant(self, operand: Operand):
        """The one value `operand` takes at every `T` of the domain (as `change_witnesses`
        compares), else None; computed without a value a `T`."""
        if not isinstance(operand, Node):
            _check_constant(operand)
            return operand
        return self._memo.constant(operand)

    def decide(self, condition: Operand, site: str) -> bool:
        """Whether `condition` holds at every `T` of the domain (True) or at none (False).

        A mixed condition raises `SymbolicRefusal` of kind `branch`, with the first `T` where it
        holds and the first where it does not. A condition node asked again answers its stored
        decision without an evaluation, or refuses again with the same witnesses at `site`."""
        if not isinstance(site, str):
            raise TypeError(f"a decision's site is a string, not {type(site).__name__}")
        decision = self._memo.decide(condition)
        if decision is True or decision is False:
            return decision
        raise SymbolicRefusal("branch", condition, site, decision)
