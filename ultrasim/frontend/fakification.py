# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A fake for every kernel a fake tensor cannot run, installed by each trace (`tracing.record`).

A kernel torch does not dispatch is replaced for the block: reached with a fake tensor it runs
nothing, is recorded as one compute operation with its arguments, and returns its fake outputs;
reached with real tensors alone it runs as written.

- An extension module's function (TransformerEngine's, apex's) makes its outputs itself, so its op
  class gives them (`op_registry.Op.fake_outputs`). Closed world: every function of a module that
  holds a registered one is replaced, and one with no op class raises `UnregisteredOpError`.
- A Triton kernel returns nothing and writes into its caller's tensors, so one fake serves every
  kernel, registered or not.
- A custom op is dispatched by torch, and recorded as an aten op is; one whose library ships no fake
  gets its op class's.

The registry is the one list of these ops. A library is seen only once it is loaded: import it
before the block.
"""

from __future__ import annotations

import contextlib
import sys
from typing import Callable, Iterator

from ultrasim.frontend.compute_modeling.op_registry import list_registered_non_aten_ops


class MissingOpError(LookupError):
    """Registered ops a loaded library cannot give, each named: a function or Triton kernel its
    module lacks, or a function whose op class has no `fake_outputs`."""

    def __init__(self, op_names: list[str]) -> None:
        self.op_names = op_names
        super().__init__(f"registered ops missing: {', '.join(op_names)}")


class UnregisteredOpError(RuntimeError):
    """An extension module's function reached with a fake tensor and no op class to give its
    outputs."""


_is_active = False


@contextlib.contextmanager
def fakify() -> Iterator[None]:
    """The fakes of the loaded libraries' kernels installed, restored on exit, a crash halfway
    included; inside another `fakify` nothing more is installed. Every registered op is resolved
    before the first is replaced; one `MissingOpError` names all that cannot be."""
    global _is_active
    if _is_active:
        yield
        return
    module_to_fake_outputs, custom_op_to_fake_outputs = _find_loaded_ops()
    with contextlib.ExitStack() as stack:
        _is_active = True
        stack.callback(_set_inactive)
        for module, fake_outputs in module_to_fake_outputs.items():
            _fakify_extension_module(stack, module, fake_outputs)
        for op_name, fake_outputs in custom_op_to_fake_outputs.items():
            _register_custom_op_fake(stack, op_name, fake_outputs)
        _fakify_triton(stack)
        yield


def _set_inactive() -> None:
    global _is_active
    _is_active = False


def _find_loaded_ops() -> tuple[dict[object, dict[str, Callable]], dict[str, Callable]]:
    """The registered ops whose library is loaded and that need a fake: each extension module with
    its functions' `fake_outputs` by name, and each custom op's `fake_outputs` by qualified name."""
    module_to_fake_outputs: dict[object, dict[str, Callable]] = {}
    custom_op_to_fake_outputs: dict[str, Callable] = {}
    missing = []
    for op_name, op_class in list_registered_non_aten_ops().items():
        if "::" in op_name:
            if op_class.fake_outputs is not None and _is_custom_op_loaded(op_name):
                custom_op_to_fake_outputs[op_name] = op_class.fake_outputs
            continue
        path, _, name = op_name.rpartition(".")
        module = sys.modules.get(path)
        if module is None:
            continue
        kernel = getattr(module, name, None)
        if kernel is None or (_is_builtin(kernel) and op_class.fake_outputs is None):
            missing.append(op_name)
        elif _is_builtin(kernel):
            module_to_fake_outputs.setdefault(module, {})[name] = op_class.fake_outputs
    if missing:
        raise MissingOpError(missing)
    return module_to_fake_outputs, custom_op_to_fake_outputs


def _is_custom_op_loaded(op_name: str) -> bool:
    import torch

    namespace, _, name = op_name.partition("::")
    return hasattr(getattr(torch.ops, namespace), name)


def _is_builtin(target) -> bool:
    return type(target).__name__ == "builtin_function_or_method"


def _innermost(launcher):
    while hasattr(launcher, "fn"):
        launcher = launcher.fn
    return launcher


def _has_fake(values) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.utils._pytree import tree_leaves

    return any(isinstance(leaf, FakeTensor) for leaf in tree_leaves(values))


def _fakify_extension_module(
    stack: contextlib.ExitStack, module, name_to_fake_outputs: dict[str, Callable]
) -> None:
    """Every function of the extension `module` replaced by its fake, on the module and on each
    loaded copy of it (`from module import function`); the originals restored by `stack`."""
    fakes = {}
    for name, value in vars(module).items():
        if _is_builtin(value):
            op_name = f"{module.__name__}.{name}"
            fakes[id(value)] = (
                value,
                _build_fake_function(value, op_name, name_to_fake_outputs.get(name)),
            )
    for loaded in list(sys.modules.values()):
        namespace = getattr(loaded, "__dict__", None)
        if namespace is None:
            continue
        for name, value in list(namespace.items()):
            if id(value) in fakes and fakes[id(value)][0] is value:
                stack.callback(setattr, loaded, name, value)
                setattr(loaded, name, fakes[id(value)][1])


def _build_fake_function(
    original: Callable, op_name: str, fake_outputs: Callable | None
) -> Callable:
    """`original` as written when no argument is fake; otherwise `fake_outputs(*a, **k)`, recorded
    (`tracing.record_operator`) and returned, or `UnregisteredOpError` when there is none."""
    from ultrasim.frontend import tracing

    def call(*arguments, **keywords):
        if not _has_fake((arguments, keywords)):
            return original(*arguments, **keywords)
        if fake_outputs is None:
            raise UnregisteredOpError(f"{op_name} reached with a fake tensor and no op class")
        outputs = fake_outputs(*arguments, **keywords)
        tracing.record_operator(op_name, (arguments, keywords), outputs)
        return outputs

    return call


def _fakify_triton(stack: contextlib.ExitStack) -> None:
    """`JITFunction.run`, `Autotuner.run` and `Heuristics.run`, which every Triton launch goes
    through, replaced: a launch with a fake argument is recorded under its kernel's import path, its
    arguments by the kernel's parameter names, and returns None, its outputs the caller's own
    tensors; a launch on real tensors runs."""
    try:
        from triton.runtime import autotuner, jit
    except ImportError:
        return
    from ultrasim.frontend import tracing

    def build_fake_run(original):
        def run(self, *arguments, **keywords):
            if not _has_fake((arguments, keywords)):
                return original(self, *arguments, **keywords)
            kernel = _innermost(self)
            launch = _get_named_launch_arguments(kernel, arguments, keywords)
            tracing.record_operator(f"{kernel.__module__}.{kernel.__name__}", ((), launch), ())
            return None

        return run

    for owner in (jit.JITFunction, autotuner.Autotuner, getattr(autotuner, "Heuristics", None)):
        if owner is not None:
            stack.callback(setattr, owner, "run", owner.run)
            owner.run = build_fake_run(owner.run)


def _get_named_launch_arguments(function, arguments: tuple, keywords: dict) -> dict:
    """A triton launch's arguments by its kernel's parameter names, then its launch options
    (`grid`, `num_warps`) by theirs."""
    import inspect

    parameters = inspect.signature(function).parameters
    named = {name: value for name, value in keywords.items() if name in parameters}
    bound = inspect.signature(function).bind_partial(*arguments, **named).arguments
    options = {name: value for name, value in keywords.items() if name not in parameters}
    return {**bound, **options}


def _register_custom_op_fake(
    stack: contextlib.ExitStack, op_name: str, fake_outputs: Callable
) -> None:
    """`fake_outputs` registered as the custom op's fake on a Library fragment `stack` destroys."""
    import torch

    library = torch.library.Library(op_name.partition("::")[0], "FRAGMENT")
    stack.callback(library._destroy)
    torch.library.register_fake(op_name, fake_outputs, lib=library)
