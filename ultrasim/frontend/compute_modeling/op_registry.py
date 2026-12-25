# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What UltraSim adds to a torch op: one class an op, registered once by its qualified name
(`aten::mm`, `vllm::unified_attention_with_output`).

The structure is `torch.utils.flop_counter`'s registry, extended: `_name_to_op_class` maps an op
name to its class, and `register_op` refuses a repeated name, as torch's `register_flop_formula`
does. An op with nothing to add has no class and reads `Op`'s defaults. The registry loads its
modules on its first read, from one fixed list, so a module never registers after a reader has
looked.
"""

from __future__ import annotations

import importlib
from typing import Callable

from .pricing import FallbackEfficiency

# The modules that register op classes, imported on the registry's first read.
REGISTERING_MODULES = (
    "ultrasim.frontend.compute_modeling.aten_ops",
    "ultrasim.frontend.serving.vllm.ops",
    "ultrasim.frontend.training.megatron.ops",
)

_name_to_op_class: dict[str, type[Op]] = {}
_is_loaded = False


class Op:
    """The defaults of an op with no class of its own: no flops, priced unprofiled by the fallback
    efficiency model, and no fake of its own (`fake_outputs`: what a trace returns for a call a fake
    tensor cannot run, `fakify`: an extension module's function, or a custom op whose library ships
    no fake)."""

    efficiency_model = FallbackEfficiency
    fake_outputs: Callable | None = None

    @staticmethod
    def calculate_flops(*arguments, **keywords) -> int:
        """The flops of one call: an aten op's from its arguments in its schema's order, defaults
        filled; any other op's from its call as recorded (`tracing.calculate_recorded_call_flops`).
        """
        return 0

    @staticmethod
    def calculate_counts_at_key(key) -> tuple[float, float] | None:
        """(flops, bytes) of the call `key` records (`pricing.get_op_call_key` with its layer and
        attention parts, as a tuple or parsed from a table), for an op whose key holds its whole
        count: the trace counts its call by it, and a table read recounts its rows by it, so a
        corrected count reaches every run. None for an op whose count its key does not hold."""
        return None


def register_op(*names: str):
    """A class decorator registering an `Op` subclass under each qualified op name in `names`."""

    def register(op_class: type[Op]) -> type[Op]:
        if _is_loaded:
            raise RuntimeError(f"{op_class.__name__}: registered after the registry was read")
        for name in names:
            if name in _name_to_op_class:
                raise RuntimeError(f"duplicate registration for {name}")
            _name_to_op_class[name] = op_class
        return op_class

    return register


def _load_registry() -> None:
    global _is_loaded
    if not _is_loaded:
        for module in REGISTERING_MODULES:
            importlib.import_module(module)
        _is_loaded = True


def get_op_class(name: str) -> type[Op]:
    """The class registered under the qualified op name `name`, else `Op`."""
    _load_registry()
    return _name_to_op_class.get(name, Op)


def list_registered_non_aten_ops() -> dict[str, type[Op]]:
    """Every registered op outside aten, name to class: custom ops (`flash_attn::...`), extension
    modules' functions and Triton kernels (each by its import path)."""
    _load_registry()
    return {name: op for name, op in _name_to_op_class.items() if not name.startswith("aten::")}


def find_op_name_in_directory(directory: str) -> str | None:
    """The registered op whose profiling-table directory is `directory`
    (`pricing.get_op_directory_name`: `aten.mm` for `aten::mm`), or None."""
    from .pricing import get_op_directory_name  # pylint: disable=import-outside-toplevel

    _load_registry()
    return next(
        (name for name in _name_to_op_class if get_op_directory_name(name) == directory), None
    )


def get_op_class_in_directory(directory: str) -> type[Op]:
    """The class registered under the op whose profiling-table directory is `directory`, else
    `Op`."""
    return get_op_class(find_op_name_in_directory(directory) or directory)
