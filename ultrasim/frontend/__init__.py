# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Record a distributed workload from a real torch model.

`tracing.record` runs the model under `FakeTensorMode` on the CPU: operators dispatch for their
shapes, nothing computes, and no GPU, driver or stub is needed. It records one rank's forward as one
stream a rank, its collectives through torch's fake process group (`fake_collectives`), and
`Trace.op_graph` spells it as the `OpGraph` UltraSim lowers. This is the one subpackage that
imports torch, installed with the `serving` or `training` extra; its names resolve lazily so
that importing this package does not import torch.

The recorder (`tracing`, `fake_collectives`) and the profiling tables (`compute_modeling`) sit at
this root, shared by `training` (Megatron-core's adapter) and `serving` (vLLM's adapter, scheduler
and the serving loop).

`require` is the one check that a framework is installed: an entry that needs one calls it with
`serving` or `training` before it imports the framework, and a missing one fails with a message
that names the missing modules and the full installation, which holds them.
"""

import importlib
import importlib.util

# The modules a serving, a Megatron training and a torchtitan training simulation import.
MODULES = {
    "serving": ("torch", "vllm", "huggingface_hub"),
    "training": ("torch", "megatron"),
    "torchtitan": ("torch", "torchtitan"),
}
# Both come with the Dockerfile's `full` target, built on the NGC PyTorch container.
INSTALL = "use the full installation: docker build --target full -t ultrasim:full ."


class MissingExtraError(ImportError):
    """A framework a simulation needs is not installed."""


def require(*extras: str) -> None:
    """Passes when every module of any one of `extras` (keys of `MODULES`) is installed; else the
    message names each one's missing modules and the install."""
    missing = {
        extra: [name for name in MODULES[extra] if importlib.util.find_spec(name) is None]
        for extra in extras
    }
    if all(missing.values()):
        raise MissingExtraError(
            "; or ".join(
                f"a {extra} run needs {', '.join(names)}: {INSTALL}"
                for extra, names in missing.items()
            )
        )


def _deferred(module: str, name: str):
    """`name` of `module`, imported at its call: `from ultrasim.frontend import *` binds an adapter
    without importing its framework, so the names resolve where one framework is absent."""

    def call(*arguments, **keywords):
        return getattr(importlib.import_module(module, __name__), name)(*arguments, **keywords)

    call.__name__ = call.__qualname__ = name
    call.__doc__ = f"`{module.lstrip('.')}.{name}`, imported at its call."
    return call


def __getattr__(name):
    if name == "Trace":
        from . import tracing

        return getattr(tracing, name)
    if name == "megatron_adapter":
        return _deferred(".training.megatron.trace", name)
    if name == "vllm_adapter":
        return _deferred(".serving.vllm.trace", name)
    raise AttributeError(name)


__all__ = ["Trace", "megatron_adapter", "vllm_adapter"]
