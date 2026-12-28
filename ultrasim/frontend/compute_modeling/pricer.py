# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`Pricer`, what gives each operation of an `ultrasim.trace` its time on one device, the host's
time to issue it or to wait for the device, and its scratch bytes. The default is the built-in GPU
pricing (`ultrasim.frontend.operator_cost.GpuPricer`)."""

from __future__ import annotations

from typing import Protocol

PRICER_METHOD_NAMES = ("price", "price_host", "find_scratch_bytes")


class Pricer(Protocol):
    """Prices the recorded operations of one device, an entry of `machine.accelerators`. A caller
    gives one to `MachineProfile.from_path` in `pricers`. A class with these three methods is a
    `Pricer`; it inherits from nothing.

    - `price`, in ms: asked about each operation that launches a GPU kernel. The machine adds
      nothing to it.
    - `price_host`, in ns: asked about each operation `price` is asked about, each host sync and
      each contiguous copy. The machine still adds the framework's call rows, the start of autograd
      and a collective's enqueue.
    - `find_scratch_bytes`, in bytes: asked about each operation `price` is asked about. The machine
      still adds the recorded tensors and the process's memory beyond its tensors.

    After the traced block ends, where a rank is on the device, each method is called once for each
    operation it is asked about, in the order of the recording, however many ranks are on it. Which
    operations launch a GPU kernel is the GPU pricing's rule: a view, a contiguous copy, a
    collective, a wait and a host sync launch none and take 0 ns on the device, also on a device
    where a copy takes time.

    Where one host call launches several operations (an op's `host_span_end`), `price_host` is
    asked about the first alone, which stands for the call.

    An exception a method raises is passed on, and a value it may not return is refused with a
    `ValueError`.
    """

    def price(self, operation) -> float:
        """The time of `operation` on the device in milliseconds: a finite real number, 0 or more,
        under 2**64 ns, for every operation asked about; 0 is valid for one the pricer does not
        model.

        `operation` is the recorded `ultrasim.frontend.tracing.Operation`, which a pricer reads and
        does not change. It may rely on these fields and no others:

        - `name`: the overload of a call PyTorch dispatches (`mm.default`, `add_.Tensor`), without
          its namespace; the `op_name` of an extension module's function or a Triton kernel.
        - `op_name`: empty for an aten op, and for a custom op UltraSim does not register. A custom
          op it registers has its qualified name (`namespace::op`); an extension module's function
          and a Triton kernel, registered or not, have their import path (`module.function`).
        - `arguments`: `(positional, keywords)`. An aten op, a custom op UltraSim does not register
          and an extension module's function have them as the code passed them. A custom op it
          registers has every argument of its schema as a keyword, a default where the call passes
          none. A Triton kernel has them as keywords by its parameters' names, its launch options
          (`grid`) among them. A tensor is a `TensorMetadata` with `dtype`, `shape` and `stride`
          (`stride` may be None). Any other value is a plain one (a number, a string, None, a torch
          dtype, device, layout or memory format), an `ObjectMetadata`, which names the type of any
          other object, or a list, tuple or dict of these.
        - `output_shapes`: the shape of each tensor the call returns, in order. Empty for a call
          that writes into its arguments and returns nothing, as a Triton kernel does.
        - `flops`: the FLOPs UltraSim counted for the call. 0 when it has no count for the op, which
          does not mean no work.
        - `bytes`: the bytes the call moves.
        - `backward`: whether the call runs in the backward pass.
        - `host_sync`: whether the operation is a point at which the host waits for the device.
          Only `price_host` is asked about one. Its `name` says which: `item_sync`,
          `copy_to_host_sync`, `copy_to_device_sync`, `device_synchronize`, `stream_synchronize` or
          `event_synchronize`. It has no arguments, no output shapes, no FLOPs and no bytes.
        - `module`: the name of the module that made the call.
        """

    def price_host(self, operation) -> float:
        """The host's time in nanoseconds to issue `operation`, or at a host sync to wait for the
        device beyond the device's own work: a finite real number, 0 or more, under 2**64.
        `operation` is as `price` gets it."""

    def find_scratch_bytes(self, operation) -> int:
        """The bytes `operation` holds on the device while it runs, beyond its tensors: an integer,
        0 or more. `operation` is as `price` gets it."""


def check_pricer(gpu_model: str, pricer) -> None:
    """Raises `TypeError` for a `pricer` of the device `gpu_model` that lacks a method of
    `Pricer`."""
    missing = [name for name in PRICER_METHOD_NAMES if not callable(getattr(pricer, name, None))]
    if missing:
        raise TypeError(
            f"the pricer of {gpu_model!r} in pricers, a {type(pricer).__name__}, has no method "
            f"{', '.join(missing)}: ultrasim.Pricer has {', '.join(PRICER_METHOD_NAMES)}"
        )
