# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`Pricer`, what gives each operation of an `ultrasim.trace` its time on the device. The default is
the built-in GPU pricing (`ultrasim.frontend.operator_cost.GpuPricer`)."""

from __future__ import annotations

from typing import Protocol


class Pricer(Protocol):
    """Gives a recorded operation its time on the device, and nothing else: the host time, the
    memory report and the network come from the `machine` of the trace. A class with this method is
    a `Pricer`; it inherits from nothing.

    After the traced block ends, `price` is called once for each priced operation, in the order of
    the recording. Which operations are priced is the GPU pricing's rule: one that launches no GPU
    kernel is not. So a contiguous copy, a collective, a wait and a host sync are never asked about
    and take 0 ns on the device, also on a device where a copy takes time; so does a view.
    """

    def price(self, operation) -> float:
        """The time of `operation` on the device in milliseconds: a finite real number, 0 or more,
        for every operation asked about; 0 is valid for one the pricer does not model. Any other
        value, and a time of 2**64 ns or more, is refused with a `ValueError`, and an exception
        raised here is passed on.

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
        - `module`: the name of the module that made the call.
        """
