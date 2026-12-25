# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The developer's build: `libmsk.so` beside `ultrasim/engine/lowering/library.py` and the
`_pybind_bindings` extension beside this file (as `pip install` builds them; the extension needs
pybind11, which the base install holds, and the Python headers), and with `--config` the cubin
for that setup, which a simulation otherwise compiles on its first use.

    python -m ultrasim.build [--config <file> [--num-gpus N] [--profile] \\
        [--no-cache]]

The cubin targets this machine's GPU, by the target table of
`ultrasim.engine.kernel.compile` (`ULTRASIM_TARGET_SM` overrides). Its spec is the topology's,
the config's and the simulation's alone
(`launch.kernel_spec`), so no workload is read, and every simulation on the same setup finds it
under its own key in the kernel cache. `--no-cache` compiles fresh into a temporary directory,
reading and writing nothing in the cache. `--config` is a `SimConfig` JSON file, its topology named
inside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import pybind_bindings_build
from .engine.lowering import build as library_build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ultrasim.build",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, help="a SimConfig JSON file: build its cubin too")
    parser.add_argument("--num-gpus", type=int, default=1, help="the GPUs the simulation spans")
    parser.add_argument("--profile", action="store_true", help="build the instrumented cubin")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="compile fresh into a temporary directory, neither reading nor "
        "writing the kernel cache (kernels/ under ULTRASIM_CACHE_DIR)",
    )
    arguments = parser.parse_args(argv)
    library_build.build()
    pybind_bindings_build.build()

    from .engine.config.sim_config import SimConfig
    from .engine.kernel.compile import cache_directory, compile_cubin, cubin_record, target_sm
    from .engine.simulation.launch import kernel_spec

    print(f"TARGET_SM={target_sm()}")
    if arguments.config is None:
        return 0
    config = SimConfig.from_path(arguments.config)
    spec = kernel_spec(config, arguments.num_gpus)
    cubin = compile_cubin(spec, profile=arguments.profile, use_cache=not arguments.no_cache)
    print("SPEC " + json.dumps(spec))
    if arguments.no_cache:
        print(f"CACHE off, built in {cubin.parent}")
    else:
        print(f"CACHE {cache_directory()}")
    print(f"CUBIN {cubin}")
    print("LINE " + json.dumps(cubin_record(cubin)["line"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
