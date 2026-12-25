# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Ahead-of-time build for `libmsk.so`, the engine's C++ core."""

from __future__ import annotations

import subprocess
from pathlib import Path

# the lowering, and the flow engine's fluid network (`ultrasim.engine.flow`). The `_pybind_bindings`
# extension's own sources include pybind11, so one this list misses fails this compile.
EXTENSION_ONLY_SOURCES = (
    "chakra_conversion.cc",
    "topology_declaration.cc",
    "ns3_export.cc",
)
SOURCES = sorted(
    source
    for source in Path(__file__).parent.glob("*.cc")
    if source.name not in EXTENSION_ONLY_SOURCES
) + sorted((Path(__file__).parents[1] / "flow").glob("*.cc"))
DEFAULT_OUTPUT = Path(__file__).with_name("libmsk.so")


def build(output: Path = DEFAULT_OUTPUT) -> Path:
    output = output.resolve()
    subprocess.run(
        [
            "g++",
            "--std=c++17",
            "-O3",
            "-pthread",
            "-shared",
            "-fPIC",
            # the library names no symbol outside its sources
            "-Wl,--no-undefined",
            *[str(source) for source in SOURCES],
            "-o",
            str(output),
        ],
        check=True,
    )
    print(f"MSK_LIBRARY={output}")
    return output
