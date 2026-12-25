# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Ahead-of-time build for `_pybind_bindings`, UltraSim's one pybind11 extension: an extension of
the Python that builds it, compiled from `pybind_bindings.cc` and the sources it binds against
pybind11's and that Python's headers. pybind11 is in the base install, since
`python -m ultrasim.build` runs this build; the extension never imports it.

It imports nothing of `ultrasim`, so `setup.py` loads it by file path in a build environment that
holds pybind11 and no numpy."""

from __future__ import annotations

import subprocess
import sysconfig
from pathlib import Path

MODULE_SOURCE = Path(__file__).with_name("pybind_bindings.cc")
LOWERING = MODULE_SOURCE.parent / "engine" / "lowering"
# The lowering's sources the extension alone compiles: `engine/lowering/build.py` leaves the same
# names out of `libmsk.so`.
LOWERING_EXTENSION_ONLY_SOURCES = (
    "chakra_conversion.cc",
    "topology_declaration.cc",
    "ns3_export.cc",
)
SOURCES = (
    MODULE_SOURCE,
    *(LOWERING / name for name in LOWERING_EXTENSION_ONLY_SOURCES),
    LOWERING / "op_graph.cc",
    MODULE_SOURCE.parent / "frontend" / "symbolic_dag.cc",
)


def extension_name() -> str:
    """The extension's file name for the running Python (`_pybind_bindings.cpython-312-...so`)."""
    return "_pybind_bindings" + sysconfig.get_config_var("EXT_SUFFIX")


def build(output: Path | None = None) -> Path:
    import pybind11

    output = (output or MODULE_SOURCE.with_name(extension_name())).resolve()
    subprocess.run(
        [
            "g++",
            "--std=c++17",
            "-O3",
            "-ffp-contract=off",  # every double operation rounds once, as Python's does
            "-pthread",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            # a symbol the sources do not define fails the import, not a later call
            "-Wl,-z,now",
            f"-I{pybind11.get_include()}",
            f"-I{sysconfig.get_paths()['include']}",
            f"-I{LOWERING}",
            *[str(source) for source in SOURCES],
            "-o",
            str(output),
        ],
        check=True,
    )
    print(f"PYBIND_BINDINGS_EXTENSION={output}")
    return output
