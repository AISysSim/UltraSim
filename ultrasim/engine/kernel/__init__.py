# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Where the kernel's CUDA lives: one translation unit and the headers it includes.

Nothing imports this package at runtime. `compile` reads the source here out of band, and
what a simulation loads is the cubin nvcc made of it.
"""

from __future__ import annotations

import os


DIRECTORY = os.path.dirname(__file__)


def include_directories(device_directory: str | None = None) -> list[str]:
    """What nvcc needs on top of the command the shipping cubin is already built with.

    CCCL comes with nvcc 12.9 at 2.8.2 and carries every primitive the kernel asks for, so the
    only include the build adds is the kernel's own directory, and the parent of the machine's
    device directory, where a custom module's `devices/<name>.cuh` resolves.
    """
    if device_directory is None:
        return [DIRECTORY]
    return [DIRECTORY, os.path.dirname(os.path.abspath(device_directory))]
