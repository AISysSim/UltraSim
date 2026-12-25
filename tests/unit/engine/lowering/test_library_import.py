# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The build's imports in a tree with no library built: they open no shared library."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.cpu_only

_IMPORT_WITHOUT_LIBRARY = """
import ctypes

def refuse(*arguments, **keywords):
    raise OSError(f"the import opened a shared library: {arguments}")

ctypes.CDLL = refuse
import ultrasim.build
"""


def test_build_imports_without_library():
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_WITHOUT_LIBRARY], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
