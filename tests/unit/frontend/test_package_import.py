# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`import ultrasim` and `import ultrasim.frontend` without torch, and `require`, the one check
that a framework is installed."""

import subprocess
import sys

import pytest

from tests.fakes import fake_modules
from ultrasim.frontend import MissingExtraError, require

pytestmark = pytest.mark.cpu_only


def test_frontend_import_avoids_torch():
    program = "import sys, ultrasim.frontend; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", program], timeout=60).returncode == 0


def test_pricer_import_avoids_torch():
    program = "import sys; from ultrasim import Pricer; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", program], timeout=60).returncode == 0


def test_require_follows_installed_modules(monkeypatch):
    fake_modules(monkeypatch, ["torch", "megatron"], absent_names=["vllm"])
    require("serving", "training")
    with pytest.raises(MissingExtraError):
        require("serving")
