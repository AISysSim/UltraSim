# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A shipped example executed as a user executes it, `python <script>` in a process of its own.
Only a real script shows a missing `__main__` guard: `ultrasim.simulate` starts worker processes,
and each one imports the script again."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_quickstart_executes_as_script(tmp_path):
    # the script reads `data/` and writes `runs/` under its working directory
    (tmp_path / "data").symlink_to(ROOT / "data")

    completed = subprocess.run(
        [sys.executable, str(ROOT / "examples/quickstart_trace.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert completed.returncode == 0, completed.stderr
    metrics = json.loads((tmp_path / "runs/quickstart/metrics.json").read_text(encoding="utf-8"))
    assert metrics["program_finish_ns"] > 0
    printed = completed.stdout.splitlines()[-1]
    assert printed == f"runs/quickstart {metrics['program_finish_ns']}"
