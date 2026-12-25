# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The sweep's launcher: an equal request is launched once, and a child's proxy answers as a direct
launch does."""

import json
import multiprocessing
import threading

import pytest

from tests.builders import send_pair, sim_config_file
from tests.common import results_within
from ultrasim.engine.config.sim_config import SimConfig
from ultrasim.engine.flow.engine import FlowLauncher
from ultrasim.sweep import LauncherProxy, SharedLauncher, serve_child

pytestmark = pytest.mark.cpu_only

_answer_s = 10.0


def _send_workload():
    return send_pair(2_500, 1_000)


def test_shared_launcher_reuses_equal_request(tmp_path):
    path = sim_config_file(tmp_path, 2)
    other = tmp_path / "other.json"
    other.write_text(json.dumps(json.loads(path.read_text()), indent=2), encoding="utf-8")
    workload = _send_workload()
    shared = SharedLauncher(FlowLauncher())

    first = shared.simulate(workload, path, run="a")
    again = shared.simulate(workload, path, run="a")
    elsewhere = shared.simulate(workload, path, run="b")

    assert first.program_finish_ns == again.program_finish_ns == elsewhere.program_finish_ns
    assert shared.counts == {"a": [1, 2], "b": [1, 1]}
    shared.simulate(workload, other, run="c")
    assert shared.counts["c"] == [0, 1]


def test_launcher_proxy_equals_direct(tmp_path):
    path = sim_config_file(tmp_path, 2)
    workload = _send_workload()
    parent_end, child_end = multiprocessing.Pipe()
    server = threading.Thread(
        target=serve_child, args=(SharedLauncher(FlowLauncher()), parent_end, "a"), daemon=True
    )
    server.start()

    try:
        [proxied] = results_within(
            _answer_s,
            lambda: LauncherProxy(child_end).simulate(workload, SimConfig.from_path(path)),
        )
    finally:
        child_end.close()

    direct = FlowLauncher().simulate(workload, SimConfig.from_path(path))
    assert proxied.program_finish_ns == direct.program_finish_ns
    server.join(_answer_s)
    assert not server.is_alive()
