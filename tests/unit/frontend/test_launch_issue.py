# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A launch issued on a launcher.

Its result reads the timeline, and its error surfaces at result.
"""

import pytest

from tests.builders import compute_chain, sim_config_file
from tests.fakes import FakeLauncher, FakeTimeline
from ultrasim.frontend.task import issue_launch

pytestmark = pytest.mark.cpu_only


def test_launch_result_reads_timeline(tmp_path):
    config = sim_config_file(tmp_path, 2)
    workload = compute_chain([40, 60])
    timeline = FakeTimeline(
        12345,
        collective_times={(0, 7): (100, 350), (1, 7): (0, 999)},
        kernel_device_time_ns=3_000_000_000,
    )
    launcher = FakeLauncher(timeline=timeline, lower_s=0.1, launch_s=0.2)
    _, _, sim_call = issue_launch(workload, config, launcher).result()
    assert sim_call.finish_ns == 12345
    assert sim_call.compute_s == pytest.approx(100e-9)
    assert sim_call.collective_s == pytest.approx(250e-9)
    assert (sim_call.lower_s, sim_call.launch_s) == (0.1, 0.2)
    assert sim_call.kernel_device_s == 3.0
    assert sim_call.uses == 1
    failing = issue_launch(workload, config, FakeLauncher(error=RuntimeError("refused")))
    with pytest.raises(RuntimeError):
        failing.result()
