# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The shared fakes hold: each fake is accepted by a product entry that takes it."""

import importlib.util
import sys

import pytest

from tests import builders, fakes
from tests.common import results_within

pytestmark = pytest.mark.cpu_only


def test_fake_serving_engine_runs_session(tmp_path):
    from ultrasim.frontend.host_cost import HostProfile
    from ultrasim.frontend.serving.loop import BatchEntry, Prompt, ServingSession

    batches = [(BatchEntry(0, "prefill", 8),), (BatchEntry(0, "decode", 1, kv_tokens=8),)]
    scheduler = fakes.FakeScheduler(batches=batches)
    engine = fakes.FakeServingEngine(
        builders.sim_config_file(tmp_path, 1),
        tmp_path,
        [scheduler],
        {(0, "step"): builders.step_timing(10_000)},
        HostProfile(*builders.host_tables(tmp_path, [("schedule", "vllm", "step", 0)])),
    )
    session = ServingSession(engine)
    session.restart()
    session.submit([Prompt(0, 8, 2)])
    session.advance(10**9)

    assert session.close().makespan_ns == 20_000
    assert scheduler.added == [Prompt(0, 8, 2)]
    assert len(session.result("engine", "serve").sim_calls) == 1


def test_fake_launcher_issues_launch(tmp_path):
    from ultrasim.frontend.task import issue_launch

    timeline = fakes.FakeTimeline(
        12_345, collective_times={(0, 2): (100, 350)}, kernel_device_time_ns=3_000_000_000
    )
    launcher = fakes.FakeLauncher(timeline=timeline, lower_s=0.1, launch_s=0.2)
    config_path = builders.sim_config_file(tmp_path, 2)
    _, _, sim_call = issue_launch(builders.compute_chain([40, 60]), config_path, launcher).result()

    assert (sim_call.finish_ns, sim_call.lower_s, sim_call.kernel_device_s) == (12_345, 0.1, 3.0)
    assert launcher.submit(builders.compute_chain([40]), None).result() is timeline
    failing = fakes.FakeLauncher(error=RuntimeError("launch"))
    with pytest.raises(RuntimeError):
        issue_launch(builders.compute_chain([40]), config_path, failing).result()


def test_fake_slot_serves_launch_scheduler():
    from ultrasim.engine.simulation.launch_scheduler import LaunchScheduler

    scheduler = LaunchScheduler([fakes.FakeSlot(0, 1 << 30, lambda workload: workload * 2)])
    [answers] = results_within(
        10.0,
        lambda: [scheduler.simulate(workload, None, {}) for workload in (5, 7)],
    )
    results_within(10.0, scheduler.close)

    assert answers == [10, 14]


def test_fake_nvcc_compiles_cubin(monkeypatch, tmp_path):
    from ultrasim.engine.kernel.compile import compile_cubin, target_sm
    from ultrasim.engine.simulation.launch import kernel_spec

    monkeypatch.delenv("ULTRASIM_CACHE_DIR", raising=False)
    monkeypatch.delenv("ULTRASIM_TARGET_SM", raising=False)
    fakes.fake_nvcc(monkeypatch, tmp_path, target_sm="sm_80")
    cubin = compile_cubin(kernel_spec(builders.mesh_config(2)))

    assert cubin.read_bytes() == b"fake cubin"
    assert cubin.parent == tmp_path / "cache" / "kernels"
    assert target_sm() == "sm_80"


def test_fake_modules_reach_require(monkeypatch):
    from ultrasim.frontend import MissingExtraError, require

    modules = fakes.fake_modules(monkeypatch, ["torch", "megatron"], absent_names=["vllm"])
    require("training")

    assert sys.modules["megatron"] is modules["megatron"]
    assert importlib.util.find_spec("vllm") is None
    with pytest.raises(MissingExtraError):
        require("serving")


def test_fake_data_dir_reaches_readers(monkeypatch, tmp_path):
    import ultrasim.paths
    from ultrasim import machine_profile

    directory = fakes.fake_data_dir(monkeypatch, tmp_path)

    assert ultrasim.paths.data_dir() == directory
    assert (
        machine_profile.get_default_calibration_directory()
        == directory / "calibrations" / "h20-node"
    )
