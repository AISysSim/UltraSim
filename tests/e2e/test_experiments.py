# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim.simulate` end to end on the real kernel launcher: a chakra_et experiment, a sweep of it
and a list of two, each built in `tmp_path`. The module imports no framework."""

import ultrasim
from tests.builders import chakra_et_experiment, mesh_machine, send_pair_nodes
from ultrasim.result import Result


def chakra_et_experiment_of(tmp_path, payload_bytes=100_000, **declared):
    """A two-rank chakra_et experiment of one send of `payload_bytes` on Config A's machine, its
    traces in `tmp_path`/traces."""
    return chakra_et_experiment(
        tmp_path, mesh_machine(2), send_pair_nodes(payload_bytes), **declared
    )


def simulated(metrics: dict) -> dict:
    """The metrics without the launch's device time and its grid, the values two launches of one
    input need not share."""
    counters = {
        name: value
        for name, value in metrics["counters"].items()
        if name not in ("kernel_device_time_ns", "launch_grid_blocks")
    }
    return {**metrics, "counters": counters}


def test_chakra_et_experiment(tmp_path):
    experiment = chakra_et_experiment_of(tmp_path)

    result = ultrasim.simulate(experiment, out=tmp_path / "out", flows=True)

    assert (tmp_path / "out/metrics.json").is_file()
    assert result.metrics == Result.from_path(tmp_path / "out").metrics
    flows = (tmp_path / "out/flows.csv").read_text(encoding="utf-8").splitlines()
    assert flows[0] == "source,destination,bytes,start_ns,finish_ns,fct_ns"
    assert len(flows) == 2  # the header and the program's one flow
    assert flows[1].startswith("0,1,100000,")


def test_sweep_experiment(tmp_path):
    sweep = {"grid": {"hardware.network.payload_mtu_bytes": [1000, 4096]}}
    experiment = chakra_et_experiment_of(tmp_path, sweep=sweep)

    result = ultrasim.simulate(experiment, out=tmp_path / "out")

    assert list(result.runs) == ["000-payload_mtu_bytes=1000", "001-payload_mtu_bytes=4096"]
    assert result.failed == {}


def test_experiment_list(tmp_path):
    items = [
        chakra_et_experiment_of(tmp_path / "first", payload_bytes=100_000),
        chakra_et_experiment_of(tmp_path / "second", payload_bytes=40_000),
    ]

    listed = ultrasim.simulate(items, out=tmp_path / "list")
    alone = [
        ultrasim.simulate(item, out=tmp_path / f"alone{index}") for index, item in enumerate(items)
    ]

    assert listed.failed == {}
    for index, result in enumerate(alone):
        assert simulated(listed.runs[f"{index:03d}"].metrics) == simulated(result.metrics)
    assert simulated(alone[0].metrics) != simulated(alone[1].metrics)
