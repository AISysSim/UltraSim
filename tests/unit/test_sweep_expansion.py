# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A sweep block expands to one resolved experiment a point, named by its index and values, and its
summary lists each point's metrics."""

import json

import pytest

from tests.builders import chakra_et_experiment, mesh_machine, send_pair_nodes
from ultrasim.sweep import expand, write_summary

pytestmark = pytest.mark.cpu_only


def _experiment(tmp_path, sweep):
    return chakra_et_experiment(tmp_path, mesh_machine(2), send_pair_nodes(1_000), sweep=sweep)


def test_sweep_expands_zip_and_grid(tmp_path):
    experiment = _experiment(
        tmp_path,
        {
            "zip": {"chakra_et.prefix": ["two", "four"]},
            "grid": {"hardware.network.payload_mtu_bytes": [1000, 2000, 4096]},
        },
    )

    points = expand(experiment)

    assert len(points) == 6
    assert points[0][0] == "000-prefix=two-payload_mtu_bytes=1000"
    assert points[5][0] == "005-prefix=four-payload_mtu_bytes=4096"
    assert [
        (point.chakra_et.prefix, point.hardware.network["payload_mtu_bytes"], point.sweep)
        for _, point in points
    ] == [(prefix, mtu, {}) for prefix in ("two", "four") for mtu in (1000, 2000, 4096)]
    pathed = expand(_experiment(tmp_path, {"grid": {"chakra_et.prefix": ["a/b"]}}))
    assert "a_b" in pathed[0][0]
    assert "/" not in pathed[0][0]


@pytest.mark.parametrize(
    "sweep",
    [
        pytest.param(
            {
                "zip": {
                    "chakra_et.prefix": ["two", "four"],
                    "hardware.network.payload_mtu_bytes": [1000],
                }
            },
            id="zip-lengths-differ",
        ),
        pytest.param({"grid": {"hardware.network.not_a_setting": [1]}}, id="key-names-no-field"),
    ],
)
def test_sweep_rejects_malformed(tmp_path, sweep):
    with pytest.raises(ValueError):
        expand(_experiment(tmp_path, sweep))


def test_sweep_summary_lists_text_metrics(tmp_path):
    experiment = _experiment(tmp_path, {"grid": {"chakra_et.prefix": ["two", "four"]}})
    points = expand(experiment)
    for (name, _), memory_fit in zip(points, ("ok", "out_of_memory"), strict=True):
        (tmp_path / name).mkdir()
        metrics = {"train_step_s": 1.5, "memory_fit": memory_fit}
        (tmp_path / name / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    assert write_summary(experiment, points, tmp_path) == 0

    assert (tmp_path / "summary.md").read_text(encoding="utf-8").splitlines() == [
        "| run | chakra_et.prefix | train_step_s | memory_fit | status |",
        "| --- | --- | --- | --- | --- |",
        "| 000-prefix=two | two | 1.5000 | ok | ok |",
        "| 001-prefix=four | four | 1.5000 | out_of_memory | ok |",
    ]
