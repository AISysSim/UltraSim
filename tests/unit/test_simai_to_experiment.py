# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`tools.simai_to_experiment`: a SimAI topology and workload as a simai experiment."""

from pathlib import Path

import pytest

from tools.simai_to_experiment import main
from ultrasim.experiment import Experiment

pytestmark = pytest.mark.cpu_only

REPO = Path(__file__).resolve().parents[2]


def test_tool_writes_shipped_example(tmp_path):
    workload = "examples/simai/all_to_all_fattree_16.txt"
    topology = REPO / "examples/simai/FatTree_k4_16g_1gps_400Gbps_H100"

    assert main(["--workload", workload, "--topology", str(topology), "--out", str(tmp_path)]) == 0

    written = Experiment.from_yaml(tmp_path / "experiment.yaml")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["experiment.yaml"]
    assert written == Experiment.from_yaml(REPO / "examples/simai_all_to_all/16gpu_16srv.yaml")
