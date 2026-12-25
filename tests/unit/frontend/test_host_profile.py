# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A host profile's tables: a count priced at its row, and a missing row read at the highest."""

import pytest

from tests.builders import host_tables
from ultrasim.frontend.host_cost import HostProfile

pytestmark = pytest.mark.cpu_only


def test_host_cost_prices_count(tmp_path):
    categories, cuda_terms = host_tables(tmp_path, [("schedule", "vllm", "step", 2000)])
    profile = HostProfile(categories, cuda_terms)
    assert profile.category("schedule", "vllm", "step", 3).seconds == pytest.approx(6e-6)
    assert profile.unmeasured == set()
    categories, cuda_terms = host_tables(tmp_path, [("schedule", "vllm", "token", 1)])
    with pytest.raises(ValueError):
        HostProfile(categories, cuda_terms)


def test_host_cost_missing_row_reads_highest(tmp_path):
    categories, cuda_terms = host_tables(
        tmp_path,
        [
            ("schedule", "vllm", "step", 2000),
            ("schedule", "vllm", "request", 500),
            ("schedule", "megatron", "step", 1500),
        ],
        cuda_rows=[
            ("launch_floor", "kernel", "call", 4000, "measured"),
            ("sync", "event", "call", 100, "measured"),
        ],
    )
    profile = HostProfile(categories, cuda_terms)
    assert profile.row_ns(("schedule", "sglang", "step")) == 2000
    assert profile.row_ns(("schedule", "sglang", "request")) == 500
    assert profile.cuda_ns("graph_launch", "graph") == 4000
    assert profile.unmeasured == {
        "host schedule sglang step",
        "host schedule sglang request",
        "cuda graph_launch graph",
    }
