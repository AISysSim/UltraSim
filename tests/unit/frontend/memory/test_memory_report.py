# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The verdict on a rank's peak memory."""

import pytest

from ultrasim.frontend.memory import PeakMemory, report_memory


@pytest.mark.parametrize(
    ("peak_bytes", "memory_fit"),
    [
        # 80 bytes left for PyTorch: a peak 10 % higher than 72 is 79.2, than 73 is 80.3
        pytest.param(72, "ok", id="ok"),
        pytest.param(73, "at_risk", id="over at 10 % more"),
        pytest.param(80, "at_risk", id="exactly full"),
        pytest.param(81, "out_of_memory", id="over"),
    ],
)
def test_memory_fit_bounds(peak_bytes, memory_fit):
    peak_memory = PeakMemory({"parameters": 30, "activations": peak_bytes - 30})
    assert report_memory(peak_memory, non_torch_bytes=20, gpu_memory_bytes=100) == {
        "peak_memory_bytes": peak_bytes,
        "memory_headroom_bytes": 80 - peak_bytes,
        "memory_fit": memory_fit,
        "holder_to_peak_bytes": {"parameters": 30, "activations": peak_bytes - 30},
    }


@pytest.mark.parametrize(
    ("activation_bytes", "memory_fit"),
    [
        # 80 bytes left for PyTorch, 50 of them the KV cache's: 27 bytes 10 % higher are 29.7, 28
        # are 30.8
        pytest.param(17, "ok", id="ok"),
        pytest.param(18, "at_risk", id="over at 10 % more"),
        pytest.param(21, "out_of_memory", id="over"),
    ],
)
def test_kv_cache_takes_no_margin(activation_bytes, memory_fit):
    # the engine sizes its KV cache, so its bytes are known
    peak_memory = PeakMemory({"parameters": 10, "activations": activation_bytes, "kv_cache": 50})
    metrics = report_memory(peak_memory, non_torch_bytes=20, gpu_memory_bytes=100)
    assert metrics["memory_fit"] == memory_fit
