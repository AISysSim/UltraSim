# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The verdict on a rank's peak memory."""

import pytest

from ultrasim.frontend.memory import PeakMemory, report_memory
from ultrasim.frontend.task import report_device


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


def test_device_report_compares_own_capacity():
    peak_memory = PeakMemory({"activations": 1_500})

    def report(capacity_bytes: int) -> dict:
        memory = report_memory(peak_memory, non_torch_bytes=0, gpu_memory_bytes=capacity_bytes)
        accelerator = {"peak_tflops_mm": 2, "gpu_memory_bytes": capacity_bytes}
        return report_device([0, 2], [0.5, 0.25], accelerator, memory, {"measured": 3, "b": 1})

    assert report(1_000)["memory_fit"] == "out_of_memory"
    assert report(2_000) == {
        "ranks": [0, 2],
        "compute_s": [0.5, 0.25],
        "peak_flops_per_s": 2e12,
        "peak_memory_bytes": 1_500,
        "memory_capacity_bytes": 2_000,
        "memory_fit": "ok",
        "label_to_time_fraction": {"b": 0.25, "measured": 0.75},
    }
