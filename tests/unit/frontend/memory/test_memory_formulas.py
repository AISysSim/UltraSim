# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The bytes a serving engine rank holds beyond PyTorch's, priced from measured units."""

from tests.fakes import FakeVllmParallelConfig
from ultrasim.frontend.memory.formulas import runtime_non_torch_bytes


def test_runtime_memory_prices_missing_high():
    config = FakeVllmParallelConfig(tensor_parallel=2)
    unmeasured = set()

    def priced(parts):
        return runtime_non_torch_bytes(
            {2: 100},
            {"gemm": 7, "add": 3},
            0,
            {"graph": 3, "kernel_node": 1},
            config,
            parts,
            (2, 10),
            unmeasured,
        )

    # 100 for the tensor parallel group, 7 for the gemm image, 2 * 3 + 10 * 1 for the graphs
    assert priced({"gemm"}) == 100 + 7 + 6 + 10 == 123
    assert unmeasured == set()
    assert priced({"attn"}) == 123
    assert unmeasured == {"kernel_image_bytes attn"}
