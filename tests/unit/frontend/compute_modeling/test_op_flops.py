# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The flops the recorder gives a call: its op class's count, 0 for an op with none."""

import torch
from torch.nn import functional

from ultrasim.frontend import tracing


class _Calls(torch.nn.Module):
    """Runs `calls` inside a module, where the recorder records."""

    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def forward(self, _):
        self.calls()


def _get_recorded_flops(calls, names) -> list[tuple[str, int]]:
    """(name, flops) of each recorded call of an op in `names` (the inputs' `randn` left out)."""
    with torch.device("meta"):
        model = _Calls(calls)
    with tracing.record(world_size=1, model=model) as recording:
        model(torch.randn(1))
    return [
        (operation.name, operation.flops)
        for operation in recording.operations
        if operation.name.split(".")[0] in names
    ]


def test_recording_counts_matmul_flops():
    def calls():
        left, right = torch.randn(3, 8), torch.randn(8, 5)
        torch.mm(left, right)
        torch.addmm(torch.randn(5), left, right)
        torch.bmm(torch.randn(4, 3, 8), torch.randn(4, 8, 5))

    # 2 x rows x columns x inner: 2 x 3 x 5 x 8 = 240; the bmm 4 batches of it
    assert _get_recorded_flops(calls, {"mm", "addmm", "bmm"}) == [
        ("mm.default", 240),
        ("addmm.default", 240),
        ("bmm.default", 960),
    ]


def test_recording_counts_causal_attention_pairs():
    def calls():
        query = torch.randn(1, 2, 4, 8)
        key, value = torch.randn(1, 2, 6, 8), torch.randn(1, 2, 6, 8)
        functional.scaled_dot_product_attention(query, key, value)
        functional.scaled_dot_product_attention(query, key, value, is_causal=True)

    # 2 x heads x pairs x (query-key head dim + value head dim): every 4 x 6 = 24 pairs, then the
    # top-left causal mask's 1 + 2 + 3 + 4 = 10
    flash = {"_scaled_dot_product_flash_attention_for_cpu"}
    assert [flops for _, flops in _get_recorded_flops(calls, flash)] == [
        2 * 2 * 24 * (8 + 8),
        2 * 2 * 10 * (8 + 8),
    ]


def test_recording_counts_elementwise_as_zero():
    def calls():
        torch.randn(3, 8) + torch.randn(3, 8)

    assert _get_recorded_flops(calls, {"add"}) == [("add.Tensor", 0)]


def test_recording_counts_matmul_overload_flops():
    def calls():
        left, right = torch.randn(3, 8), torch.randn(8, 5)
        batch_left, batch_right = torch.randn(4, 3, 8), torch.randn(4, 8, 5)
        torch.mm(left, right, out=torch.empty(3, 5))
        torch.addmm(torch.randn(5), left, right, out=torch.empty(3, 5))
        torch.bmm(batch_left, batch_right, out=torch.empty(4, 3, 5))
        torch.baddbmm(torch.randn(5), batch_left, batch_right, out=torch.empty(4, 3, 5))
        left, right = left.bfloat16(), right.bfloat16()
        batch_left, batch_right = batch_left.bfloat16(), batch_right.bfloat16()
        # (torch's fake tensors cannot run `addmm.dtype` or `baddbmm.dtype`: their decomposition
        # reads `out_dtype` as `beta`)
        torch.ops.aten.mm.dtype(left, right, torch.float32)
        torch.ops.aten.bmm.dtype(batch_left, batch_right, torch.float32)

    # each counts as its default overload: 240 for a 3 x 8 by 8 x 5 product, 960 for 4 batches
    assert _get_recorded_flops(calls, {"mm", "addmm", "bmm", "baddbmm"}) == [
        ("mm.out", 240),
        ("addmm.out", 240),
        ("bmm.out", 960),
        ("baddbmm.out", 960),
        ("mm.dtype", 240),
        ("bmm.dtype", 960),
    ]
