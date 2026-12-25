# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The bytes the recorder counts for a call that reads its first argument only in part: an index
read reads its source at the elements it gathers, and an overwrite writes its target once without
reading it, and an index write moves its target's indexed rows alone. A profiling table read from
disk counts an aten row's bytes by the same rule."""

import torch

from tests.builders import write_profiling_run
from ultrasim.frontend import tracing
from ultrasim.frontend.compute_modeling.pricing import (
    ProfiledOpCall,
    ProfilingTable,
    format_op_call_key,
    get_op_call_key,
    list_calibration_runs,
)

BF16, INT64 = 2, 8


class _PartialReads(torch.nn.Module):
    def forward(self, source, index, weight, tokens, target):
        torch.gather(source, 1, index)
        torch.nn.functional.embedding(tokens, weight)
        target.copy_(source)
        target.zero_()


def _get_recorded_bytes() -> dict[str, int]:
    with torch.device("meta"):
        model = _PartialReads()
    with tracing.record(world_size=1, model=model) as recording:
        model(
            torch.randn(64, 32, dtype=torch.bfloat16),
            torch.zeros(64, 4, dtype=torch.int64),
            torch.randn(1000, 32, dtype=torch.bfloat16),
            torch.zeros(16, dtype=torch.int64),
            torch.empty(64, 32, dtype=torch.bfloat16),
        )
    return {operation.name: operation.bytes for operation in recording.operations}


def test_index_read_counts_output_elements():
    recorded = _get_recorded_bytes()

    # the index, the 64 x 4 gathered elements read, and the same written
    assert recorded["gather.default"] == 64 * 4 * INT64 + 2 * 64 * 4 * BF16
    # the token ids, and 16 rows of 32 read from the table and written
    assert recorded["embedding.default"] == 16 * INT64 + 2 * 16 * 32 * BF16


def test_overwrite_counts_its_target_once():
    recorded = _get_recorded_bytes()

    assert recorded["copy_.default"] == 2 * 64 * 32 * BF16
    assert recorded["zero_.default"] == 64 * 32 * BF16


class _IndexWrites(torch.nn.Module):
    def forward(self, target, rows, values, mask):
        target.index_put_((rows,), values)
        target.index_put_((rows,), values, accumulate=True)
        target[mask] = 0


def _get_index_write_bytes() -> list[int]:
    with torch.device("meta"):
        model = _IndexWrites()
    with tracing.record(world_size=1, model=model) as recording:
        model(
            torch.empty(64, 32, dtype=torch.bfloat16),
            torch.zeros(16, dtype=torch.int64),
            torch.randn(16, 32, dtype=torch.bfloat16),
            torch.zeros(64, dtype=torch.bool),
        )
    writes = [op for op in recording.operations if op.name == "index_put_.default"]
    return [operation.bytes for operation in writes]


def test_index_write_counts_indexed_rows():
    overwrite, accumulate, masked = _get_index_write_bytes()

    # the 16 row indices and the 16 x 32 values read, and the 16 indexed rows of 32 written
    assert overwrite == 16 * INT64 + 16 * 32 * BF16 + 16 * 32 * BF16
    # the same, and the 16 indexed rows read before they are added to
    assert accumulate == 16 * INT64 + 16 * 32 * BF16 + 2 * 16 * 32 * BF16
    # a scalar written under a mask is a masked fill: the 64-row mask, the scalar, and the whole
    # 64 x 32 target read and written
    assert masked == 64 + BF16 + 2 * 64 * 32 * BF16


def test_profiling_table_counts_aten_rows(tmp_path):
    with torch.device("meta"):
        model = _PartialReads()
    with tracing.record(world_size=1, model=model) as recording:
        model(
            torch.randn(64, 32, dtype=torch.bfloat16),
            torch.zeros(64, 4, dtype=torch.int64),
            torch.randn(1000, 32, dtype=torch.bfloat16),
            torch.zeros(16, dtype=torch.int64),
            torch.empty(64, 32, dtype=torch.bfloat16),
        )
    gather = next(op for op in recording.operations if op.name == "gather.default")
    key = format_op_call_key(get_op_call_key(gather))
    # a row an earlier count wrote: the whole source read
    stale = ProfiledOpCall(key, 0, 0, 0, gather.bytes + 64 * 32 * BF16, {"kernel_only": (0.01, 1)})
    write_profiling_run(tmp_path, "h20", "20260101T000000Z-aaaaaa", {"aten.gather": [stale]})

    table = ProfilingTable.from_run_directories(
        list_calibration_runs(tmp_path / "operators" / "h20")
    )

    assert table.op_directory_to_calls["aten.gather"][0].moved_bytes == gather.bytes
