# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The bytes an op call allocates inside itself (`scratch_bytes`), read from the profiling table: a
measured point, linear between two points of its line, and None where no run measured it."""

import pytest

from tests.builders import calibration_directory, machine_profile_dir
from ultrasim.frontend.compute_modeling.pricing import (
    ProfiledOpCall,
    ProfilingTable,
    read_profiled_op_calls,
    write_profiled_op_calls,
)
from ultrasim.machine_profile import MachineProfile

pytestmark = pytest.mark.cpu_only

_DIRECTORY = "aten.sum"
_TEMPLATE = '["sum.dim_IntList",[["tensor","bfloat16",["$T",64],[64,1]],[0]],[]]'
_TIME = {"kernel_only": (0.01, 1)}


def _key(tokens: int) -> str:
    return _TEMPLATE.replace('"$T"', str(tokens))


def _call(tokens: int, scratch_bytes: int | None) -> ProfiledOpCall:
    return ProfiledOpCall(_TEMPLATE, tokens, 1, 0, 0, _TIME, scratch_bytes)


def _lookup(table: ProfilingTable, tokens: int) -> int | None:
    return table.find_scratch_bytes(_DIRECTORY, _key(tokens), tokens, 1)


def test_scratch_bytes_column_follows_moved_bytes_and_round_trips(tmp_path):
    calls = [_call(8, 22544384), _call(16, None)]
    path = tmp_path / _DIRECTORY / "points.csv"

    write_profiled_op_calls(path, calls)

    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("key,tokens,request_count,flops,moved_bytes,scratch_bytes,")
    assert read_profiled_op_calls(path) == calls


def test_file_without_the_column_reads_as_not_measured(tmp_path):
    path = tmp_path / _DIRECTORY / "points.csv"
    path.parent.mkdir()
    path.write_text(
        "key,tokens,request_count,flops,moved_bytes,kernel_only_ms,kernel_only_kernel_count,"
        "graph_replay_ms,graph_replay_kernel_count\n"
        f'"{_TEMPLATE.replace(chr(34), chr(34) * 2)}",8,1,0,0,0.01,1,,\n',
        encoding="utf-8",
    )

    (read,) = read_profiled_op_calls(path)

    assert read.scratch_bytes is None
    assert _lookup(ProfilingTable({_DIRECTORY: [read]}), 8) is None


def test_empty_cell_is_not_measured_and_zero_is_measured():
    table = ProfilingTable({_DIRECTORY: [_call(8, None), _call(16, 0)]})

    assert _lookup(table, 8) is None
    assert _lookup(table, 16) == 0


def test_scratch_is_linear_between_two_points_of_its_line():
    table = ProfilingTable({_DIRECTORY: [_call(8, 1000), _call(16, 3000), _call(32, 3000)]})

    assert _lookup(table, 8) == 1000
    assert _lookup(table, 12) == 2000
    assert _lookup(table, 24) == 3000
    assert _lookup(table, 4) is None
    assert _lookup(table, 64) is None


def test_scratch_line_skips_a_point_that_was_not_measured():
    table = ProfilingTable({_DIRECTORY: [_call(8, 1000), _call(16, None), _call(32, 3000)]})

    assert _lookup(table, 16) == 1667


def test_first_run_with_a_measurement_wins_and_an_older_run_fills_a_gap():
    newer = {_DIRECTORY: [_call(8, 500), _call(16, None)]}
    older = {_DIRECTORY: [_call(8, 900), _call(16, 1500)]}

    table = ProfilingTable(newer, older)

    assert _lookup(table, 8) == 500
    assert _lookup(table, 16) == 1500


def test_graph_row_merges_into_a_point_without_dropping_its_scratch(tmp_path):
    from ultrasim.frontend.compute_modeling.profiler import merge_profiled_rows

    row = {"key": _TEMPLATE, "tokens": 8, "request_count": 1, "flops": 0, "moved_bytes": 0}
    eager = {**row, "kernel_only_ms": 0.01, "kernel_only_kernel_count": 1, "scratch_bytes": 4096}
    graph = {**row, "graph_replay_ms": 0.02, "graph_replay_kernel_count": 1}

    merge_profiled_rows([(_DIRECTORY, eager)], tmp_path)
    merge_profiled_rows([(_DIRECTORY, graph)], tmp_path)

    (merged,) = read_profiled_op_calls(tmp_path / _DIRECTORY / "points.csv")
    assert merged.scratch_bytes == 4096
    assert set(merged.mode_to_ms_and_kernel_count) == {"kernel_only", "graph_replay"}


def test_workspace_bytes_is_read_from_a_calibration_and_none_without_it(tmp_path):
    measured = calibration_directory(
        tmp_path, "measured", {"non_torch_units.json": {"workspace_bytes": 9568256}}
    )
    shipped = calibration_directory(
        tmp_path, "shipped", {"non_torch_units.json": {"nccl_connect_bytes": {"2": 100}}}
    )
    directory = machine_profile_dir(tmp_path)

    assert MachineProfile.from_path(directory, [measured]).workspace_bytes == 9568256
    assert MachineProfile.from_path(directory, [shipped]).workspace_bytes is None
