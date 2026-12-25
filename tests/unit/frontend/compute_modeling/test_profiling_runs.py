# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A GPU's profiling table is every run of every calibration it is read from, and the default
calibration's: a run is removed by deleting its directory, and no calibration hides another's
points."""

import shutil

import pytest

from tests import fakes
from tests.builders import calibration_directory, machine_profile_dir, write_profiling_run
from ultrasim.frontend.compute_modeling.pricing import (
    ProfiledOpCall,
    ProfilingTable,
    list_calibration_runs,
)
from ultrasim.machine_profile import MachineProfile

pytestmark = pytest.mark.cpu_only

# directories of ops outside aten: a table read recounts no row of theirs
_GEMM, _NORM = "transformer_engine_torch.generic_gemm", "transformer_engine_torch.rmsnorm_fwd"
_CONVERTED = "20251201T000000Z-converted"
_OLD, _NEW = "20260101T000000Z-aaaaaa", "20260201T000000Z-bbbbbb"


def _build_key(width: int) -> str:
    return f'["generic_gemm",[["tensor","bfloat16",[1,{width}],[{width},1]]],[]]'


def _build_point(width: int, ms: float, mode: str = "kernel_only") -> ProfiledOpCall:
    return ProfiledOpCall(_build_key(width), 0, 0, 0, 0, {mode: (ms, 1)})


def _build_table(tmp_path, calibrations) -> ProfilingTable:
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path / "machine"), calibrations)
    return ProfilingTable.from_run_directories(profile.list_profiling_runs("h20"))


def _read_ms(table: ProfilingTable, width: int, mode: str = "kernel_only"):
    return table.find_price(_GEMM, _build_key(width), 0, 0, mode)


@pytest.fixture(name="default")
def fixture_default(monkeypatch, tmp_path):
    """The default calibration of a fake data directory, holding one run of two points of width 1
    (1 ms) and width 2 (2 ms)."""
    default = fakes.fake_data_dir(monkeypatch, tmp_path) / "calibrations" / "h20-node"
    write_profiling_run(
        default, "h20", _CONVERTED, {_GEMM: [_build_point(1, 1.0), _build_point(2, 2.0)]}
    )
    return default


def test_listed_calibration_keeps_default_points(tmp_path, default):
    small = calibration_directory(tmp_path, "small", {})
    write_profiling_run(small, "h20", _OLD, {_NORM: [_build_point(7, 7.0)]})

    table = _build_table(tmp_path, [small])

    assert _read_ms(table, 1) == (1.0, 1, "measured")
    assert _read_ms(table, 2) == (2.0, 1, "measured")
    assert table.find_price(_NORM, _build_key(7), 0, 0, "kernel_only") == (7.0, 1, "measured")


def test_first_calibration_wins_newest_run(tmp_path, default):
    first = calibration_directory(tmp_path, "first", {})
    write_profiling_run(first, "h20", _OLD, {_GEMM: [_build_point(1, 10.0)]})
    write_profiling_run(first, "h20", _NEW, {_GEMM: [_build_point(1, 11.0)]})
    second = calibration_directory(tmp_path, "second", {})
    write_profiling_run(
        second, "h20", _NEW, {_GEMM: [_build_point(1, 20.0), _build_point(3, 23.0)]}
    )

    ordered = _build_table(tmp_path, [first, second])
    reversed_order = _build_table(tmp_path, [second, first])

    assert _read_ms(ordered, 1) == (11.0, 1, "measured")
    assert _read_ms(reversed_order, 1) == (20.0, 1, "measured")
    # a point only a later calibration holds, and one only the default calibration holds
    assert _read_ms(ordered, 3) == (23.0, 1, "measured")
    assert _read_ms(ordered, 2) == (2.0, 1, "measured")


def test_deleting_run_removes_points(tmp_path, default):
    calibration = calibration_directory(tmp_path, "mine", {})
    write_profiling_run(
        calibration, "h20", _OLD, {_GEMM: [_build_point(1, 10.0), _build_point(5, 15.0)]}
    )
    polluted = write_profiling_run(calibration, "h20", _NEW, {_GEMM: [_build_point(1, 99.0)]})
    assert _read_ms(_build_table(tmp_path, [calibration]), 1) == (99.0, 1, "measured")

    shutil.rmtree(polluted)

    table = _build_table(tmp_path, [calibration])
    assert _read_ms(table, 1) == (10.0, 1, "measured")
    assert _read_ms(table, 5) == (15.0, 1, "measured")
    assert list_calibration_runs(calibration / "operators" / "h20") == [
        calibration / "operators/h20" / _OLD
    ]


def test_run_keeps_earlier_modes(tmp_path, default):
    calibration = calibration_directory(tmp_path, "mine", {})
    eager = _build_point(1, 10.0, "kernel_only")
    write_profiling_run(calibration, "h20", _OLD, {_GEMM: [eager]})
    write_profiling_run(calibration, "h20", _NEW, {_GEMM: [_build_point(1, 4.0, "graph_replay")]})

    table = _build_table(tmp_path, [calibration])

    assert _read_ms(table, 1, "kernel_only") == (10.0, 1, "measured")
    assert _read_ms(table, 1, "graph_replay") == (4.0, 1, "measured")


def test_fixed_key_reads_first_calibration_at_any_step(tmp_path, default):
    # two calibrations profile one fixed-shape call, each at its own token count
    first = calibration_directory(tmp_path, "first", {})
    write_profiling_run(
        first,
        "h20",
        _OLD,
        {_GEMM: [ProfiledOpCall(_build_key(9), 16, 1, 0, 0, {"kernel_only": (1.0, 1)})]},
    )
    second = calibration_directory(tmp_path, "second", {})
    write_profiling_run(
        second,
        "h20",
        _OLD,
        {_GEMM: [ProfiledOpCall(_build_key(9), 8, 1, 0, 0, {"kernel_only": (2.0, 1)})]},
    )

    ordered = _build_table(tmp_path, [first, second])
    reversed_order = _build_table(tmp_path, [second, first])

    assert _read_ms(ordered, 9) == (1.0, 1, "measured")
    assert _read_ms(reversed_order, 9) == (2.0, 1, "measured")
    # an efficiency model learns the call once
    learned = [
        call for call in ordered.op_directory_to_calls[_GEMM] if call.key_template == _build_key(9)
    ]
    assert [call.tokens for call in learned] == [16]


def test_token_line_reads_one_run(tmp_path, default):
    template = '["generic_gemm",[["tensor","bfloat16",["$T",64],[64,1]]],[]]'
    first = calibration_directory(tmp_path, "first", {})
    write_profiling_run(
        first,
        "h20",
        _OLD,
        {
            _GEMM: [
                ProfiledOpCall(template, 8, 1, 0, 0, {"kernel_only": (1.0, 1)}),
                ProfiledOpCall(template, 32, 1, 0, 0, {"kernel_only": (4.0, 1)}),
            ]
        },
    )
    second = calibration_directory(tmp_path, "second", {})
    write_profiling_run(
        second,
        "h20",
        _OLD,
        {_GEMM: [ProfiledOpCall(template, 16, 1, 0, 0, {"kernel_only": (10.0, 1)})]},
    )

    table = _build_table(tmp_path, [first, second])

    # the first run's line alone, 1 ms at T = 8 to 4 ms at T = 32: 1 + 3 × (24 − 8) / 24 = 3 ms at
    # T = 24; the second run's point at T = 16 is no point of it
    key = template.replace('"$T"', "24")
    assert table.find_price(_GEMM, key, 24, 1, "kernel_only") == (3.0, 1, "interpolated")


def test_token_line_falls_to_next_run(tmp_path, default):
    template = '["generic_gemm",[["tensor","bfloat16",["$T",64],[64,1]]],[]]'
    first = calibration_directory(tmp_path, "first", {})
    write_profiling_run(
        first,
        "h20",
        _OLD,
        {
            _GEMM: [
                ProfiledOpCall(template, 8, 1, 0, 0, {"kernel_only": (1.0, 1)}),
                ProfiledOpCall(template, 32, 1, 0, 0, {"kernel_only": (4.0, 1)}),
            ]
        },
    )
    second = calibration_directory(tmp_path, "second", {})
    write_profiling_run(
        second,
        "h20",
        _OLD,
        {
            _GEMM: [
                ProfiledOpCall(template, 32, 1, 0, 0, {"kernel_only": (10.0, 1)}),
                ProfiledOpCall(template, 64, 1, 0, 0, {"kernel_only": (14.0, 1)}),
            ]
        },
    )

    table = _build_table(tmp_path, [first, second])

    def read(tokens: int):
        key = template.replace('"$T"', str(tokens))
        return table.find_price(_GEMM, key, tokens, 1, "kernel_only")

    # T = 48 is past the first run's line, which ends at T = 32: the second run's line, 10 ms at
    # T = 32 to 14 ms at T = 64, reads 10 + 4 × (48 − 32) / 32 = 12 ms
    assert read(48) == (12.0, 1, "interpolated")
    # inside the first run's line, the first run's alone: 1 + 3 × (24 − 8) / 24 = 3 ms
    assert read(24) == (3.0, 1, "interpolated")
    # past every line
    assert read(96) is None
