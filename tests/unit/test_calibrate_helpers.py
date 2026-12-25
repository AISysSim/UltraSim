# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The calibrate helpers: profile rows merged by key, closure terms placed on their resource, a
GPU profiling run written whole as a new run of the calibration, and the rounds that profile what
a simulation's table lacks."""

import pytest

from tests.builders import machine_profile_dir, write_profiling_run
from tests.fakes import FakeCalibration
from ultrasim.calibrate import (
    closure_units,
    format_points_above_efficiency_one,
    merge_profile_rows,
    open_calibration_run,
    profile_missing_op_calls,
)
from ultrasim.frontend.compute_modeling.pricing import (
    ProfiledOpCall,
    list_calibration_runs,
    read_profiled_op_calls,
    write_profiled_op_calls,
)
from ultrasim.frontend.compute_modeling.profiler import UnprofiledOpCall
from ultrasim.frontend.host_spans.closure import Terms
from ultrasim.machine_profile import MachineProfile

pytestmark = pytest.mark.cpu_only


def test_profile_rows_merge_by_key(tmp_path):
    profile = tmp_path / "host_costs.csv"
    merge_profile_rows(profile, [("c1", "vllm", "call", 5.0)])
    assert profile.read_text() == "category,framework,unit,value\nc1,vllm,call,5.0\n"

    merge_profile_rows(profile, [("c1", "vllm", "call", 5.0), ("c2", "vllm", "call", 7.0)])
    merge_profile_rows(profile, [("c1", "vllm", "call", 9.0), ("c3", "vllm", "call", 1.0)])

    assert profile.read_text() == (
        "category,framework,unit,value\nc1,vllm,call,9.0\nc2,vllm,call,7.0\nc3,vllm,call,1.0\n"
    )


def test_closure_units_place_rows_on_resource():
    calibration = FakeCalibration(
        terms={
            ("vllm", "loop", "EngineCore_0"): Terms(100.0, 2.0, 1, 4, 2),
            ("vllm", "loop_call", "EngineCore_0"): Terms(30.0, None, 1, 1, 1),
        }
    )

    rows = closure_units(calibration, (), (("EngineCore", "engine_host"),), {})

    assert sorted(rows) == [
        ("vllm", "loop", "engine_host", "byte", 2.0, "EngineCore_0"),
        ("vllm", "loop_call", "engine_host", "call", 130.0, "EngineCore_0"),
    ]


_EARLIER = "19700101T000000Z-earlier"
_CALLS = [ProfiledOpCall('["mm.default",[],[]]', 0, 0, 10, 20, {"kernel_only": (0.5, 1)})]


def _read_files(directory):
    """{path relative to `directory`: bytes} of every file under it."""
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _measure(calibration) -> None:
    """What a profiling run does: write its op calls into the one run `calibration` holds."""
    [run] = list_calibration_runs(calibration / "operators" / "b200")
    write_profiled_op_calls(run / "aten.mm" / "points.csv", _CALLS)


def test_calibration_run_keeps_earlier_runs(tmp_path):
    out = tmp_path / "out"
    write_profiling_run(out, "b200", _EARLIER, {"aten.add": _CALLS})
    earlier = _read_files(out)

    with open_calibration_run(out, "b200") as calibration:
        _measure(calibration)

    earlier_run, new_run = sorted(
        list_calibration_runs(out / "operators" / "b200"), key=lambda run: run.name
    )
    assert earlier_run.name == _EARLIER
    assert read_profiled_op_calls(new_run / "aten.mm" / "points.csv") == _CALLS
    assert {name: held for name, held in _read_files(out).items() if _EARLIER in name} == earlier
    assert not [path for path in out.iterdir() if path.name.startswith(".")]


def test_calibration_run_empty_adds_nothing(tmp_path):
    out = tmp_path / "out"
    write_profiling_run(out, "b200", _EARLIER, {"aten.add": _CALLS})
    earlier = _read_files(out)

    with open_calibration_run(out, "b200"):
        pass

    assert _read_files(out) == earlier
    assert [path.name for path in out.iterdir()] == ["operators"]


def test_interrupted_run_is_not_read(tmp_path):
    out = tmp_path / "out"
    earlier = write_profiling_run(out, "b200", _EARLIER, {"aten.add": _CALLS})
    profile = machine_profile_dir(tmp_path / "machine")

    with pytest.raises(KeyboardInterrupt):
        with open_calibration_run(out, "b200") as calibration:
            _measure(calibration)
            # a reader of `out` meanwhile, and a reader of what an interruption leaves
            assert MachineProfile.from_path(profile, [out]).list_profiling_runs("b200") == (
                earlier,
            )
            raise KeyboardInterrupt

    assert MachineProfile.from_path(profile, [out]).list_profiling_runs("b200") == (earlier,)
    assert list_calibration_runs(out / "operators" / "b200") == [earlier]
    assert [path.name for path in out.iterdir()] == ["operators"]


def test_killed_run_is_not_read(tmp_path):
    out = tmp_path / "out"
    profile = machine_profile_dir(tmp_path / "machine")
    killed = open_calibration_run(out, "b200")
    _measure(killed.__enter__())

    # the process dies here: the block never ends, so nothing is renamed
    assert MachineProfile.from_path(profile, [out]).list_profiling_runs("b200") == ()
    assert not (out / "operators").exists()


def test_report_names_points_above_one(tmp_path):
    # 1 MB moves in 1 ms at these peaks; a one-kernel call at 0.01 ms is the floor
    accelerator = {"peak_tflops_mm": 1, "peak_memory_bandwidth_GBps": 1, "multiprocessor_count": 4}
    floor = ProfiledOpCall('["floor"]', 0, 0, 0, 1, {"kernel_only": (0.01, 1)})

    def copy(name: str, ms: float) -> ProfiledOpCall:
        return ProfiledOpCall(f'["{name}"]', 0, 0, 0, 10**6, {"kernel_only": (ms, 1)})

    operators = tmp_path / "operators" / "b200"
    write_profiling_run(tmp_path, "b200", _EARLIER, {"x": [floor, copy("earlier fast", 0.26)]})
    write_profiling_run(
        tmp_path, "b200", "20260101T000000Z-new", {"x": [copy("fast", 0.51), copy("slow", 2.01)]}
    )

    lines = format_points_above_efficiency_one(tuple(list_calibration_runs(operators)), accelerator)

    # 1 ms of work in 0.5 ms past the floor: efficiency 2; the earlier run's point is not this run's
    assert len(lines) == 1
    assert '["fast"]' in lines[0] and "efficiency 2.000" in lines[0]


def test_profiling_rounds_keep_points_past_unreplayable_call():
    measurable = UnprofiledOpCall(
        "aten.mm", '["mm"]', 64, 1, 0, 0, frozenset({"kernel_only"}), '["mm"]'
    )
    unreplayable = UnprofiledOpCall(
        "vllm.moe_forward", '["moe"]', 64, 1, 0, 0, frozenset(), '["moe"]'
    )
    table = set()

    def list_missing_op_calls():
        return [call for call in (measurable, unreplayable) if call not in table]

    def measure_op_calls(calls):
        """Each call measured into the table, but no replay launches the unreplayable one."""
        table.update(call for call in calls if call != unreplayable)
        return sum(call == unreplayable for call in calls)

    profiled, missing = profile_missing_op_calls(list_missing_op_calls, measure_op_calls, 2)

    assert missing == [unreplayable]
    assert measurable in profiled
