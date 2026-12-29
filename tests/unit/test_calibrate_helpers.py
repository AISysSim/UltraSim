# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The calibrate helpers: profile rows merged by key, closure terms placed on their resource, a
GPU profiling run written whole as a new run of the calibration, and the rounds that profile what
a simulation's table lacks; the types and the CUDA terms a command measures, and the cards of the
host it measures on."""

import dataclasses
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests.builders import (
    calibration_directory,
    experiment_yaml,
    h20_accelerator,
    machine_profile_dir,
    serving_mapping,
    write_profiling_run,
)
from tests.fakes import FakeCalibration
from ultrasim.calibrate import (
    add_cuda_term_rows,
    calibrate,
    calibrate_cuda_terms,
    closure_units,
    format_points_above_efficiency_one,
    host,
    list_cuda_terms,
    merge_profile_rows,
    open_calibration_run,
    profile_missing_op_calls,
    read_cuda_term_keys,
    select_measured_types,
    select_missing_cuda_terms,
)
from ultrasim.cli import main
from ultrasim.experiment import Experiment
from ultrasim.frontend.compute_modeling.pricing import (
    ProfiledOpCall,
    list_calibration_runs,
    read_profiled_op_calls,
    write_profiled_op_calls,
)
from ultrasim.frontend.compute_modeling.profiler import UnprofiledOpCall
from ultrasim.frontend.host_cards import HostCard, build_card_environment, select_measured_cards
from ultrasim.frontend.host_spans.closure import Terms
from ultrasim.frontend.host_spans.drivers import check_driver_runs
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


def test_no_profile_row_writes_no_table(tmp_path, capsys):
    absent, held = tmp_path / "absent.csv", tmp_path / "held.csv"
    merge_profile_rows(held, [("c1", "vllm", "call", 5.0)])
    capsys.readouterr()

    for profile in (absent, held):
        merge_profile_rows(profile, [])

    assert not absent.exists()
    assert held.read_text() == "category,framework,unit,value\nc1,vllm,call,5.0\n"
    printed = capsys.readouterr().out
    assert f"WROTE no row to {absent}" in printed
    assert f"WROTE no row to {held}" in printed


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


_HOST_CARDS = [
    HostCard(0, "Server Edition", "GPU-a", (12, 0)),
    HostCard(1, "Server Edition", "GPU-b", (12, 0)),
    HostCard(2, "Workstation Edition", "GPU-c", (12, 0)),
]
_EVERY_UUID = {"GPU-a", "GPU-b", "GPU-c"}


def test_card_environment_names_cards_in_bus_order():
    # CUDA numbers a process's devices in the order of the variable, once it is told the bus order
    assert build_card_environment([0, 2]) == {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0,2",
    }


@pytest.mark.parametrize(
    ("visible_uuids", "local_indices", "expected"),
    [
        (_EVERY_UUID, [2, 0], ["GPU-a", "GPU-c"]),
        # a server of eight, on a host of three
        (_EVERY_UUID, [0, 1, 2, 3, 4, 5, 6, 7], ["GPU-a", "GPU-b", "GPU-c"]),
        (_EVERY_UUID, [2, 3], ["GPU-c"]),
        ({"GPU-b", "GPU-c"}, [0, 1], ["GPU-b"]),
    ],
)
def test_measured_cards_are_held_and_visible(visible_uuids, local_indices, expected):
    cards = select_measured_cards(_HOST_CARDS, visible_uuids, local_indices)

    assert [card.uuid for card in cards] == expected


def test_measured_cards_rejects_host_without_any():
    with pytest.raises(ValueError, match=r"local_index \[3, 4\], and this host has 3 cards"):
        select_measured_cards(_HOST_CARDS, _EVERY_UUID, [4, 3])


def test_measured_cards_rejects_all_hidden():
    with pytest.raises(ValueError, match=r"CUDA_VISIBLE_DEVICES hides cards \[0, 1\]"):
        select_measured_cards(_HOST_CARDS, {"GPU-c"}, [0, 1])


def _training_experiment(
    engine: str, gpu_count: int = 1, options: dict | None = None
) -> Experiment:
    return Experiment.from_dict(
        {
            "model": "tiny_model",
            "hardware": {"gpus": gpu_count},
            "training": {
                "engine": engine,
                "gpus": list(range(gpu_count)),
                **({"options": options} if options else {}),
            },
            "workload": {"file": "workload.json"},
        }
    )


def test_measured_types_follow_engine_drivers():
    megatron, torchtitan = _training_experiment("megatron"), _training_experiment("torchtitan")
    serving = Experiment.from_dict(serving_mapping([{"role": "both", "gpus": [0]}]))

    assert select_measured_types(megatron, None) == ("gpu", "cpu")
    assert select_measured_types(serving, None) == ("gpu", "cpu")
    assert select_measured_types(serving, "cpu") == ("cpu",)
    assert select_measured_types(torchtitan, None) == ("gpu",)
    with pytest.raises(ValueError, match="no driver for torchtitan"):
        select_measured_types(torchtitan, "cpu")


def test_calibrate_rejects_serving_several_gpu_models(tmp_path):
    machine = machine_profile_dir(
        tmp_path,
        accelerators={"H20": h20_accelerator, "H100": h20_accelerator},
        gpu_types=["H20", "H100"],
    )
    declared = serving_mapping([{"role": "both", "gpus": [0]}, {"role": "both", "gpus": [1]}])
    declared["hardware"]["machine_profile"] = str(machine)

    with pytest.raises(ValueError, match="several GPU models"):
        calibrate(Experiment.from_dict(declared), tmp_path / "out", rank=1)
    assert not (tmp_path / "out").exists()


@pytest.fixture
def megatron_configs(monkeypatch):
    """megatron-core's three config modules, each class with the fields' defaults of its own that
    the offloaded optimizer reads."""

    @dataclasses.dataclass
    class OptimizerConfig:
        optimizer_cpu_offload: bool = False
        optimizer_offload_fraction: float = 0.0

    @dataclasses.dataclass
    class EmptyConfig:
        pass

    for name in ("", ".core", ".core.distributed", ".core.optimizer", ".core.transformer"):
        monkeypatch.setitem(sys.modules, f"megatron{name}", ModuleType(f"megatron{name}"))
    for path, class_name, config in (
        (
            "distributed.distributed_data_parallel_config",
            "DistributedDataParallelConfig",
            EmptyConfig,
        ),
        ("optimizer.optimizer_config", "OptimizerConfig", OptimizerConfig),
        ("transformer.transformer_config", "TransformerConfig", EmptyConfig),
    ):
        module = ModuleType(f"megatron.core.{path}")
        setattr(module, class_name, config)
        monkeypatch.setitem(sys.modules, module.__name__, module)


_OFFLOADED = {"optimizer_cpu_offload": True, "optimizer_offload_fraction": 1.0}
_RECORDING = ("sync", "nccl_enqueue")


@pytest.mark.parametrize(
    ("options", "server_count", "expected"),
    [
        ({}, 1, _RECORDING),
        # megatron-core offloads a share of 0 until the fraction is given
        ({"optimizer_cpu_offload": True}, 1, _RECORDING),
        (_OFFLOADED, 1, (*_RECORDING, "concurrent_copy", "offloaded_step", "numa_capacity")),
        # one rank a server copies alone
        (_OFFLOADED, 2, (*_RECORDING, "copy", "offloaded_step", "numa_capacity")),
    ],
)
def test_cuda_terms_follow_optimizer_offload(
    tmp_path, megatron_configs, options, server_count, expected
):
    machine = machine_profile_dir(
        tmp_path, gpu_count=2, server_count=server_count, leaf_switch=True
    )
    experiment = _training_experiment("megatron", gpu_count=2, options=options)

    assert list_cuda_terms(experiment, MachineProfile.from_path(machine)) == expected


def test_cuda_terms_follow_framework(tmp_path):
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path))
    serving = Experiment.from_dict(serving_mapping([{"role": "both", "gpus": [0]}]))

    assert list_cuda_terms(serving, profile) == ()
    assert list_cuda_terms(_training_experiment("torchtitan"), profile) == ("sync", "nccl_enqueue")


_CUDA_HEADER = "term,variant,unit,value,source\n"
# a value the writer would not spell this way, a recorded row, and no line end after the last row
_HELD_CUDA_ROWS = (
    "sync,item,call,9.50,measured\n"
    'numa_capacity,rank_pages,byte,255550554112.0,"measured run, node 0"'
)


def test_cuda_term_rows_keep_held_rows(tmp_path):
    path = calibration_directory(
        tmp_path, "own", {"operators/h20/cuda_terms.csv": _CUDA_HEADER + _HELD_CUDA_ROWS}
    ) / ("operators/h20/cuda_terms.csv")

    add_cuda_term_rows(
        path,
        [("sync", "event", "call", 4.0, "measured"), ("sync", "item", "call", 7.0, "measured")],
    )

    assert path.read_text(encoding="utf-8") == (
        f"{_CUDA_HEADER}{_HELD_CUDA_ROWS}\nsync,event,call,4.0,measured\n"
    )
    assert [each.name for each in path.parent.iterdir()] == ["cuda_terms.csv"]


def test_cuda_term_rows_start_table(tmp_path):
    path = tmp_path / "operators" / "h20" / "cuda_terms.csv"

    add_cuda_term_rows(path, [("sync", "item", "call", 7.0, "measured")])

    assert path.read_text(encoding="utf-8") == f"{_CUDA_HEADER}sync,item,call,7.0,measured\n"


def test_missing_cuda_terms_lack_variant(tmp_path):
    path = tmp_path / "cuda_terms.csv"
    rows = "copy,h2d_pinned,byte,1,measured\nlaunch_floor,kernel,kernel,1,measured\n"
    path.write_text(_CUDA_HEADER + rows, encoding="utf-8")

    # `copy` has four variants and the table one of them
    missing = select_missing_cuda_terms(
        ("launch_floor", "copy", "graph_launch"), read_cuda_term_keys(path)
    )

    assert missing == ("copy", "graph_launch")


def test_calibrate_reports_unmeasured_cuda_terms(tmp_path, capsys):
    rows = f"{_HELD_CUDA_ROWS}\ngraph_launch,graph,graph,1,measured\n"
    out = calibration_directory(
        tmp_path, "own", {"operators/h20/cuda_terms.csv": _CUDA_HEADER + rows}
    )

    # the one term read is held, so nothing runs on a card
    calibrate_cuda_terms(out, "H20", [], ("graph_launch",))

    kept, left_out = capsys.readouterr().out.splitlines()
    assert kept.startswith("KEPT CUDA terms of H20: sync, numa_capacity, graph_launch;")
    assert left_out.startswith(
        "LEFT OUT CUDA terms of H20: launch_floor, copy, concurrent_copy, offloaded_step, "
        "memory_release, memory_map, ipc_collect, ipc_export, nccl_enqueue, nccl_comm_init;"
    )
    assert (out / "operators/h20/cuda_terms.csv").read_text(encoding="utf-8") == (
        _CUDA_HEADER + rows
    )


_FOUR_RANKS = {"tensor_parallel_size": 4}


@pytest.mark.parametrize(
    ("instances", "options", "process_count"),
    [
        # one engine stands for every combined instance
        ([{"role": "both", "gpus": [0]}, {"role": "both", "gpus": [1]}], None, 1),
        ([{"role": "both", "gpus": [0, 1, 2, 3]}], _FOUR_RANKS, 4),
        # one prefill and one decode engine stand for every such instance
        (
            [
                {"role": "decode", "gpus": [8, 9, 10, 11]},
                {"role": "decode", "gpus": [12, 13, 14, 15]},
                {"role": "prefill", "gpus": [0, 1, 2, 3]},
            ],
            _FOUR_RANKS,
            8,
        ),
    ],
)
def test_serving_driver_needs_gpu_per_process(instances, options, process_count):
    experiment = Experiment.from_dict(serving_mapping(instances, options=options))

    check_driver_runs(experiment, process_count)
    with pytest.raises(ValueError, match=f"runs {process_count} processes .* sees "):
        check_driver_runs(experiment, process_count - 1)


def test_training_driver_needs_gpu_per_rank():
    experiment = _training_experiment("megatron", gpu_count=16)

    check_driver_runs(experiment, 16)
    with pytest.raises(ValueError, match="runs 16 processes .* sees 8 GPUs"):
        check_driver_runs(experiment, 8)


def test_host_calibrations_at_once_keep_own_spans(tmp_path, monkeypatch):
    experiment = Experiment.from_dict(serving_mapping([{"role": "both", "gpus": [0]}]))
    out = tmp_path / "calibration"
    span_files = []

    def run_engine(_command, env, check):
        assert check
        spans = Path(env["HOST_SPANS_DIR"])
        own_file = spans / f"spans.{len(span_files)}.jsonl"
        own_file.touch()
        span_files.append(own_file)
        if len(span_files) == 1:
            # a second calibration into the same directory, while the first one's engine runs
            host(experiment, out)
        assert list(spans.iterdir()) == [own_file]

    benchmarks = SimpleNamespace(stdout=[], wait=lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_options: benchmarks)
    monkeypatch.setattr(subprocess, "run", run_engine)

    host(experiment, out)

    assert len(span_files) == 2
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("arguments", [["--type", "cuda"], ["--type", "gpu"]])
def test_calibrate_command_rejects_arguments(tmp_path, arguments):
    # `cuda` is no type; `gpu` reads an experiment
    if "cuda" in arguments:
        path = experiment_yaml(tmp_path, _training_experiment("megatron").to_dict())
        arguments = [*arguments, "--input", str(path)]

    with pytest.raises(SystemExit) as refused:
        main(["calibrate", *arguments, "--out", str(tmp_path / "out")])

    assert refused.value.code == 2
    assert not (tmp_path / "out").exists()
