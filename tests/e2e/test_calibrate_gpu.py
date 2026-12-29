# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim calibrate --type gpu` on a serving instance (real vLLM, each call replayed on this
host's GPU), the H20's shipped profiling table read beside it: each command writes one new
run of the calibration for what the GPU's profiling table lacks, and changes no earlier run; the
command adds the CUDA terms that the experiment's simulation reads and the GPU model's file
lacks."""

import json
from pathlib import Path

import ultrasim
from tests.builders import (
    experiment_yaml,
    h20_accelerator,
    machine_profile_dir,
    tiny_hf_config,
    workload_file,
)
from ultrasim import calibrate
from ultrasim.cli import main
from ultrasim.experiment import Experiment
from ultrasim.frontend.compute_modeling.pricing import ProfilingTable, list_calibration_runs
from ultrasim.frontend.host_cards import list_host_cards
from ultrasim.machine_profile import MachineProfile

ROOT = Path(__file__).resolve().parents[2]
LLAMA = ROOT / "data/models/llama_3_2_1b.json"
QWEN3_32B = ROOT / "data/models/qwen3_32b.json"
GPU_COUNT = 8
# token budgets past the shipped table's 8,192, so a command always finds calls it lacks
FIRST_TOKENS, SECOND_TOKENS = 12288, 24576


def _build_experiment(
    tmp_path,
    machine,
    batched_tokens: int,
    compilation: dict,
    model: Path = LLAMA,
    tensor_parallel_size: int = 1,
    max_num_seqs: int = 4,
    max_model_len: int = 64,
) -> Experiment:
    """One instance of `model` at `tensor_parallel_size` scheduling `batched_tokens` a step under
    vLLM's `compilation_config` `compilation`. A calibration traces every captured size and prices
    a batch for every KV length and request count, so few captured sizes and low limits keep a test
    short."""
    requests = [{"prompt_length": 16 + 8 * index, "response_length": 4} for index in range(4)]
    return Experiment.from_dict(
        {
            "model": str(model),
            "hardware": {"gpus": GPU_COUNT, "machine_profile": str(machine)},
            "serving": {
                "engine": "vllm",
                "options": {
                    "tensor_parallel_size": tensor_parallel_size,
                    "max_model_len": max_model_len,
                    "max_num_seqs": max_num_seqs,
                    "max_num_batched_tokens": batched_tokens,
                    "compilation_config": compilation,
                    "num_gpu_blocks_override": 4096,
                },
                "instances": [{"role": "both", "gpus": list(range(tensor_parallel_size))}],
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": requests}]))},
        }
    )


def _read_files(directory):
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _read_points(runs) -> set:
    """Each (op directory, key template, tokens, requests, mode) that `runs` hold a time of."""
    table = ProfilingTable.from_run_directories(runs)
    return {
        (directory, call.key_template, call.tokens, call.request_count, mode)
        for directory, calls in table.op_directory_to_calls.items()
        for call in calls
        for mode in call.mode_to_ms_and_kernel_count
    }


def _build_machine(tmp_path, server_count: int = 1) -> Path:
    major, minor = list_host_cards()[0].compute_capability
    return machine_profile_dir(
        tmp_path / "machine",
        gpu_count=GPU_COUNT,
        server_count=server_count,
        roce_switch=True,
        compute_capability=f"{major}.{minor}",
    )


def test_calibrate_gpu_writes_missing_points(tmp_path):
    machine = _build_machine(tmp_path)
    out = tmp_path / "calibration"
    operators = out / "operators" / "h20"
    # captured up to the shipped table's 8,192 tokens, so every step past it is eager
    first_experiment, second_experiment = (
        _build_experiment(tmp_path, machine, tokens, {"cudagraph_capture_sizes": [8, 8192]})
        for tokens in (FIRST_TOKENS, SECOND_TOKENS)
    )

    calibrate.calibrate(first_experiment, out)
    [first] = list_calibration_runs(operators)
    first_files = _read_files(first)

    calibrate.calibrate(second_experiment, out)
    second, same_first = list_calibration_runs(operators)
    assert same_first == first
    assert _read_files(first) == first_files
    # the second run holds only points the first run did not
    first_points, second_points = _read_points([first]), _read_points([second])
    assert first_points and second_points
    assert not first_points & second_points

    # a third command finds nothing missing, so it adds no run; reading both runs covers it
    calibrate.calibrate(second_experiment, out)
    assert list_calibration_runs(operators) == [second, first]
    table_runs = MachineProfile.from_path(machine, [out]).list_profiling_runs("h20")
    assert first_points | second_points <= _read_points(table_runs)


def test_calibrate_gpu_profiles_new_attention_layer(tmp_path):
    # Qwen3-32B at one KV head per query head, an attention layer the shipped table holds no point
    # of: the command replays a sample of its batches, decodes in graph replay and prefills
    # kernel-only. A graph replays its batch on caches past twice the L2, so the large KV heads keep
    # it short
    config = json.loads(QWEN3_32B.read_text(encoding="utf-8"))
    model = tmp_path / "qwen3_32b_kv64.json"
    model.write_text(json.dumps({**config, "num_key_value_heads": 64}), encoding="utf-8")
    out = tmp_path / "calibration"
    experiment = _build_experiment(
        tmp_path,
        _build_machine(tmp_path),
        4096,
        {"cudagraph_capture_sizes": [64, 4096]},
        model,
        max_num_seqs=64,
        max_model_len=1024,
    )

    calibrate.calibrate(experiment, out)

    [run] = list_calibration_runs(out / "operators" / "h20")
    attention_points = [
        (json.loads(key), mode)
        for directory, key, _, _, mode in _read_points([run])
        if directory == "vllm.unified_attention_with_output"
    ]
    assert {mode for _, mode in attention_points} == {"kernel_only", "graph_replay"}
    # a loaded server's prefill step runs many decodes beside long chunks: the sample holds such
    # batches, since a model learned on decodes and lone prefills under-prices them
    query_lengths = [
        [query for query, _ in dict(key[-1][1])["sequences"]] for key, _ in attention_points
    ]
    assert any(lengths.count(1) >= 32 and max(lengths) >= 512 for lengths in query_lengths)


def test_calibrate_gpu_fits_tensor_parallel_token_lines(tmp_path):
    # Qwen3-32B at tensor parallel 8, compiled, past its largest captured size: each eager step
    # copies every all-reduce's input, and the fused kernels and that copy are each profiled on a
    # token line. The shipped table holds this attention layer, so no attention call is replayed,
    # and holds the fused kernels at some steps only, which must not keep the others off their line
    out = tmp_path / "calibration"
    experiment = _build_experiment(
        tmp_path,
        _build_machine(tmp_path),
        2048,
        {"cudagraph_capture_sizes": [8, 512]},
        QWEN3_32B,
        tensor_parallel_size=8,
    )

    calibrate.calibrate(experiment, out)

    [run] = list_calibration_runs(out / "operators" / "h20")
    directory_to_calls = ProfilingTable.from_run_directories([run]).op_directory_to_calls
    fused = directory_to_calls.get("inductor_fused_kernel", [])
    assert fused and all("$" in call.key_template for call in fused)
    copy = '["tensor","uint8",["$(10240 * T)"],[1]]'
    assert {call.key_template for call in directory_to_calls.get("aten.copy_", [])} == {
        f'["copy_.default",[{copy},{copy}],[]]'
    }


def test_calibrate_command_leaves_out_unread_cuda_terms(tmp_path, capfd):
    machine = _build_machine(tmp_path, server_count=GPU_COUNT)
    experiment = _build_experiment(tmp_path, machine, 4096, {"cudagraph_capture_sizes": [8, 4096]})
    path = experiment_yaml(tmp_path, experiment.to_dict())
    out = tmp_path / "calibration"

    assert main(["calibrate", "--type", "gpu", "--input", str(path), "--out", str(out)]) == 0

    # a serving simulation reads no CUDA term
    assert not list(out.rglob("cuda_terms.csv"))
    printed = capfd.readouterr().out
    # the command names the GPU model and each card it uses, by the driver's name
    assert f"GPU MODEL H20 on card 0 {list_host_cards()[0].name}\n" in printed
    assert "LEFT OUT CUDA terms of H20: launch_floor, graph_launch, sync, " in printed


def _write_training_experiment(tmp_path, machine, options: dict) -> Path:
    """Llama 3.2 1B under Megatron on the first card of each of `machine`'s servers, with
    `options` beside the least a training step needs."""
    sequences = [{"prompt_length": 1024, "response_length": 0}] * GPU_COUNT
    experiment = Experiment.from_dict(
        {
            "model": str(LLAMA),
            "hardware": {"gpus": GPU_COUNT, "machine_profile": str(machine)},
            "training": {
                "engine": "megatron",
                "gpus": list(range(GPU_COUNT)),
                "options": {
                    "tensor_model_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "global_batch_size": GPU_COUNT,
                    "micro_batch_size": 1,
                    **options,
                },
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": sequences}]))},
        }
    )
    return experiment_yaml(tmp_path, experiment.to_dict())


def _read_terms(rows: str) -> set[str]:
    return {line.split(",")[0] for line in rows.splitlines()}


def test_calibrate_command_adds_missing_cuda_terms(tmp_path):
    # one card a server: the terms of an offloaded optimizer step take 68 GiB of host memory for
    # each card that they are measured on, and every card of rank 0's server is
    machine = _build_machine(tmp_path, server_count=GPU_COUNT)
    out = tmp_path / "calibration"
    arguments = ["calibrate", "--type", "gpu", "--out", str(out), "--input"]
    cuda_terms = out / "operators" / "h20" / "cuda_terms.csv"

    assert main([*arguments, str(_write_training_experiment(tmp_path, machine, {}))]) == 0
    first = cuda_terms.read_text(encoding="utf-8")
    assert _read_terms(first) == {"term", "sync", "nccl_enqueue"}

    offloaded = {"optimizer_cpu_offload": True, "optimizer_offload_fraction": 1.0}
    path = _write_training_experiment(tmp_path, machine, offloaded)
    assert main([*arguments, str(path)]) == 0
    both = cuda_terms.read_text(encoding="utf-8")
    assert both.startswith(first)
    assert _read_terms(both[len(first) :]) == {"copy", "offloaded_step", "numa_capacity"}

    # a third command finds every term it reads
    assert main([*arguments, str(path)]) == 0
    assert cuda_terms.read_text(encoding="utf-8") == both


def test_calibrate_rank_measures_own_gpu_model(tmp_path):
    """Of a job on two GPU models, `rank=1` measures what rank 1's needs of the step recorded for
    rank 0's, so a simulation then reads every time of rank 1's from the calibration."""
    major, minor = list_host_cards()[0].compute_capability
    machine = machine_profile_dir(
        tmp_path / "machine",
        gpu_count=2,
        server_count=2,
        roce_switch=True,
        accelerators={
            "H20": {**h20_accelerator, "compute_capability": "9.0"},
            "OTHER": {**h20_accelerator, "compute_capability": f"{major}.{minor}"},
        },
        gpu_types=["H20", "OTHER"],
    )
    sequences = [{"prompt_length": 64, "batch_size": 2}]
    experiment = Experiment.from_dict(
        {
            "model": str(tiny_hf_config(tmp_path, "llama")),
            "hardware": {"gpus": 2, "machine_profile": str(machine)},
            "training": {
                "engine": "megatron",
                "gpus": [0, 1],
                "options": {
                    "tensor_model_parallel_size": 2,
                    "pipeline_model_parallel_size": 1,
                    "global_batch_size": 2,
                    "micro_batch_size": 1,
                },
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": sequences}]))},
        }
    )
    out = tmp_path / "calibration"

    calibrate.calibrate(experiment, out, rank=1)

    assert [path.name for path in (out / "operators").iterdir()] == ["other"]
    declared = experiment.to_dict()
    declared["hardware"]["calibrations"] = [str(out)]
    calibrated = Experiment.from_dict(declared)
    metrics = ultrasim.simulate(calibrated, out=tmp_path / "out").metrics
    labels = set(metrics["devices"]["OTHER"]["label_to_time_fraction"])
    assert labels
    assert labels <= {"measured", "interpolated"}
    # the default calibration holds the H20
    assert metrics["calibrated"] is True
