# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving experiment with real vLLM and a training experiment with real Megatron, each on a tiny
model config built in `tmp_path`, simulated from start to end through `ultrasim.simulate`. Every
input is built in the test; the machine profile names no calibration, so the simulation reads the
shipped one, which always holds its GPU's runs."""

import json

import pytest

import ultrasim
from tests.builders import h20_accelerator, machine_profile_dir, tiny_hf_config, workload_file
from ultrasim.experiment import Experiment


def written_metrics(out) -> dict:
    """The `metrics.json` a simulation wrote into `out`."""
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def serving_experiment(tmp_path, family: str = "qwen3", **options) -> Experiment:
    """Four short requests to a tiny model of `family` on one engine of two ranks, launched with
    `options`."""
    requests = [
        {"prompt_length": 16 + 8 * index, "response_length": 4, "arrival_ns": 1_000 * index}
        for index in range(4)
    ]
    return Experiment.from_dict(
        {
            "model": str(tiny_hf_config(tmp_path, family)),
            "hardware": {
                "gpus": 2,
                "machine_profile": str(
                    machine_profile_dir(tmp_path, gpu_count=2, roce_switch=True)
                ),
            },
            "serving": {
                "engine": "vllm",
                "options": {"tensor_parallel_size": 2, "max_model_len": 1024, **options},
                "instances": [{"role": "both", "gpus": [0, 1]}],
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": requests}]))},
        }
    )


# 1,024 tokens of KV cache hold the four requests; the cache an H20 admits for this tiny model is
# tens of millions of blocks, and vLLM builds an object a block.
FEW_BLOCKS = 64


def test_serving_experiment(tmp_path):
    experiment = serving_experiment(tmp_path, num_gpu_blocks_override=FEW_BLOCKS)

    ultrasim.simulate(experiment, out=tmp_path / "first")
    ultrasim.simulate(experiment, out=tmp_path / "second")

    first = written_metrics(tmp_path / "first")
    assert first["requests"] == 4
    assert first == written_metrics(tmp_path / "second")
    assert first["kv_block_count"] == FEW_BLOCKS
    assert first["memory_fit"] == "ok"
    holder_to_bytes = first["holder_to_peak_bytes"]
    assert set(holder_to_bytes) >= {"parameters", "activations", "kv_cache"}
    assert sum(holder_to_bytes.values()) == first["peak_memory_bytes"]
    assert "| kv_cache |" in (tmp_path / "first" / "breakdown.md").read_text(encoding="utf-8")


def test_serving_memory_equals_symbolic(tmp_path):
    """A symbolic trace holds no memory of its own: the metrics come from vLLM's concrete run."""
    concrete = serving_experiment(tmp_path, num_gpu_blocks_override=FEW_BLOCKS)
    declared = concrete.to_dict()
    declared["serving"]["enable_symbolic_tracing"] = True
    ultrasim.simulate(concrete, out=tmp_path / "concrete")
    ultrasim.simulate(Experiment.from_dict(declared), out=tmp_path / "symbolic")

    names = (
        "peak_memory_bytes",
        "holder_to_peak_bytes",
        "memory_headroom_bytes",
        "memory_fit",
        "kv_block_count",
    )
    first, second = (written_metrics(tmp_path / name) for name in ("concrete", "symbolic"))
    assert {name: first[name] for name in names} == {name: second[name] for name in names}


def test_serving_memory_moe_workspace(tmp_path):
    """`other` holds the buffers vLLM's MoE kernels share, which grow with the step's tokens."""
    tokens_to_other_bytes = {}
    for tokens in (8192, 16384):
        experiment = serving_experiment(
            tmp_path,
            "qwen3_moe",
            num_gpu_blocks_override=FEW_BLOCKS,
            max_num_batched_tokens=tokens,
        )
        ultrasim.simulate(experiment, out=tmp_path / str(tokens))
        holder_to_bytes = written_metrics(tmp_path / str(tokens))["holder_to_peak_bytes"]
        tokens_to_other_bytes[tokens] = holder_to_bytes["other"]

    # 2 experts a token, two bf16 buffers of hidden size 64
    workspace_token_bytes = 2 * (64 + 64) * 2
    grown_bytes = tokens_to_other_bytes[16384] - tokens_to_other_bytes[8192]
    assert grown_bytes == 8192 * workspace_token_bytes


def test_serving_memory_too_small_to_launch(tmp_path):
    """vLLM refuses to start when its share of the GPU is less than its engine takes, a declared
    KV cache or not; with none, it has no block to serve with."""
    no_room = {"gpu_memory_utilization": 0.001}
    declared = serving_experiment(tmp_path, **no_room, num_gpu_blocks_override=FEW_BLOCKS)
    ultrasim.simulate(declared, out=tmp_path / "declared")
    ultrasim.simulate(serving_experiment(tmp_path, **no_room), out=tmp_path / "derived")

    assert written_metrics(tmp_path / "declared")["memory_fit"] == "out_of_memory"
    assert written_metrics(tmp_path / "declared")["requests"] == 4
    derived = written_metrics(tmp_path / "derived")
    assert derived["memory_fit"] == "out_of_memory"
    assert derived["kv_block_count"] == 0
    assert "requests" not in derived


def build_training_experiment(
    directory, gpu_count: int = 2, global_batch_size: int = 2, machine=None, **options
) -> Experiment:
    """Two steps of `global_batch_size` 64-token sequences on a tiny llama, one sequence a
    micro-batch, data parallel over `gpu_count` GPUs of the machine profile `machine`, else of one
    of H20s, with `options` added; its inputs are written in `directory`."""
    if machine is None:
        machine = machine_profile_dir(directory, gpu_count=gpu_count, roce_switch=True)
    sequences = [{"prompt_length": 64}] * global_batch_size
    return Experiment.from_dict(
        {
            "model": str(tiny_hf_config(directory, "llama")),
            "hardware": {"gpus": gpu_count, "machine_profile": str(machine)},
            "training": {
                "engine": "megatron",
                "options": {
                    "tensor_model_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "global_batch_size": global_batch_size,
                    "micro_batch_size": 1,
                    **options,
                },
                "gpus": list(range(gpu_count)),
            },
            "workload": {"file": str(workload_file(directory, [{"sequences": sequences}] * 2))},
        }
    )


@pytest.fixture(scope="module")
def base_training_out(tmp_path_factory):
    """The output directory of `build_training_experiment` at its defaults."""
    directory = tmp_path_factory.mktemp("base_training")
    ultrasim.simulate(build_training_experiment(directory), out=directory / "out")
    return directory / "out"


def test_training_experiment(tmp_path):
    experiment = build_training_experiment(tmp_path)

    ultrasim.simulate(experiment, out=tmp_path / "first")
    ultrasim.simulate(experiment, out=tmp_path / "second")

    first = written_metrics(tmp_path / "first")
    assert first == written_metrics(tmp_path / "second")
    assert first["memory_fit"] == "ok"
    beyond_any_gpu = 1 << 50
    declared = Experiment.from_dict(
        {**experiment.to_dict(), "memory": {"trainer_non_torch_bytes": beyond_any_gpu}}
    )
    ultrasim.simulate(declared, out=tmp_path / "declared")
    over = written_metrics(tmp_path / "declared")
    # a process that holds more than the GPU's memory leaves PyTorch none
    assert over["peak_memory_bytes"] == first["peak_memory_bytes"]
    assert over["memory_headroom_bytes"] < 0
    assert over["memory_fit"] == "out_of_memory"
    assert over["train_step_s"] == first["train_step_s"]


def build_mixed_machine(directory):
    """A machine profile of two GPUs of two GPU models, `SLOW` and `FAST`, that differ only in their
    peaks and that no calibration holds."""
    slow = {
        **h20_accelerator,
        "peak_tflops_mm": h20_accelerator["peak_tflops_mm"] / 4,
        "peak_memory_bandwidth_GBps": h20_accelerator["peak_memory_bandwidth_GBps"] / 4,
    }
    return machine_profile_dir(
        directory,
        gpu_count=2,
        roce_switch=True,
        accelerators={"SLOW": slow, "FAST": h20_accelerator},
        gpu_types=["FAST", "SLOW"],
    )


def check_mixed_devices(metrics: dict, breakdown: str) -> None:
    """That rank 0 is on the faster GPU model and rank 1 on the slower, each at its own times."""
    devices = metrics["devices"]
    assert {name: device["ranks"] for name, device in devices.items()} == {"FAST": [0], "SLOW": [1]}
    assert devices["SLOW"]["compute_s"][0] > devices["FAST"]["compute_s"][0] > 0
    assert devices["FAST"]["compute_s"] == [metrics["firings"]["train_step"]["compute_s"]]
    assert devices["FAST"]["peak_flops_per_s"] == 4 * devices["SLOW"]["peak_flops_per_s"]
    assert metrics["calibrated"] is False
    assert "| SLOW | 1 |" in breakdown


def test_megatron_simulates_two_gpu_models(tmp_path):
    experiment = build_training_experiment(
        tmp_path, machine=build_mixed_machine(tmp_path), tensor_model_parallel_size=2
    )

    metrics = ultrasim.simulate(experiment, out=tmp_path / "out").metrics

    check_mixed_devices(metrics, (tmp_path / "out" / "breakdown.md").read_text(encoding="utf-8"))
    peaks = [device["peak_flops_per_s"] for device in metrics["devices"].values()]
    capacity_flops = sum(peaks) * metrics["train_step_s"]
    assert metrics["mfu"] == pytest.approx(metrics["model_flops"] / capacity_flops)


def test_torchtitan_simulates_two_gpu_models(tmp_path):
    pytest.importorskip("torchtitan")
    # work enough that the peaks set each GPU operation's time: the efficiency that an uncalibrated
    # GPU model takes for a matrix multiply far below the measured sizes can fall as its peaks rise
    sequences = [{"prompt_length": 2048, "batch_size": 16}]
    experiment = Experiment.from_dict(
        {
            "model": "llama3/debugmodel",
            "hardware": {"gpus": 2, "machine_profile": str(build_mixed_machine(tmp_path))},
            "training": {
                "engine": "torchtitan",
                "options": {
                    "training.seq_len": 2048,
                    "training.local_batch_size": 8,
                    "parallelism.data_parallel_shard_degree": 2,
                },
                "gpus": [0, 1],
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": sequences}]))},
        }
    )

    metrics = ultrasim.simulate(experiment, out=tmp_path / "out").metrics

    check_mixed_devices(metrics, (tmp_path / "out" / "breakdown.md").read_text(encoding="utf-8"))


def test_training_reports_utilization(base_training_out):
    metrics = written_metrics(base_training_out)

    assert 0 < metrics["mfu"] <= metrics["hfu"] <= 1
    # nothing is recomputed
    assert metrics["hardware_flops"] == metrics["model_flops"]
    # the H20's 148 TFLOPS on 2 GPUs
    assert metrics["peak_flops_per_s"] == 148e12
    capacity_flops = 2 * 148e12 * metrics["train_step_s"]
    assert metrics["mfu"] == pytest.approx(metrics["model_flops"] / capacity_flops)
    breakdown = (base_training_out / "breakdown.md").read_text(encoding="utf-8")
    assert "\n\n## Operators\n\n" in breakdown


def test_training_model_flops_hand_count(base_training_out):
    """The matrix multiplies and attention of the tiny llama, counted from its shapes."""
    tokens, sequence_count, layer_count = 64, 4, 2
    hidden, feed_forward, vocabulary = 64, 256, 1024
    heads, kv_heads, head_dim = 4, 2, 16
    # (in, out) of each linear layer; the gated feed-forward's first makes the gate and the value
    layer_linears = [
        (hidden, (heads + 2 * kv_heads) * head_dim),
        (heads * head_dim, hidden),
        (hidden, 2 * feed_forward),
        (feed_forward, hidden),
    ]
    linears = layer_linears * layer_count + [(hidden, vocabulary)]
    linear_flops = sum(2 * tokens * inputs * outputs for inputs, outputs in linears)
    # twice the forward: the input's gradient and the weight's, the first linear layer's input
    # included, since the embedding before it is trained
    linear_backward_flops = 2 * linear_flops
    # a causal query attends the keys up to itself; scores and output each take a multiply and an
    # add per pair and head element
    causal_pairs = tokens * (tokens + 1) // 2
    attention_flops = layer_count * 2 * 2 * heads * causal_pairs * head_dim
    # the gradients of the two products take twice the forward, and the scores are computed again
    attention_backward_flops = 2.5 * attention_flops
    hand_count = sequence_count * (
        linear_flops + linear_backward_flops + attention_flops + attention_backward_flops
    )

    model_flops = written_metrics(base_training_out)["model_flops"]
    assert model_flops == pytest.approx(hand_count, rel=0.01)


def test_training_flops_match_across_data_parallel(tmp_path):
    gpu_count_to_model_flops = {}
    for gpu_count in (2, 4):
        directory = tmp_path / str(gpu_count)
        directory.mkdir()
        experiment = build_training_experiment(directory, gpu_count, global_batch_size=4)
        ultrasim.simulate(experiment, out=directory / "out")
        gpu_count_to_model_flops[gpu_count] = written_metrics(directory / "out")["model_flops"]

    assert gpu_count_to_model_flops[2] == gpu_count_to_model_flops[4]


def test_training_flops_under_overlap_grad_reduce(tmp_path):
    """Two micro-batches a mini-batch: with the option, the closing one and the other are two
    traced micro-batches with a launch count each."""
    option_to_model_flops = {}
    for is_overlapped in (False, True):
        directory = tmp_path / str(is_overlapped)
        directory.mkdir()
        experiment = build_training_experiment(
            directory, global_batch_size=4, overlap_grad_reduce=is_overlapped
        )
        ultrasim.simulate(experiment, out=directory / "out")
        option_to_model_flops[is_overlapped] = written_metrics(directory / "out")["model_flops"]

    assert option_to_model_flops[True] == option_to_model_flops[False]


def test_training_recomputation_adds_hardware_flops(tmp_path, base_training_out):
    experiment = build_training_experiment(
        tmp_path,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
    )
    ultrasim.simulate(experiment, out=tmp_path / "out")

    metrics = written_metrics(tmp_path / "out")
    assert metrics["hardware_flops"] > metrics["model_flops"]
    assert metrics["hfu"] > metrics["mfu"]
    assert metrics["model_flops"] == written_metrics(base_training_out)["model_flops"]
