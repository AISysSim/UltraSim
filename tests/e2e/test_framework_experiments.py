# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving experiment with real vLLM and a training experiment with real Megatron, each on a tiny
model config built in `tmp_path`, simulated from start to end through `ultrasim.simulate`. Every
input is built in the test; the machine profile names no calibration, so the simulation reads the
shipped one, which always holds its GPU's runs."""

import json

import ultrasim
from tests.builders import machine_profile_dir, tiny_hf_config, workload_file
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
                "gpu": "H20",
                "gpus": 2,
                "machine_profile": str(
                    machine_profile_dir(tmp_path, gpu_count=2, leaf_switch=True)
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


def test_training_experiment(tmp_path):
    sequences = [{"prompt_length": 64}] * 2
    experiment = Experiment.from_dict(
        {
            "model": str(tiny_hf_config(tmp_path, "llama")),
            "hardware": {
                "gpu": "H20",
                "gpus": 2,
                "machine_profile": str(
                    machine_profile_dir(tmp_path, gpu_count=2, leaf_switch=True)
                ),
            },
            "training": {
                "engine": "megatron",
                "options": {
                    "tensor_model_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "global_batch_size": 2,
                    "micro_batch_size": 1,
                },
                "gpus": [0, 1],
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": sequences}] * 2))},
        }
    )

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
