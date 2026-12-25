# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A tiny Megatron model recorded by real Megatron with `overlap_grad_reduce` on and off.

With the option on the recorded step is a closing micro-batch of a non-first batch: each gradient
bucket's reduce-scatter is issued inside backward, where Megatron issues it, and every bucket is
waited after the last backward layer, where `finish_grad_sync` waits it. Without that bucket work
the graph is the one an experiment that never names the option records.
"""

import difflib
import json
import types

import pytest
import torch
import torch.distributed as dist

from tests.builders import tiny_hf_config
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend import tracing
from ultrasim.frontend.training.batch import equal_rows
from ultrasim.frontend.training.megatron.engine import build_megatron_parallelism
from ultrasim.frontend.training.megatron.step import megatron_record
from ultrasim.frontend.training.megatron.trace import (
    PendingLaunchWithoutOverlapError,
    finalize_model_gradients,
    megatron_micro_batch,
)

LAYER_COUNT = 4
# the tiny model's gradient buffer holds some hundreds of thousands of elements, so a bucket of
# 20,000 closes several times in one buffer
BUCKET_ELEMENTS = 20_000


def recorded_graph(tmp_path, is_moe: bool, **options):
    """The tiny model's micro-batch recorded through Megatron's own step on two ranks, at the
    parallelism `options` name: data parallel 2, or for the MoE model expert parallel 2, whose
    experts have no data-parallel peer."""
    parallelism = build_megatron_parallelism(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=2 if is_moe else 1,
        expert_tensor_parallel_size=1,
        world_size=2,
        **options,
    )
    config = json.loads(
        (tiny_hf_config(tmp_path, "qwen3", layer_count=LAYER_COUNT) / "config.json").read_text(
            encoding="utf-8"
        )
    )
    if is_moe:
        config |= {
            "architectures": ["Qwen3MoeForCausalLM"],
            "model_type": "qwen3_moe",
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "norm_topk_prob": True,
        }
    graph, _ = megatron_micro_batch(
        {"config": config, "overrides": {}}, parallelism, equal_rows(1, 64), True, megatron_record
    )
    return graph


def bucket_reduces(operations):
    """The position of each reduce-scatter launch of `operations`."""
    return [
        index
        for index, operation in enumerate(operations)
        if operation.collective == CollectiveKind.REDUCE_SCATTER
    ]


def outline(operations):
    return [(operation.name, operation.module, operation.backward) for operation in operations]


@pytest.fixture(scope="module", params=["dense", "moe"])
def is_moe(request):
    return request.param == "moe"


@pytest.fixture(scope="module")
def overlapped(tmp_path_factory, is_moe):
    return recorded_graph(
        tmp_path_factory.mktemp("overlap_on"),
        is_moe,
        overlap_grad_reduce=True,
        gradient_bucket_element_count=BUCKET_ELEMENTS,
    )


def test_overlap_grad_reduce_issues_backward_buckets(overlapped):
    reduces = [overlapped.operations[index] for index in bucket_reduces(overlapped.operations)]

    # the small bucket closes the gradient buffer several times, most of them at the layer whose
    # gradients closed them
    assert len(reduces) > 1
    assert sum("decoder.layers." in operation.module for operation in reduces) > 1
    assert all(operation.backward for operation in reduces)


def test_overlap_grad_reduce_waits_after_backward(overlapped):
    operations = overlapped.operations
    reduces = bucket_reduces(operations)
    reduce_ids = [operations[index].launch_id for index in reduces]
    waits = [
        index
        for index, operation in enumerate(operations)
        if operation.waited_launch_id in reduce_ids
    ]
    last_backward_compute = max(
        index
        for index, operation in enumerate(operations)
        if operation.backward
        and operation.collective is None
        and operation.waited_launch_id is None
    )

    assert [operations[index].waited_launch_id for index in waits] == reduce_ids
    assert min(waits) > last_backward_compute
    assert min(waits) > max(reduces)


def test_closing_micro_batch_less_bucket_work_matches_option_off(overlapped, tmp_path, is_moe):
    """The option-off graph is the closing micro-batch's operations with nothing taken away but
    each bucket's work: the scaling of its gradients (`mul_`, which a bucket over a one-rank
    group does without a reduce), its reduce-scatter and the waits that name it."""
    off = recorded_graph(tmp_path, is_moe)
    on = overlapped.operations
    reduces = set(bucket_reduces(on))
    reduce_ids = {on[index].launch_id for index in reduces}

    steps = difflib.SequenceMatcher(
        None, outline(off.operations), outline(on), autojunk=False
    ).get_opcodes()

    assert {tag for tag, *_ in steps} == {"equal", "insert"}
    inserted = [
        index for tag, _, _, start, stop in steps if tag == "insert" for index in range(start, stop)
    ]
    assert all(
        on[index].name == "mul_.Tensor"
        or index in reduces
        or on[index].waited_launch_id in reduce_ids
        for index in inserted
    )
    assert reduces <= set(inserted)
    assert bucket_reduces(off.operations) == []


def test_overlap_grad_reduce_leaves_the_gradient_sync_nothing_to_reduce(overlapped):
    assert overlapped.scopes["gradient_sync"].operations == []


def test_overlap_grad_reduce_off_reduces_in_the_gradient_sync(tmp_path):
    off = recorded_graph(tmp_path / "off", False, overlap_grad_reduce=False)
    absent = recorded_graph(tmp_path / "absent", False)

    assert off.operations == absent.operations
    assert not any(operation.backward for operation in off.operations if operation.collective)
    reduces = [
        operation
        for operation in off.scopes["gradient_sync"].operations
        if operation.collective == CollectiveKind.REDUCE_SCATTER
    ]
    assert len(reduces) == 1


def test_finalize_rejects_pending_launch_without_overlap():
    chunk = types.SimpleNamespace(ddp_config=types.SimpleNamespace(overlap_grad_reduce=False))
    with tracing.record(world_size=2):
        gradients = torch.randn(4, 4)
        with tracing.scope("step"):
            dist.all_reduce(gradients, async_op=True)
            with pytest.raises(
                PendingLaunchWithoutOverlapError, match=r"allreduce_#0 .*overlap_grad_reduce off"
            ):
                finalize_model_gradients([chunk])


def overlapped_experiment(tmp_path, global_batch_size: int, **options):
    """A training experiment of the tiny model on two GPUs with the option on and a small bucket:
    `global_batch_size` sequences a mini-batch, one a micro-batch, over two mini-batches. Tensor
    parallel 1, so the micro-batch's only collectives are its gradient buckets' reduces."""
    from tests.builders import machine_profile_dir, workload_file
    from ultrasim.experiment import Experiment

    sequences = [{"prompt_length": 64}] * global_batch_size
    return Experiment.from_dict(
        {
            "model": str(tiny_hf_config(tmp_path, "llama", layer_count=LAYER_COUNT)),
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
                    "global_batch_size": global_batch_size,
                    "micro_batch_size": 1,
                    "overlap_grad_reduce": True,
                    "bucket_size": BUCKET_ELEMENTS,
                    **options,
                },
                "gpus": [0, 1],
            },
            "workload": {"file": str(workload_file(tmp_path, [{"sequences": sequences}] * 2))},
        }
    )


def test_overlap_grad_reduce_prices_the_reduces_once(tmp_path):
    """Two micro-batches a mini-batch against one: the second is launched too, as the option-off
    program, which holds no collective, since only the closing micro-batch issues the buckets."""
    import ultrasim

    for name, batch_size in (("two", 4), ("one", 2)):
        ultrasim.simulate(
            overlapped_experiment(tmp_path / name, batch_size), out=tmp_path / f"{name}_out"
        )
    firings = {
        name: json.loads((tmp_path / f"{name}_out" / "metrics.json").read_text(encoding="utf-8"))[
            "firings"
        ]["train_step"]
        for name in ("two", "one")
    }

    assert firings["two"]["launches"] == 2 * firings["one"]["launches"] == 4
    assert firings["two"]["collective_s"] == firings["one"]["collective_s"] > 0
    assert firings["two"]["compute_s"] > firings["one"]["compute_s"]
    assert "prepare" not in firings["one"]["phases"]
    assert firings["one"]["phases"]["gradient_sync"] == 0


def test_overlap_grad_reduce_refused_with_packed_micro_batches(tmp_path):
    import dataclasses

    from ultrasim.frontend.training.batch import Row
    from ultrasim.frontend.training.experiment import training_firing

    experiment = overlapped_experiment(tmp_path, 2)
    engine, firing = training_firing(
        experiment, tmp_path / "unused", True, None, None, eager_kernel_gap_ns=0.0
    )
    packed = dataclasses.replace(firing.batch, envelopes=((Row(64, 0),),))

    with pytest.raises(NotImplementedError, match="overlap_grad_reduce"):
        engine.cost(packed, None)
