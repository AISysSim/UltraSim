# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The two engines `ultrasim calibrate --type cpu` hooks without verl: a vLLM engine on a
reduced serving workload (with a decode instance, a prefill and a decode engine handing the
workload's requests over NixlConnector, the decode one hooked), and Megatron steps of the
Experiment's parallelism. Neither reads weights
(vLLM's `load_format=dummy`, Megatron's provider with no initialisation: host costs do not depend on
weight values); both build the model from the Experiment's `model:` config and write span files the
public closure reads.

Each runs in a child process with this directory on its `PYTHONPATH`, so `sitecustomize` hooks it
from its start. Started by ultrasim.calibrate only; not a user command.
"""

import json
import multiprocessing
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

trainer_role = "MegatronTrainer"
# the NIXL backend vLLM's NixlConnector registers its KV with by default; nixl creates the backend
# `NIXL_BACKEND` names, its own default when unset
nixl_backend = "UCX"
served_requests = 16
measured_steps = 2


def count_gpu_processes(experiment) -> int:
    """The processes the driver of `experiment` starts that each hold a GPU: a Megatron rank for
    each training GPU, or the tensor-parallel ranks of each vLLM engine it runs, which is one engine
    whatever the instance count, or a prefill and a decode engine."""
    if experiment.training is not None:
        return len(experiment.training.gpus)
    engine_count = 2 if _is_disaggregated(experiment) else 1
    return engine_count * _get_tensor_parallel_size(experiment)


def _is_disaggregated(experiment) -> bool:
    return any(instance.role == "decode" for instance in experiment.serving.instances)


def _get_tensor_parallel_size(experiment) -> int:
    # vLLM's own default for an option the experiment leaves unset
    return experiment.serving.instance_options().get("tensor_parallel_size", 1)


def check_driver_runs(experiment, visible_gpu_count: int) -> None:
    """Raises `ValueError` for an experiment its driver does not execute on `visible_gpu_count`
    GPUs: one with more GPU processes (`count_gpu_processes`), or Megatron's overlap_grad_reduce."""
    training_section = experiment.training
    if training_section is not None and training_section.options.get("overlap_grad_reduce", False):
        raise ValueError(
            "calibrate --type cpu does not execute overlap_grad_reduce: its driver builds "
            "Megatron's DDP without it; give --type gpu to measure the GPU alone"
        )
    process_count = count_gpu_processes(experiment)
    if process_count > visible_gpu_count:
        raise ValueError(
            f"calibrate --type cpu runs {process_count} processes of this experiment, each on a "
            f"GPU of its own, and the command sees {visible_gpu_count} GPUs: run it on a server "
            f"with {process_count}, or give --type gpu to measure the GPU alone"
        )


def _hooked(command: list[str], out: Path) -> Path:
    spans = out / "spans"
    spans.mkdir()
    paths = [str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(path for path in paths if path),
        HOST_SPANS_DIR=str(spans),
    )
    subprocess.run(command, env=env, check=True)
    return spans


def mark_measured() -> None:
    """This process's measured mark, `measured.<pid>.json` beside its spans: its calls before it are
    its warm-up's, which the closure leaves out (`closure.measured_marks`)."""
    import json
    import time

    mark = {"pid": os.getpid(), "t_ns": time.perf_counter_ns()}
    Path(os.environ["HOST_SPANS_DIR"], f"measured.{mark['pid']}.json").write_text(json.dumps(mark))


def _spans_line() -> None:
    files = list(Path(os.environ["HOST_SPANS_DIR"]).glob("spans.*.jsonl"))
    print(f"SPANS {len(files)} files", flush=True)


def serving(experiment, out: Path) -> Path:
    """Run the Experiment's vLLM engine under the span hooks, its prefill and decode engines when it
    declares a decode instance (`_serve_disaggregated`); return the span directory."""
    (out / "experiment.yaml").write_text(experiment.to_yaml(), encoding="utf-8")
    mode = "serving_disaggregated" if _is_disaggregated(experiment) else "serving"
    return _hooked([sys.executable, "-m", __name__, mode, str(out / "experiment.yaml")], out)


def training(experiment, out: Path) -> Path:
    """Run one warm-up step, then the steps rank 0 measures its launch rows on
    (`launch_rows.measure`, written to `launch_rows.MEASUREMENT_FILE` of the span directory; none
    for an experiment `launch_rows.get_refusal` names), all of which the
    closure leaves out (each process marks their end, `mark_measured`), then `measured_steps`
    Megatron steps, of the Experiment's parallelism and optimizer placement under the span hooks,
    one process a GPU; return the span directory."""
    (out / "experiment.yaml").write_text(experiment.to_yaml(), encoding="utf-8")
    ranks = str(count_gpu_processes(experiment))
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        ranks,
        "-m",
        __name__,
        "training",
        str(out / "experiment.yaml"),
    ]
    return _hooked(command, out)


# The driver of each framework `ultrasim calibrate --type cpu` executes.
ENGINE_TO_DRIVER = {"vllm": serving, "megatron": training}


def _serve(experiment) -> None:
    """The first `served_requests` of the workload on the Experiment's engine options, prompts of
    random token ids (no tokenizer), each to its output length."""
    from vllm import LLM, SamplingParams

    from ultrasim.frontend.serving.experiment import prompts

    llm = LLM(
        model=str(_dummy_model(experiment)),
        skip_tokenizer_init=True,
        load_format="dummy",
        **experiment.serving.instance_options(),
    )
    engine = llm.llm_engine
    vocab = engine.model_config.get_vocab_size()
    generator = random.Random(0)
    for request in prompts(experiment.workload)[:served_requests]:
        prompt = [generator.randrange(1, vocab) for _ in range(request.prompt_tokens)]
        params = SamplingParams(
            **experiment.workload.sampling,
            max_tokens=request.output_tokens,
            ignore_eos=True,
            detokenize=False,
        )
        engine.add_request(str(request.id), {"prompt_token_ids": prompt}, params)
    while engine.has_unfinished_requests():
        engine.step()
        _spans_line()


def _dummy_model(experiment) -> Path:
    import tempfile

    from ultrasim.frontend.serving.experiment import model_config

    model = Path(tempfile.mkdtemp(prefix="ultrasim-calibrate-"))
    shutil.copyfile(model_config(experiment.model), model / "config.json")
    return model


def _serve_disaggregated(experiment) -> None:
    """The workload's requests on one prefill and one decode engine of the Experiment's options,
    whatever the count of its instances, NixlConnector between them, each in a process of its own on
    the next `tensor_parallel_size` visible GPUs:
    the prefill engine samples each request's first token and hands its KV over, the decode engine
    reads it and decodes the rest. The first request goes alone, so the connectors' handshake is
    done before the rest, which are handed in the groups each prefill step completes. Only the
    decode engine's processes are hooked."""
    import socket

    # one model directory for both: the connector refuses engines of different configurations
    model = _dummy_model(experiment)
    context = multiprocessing.get_context("spawn")
    handed, warm, done = context.Queue(), context.Event(), context.Event()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    rank_count = _get_tensor_parallel_size(experiment)
    devices = visible.split(",") if visible else [str(gpu) for gpu in range(2 * rank_count)]
    hooks = os.environ.pop("HOST_SPANS_DIR")
    os.environ.setdefault("NIXL_BACKEND", nixl_backend)
    processes = []
    for index, role in enumerate(("prefill", "decode")):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        gpus = devices[index * rank_count : (index + 1) * rank_count]
        os.environ.update(
            CUDA_VISIBLE_DEVICES=",".join(gpus), VLLM_NIXL_SIDE_CHANNEL_PORT=str(port)
        )
        if role == "decode":
            os.environ["HOST_SPANS_DIR"] = hooks
        process = context.Process(
            target=_disaggregated_engine,
            args=(experiment, model, role, handed, (warm, done)),
        )
        process.start()
        processes.append(process)
    # the decode engine ends the execution: the prefill engine serves its KV until then
    prefill, decode = processes
    decode.join()
    done.set()
    prefill.join()
    for process in processes:
        if process.exitcode:
            raise RuntimeError(f"a disaggregated engine exited {process.exitcode}")


def _disaggregated_engine(experiment, model: Path, role: str, handed, events) -> None:
    """One engine of `_serve_disaggregated` on the workload's requests (`_prefill`, `_decode`)."""
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    from ultrasim.frontend.serving.experiment import prompts

    llm = LLM(
        model=str(model),
        skip_tokenizer_init=True,
        load_format="dummy",
        kv_transfer_config=KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both"),
        **experiment.serving.instance_options(),
    )

    def params(max_tokens: int, transfer: dict) -> SamplingParams:
        return SamplingParams(
            **experiment.workload.sampling,
            max_tokens=max_tokens,
            ignore_eos=True,
            detokenize=False,
            extra_args={"kv_transfer_params": transfer},
        )

    serve = _prefill if role == "prefill" else _decode
    serve(llm.llm_engine, prompts(experiment.workload), params, handed, events)


def _prefill(engine, requests, params, handed, events) -> None:
    """Each request's first token sampled, its prompt of random token ids, output length and KV
    transfer parameters sent to `handed` once sampled, the first request alone until the decode
    engine is `warm`; its KV served until `done`."""
    warm, done = events
    vocab = engine.model_config.get_vocab_size()
    generator = random.Random(0)
    held = {}
    for wave in (requests[:1], requests[1:]):
        for request in wave:
            prompt = [generator.randrange(1, vocab) for _ in range(request.prompt_tokens)]
            held[str(request.id)] = (prompt, request.output_tokens)
            transfer = {"do_remote_decode": True}
            engine.add_request(str(request.id), {"prompt_token_ids": prompt}, params(1, transfer))
        while engine.has_unfinished_requests():
            for output in engine.step():
                if output.finished:
                    prompt, output_tokens = held[output.request_id]
                    transfer = output.kv_transfer_params
                    handed.put((output.request_id, prompt, output_tokens, transfer))
        warm.wait()
    # the decode engine's reads are one-sided: an idle prefill engine holds the KV with no step
    done.wait()


def _decode(engine, requests, params, handed, events) -> None:
    """Each handed request added as it comes, its KV read from the prefill engine and its output
    decoded; `warm` once the first is, `done` once every request is."""
    import queue

    warm, done = events
    taken = 0
    while taken < len(requests) or engine.has_unfinished_requests():
        try:
            while True:
                request_id, prompt, output_tokens, transfer = handed.get_nowait()
                engine.add_request(
                    request_id, {"prompt_token_ids": prompt}, params(output_tokens, transfer)
                )
                taken += 1
        except queue.Empty:
            pass
        if engine.has_unfinished_requests():
            if any(output.finished for output in engine.step()):
                warm.set()
            _spans_line()
    done.set()


def _pack_micro_batch(row_tokens: int, row_count: int):
    """The inputs of the micro-batch the trace records (`megatron.step`), `row_count` rows of
    `row_tokens` packed into one sequence: its position ids and its `PackedSeqParams`."""
    import itertools

    import torch
    from megatron.core.packed_seq_params import PackedSeqParams

    lengths = [row_tokens] * row_count
    offsets = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device="cuda")
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=offsets,
        cu_seqlens_kv=offsets,
        cu_seqlens_q_padded=offsets,
        cu_seqlens_kv_padded=offsets,
        max_seqlen_q=row_tokens,
        max_seqlen_kv=row_tokens,
    )
    positions = torch.cat([torch.arange(length, device="cuda") for length in lengths])[None]
    return positions, packed


def _measure_launch_rows(run_step) -> None:
    """The steps of the launch rows (`launch_rows`), before the measured mark, so the closure leaves
    them out as it does the warm-up: rank 0 measures and writes `launch_rows.MEASUREMENT_FILE`
    beside its spans, and every other rank runs the same steps, which its collectives need."""
    import torch

    from ultrasim.frontend.host_spans import launch_rows

    if torch.distributed.get_rank() != 0:
        launch_rows.run_unmeasured(run_step)
        return
    measurement = launch_rows.measure(run_step)
    path = Path(os.environ["HOST_SPANS_DIR"], launch_rows.MEASUREMENT_FILE)
    path.write_text(json.dumps(measurement), encoding="utf-8")


def _run_steps(run_step, should_measure_launch_rows: bool) -> None:
    """One warm-up step, the steps of the launch rows when `should_measure_launch_rows`, the
    measured mark, then `measured_steps` steps."""
    run_step()
    if should_measure_launch_rows:
        _measure_launch_rows(run_step)
    mark_measured()
    for _ in range(measured_steps):
        run_step()


def _train(experiment) -> None:
    import torch
    from megatron.core import parallel_state
    from megatron.core.distributed import (
        DistributedDataParallel,
        DistributedDataParallelConfig,
        finalize_model_grads,
    )
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed

    from ultrasim.frontend.host_spans import launch_rows
    from ultrasim.frontend.serving.experiment import model_config
    from ultrasim.frontend.training.megatron.engine import build_megatron_parallelism
    from ultrasim.frontend.training.megatron.model import megatron_overrides, megatron_provider
    from ultrasim.workload import read_workload

    multiprocessing.current_process().name = trainer_role
    torch.distributed.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    options = experiment.training.options
    hf_config = json.loads(model_config(experiment.model).read_text(encoding="utf-8"))
    tensor_parallel = options.get("tensor_model_parallel_size", 1)
    # ModelParallelConfig.__post_init__'s rule, as the firing reads it
    expert_tensor_parallel = options.get("expert_tensor_parallel_size") or tensor_parallel
    parallelism = build_megatron_parallelism(
        tensor_parallel_size=tensor_parallel,
        pipeline_parallel_size=options.get("pipeline_model_parallel_size", 1),
        expert_parallel_size=options.get("expert_model_parallel_size", 1),
        expert_tensor_parallel_size=expert_tensor_parallel,
    )
    model = {"config": hf_config, "overrides": megatron_overrides(options)}
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=parallelism["tensor_parallel"],
        pipeline_model_parallel_size=parallelism["pipeline_parallel"],
        expert_model_parallel_size=parallelism["expert_parallel"],
        expert_tensor_parallel_size=parallelism["expert_tensor_parallel"],
    )
    model_parallel_cuda_manual_seed(0)
    provider = megatron_provider(model, parallelism)
    gpt = provider.provide(
        pre_process=parallel_state.is_pipeline_first_stage(),
        post_process=parallel_state.is_pipeline_last_stage(),
    )
    model = DistributedDataParallel(
        provider, DistributedDataParallelConfig(use_distributed_optimizer=True), gpt
    )
    # the experiment's optimizer placement: an offloaded share is stepped by megatron-core's
    # HybridDeviceOptimizer on the host, on the precision-aware path its offload requires
    offload = bool(options.get("optimizer_cpu_offload", False))
    placement = {name: options[name] for name in ("optimizer_offload_fraction",) if name in options}
    optimizer = get_megatron_optimizer(
        OptimizerConfig(
            optimizer="adam",
            lr=1e-6,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
            clip_grad=1.0,
            optimizer_cpu_offload=offload,
            use_precision_aware_optimizer=offload,
            **placement,
        ),
        [model],
    )
    provider.finalize_model_grads_func = finalize_model_grads
    sequence = read_workload(experiment.workload.file).steps[0].sequences[0]
    tokens = sequence.prompt_length + sequence.response_length
    vocab = hf_config["vocab_size"]
    sequences = options["micro_batch_size"]
    micro_batches = options["global_batch_size"] // (
        sequences * parallel_state.get_data_parallel_world_size()
    )

    positions, packed = _pack_micro_batch(tokens, sequences)

    def batches():
        while True:
            yield torch.randint(0, vocab, (1, tokens * sequences), device="cuda")

    def forward_step(data, chunk):
        ids = next(data)
        output = chunk(ids, positions, None, labels=ids, packed_seq_params=packed)
        return output, lambda losses: (losses.float().mean(), {})

    data = batches()

    def run_step() -> None:
        model.zero_grad_buffer()
        optimizer.zero_grad()
        get_forward_backward_func()(
            forward_step_func=forward_step,
            data_iterator=data,
            model=[model],
            num_microbatches=micro_batches,
            seq_length=tokens * sequences,
            micro_batch_size=1,
        )
        optimizer.step()
        _spans_line()

    _run_steps(run_step, launch_rows.get_refusal(options) is None)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    from ultrasim.experiment import Experiment

    run = {
        "serving": _serve,
        "serving_disaggregated": _serve_disaggregated,
        "training": _train,
    }[sys.argv[1]]
    run(Experiment.from_yaml(sys.argv[2]))
