# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The units of the serving engine's non-torch memory: vLLM's TP group, built and used as vLLM
builds and uses it.

    python -m scripts.non_torch_units [--ranks 2 4] [--all-reduce-mib 1 8 32 128]
    python -m scripts.non_torch_units --graphs 1 4 16 64 --kernel-nodes 16 64 256 1024
    python -m scripts.non_torch_units --workspace-threads 1 2 4 8

For each P in `--ranks`, P processes on P GPUs. Each rank builds vLLM's groups with the worker's own
`init_worker_distributed_environment` (TP of P ranks with its device communicator: pynccl, custom
all-reduce and torch symmetric memory; the EP group of a MoE model; no engine and no model). vLLM
takes its memory snapshot after this build, so the build is outside the engine's non-torch growth.
Then the TP group is used as the profile run uses it: `tensor_model_parallel_all_reduce` at each
size of `--all-reduce-mib` (each size takes the path vLLM picks for it, so every path's first use is
read), then `tensor_model_parallel_all_gather` (the logits gather, on torch's device group).
Non-torch bytes are the device's used bytes (`cudaMemGetInfo`, as vLLM reads them) less torch's
reserved bytes. Each stage prints `UNIT <group size> <part> <bytes> rank=<r>`, the growth over the
stage before; `connect` is the growth over the build, the group's first-use bytes.

With `--graphs`, the units of an instantiated CUDA graph instead, on one GPU and torch only: for
each graph count G and kernel count K, a fresh process captures G graphs of K kernel nodes each
(torch's `CUDAGraph`, as vLLM captures), and prints `GRAPH <G> <K> cublas_handle <bytes>
first_capture <bytes> held <bytes> released <bytes>`: the cuBLAS handle's bytes, a first one-node
capture's one-time bytes after it, the non-torch growth with the G graphs instantiated after both,
and what stays after they are destroyed. `GRAPH fit` is the least-squares fit of `held` to G × bytes
a graph + G × K × bytes a kernel node.

With `--workspace-threads`, the units of a math library's workspace instead (`workspace_bytes`), on
one GPU and torch only: for each thread count N, a fresh process runs a bf16 GEMM (cuBLAS) and a
GEMM with a bias (cuBLASLt) on each of N threads, and prints `WORKSPACE <N> allocated <bytes> held
<bytes>`: the growth of torch's allocation and of the device's used bytes (`cudaMemGetInfo`) over
the process before the threads' first call. `WORKSPACE fit` is the least-squares fit of `allocated`
(PyTorch's own count, which `max_memory_allocated` reads) to a fixed part + N × bytes a thread;
`held` also holds the driver's per-thread state outside PyTorch. `workspace_bytes` is the fit's
bytes a thread: the cuBLAS and cuBLASLt workspaces, which a library keeps until the process ends, so
they are no op's scratch. A rank adds it once for each thread that runs a GEMM (a training rank: its
main thread and its autograd thread). `WORKSPACE autograd` is one forward and backward of a linear
layer: its gradients, a cuBLAS workspace on each of the two threads and the main thread's cuBLASLt
one.
"""

from __future__ import annotations

import argparse
import gc
import os

import torch
import torch.multiprocessing as mp


def non_torch_bytes(device: torch.device) -> int:
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    return total - free - torch.cuda.memory_reserved(device)


def rank_main(rank: int, ranks: int, port: int, all_reduce_mib: list[int]) -> None:
    from vllm.config import (
        CompilationConfig,
        ParallelConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        tensor_model_parallel_all_gather,
        tensor_model_parallel_all_reduce,
    )
    from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.zeros(1, device=device)
    readings = {"context": non_torch_bytes(device)}
    # The all-reduce + norm fusion sizes its compile ranges from a model; its FlashInfer workspace
    # is not the TP group's.
    no_fusion = CompilationConfig(pass_config=PassConfig(fuse_allreduce_rms=False))
    config = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=ranks, enable_expert_parallel=True),
        compilation_config=no_fusion,
    )
    with set_current_vllm_config(config):
        init_worker_distributed_environment(config, rank, f"tcp://127.0.0.1:{port}", rank, "nccl")
        readings["build"] = non_torch_bytes(device)
        for mib in all_reduce_mib:
            tensor = torch.ones(mib * 2**19, dtype=torch.bfloat16, device=device)
            tensor_model_parallel_all_reduce(tensor)
            del tensor
            readings[f"all_reduce_{mib}mib"] = non_torch_bytes(device)
        tensor = torch.ones(2**19, dtype=torch.bfloat16, device=device)
        tensor_model_parallel_all_gather(tensor)
        del tensor
        readings["all_gather"] = non_torch_bytes(device)
        destroy_model_parallel()
        destroy_distributed_environment()
    previous = 0
    for part, current in readings.items():
        print(f"UNIT {ranks} {part} {current - previous} rank={rank}", flush=True)
        previous = current
    print(f"UNIT {ranks} connect {previous - readings['build']} rank={rank}", flush=True)


def graph_point(graphs: int, kernel_nodes: int, results) -> None:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    tensor = torch.zeros(1, device=device)
    tensor.add_(1.0)
    context = non_torch_bytes(device)
    # vLLM's engine holds a cuBLAS handle before its first capture; the first capture's one-time
    # bytes are not a graph's.
    torch.cuda.current_blas_handle()
    handle = non_torch_bytes(device)
    warm_up = torch.cuda.CUDAGraph()
    with torch.cuda.graph(warm_up):
        tensor.add_(1.0)
    before = non_torch_bytes(device)
    captured = []
    for _ in range(graphs):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(kernel_nodes):
                tensor.add_(1.0)
        captured.append(graph)
    held = non_torch_bytes(device) - before
    for graph in captured:
        graph.reset()
    del captured
    released = non_torch_bytes(device) - before
    results.put((handle - context, before - handle, held, released))


def graph_units(graph_counts: list[int], kernel_counts: list[int]) -> None:
    context = mp.get_context("spawn")
    rows = []
    for graphs in graph_counts:
        for kernel_nodes in kernel_counts:
            # A fresh process a point: the driver keeps a destroyed graph's memory for the next.
            results = context.Queue()
            process = context.Process(target=graph_point, args=(graphs, kernel_nodes, results))
            process.start()
            handle, first, held, released = results.get()
            process.join()
            print(
                f"GRAPH {graphs} {kernel_nodes} cublas_handle {handle} first_capture {first} held "
                f"{held} "
                f"released {released}",
                flush=True,
            )
            rows.append((graphs, graphs * kernel_nodes, held))
    design = torch.tensor([[graphs, nodes] for graphs, nodes, _ in rows], dtype=torch.float64)
    held = torch.tensor([[held] for _, _, held in rows], dtype=torch.float64)
    graph_bytes, node_bytes = torch.linalg.lstsq(design, held).solution.flatten().tolist()
    print(
        f"GRAPH fit bytes_per_graph {graph_bytes:.0f} bytes_per_kernel_node {node_bytes:.1f}",
        flush=True,
    )


def workspace_point(threads: int, results) -> None:
    import threading

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    weight = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    bias = torch.randn(256, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()

    def used_bytes() -> int:
        free, total = torch.cuda.mem_get_info(device)
        return total - free

    allocated, held = torch.cuda.memory_allocated(device), used_bytes()
    gemm_done = threading.Barrier(threads + 1)
    release = threading.Event()

    def run() -> None:
        torch.cuda.set_device(device)
        weight @ weight
        torch.nn.functional.linear(weight, weight, bias)
        torch.cuda.synchronize()
        gemm_done.wait()
        release.wait()

    workers = [threading.Thread(target=run) for _ in range(threads)]
    for worker in workers:
        worker.start()
    gemm_done.wait()
    results.put((torch.cuda.memory_allocated(device) - allocated, used_bytes() - held))
    release.set()
    for worker in workers:
        worker.join()


def autograd_point(results) -> None:
    """The growth of one thread's forward and backward of a linear layer: the autograd thread's
    workspace beside the main thread's."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    linear = torch.nn.Linear(256, 256, device=device, dtype=torch.bfloat16)
    x = torch.randn(256, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    torch.cuda.synchronize()

    def used_bytes() -> int:
        free, total = torch.cuda.mem_get_info(device)
        return total - free

    allocated, held = torch.cuda.memory_allocated(device), used_bytes()
    linear(x).sum().backward()
    torch.cuda.synchronize()
    results.put((torch.cuda.memory_allocated(device) - allocated, used_bytes() - held))


def workspace_units(thread_counts: list[int]) -> None:
    context = mp.get_context("spawn")
    rows = []
    for threads in thread_counts:
        # A fresh process a point: a library keeps a thread's workspace until the process ends.
        results = context.Queue()
        process = context.Process(target=workspace_point, args=(threads, results))
        process.start()
        allocated, held = results.get()
        process.join()
        print(f"WORKSPACE {threads} allocated {allocated} held {held}", flush=True)
        rows.append((threads, allocated))
    design = torch.tensor([[1, threads] for threads, _ in rows], dtype=torch.float64)
    allocated = torch.tensor([[allocated] for _, allocated in rows], dtype=torch.float64)
    fixed_bytes, thread_bytes = torch.linalg.lstsq(design, allocated).solution.flatten().tolist()
    print(
        f"WORKSPACE fit fixed_bytes {fixed_bytes:.0f} bytes_per_thread {thread_bytes:.0f}",
        flush=True,
    )
    results = context.Queue()
    process = context.Process(target=autograd_point, args=(results,))
    process.start()
    allocated, held = results.get()
    process.join()
    print(f"WORKSPACE autograd allocated {allocated} held {held}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ranks", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--all-reduce-mib", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument("--graphs", type=int, nargs="+")
    parser.add_argument("--kernel-nodes", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--workspace-threads", type=int, nargs="+")
    args = parser.parse_args()
    if args.workspace_threads:
        print(f"torch {torch.__version__} gpu {torch.cuda.get_device_name()}", flush=True)
        workspace_units(args.workspace_threads)
        return
    if args.graphs:
        print(f"torch {torch.__version__} gpu {torch.cuda.get_device_name()}", flush=True)
        graph_units(args.graphs, args.kernel_nodes)
        return
    import vllm

    print(
        f"torch {torch.__version__} vllm {vllm.__version__} nccl "
        f"{'.'.join(map(str, torch.cuda.nccl.version()))} "
        f"gpus {torch.cuda.device_count()} NCCL_CUMEM_ENABLE {os.environ.get('NCCL_CUMEM_ENABLE')}",
        flush=True,
    )
    for index, ranks in enumerate(args.ranks):
        mp.spawn(
            rank_main, args=(ranks, 29500 + index, args.all_reduce_mib), nprocs=ranks, join=True
        )


if __name__ == "__main__":
    main()
