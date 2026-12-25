# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The bytes a serving engine rank holds beyond PyTorch's, from measured units."""

from __future__ import annotations


def runtime_non_torch_bytes(
    connect_bytes: dict[int, int],
    image_bytes: dict[str, int],
    expert_parallel_bytes: int,
    graph_bytes: dict[str, int],
    vllm_config,
    parts: set[str],
    profiled_graphs: tuple[int, int],
    unmeasured: set[str] | None = None,
) -> int:
    """vLLM's non-torch growth from its post-init snapshot to the end of its `profile_run`, priced
    `estimated`: the first-use (connect) bytes of each NCCL group the launch builds — TP, PP, DP
    and, for a MoE model at DP > 1, EP over DP × TP — from `connect_bytes` (group size → bytes,
    `scripts.non_torch_units`), the bytes expert parallelism adds at DP 1, `expert_parallel_bytes`
    (its EP group has TP's ranks and makes no collective of its own), and the kernel image of each
    operator part the launch's trace reaches, `parts`, from `image_bytes` (part → bytes,
    `scripts.kernel_image_units`), and the CUDA graphs vLLM's CUDA graph memory profile
    instantiates, `profiled_graphs` (graphs, kernel nodes; `TracedModel.profiled_graphs`), at
    `graph_bytes`' bytes a graph and a kernel node (`scripts.non_torch_units --graphs`): the driver
    keeps a destroyed graph's memory. The CUDA context and each communicator's build are in vLLM's
    snapshot, and a group of one makes no collective. A part shared between modules is counted once
    a part, so the sum errs high. A group size or a part the units lack is priced at the highest
    measured unit of its kind, erring high, and its label added to `unmeasured`.
    """
    parallel = vllm_config.parallel_config
    sizes = [
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.data_parallel_size,
    ]
    expert = 0
    if vllm_config.model_config.is_moe:
        if parallel.data_parallel_size > 1:
            sizes.append(parallel.data_parallel_size * parallel.tensor_parallel_size)
        elif parallel.enable_expert_parallel:
            expert = expert_parallel_bytes
    connected = [size for size in sizes if size > 1]
    if unmeasured is None:
        unmeasured = set()
    graphs, kernel_nodes = profiled_graphs
    graph_term = graphs * graph_bytes["graph"] + kernel_nodes * graph_bytes["kernel_node"]
    return (
        sum(_unit(connect_bytes, size, "nccl_connect_bytes", unmeasured) for size in connected)
        + expert
        + sum(_unit(image_bytes, part, "kernel_image_bytes", unmeasured) for part in parts)
        + graph_term
    )


def _unit(units: dict, key, kind: str, unmeasured: set[str]) -> int:
    """`units[key]`; for a key `units` lacks, the highest unit (0 with none), its label recorded."""
    if key in units:
        return units[key]
    unmeasured.add(f"{kind} {key}")
    return max(units.values(), default=0)
