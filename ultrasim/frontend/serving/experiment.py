# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving `Experiment` through the serving loop: the config from the machine profile and the
`serving` section, vLLM's `EngineArgs` from the section's options (vLLM's own names, its own
defaults), the prompts from the workload, the profiling table from the machine profile. A call the
table lacks is estimated, counted as an unmeasured point and labelled, never refused.
"""

from __future__ import annotations

import dataclasses
import shutil
import statistics
from pathlib import Path
from typing import NamedTuple

from ultrasim.frontend.task import TaskResult, write_outputs
from ultrasim.paths import cache_dir
from ultrasim.workload import read_workload

from .agent_loop import AgentLoop, Session, ToolTime
from .loop import Prompt, RequestPath, ServingSession

decode_buckets = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def model_files(reference: str, needs_weights: bool) -> tuple[Path, Path | None]:
    """(config.json, the weights' directory or None) of the experiment's `model`: a directory, a
    config.json path or a Hugging Face id (`org/name`), whose files are fetched into `models/<id>/`
    under the cache root (`paths.cache_dir`) — the weights only when `needs_weights` (the real
    engine)."""
    path = Path(reference)
    hub_id = not path.exists() and reference.count("/") == 1 and not reference.endswith(".json")
    if hub_id:
        path = cache_dir() / "models" / reference
    directory = path if path.is_dir() or hub_id else None
    config = path / "config.json" if directory else path
    has_weights = directory is not None and any(directory.glob("*.safetensors"))
    if hub_id and not (config.exists() and (has_weights or not needs_weights)):
        from huggingface_hub import snapshot_download

        patterns = None if needs_weights else ["config.json"]
        snapshot_download(reference, local_dir=directory, allow_patterns=patterns)
        has_weights = any(directory.glob("*.safetensors"))
    if not needs_weights:
        return config, None
    if not has_weights:
        raise ValueError(
            f"model {reference}: no weights (*.safetensors) beside {config}; the real engine needs "
            f"them — "
            f"give a directory holding config.json and the weights, or a Hugging Face id"
        )
    size = sum(file.stat().st_size for file in directory.glob("*.safetensors"))
    print(f"MODEL {reference} weights {directory} bytes {size}", flush=True)
    return config, directory


def model_config(model: str) -> Path:
    return model_files(model, needs_weights=False)[0]


def model_name(model: str) -> str:
    path = Path(model)
    return (path.stem if path.suffix == ".json" else path.name).lower().replace("_", "-")


def sim_config(experiment, profile, tensor_parallel: int) -> dict:
    """The `ultrasim.config.v1` config: the machine profile's machine facts and the experiment's
    instances."""
    serving = experiment.serving
    machine = profile.declared["machine"]
    if experiment.hardware.gpus != machine["metadata"]["num_gpus"]:
        raise ValueError(
            f"hardware.gpus {experiment.hardware.gpus}; the machine profile {profile.path} has "
            f"{machine['metadata']['num_gpus']}"
        )
    instances = [
        {
            "engine": serving.engine,
            "role": instance.role,
            "tensor_parallel": tensor_parallel,
            "gpus": list(instance.gpus),
        }
        for instance in serving.instances
    ]
    section = {"instances": instances}
    if serving.kv_transfer_bytes_per_s is not None:
        section["kv_transfer_bytes_per_s"] = serving.kv_transfer_bytes_per_s
    return {"format": "ultrasim.config.v1", **profile.config(), "serving": section}


def sessions(workload) -> list[Session]:
    """The file's one step, a session a sequence in file order (its tag), arrivals from the
    earliest; in closed loop (`workload.clients`) every arrival 0, the driver's to set. Refuses a
    file of more than one step, in open loop a sequence with no `arrival_ns` and in closed loop one
    with it."""
    steps = read_workload(workload.file).steps
    if len(steps) != 1:
        raise ValueError(f"{workload.file}: a serving workload is one step, not {len(steps)}")
    sequences = steps[0].sequences
    if workload.clients is not None:
        timed = [
            index for index, sequence in enumerate(sequences) if sequence.arrival_ns is not None
        ]
        if timed:
            raise ValueError(
                f"{workload.file}: closed loop: sequences {timed[:3]} carry arrival_ns"
            )
        return [Session(index, sequence, 0) for index, sequence in enumerate(sequences)]
    missing = [index for index, sequence in enumerate(sequences) if sequence.arrival_ns is None]
    if missing:
        raise ValueError(f"{workload.file}: sequences {missing[:3]} carry no arrival_ns")
    start = min(sequence.arrival_ns for sequence in sequences)
    return [
        Session(index, sequence, sequence.arrival_ns - start)
        for index, sequence in enumerate(sequences)
    ]


def prompts(workload) -> list[Prompt]:
    """The sessions' first prompts (`sessions`), a prompt's id its sequence's index."""
    return [
        Prompt(
            session.tag,
            session.request.prompt_length,
            session.request.response_length,
            session.arrival_ns,
            accepted_tokens=session.request.mtp_accepted,
        )
        for session in sessions(workload)
    ]


class ServingFiring(NamedTuple):
    """A serving firing's work: its sessions (`sessions`) and, in closed loop, its clients."""

    sessions: tuple[Session, ...]
    clients: int | None


class VllmServingTask:
    """Serving's task: a firing's sessions on one `AgentLoop` over `session`, each first turn at its
    arrival (open loop) or, with `clients` N, the first N at 0 and each next one in file order at
    the end of a session ended (closed loop); each later turn at its turn's end plus its tool call
    (`ToolTime`).
    """

    def __init__(self, session: ServingSession) -> None:
        self.session = session

    def run(self, firing: ServingFiring) -> TaskResult:
        """The sessions on a fresh opening of the serving session to the end, the session closed;
        its phases the session's `engine` and `engine_host` sums."""
        waiting = list(firing.sessions)
        loop = AgentLoop(self.session, ToolTime())
        loop.restart(None)
        clients = firing.clients or len(waiting)
        try:
            loop.submit(waiting[:clients])
            waiting = waiting[clients:]
            while (until_ns := loop.next_end_ns()) is not None:
                ended = loop.advance(until_ns)
                for end_ns, _ in sorted(ended, key=lambda item: item[0]):
                    if waiting:
                        loop.submit([dataclasses.replace(waiting.pop(0), arrival_ns=end_ns)])
        finally:
            loop.close()
        return self.session.result("engine", "serve")


def api_server_path(host_profile, has_prefix_caching: bool) -> RequestPath:
    """vLLM's API server between the serving client and the engine core, measured by
    `artifacts/tools/api_path_probe.py`: the ingress a request and a prompt token, which requests
    sent together share, the latency a request and a prompt token, which each waits alone, the
    engine core's prefix cache block hash a prompt token when `has_prefix_caching` (vLLM hashes a
    request's blocks as it receives it), and the egress a request."""

    def row_ns(unit: str) -> float:
        return host_profile.row_ns(("hand_off", "vllm", unit))

    token_ns = row_ns("api_server_ingress token")
    if has_prefix_caching:
        token_ns += row_ns("prefix_cache_block_hash token")
    return RequestPath(
        round(row_ns("api_server_ingress request")),
        token_ns,
        round(row_ns("api_server_egress request")),
        round(row_ns("api_server_latency request")),
        row_ns("api_server_latency token"),
    )


def run_serving(experiment, profile, out: Path, launcher) -> dict:
    """The loop on `experiment`, its client behind vLLM's API server (`api_server_path`), its
    programs on `launcher`; `out` gets `timeline.jsonl`, `metrics.json` and `breakdown.md`. Needs
    vLLM and a GPU."""
    from ultrasim.frontend import require
    from ultrasim.frontend.memory import format_memory_section

    from .metrics import metrics, read_jsonl
    from .vllm.engine import VllmEngine

    require("serving")

    is_calibrated = profile.is_calibrated(profile.get_rank_gpu_model(experiment.rank_gpus))
    engine = VllmEngine(experiment, profile, launcher)
    memory_section = format_memory_section(engine.peak_memory, engine.non_torch_bytes)
    if not engine.kv_blocks:
        # no scheduler runs without a KV block: the launch has its memory metrics and no time
        return write_outputs(
            out,
            engine.report_memory(),
            {},
            is_calibrated,
            engine.are_memory_units_measured,
            memory_section,
        )
    session = ServingSession(
        engine,
        api_server_path(engine.host_profile, engine.vllm_config.cache_config.enable_prefix_caching),
    )
    workload = experiment.workload
    firing = ServingFiring(tuple(sessions(workload)), workload.clients)
    served = VllmServingTask(session).run(firing)
    result = session.close()
    shutil.copyfile(result.timeline, out / "timeline.jsonl")

    roles = [instance.role for instance in experiment.serving.instances]
    section = breakdown(
        result,
        engine,
        roles,
        engine.vllm_config.scheduler_config.max_num_batched_tokens,
    )
    measured = write_outputs(
        out,
        metrics(read_jsonl(out / "timeline.jsonl")) | engine.report_memory(),
        {"serve": served},
        is_calibrated,
        engine.are_memory_units_measured,
        section + memory_section,
    )
    print(
        f"RUN steps {len(result.iterations)} makespan_s {result.makespan_ns / 1e9:.4f}", flush=True
    )
    return measured


def bucket(role: str, batch: int, prefill_tokens: int, max_num_batched_tokens: int) -> str:
    if not batch:
        return "read_start"
    if role == "prefill":
        return (
            f"chunk{max_num_batched_tokens}"
            if prefill_tokens == max_num_batched_tokens
            else "partial"
        )
    if prefill_tokens:
        return "mixed"
    return next(
        (f"decode{size}" for size in decode_buckets if batch <= size),
        f"decode>{decode_buckets[-1]}",
    )


def breakdown(result, engine, roles: list[str], max_num_batched_tokens: int) -> str:
    """One row an instance's step bucket, medians in ms: the step, its shape's GPU time split into
    the op call rows (one CUDA graph replayed, an eager step's device time, or an op call's
    outside the graph) and the rest: the collectives and the wait for the host's issue, the kernel
    gap, the attention at the batch's own KV lengths, and the host time by mechanism; a read-start
    step of no forward is a bucket of its own."""
    split = {}
    for (instance, step), timing in engine.costs.items():
        kernel_only = sum(ms for _, ms, _ in timing.timed)
        split[instance, step] = (kernel_only, timing.gpu_ns / 1e6 - kernel_only)
    grouped: dict = {}
    for row in result.iterations:
        name = bucket(
            roles[row.instance], row.batch_size, row.prefill_tokens, max_num_batched_tokens
        )
        grouped.setdefault((row.instance, name), []).append(row)
    mechanisms = list(result.iterations[0].mechanism_to_host_ns)
    header = [
        "instance",
        "bucket",
        "steps",
        "step_ms",
        "shape_gpu_ms",
        "kernel_only_ms",
        "collectives_and_issue_wait_ms",
        "graph_gap_ms",
        "attention_ms",
        "host_ms",
        *mechanisms,
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for (instance, name), rows in sorted(grouped.items()):

        def median(values):
            return f"{statistics.median(values):.3f}"

        parts = [split.get((instance, row.step_shape), (0.0, 0.0)) for row in rows]
        cells = [
            roles[instance],
            name,
            str(len(rows)),
            median([(row.finish_ns - row.start_ns) / 1e6 for row in rows]),
            median([(row.gpu_ns - row.graph_gap_ns - row.attention_ns) / 1e6 for row in rows]),
            median([part[0] for part in parts]),
            median([part[1] for part in parts]),
            median([row.graph_gap_ns / 1e6 for row in rows]),
            median([row.attention_ns / 1e6 for row in rows]),
            median([row.cpu_ns / 1e6 for row in rows]),
            *(
                median([row.mechanism_to_host_ns[mechanism] / 1e6 for row in rows])
                for mechanism in mechanisms
            ),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
