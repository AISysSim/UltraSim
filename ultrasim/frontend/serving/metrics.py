# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The serving metrics one burst is judged by, read from the JSON-lines files a simulation
writes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def token_gaps_ms(token_finish_ns: list[int]) -> list[float]:
    """The gaps between a request's consecutive token finishes. Tokens that finish at one instant
    are one chunk of k: its gap from the previous chunk counts as k gaps of its gap / k. The first
    chunk has no previous finish and adds no gap."""
    chunks: list[list[int]] = []  # [finish_ns, tokens]
    for finish_ns in token_finish_ns:
        if chunks and chunks[-1][0] == finish_ns:
            chunks[-1][1] += 1
        else:
            chunks.append([finish_ns, 1])
    gaps = []
    for (previous_ns, _), (finish_ns, tokens) in zip(chunks, chunks[1:]):
        gaps.extend([(finish_ns - previous_ns) / tokens / 1e6] * tokens)
    return gaps


def metrics(requests: list[dict]) -> dict:
    """Makespan from first arrival to last completion; TTFT = first token − arrival;
    TPOT = (finish − first token) / (output tokens − 1); TBT = the gaps between consecutive token
    finishes, pooled over requests (`token_gaps_ms`); scheduling delay = first scheduled step −
    queued, vLLM's queue time; throughput = output tokens / makespan. A key whose instants some
    row lacks is left out (a real client records no token finishes and no engine instants)."""
    start_ns = min(r["arrival_ns"] for r in requests)
    makespan_s = (max(r["finish_ns"] for r in requests) - start_ns) / 1e9
    ttft_ms = [(r["first_token_ns"] - r["arrival_ns"]) / 1e6 for r in requests]
    tpot_ms = [
        (r["finish_ns"] - r["first_token_ns"]) / (r["output_tokens"] - 1) / 1e6
        for r in requests
        if r["output_tokens"] > 1
    ]
    output_tokens = sum(r["output_tokens"] for r in requests)
    values = {
        "requests": len(requests),
        "makespan_s": makespan_s,
        "ttft_p50_ms": float(np.percentile(ttft_ms, 50)),
        "ttft_p90_ms": float(np.percentile(ttft_ms, 90)),
        "ttft_p95_ms": float(np.percentile(ttft_ms, 95)),
        "ttft_p99_ms": float(np.percentile(ttft_ms, 99)),
        "tpot_p50_ms": float(np.percentile(tpot_ms, 50)),
        "tpot_p95_ms": float(np.percentile(tpot_ms, 95)),
        "tpot_p99_ms": float(np.percentile(tpot_ms, 99)),
    }
    if all("token_finish_ns" in r for r in requests):
        tbt_ms = [gap for r in requests for gap in token_gaps_ms(r["token_finish_ns"])]
        values["tbt_p99_ms"] = float(np.percentile(tbt_ms, 99))
    if all("queued_ns" in r and "first_scheduled_ns" in r for r in requests):
        scheduling_delay_ms = [(r["first_scheduled_ns"] - r["queued_ns"]) / 1e6 for r in requests]
        values["scheduling_delay_p99_ms"] = float(np.percentile(scheduling_delay_ms, 99))
    values["throughput_tokens_per_s"] = output_tokens / makespan_s
    return values
