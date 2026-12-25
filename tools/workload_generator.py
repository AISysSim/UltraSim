# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A workload file (`ultrasim.workload`) from a spec file: `steps` steps of `sequences` sequences,
composed as Vidur's request generator: a length generator x an arrival generator, one
`numpy.random.default_rng(seed)` drawing every step's prompt lengths, then its output lengths, then
the arrivals, then the tool times. A serving workload is one step with `arrivals`, or with none for
a closed loop (`workload.clients`); a training workload has none. A step whose sequences are
all equal is written as one entry with `batch_size`.

    python -m tools.workload_generator --spec examples/workloads/burst_256_seed0.yaml \\
        --out burst_256_seed0.json

The spec, every length in tokens:

    # a step's sequences; a trace's first rows, all of them when omitted (one step)
    sequences: 256
    steps: 1                   # 1 when omitted
    seed: 0                    # 0 when omitted
    lengths:
      prompt: {distribution: lognormal, median: 512, sigma: 0.8, clip: [16, 2048]}
      output: {distribution: lognormal, median: 128, sigma: 1.0, clip: [16, 2048]}
    arrivals: {process: poisson, rate_per_s: 4}   # omitted for training and a closed loop
    # omitted for one turn
    turns: {count: 4, appended: 64, tool_ns: {mean: 2000000000, stddev: 500000000}}

A side's `distribution`: `fixed` (`tokens`), `uniform` (`low`, `high`), `lognormal` (`median`,
`sigma`) or `zipf` (`a`, over its `clip` range); `clip: [low, high]` is optional except for `zipf`.
`lengths: {trace: <csv>}` reads both sides from a public trace. `arrivals`' `process`: `burst` (all
0), `from` (`workload`: step 0's arrival_ns of a workload file), `poisson` (`rate_per_s`), `gamma`
(`rate_per_s`, `cv`) or `trace` (`file`: a public trace's timestamps).

`turns`: each sequence a session of `count` turns, each generating its drawn output; turn k+1's
prompt is turn k's prompt, its output and `appended` tool tokens; the tool time after each turn but
the last is normal(`mean`, `stddev`) ns, clipped at 0. The sequence's `response_length` is every
token past its first prompt. A count of 1 writes no turns.
"""

import argparse
import calendar
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from ultrasim.workload import read_workload

# A public trace's columns: arrival timestamp, prompt tokens, output tokens.
trace_columns = {
    "splitwise": (
        "TIMESTAMP",
        "ContextTokens",
        "GeneratedTokens",
    ),  # Azure LLM inference traces 2023
    "burstgpt": ("Timestamp", "Request tokens", "Response tokens"),
}


def read_trace(path: Path, count: int | None) -> tuple[list[int], list[int], list[int]]:
    """The first `count` rows of a public trace: prompt tokens, output tokens, arrival ns from its
    first row."""
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames or []
        matches = [name for name, columns in trace_columns.items() if set(columns) & set(header)]
        if not matches:
            raise ValueError(f"{path} has none of the known traces' columns {trace_columns}")
        columns = trace_columns[matches[0]]
        missing = [column for column in columns if column not in header]
        if missing:
            raise ValueError(f"{path} ({matches[0]}) has no column {missing}")
        timestamp, prompt, output = columns
        rows = []
        for row in reader:
            if count is not None and len(rows) == count:
                break
            rows.append(row)
    times_ns = [timestamp_ns(row[timestamp]) for row in rows]
    start_ns = times_ns[0]
    arrivals_ns = [time_ns - start_ns for time_ns in times_ns]
    return [int(row[prompt]) for row in rows], [int(row[output]) for row in rows], arrivals_ns


def timestamp_ns(text: str) -> int:
    """Seconds as a number (BurstGPT) or a `YYYY-MM-DD HH:MM:SS.fffffff` date (Splitwise), in ns."""
    try:
        return round(float(text) * 1e9)
    except ValueError:
        pass
    whole, _, fraction = text.strip().partition(".")
    seconds = calendar.timegm(datetime.strptime(whole, "%Y-%m-%d %H:%M:%S").timetuple())
    return seconds * 10**9 + int(fraction.ljust(9, "0")[:9])


# Each kind's named fields, all required.
distributions = {
    "fixed": ("tokens",),
    "uniform": ("low", "high"),
    "lognormal": ("median", "sigma"),
    "zipf": ("a",),
}
processes = {
    "burst": (),
    "from": ("workload",),
    "poisson": ("rate_per_s",),
    "gamma": ("rate_per_s", "cv"),
    "trace": ("file",),
}


@dataclass(frozen=True)
class Side:
    """One side's length distribution: its kind, its named fields and its optional clip."""

    distribution: str
    fields: dict
    clip: tuple[int, int] | None


@dataclass(frozen=True)
class Arrivals:
    process: str
    fields: dict


@dataclass(frozen=True)
class Turns:
    count: int
    appended: int
    tool_mean_ns: float
    tool_stddev_ns: float


@dataclass(frozen=True)
class Spec:
    """A workload spec as read: `sides` (prompt, output), or `trace` for both from a public
    trace."""

    sequences: int | None
    steps: int
    seed: int
    sides: tuple[Side, Side] | None
    trace: Path | None
    arrivals: Arrivals | None
    turns: Turns | None = None


def named(
    where: str, declared, kind_key: str, kinds: dict, optional: tuple = ()
) -> tuple[str, dict]:
    if not isinstance(declared, dict) or declared.get(kind_key) not in kinds:
        raise ValueError(f"{where}: {kind_key} is one of {sorted(kinds)}, not {declared!r}")
    kind = declared[kind_key]
    fields = {key: value for key, value in declared.items() if key != kind_key}
    missing = [key for key in kinds[kind] if key not in fields]
    unknown = [key for key in fields if key not in kinds[kind] and key not in optional]
    if missing or unknown:
        raise ValueError(
            f"{where}: {kind} takes {list(kinds[kind])}; missing {missing}, unknown {unknown}"
        )
    return kind, fields


def read_side(where: str, declared) -> Side:
    distribution, fields = named(where, declared, "distribution", distributions, optional=("clip",))
    clip = fields.pop("clip", None)
    if clip is not None:
        clip = (int(clip[0]), int(clip[1]))
    if distribution == "zipf" and clip is None:
        raise ValueError(f"{where}: zipf draws over its clip range; give clip: [low, high]")
    return Side(distribution, fields, clip)


def read_spec(path: Path) -> Spec:
    return parse_spec(yaml.safe_load(Path(path).read_text(encoding="utf-8")), path)


def parse_spec(declared: dict, path="spec") -> Spec:
    """A spec's declared fields, every one checked; the one place a spec is validated."""
    known = ("sequences", "steps", "seed", "lengths", "arrivals", "turns")
    unknown = [key for key in declared if key not in known]
    if unknown:
        raise ValueError(f"{path}: unknown fields {unknown}; a spec has {list(known)}")
    lengths = declared.get("lengths") or {}
    sides = trace = None
    if set(lengths) == {"trace"}:
        trace = Path(lengths["trace"])
    elif set(lengths) == {"prompt", "output"}:
        sides = (
            read_side("lengths.prompt", lengths["prompt"]),
            read_side("lengths.output", lengths["output"]),
        )
    else:
        raise ValueError(
            f"{path}: lengths is {{prompt, output}} or {{trace}}, not {sorted(lengths)}"
        )
    arrivals = None
    if declared.get("arrivals") is not None:
        arrivals = Arrivals(*named("arrivals", declared["arrivals"], "process", processes))
    turns = None
    if declared.get("turns") is not None:
        turns = read_turns(declared["turns"])
    steps = int(declared.get("steps", 1))
    sequences = declared.get("sequences")
    if sequences is None and (steps != 1 or trace is None):
        raise ValueError(
            f"{path}: sequences is required unless the lengths come from a trace, on one step"
        )
    return Spec(
        None if sequences is None else int(sequences),
        steps,
        int(declared.get("seed", 0)),
        sides,
        trace,
        arrivals,
        turns,
    )


def read_turns(declared) -> Turns:
    if not isinstance(declared, dict) or sorted(declared) != ["appended", "count", "tool_ns"]:
        raise ValueError(f"turns takes count, appended and tool_ns, not {declared!r}")
    tool_ns = declared["tool_ns"]
    if not isinstance(tool_ns, dict) or sorted(tool_ns) != ["mean", "stddev"]:
        raise ValueError(f"turns.tool_ns takes mean and stddev, not {tool_ns!r}")
    if int(declared["count"]) < 1:
        raise ValueError(f"turns.count {declared['count']} is below 1")
    return Turns(
        int(declared["count"]),
        int(declared["appended"]),
        float(tool_ns["mean"]),
        float(tool_ns["stddev"]),
    )


def with_turns(sequence: dict, turns: Turns, tool_ns: list[int]) -> dict:
    """`sequence` as a session of `turns.count` turns, `tool_ns` the tool time after each turn but
    the last."""
    if turns.count == 1:
        return sequence
    first_prompt, response = sequence["prompt_length"], sequence["response_length"]
    written = []
    for number in range(turns.count):
        prompt_length = first_prompt + number * (response + turns.appended)
        turn_tool_ns = tool_ns[number] if number < turns.count - 1 else 0
        written.append(
            {"prompt_length": prompt_length, "response_length": response, "tool_ns": turn_tool_ns}
        )
    last = written[-1]
    trajectory_tokens = last["prompt_length"] + response - first_prompt
    return {**sequence, "response_length": trajectory_tokens, "turns": written}


def draw(side: Side, count: int, rng) -> np.ndarray:
    fields = side.fields
    if side.distribution == "fixed":
        drawn = np.full(count, int(fields["tokens"]))
    elif side.distribution == "uniform":
        drawn = rng.integers(int(fields["low"]), int(fields["high"]) + 1, count)
    elif side.distribution == "lognormal":
        drawn = np.rint(
            rng.lognormal(np.log(float(fields["median"])), float(fields["sigma"]), count)
        )
    else:
        low, high = side.clip
        weights = np.arange(1, high - low + 2, dtype=float) ** -float(fields["a"])
        drawn = low + rng.choice(high - low + 1, count, p=weights / weights.sum())
    if side.clip is not None:
        drawn = np.clip(drawn, *side.clip)
    return drawn.astype(int)


def arrival_times(spec: Arrivals, count: int, rng) -> list[int]:
    fields = spec.fields
    if spec.process == "burst":
        return [0] * count
    if spec.process == "from":
        recorded = read_workload(fields["workload"]).steps[0].sequences
        if len(recorded) < count:
            raise ValueError(
                f"{fields['workload']} records {len(recorded)} arrivals, {count} asked"
            )
        return [sequence.arrival_ns for sequence in recorded[:count]]
    if spec.process == "trace":
        return read_trace(Path(fields["file"]), count)[2]
    rate = float(fields["rate_per_s"])
    if spec.process == "poisson":
        intervals_s = rng.exponential(1 / rate, count)
    else:
        shape = 1 / float(fields["cv"]) ** 2
        intervals_s = rng.gamma(shape, 1 / (rate * shape), count)
    return [round(t * 1e9) for t in np.cumsum(intervals_s)]


def compact(sequences: list[dict]) -> list[dict]:
    if len(sequences) > 1 and all(sequence == sequences[0] for sequence in sequences):
        return [{**sequences[0], "batch_size": len(sequences)}]
    return sequences


def generate(spec: Spec) -> dict:
    """The workload file's document: step k the drawn pairs [k·sequences, (k+1)·sequences); arrivals
    only with `spec.arrivals`, on one step. `spec.sequences` None: a trace's every row, on one
    step."""
    rng = np.random.default_rng(spec.seed)
    total = None if spec.sequences is None else spec.steps * spec.sequences
    if spec.trace is not None:
        prompt, output, _ = read_trace(spec.trace, total)
    else:
        prompt_side, output_side = spec.sides
        prompt = draw(prompt_side, total, rng)
        output = draw(output_side, total, rng)
    count = len(prompt) // spec.steps
    sequences = [
        {"prompt_length": int(prompt[index]), "response_length": int(output[index])}
        for index in range(len(prompt))
    ]
    if spec.arrivals is not None:
        if spec.steps != 1:
            raise ValueError(
                f"arrivals are a serving workload's, one step; {spec.steps} steps asked"
            )
        for sequence, arrival_ns in zip(sequences, arrival_times(spec.arrivals, len(prompt), rng)):
            sequence["arrival_ns"] = arrival_ns
    if spec.turns is not None:
        drawn = rng.normal(
            spec.turns.tool_mean_ns, spec.turns.tool_stddev_ns, (len(prompt), spec.turns.count - 1)
        )
        tool_ns = np.clip(np.rint(drawn), 0, None).astype(int)
        sequences = [
            with_turns(sequence, spec.turns, [int(value) for value in tool_ns[index]])
            for index, sequence in enumerate(sequences)
        ]
    return {
        "steps": [
            {"step": step, "sequences": compact(sequences[step * count : (step + 1) * count])}
            for step in range(spec.steps)
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--spec", type=Path, required=True, help="the workload spec YAML (this module's docstring)"
    )
    parser.add_argument("--out", type=Path, required=True, help="the workload.json written")
    args = parser.parse_args()
    try:
        spec = read_spec(args.spec)
    except ValueError as error:
        parser.error(str(error))
    document = generate(spec)
    args.out.write_text(json.dumps(document) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
