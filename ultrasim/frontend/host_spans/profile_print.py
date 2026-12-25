# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The output of `ultrasim calibrate --type cpu`."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from .closure import max_gap_share, max_prediction_error

columns = ("engine", "mechanism", "resource", "unit", "value")


def _print_units(units) -> bool:
    failed = False
    keys = set()
    for *fields, value in units:
        key = tuple(fields[:3])
        bad = key in keys or not value > 0
        keys.add(key)
        failed = failed or bad
        print(f"UNIT {' '.join(fields)} {value:.6g}{' FAIL' if bad else ''}")
    return failed


def _print_counts(counts) -> bool:
    failed = False
    for engine, name, derived, seen in counts:
        bad = seen is not None and seen != derived
        failed = failed or bad
        seen_text = "none" if seen is None else seen
        print(f"COUNT {engine} {name} derived {derived} seen {seen_text}{' FAIL' if bad else ''}")
    return failed


def _print_gaps(gaps) -> bool:
    failed = False
    for name, share, gap_s, floor_s, judged in gaps:
        if gap_s <= floor_s:
            print(f"GAP {name} {share:.2%} gap_s {gap_s:.4f} below resolution {floor_s:.4f}")
            continue
        if not judged:
            print(f"GAP {name} {share:.2%} gap_s {gap_s:.4f} not judged")
            continue
        bad = share > max_gap_share
        failed = failed or bad
        print(f"GAP {name} {share:.2%}{' FAIL' if bad else ''}")
    return failed


def _print_predicts(predicts) -> bool:
    failed = False
    for engine, mechanism, resource, error in predicts:
        bad = error > max_prediction_error
        failed = failed or bad
        print(f"PREDICT {engine} {mechanism} {resource} error {error:.1%}{' FAIL' if bad else ''}")
    return failed


def _print_absent(absent) -> bool:
    failed = False
    for mode, engine, mechanism, resource in absent:
        failed = True
        print(
            f"ABSENT {mode} {engine} {mechanism} {resource} every call waited on the device: a "
            f"wait, never a unit FAIL"
        )
    return failed


def print_profile(
    units,
    counts,
    gaps,
    spreads,
    overhead,
    out: Path | None,
    predicts=(),
    absent=(),
    columns=columns,
) -> int:
    """Prints a UNIT line a row of `units` (its key fields under `columns`, a leaf's (engine,
    mechanism, resource, unit) or a category row's (category, framework, unit), then its value ns),
    a COUNT line a derived count of `counts` (engine, name, derived, seen; seen None: no span read
    it), a GAP line a (name, share, gap_s, floor_s, judged) of `gaps` (a gap no larger than its
    resolution floor is below what the instrument resolves, and a gap not judged is printed, neither
    ever a failure), a SPREAD line a (engine, mechanism, resource, spread) of `spreads`, a PREDICT
    line a (engine, mechanism, resource, error) of `predicts` (a leaf against the benchmark of its
    mechanism) and the OVERHEAD line of `overhead` (spans, empty_span_ns, bound_s), and an ABSENT
    line a (mode, engine, mechanism, resource) of `absent` (a row the simulation reads whose every
    call waited on the device: a wait is never a unit). When every check passes it writes the CSV
    to `out` (None: nowhere) and prints it between BEGIN and END, returning 0; a duplicate key, a
    unit not above zero (`HostProfile` refuses both), an absent row, a judged gap over
    `max_gap_share`, a prediction miss over `max_prediction_error` or a count mismatch returns 1
    with no marker and `out` untouched.
    """
    units_failed = _print_units(units)
    counts_failed = _print_counts(counts)
    gaps_failed = _print_gaps(gaps)
    for engine, mechanism, resource, spread in spreads:
        print(f"SPREAD {engine} {mechanism} {resource} {spread:.1%}")
    predicts_failed = _print_predicts(predicts)
    absent_failed = _print_absent(absent)
    spans, empty_span_ns, bound_s = overhead
    print(f"OVERHEAD spans {spans} empty_span_ns {empty_span_ns:g} bound_s {bound_s:.4f}")
    if units_failed or counts_failed or gaps_failed or predicts_failed or absent_failed:
        return 1
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    for *fields, value in units:
        writer.writerow((*fields, repr(float(value))))
    if out is not None:
        Path(out).write_text(text.getvalue())
    print("BEGIN")
    print(text.getvalue(), end="")
    print("END", flush=True)
    return 0
