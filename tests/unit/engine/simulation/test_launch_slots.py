# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A program settles to the same times in a launch slot, in a GPU's launching process and in every
slot of the driver's split as in a launch of its own."""

import pytest

from tests import builders
from tests.common import digest, kernel_result, results_within, settled_timeline_fields
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.engine.lowering.program import SimProgram
from ultrasim.engine.simulation import launch
from ultrasim.engine.simulation.launching_process import start_launching_processes
from ultrasim.engine.simulation.slot_layout import GranuleSlots

# Far above a launching process's start and launch on a warm kernel cache.
_launching_s = 300.0


def _compile_ring_all_reduce():
    return SimProgram.compile(
        builders.collective(CollectiveKind.ALL_REDUCE, 4, 1 << 20), builders.mesh_config(4)
    )


def test_launch_slot_reuse_keeps_times():
    ring = _compile_ring_all_reduce()
    send = SimProgram.compile(builders.send_pair(1 << 20, 1_000, rank_count=4), ring.config)
    sections = ("result.operations.finish_ns", "result.flows.fct_ns")
    ring_digest, send_digest = (
        digest(launch.run_kernel(program, sections=sections, mode="normal"), sections)
        for program in (ring, send)
    )
    cubin = launch.ensure_cubin(launch.kernel_spec(ring.config))[0]

    [slot] = launch.create_launch_slots([cubin])
    with slot:
        slot_digests = [
            digest(slot.execute(program, cubin, sections=sections, mode="normal"), sections)
            for program in (ring, send, ring)
        ]

    assert slot_digests == [ring_digest, send_digest, ring_digest]


def _slot_timelines(program, **layout) -> list:
    """`program` executed at once in every launch slot of one GPU's launching process: one
    timeline a slot."""
    (launching,) = start_launching_processes(
        [program.config], gpu_count=1, margin_bytes=0, **layout
    )
    try:
        return results_within(
            _launching_s,
            *(
                lambda slot=slot: slot.simulate(program.workload, program.config)
                for slot in launching.slots
            ),
        )
    finally:
        launching.close()


def test_launching_process_matches_engine():
    program = _compile_ring_all_reduce()
    expected = launch.MSKEngine().execute(program)

    [[timeline]] = results_within(_launching_s, lambda: _slot_timelines(program))

    assert digest(timeline, settled_timeline_fields) == digest(expected, settled_timeline_fields)


def test_granule_slots_equal_times():
    program = _compile_ring_all_reduce()
    whole_gpu_digest = digest(kernel_result(program), settled_timeline_fields)

    [timelines] = results_within(
        _launching_s, lambda: _slot_timelines(program, layout=GranuleSlots())
    )

    slot_digests = [digest(timeline, settled_timeline_fields) for timeline in timelines]
    assert slot_digests == [whole_gpu_digest] * len(timelines)


def _catch_dry_run_end(program, margin_bytes: int) -> tuple[launch.DryRunEndError, int]:
    """The `DryRunEndError` a dry run of `program` raises in the one launch slot of a GPU that keeps
    `margin_bytes` out of its sim image budget, and that budget."""
    (launching,) = start_launching_processes(
        [program.config], gpu_count=1, margin_bytes=margin_bytes, is_dry_run=True
    )
    try:
        (slot,) = launching.slots
        with pytest.raises(launch.DryRunEndError) as raised:
            results_within(_launching_s, lambda: slot.simulate(program.workload, program.config))
        return raised.value, slot.budget_bytes
    finally:
        launching.close()


def test_dry_run_reports_fit_without_launch():
    program = _compile_ring_all_reduce()

    end, budget_bytes = _catch_dry_run_end(program, 0)

    assert end.does_fit
    assert f"{budget_bytes:,} sim image budget bytes" in end.detail

    # The build refuses this program's sim image at a budget of 8 MiB.
    refused, _small_bytes = _catch_dry_run_end(program, budget_bytes - (8 << 20))

    assert not refused.does_fit
    assert "past its budget" in refused.detail
