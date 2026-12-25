# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A compiled launch at tensor parallel > 1: its fused kernels and input copies read token lines."""

from tests import builders
from ultrasim.engine.lowering import CollectiveKind
from ultrasim.frontend.compute_modeling.inductor import build_fused_kernel
from ultrasim.frontend.compute_modeling.pricing import ProfiledOpCall, ProfilingTable
from ultrasim.frontend.compute_modeling.profiler import UnprofiledOpCallRecorder
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.serving.loop import Parallelism
from ultrasim.frontend.serving.vllm.step import Collective, StepOpCallPricer, StepShape, traced_rows
from ultrasim.frontend.tracing import calculate_aten_call_counts


def test_compiled_tensor_parallel_calls_read_token_lines(tmp_path):
    # a compiled launch at tensor parallel 2: two fused kernels around an all-reduce, at two decode
    # graph steps and two mixed eager steps, where vLLM also copies the all-reduce's input; the
    # table holds the wide fused kernel at T 256 alone, as a shipped table holds part of a launch
    def fused(tokens, bytes_per_token):
        return build_fused_kernel([], bytes_per_token * tokens)

    wide_key = '["inductor_fused_kernel",["boundary_bytes",6291456]]'
    table = ProfilingTable(
        {
            "inductor_fused_kernel": [
                ProfiledOpCall(wide_key, 256, 256, 0, 6291456, {"graph_replay": (0.01, 1)})
            ]
        }
    )
    recorder = UnprofiledOpCallRecorder(table)
    host = HostProfile(
        *builders.host_tables(tmp_path, [("launch", "vllm", "inductor_kernel call", 1_000)])
    )
    pricer = StepOpCallPricer(recorder, host)
    graph_steps = [(StepShape(tokens, tokens, 64), False) for tokens in (256, 512)]
    eager_steps = [(StepShape(tokens, 0, 0, ((tokens, 0),)), True) for tokens in (1024, 2048)]
    for step, is_eager in graph_steps + eager_steps:
        sequence = [
            fused(step.tokens, 5256),
            Collective(CollectiveKind.ALL_REDUCE, 4096 * step.tokens, "layers.0.o_proj"),
            fused(step.tokens, 24576),
        ]
        traced_rows(sequence, pricer, step, is_eager, Parallelism(2, 2, 1), eager_kernel_gap_ns=0.0)

    missing = recorder.list_unprofiled_op_calls()

    # every fused kernel reads its line in T, the table's or not; the input copy is a copy_ of the
    # all-reduce's bytes at each eager step, on a line of its own
    fused_templates = {
        call.key_template for call in missing if call.op_directory == "inductor_fused_kernel"
    }
    assert fused_templates == {
        '["inductor_fused_kernel",["boundary_bytes","$(5256 * T)"]]',
        '["inductor_fused_kernel",["boundary_bytes","$(24576 * T)"]]',
    }
    copies = [call for call in missing if call.op_directory == "aten.copy_"]
    assert sorted((call.tokens, call.request_count) for call in copies) == [(1024, 1), (2048, 1)]
    tensor = '["tensor","uint8",["$(4096 * T)"],[1]]'
    assert {call.key_template for call in copies} == {f'["copy_.default",[{tensor},{tensor}],[]]'}
    assert all(
        calculate_aten_call_counts(call.key) == (call.flops, call.moved_bytes) for call in copies
    )
