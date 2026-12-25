# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A recording made once at a symbolic token count, bound at a concrete one, equals the recording
made at that count."""

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tests.builders import toy_layer_model
from ultrasim.frontend import symbolic_tracing, tracing
from ultrasim.frontend.size_node import DispatchCache, GuardEvaluator, symbolic_sizes
from ultrasim.frontend.symbolic import SymbolDomain

# a row of 4096 float32 elements is 16 KiB: an activation crosses 1 MiB inside the domain
hidden_size = 4096
domain = tuple(range(4, 257))
bound_counts = (4, 31, 129, 256)
# a head reads 8 rows of the body's output, so a body shorter than that would hand it fewer
head_domain = tuple(range(8, 257))
head_bound_counts = (8, 31, 129, 256)


def model_on_meta(**options):
    with torch.device("meta"):
        return toy_layer_model(hidden_size, **options)


def record_symbolic(model, world_size, forward):
    """`forward(tokens)` recorded once at the symbolic token count over `domain`."""
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    guard_evaluator = GuardEvaluator(SymbolDomain(domain))
    with (
        fake_mode,
        symbolic_tracing.record(world_size=world_size, model=model) as recording,
        symbolic_sizes(fake_mode, guard_evaluator, DispatchCache()) as tokens,
    ):
        forward(tokens)
    return recording, guard_evaluator.symbol_domain


def test_symbolic_recording_binds_to_concrete():
    model = model_on_meta(has_all_reduce=True)
    symbolic, symbol_domain = record_symbolic(
        model, 2, lambda tokens: model(torch.zeros(tokens, hidden_size))
    )
    for token_count in bound_counts:
        with tracing.record(world_size=2, model=model) as concrete:
            model(torch.zeros(token_count, hidden_size))
        bound = symbolic_tracing.bind(symbolic, symbol_domain, token_count)
        assert tracing.first_difference(bound.operations, concrete.operations) is None


def test_symbolic_cut_head_equals_concrete():
    body, head = model_on_meta(), model_on_meta(layer_count=1)
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    guard_evaluator = GuardEvaluator(SymbolDomain(head_domain))
    with (
        fake_mode,
        symbolic_tracing.record(world_size=1, model=body) as recorded_body,
        symbolic_sizes(fake_mode, guard_evaluator, DispatchCache()) as tokens,
    ):
        at = symbolic_tracing.cut(body(torch.zeros(tokens, hidden_size)))
    with fake_mode, symbolic_tracing.record(world_size=1, model=head, cut=at) as continued:
        head(symbolic_tracing.head_input_stand_in(at, 8))
    symbolic = tracing.Trace(
        1, [*recorded_body.operations, *continued.operations[len(at.operations) :]]
    )
    for token_count in head_bound_counts:
        with tracing.record(world_size=1, model=torch.nn.ModuleList([body, head])) as concrete:
            hidden = body(torch.zeros(token_count, hidden_size))
            head(hidden[:8])
        bound = symbolic_tracing.bind(symbolic, guard_evaluator.symbol_domain, token_count)
        assert tracing.first_difference(bound.operations, concrete.operations) is None


class _PartialReads(torch.nn.Module):
    def forward(self, source, index, table, token_ids, target, rows):
        torch.gather(source, 1, index)
        torch.nn.functional.embedding(token_ids, table)
        target.copy_(source)
        target.zero_()
        target.index_put_((rows,), source[: rows.shape[0]])


def _record_partial_reads(model, tokens):
    model(
        torch.zeros(tokens, 32, dtype=torch.bfloat16),
        torch.zeros(tokens, 4, dtype=torch.int64),
        torch.zeros(1000, 32, dtype=torch.bfloat16),
        torch.zeros(tokens, dtype=torch.int64),
        torch.zeros(tokens, 32, dtype=torch.bfloat16),
        torch.zeros(4, dtype=torch.int64),
    )


def test_symbolic_bytes_match_concrete_partial_reads():
    model = _PartialReads()
    symbolic, symbol_domain = record_symbolic(
        model, 1, lambda tokens: _record_partial_reads(model, tokens)
    )
    for token_count in bound_counts:
        with tracing.record(world_size=1, model=model) as concrete:
            _record_partial_reads(model, token_count)
        bound = symbolic_tracing.bind(symbolic, symbol_domain, token_count)
        bound_bytes = [(each.name, each.bytes) for each in bound.operations]
        concrete_bytes = [(each.name, each.bytes) for each in concrete.operations]
        assert bound_bytes == concrete_bytes
