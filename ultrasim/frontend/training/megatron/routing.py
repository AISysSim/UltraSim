# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A step's measured MoE routing on the traced Megatron firing:
each layer's expert loads as the expert-parallel all-to-all's per-peer bytes and as the grouped
GEMM's tokens per local expert. Pure arithmetic, no torch."""

from __future__ import annotations

import re

from ultrasim.engine.lowering.op_graph import CollectiveKind

_layer_pattern = re.compile(r"\.layers\.(\d+)(?:\.|$)")


def decoder_layer_index(module: str) -> int:
    """The decoder layer a traced module sits in."""
    found = _layer_pattern.search(module)
    if found is None:
        raise ValueError(f"module {module!r} names no decoder layer")
    return int(found.group(1))


def expert_shares(loads: tuple[int, ...], peers: int) -> tuple[float, ...]:
    """F[p]: the share of one layer's routed tokens on peer p's local experts, each peer holding a
    contiguous block of `len(loads) / peers` experts (spec :119)."""
    if len(loads) % peers:
        raise ValueError(f"{len(loads)} experts do not split over {peers} expert-parallel peers")
    local = len(loads) // peers
    total = sum(loads)
    return tuple(sum(loads[peer * local : (peer + 1) * local]) / total for peer in range(peers))


def all_to_all_matrix(
    buffer_bytes: int, shares: tuple[float, ...], weight_side: str
) -> tuple[int, ...]:
    """Row-major peers x peers bytes, the same on every rank: `weight_side` "destination" (dispatch,
    combine-grad) moves src->dst buffer_bytes*F[dst], "source" (combine, dispatch-grad)
    buffer_bytes*F[src] (spec :122-125). Largest remainder per row, every entry at least 1 byte."""
    # ponytail: 1-byte floor instead of a zero-flow path in C++; one header packet, add zero flows
    # if a simulation shows it
    if weight_side not in ("destination", "source"):
        raise ValueError(f"weight_side {weight_side!r} is not one of destination, source")
    matrix = []
    for source, source_share in enumerate(shares):
        if weight_side == "destination":
            row = [buffer_bytes * share for share in shares]
        else:
            row = [buffer_bytes * source_share] * len(shares)
        matrix += _whole_bytes(row)
    return tuple(matrix)


def _whole_bytes(row: list[float]) -> list[int]:
    whole = [int(value) for value in row]
    leftover = round(sum(row)) - sum(whole)
    largest_fractions = sorted(range(len(row)), key=lambda index: whole[index] - row[index])
    for index in largest_fractions[:leftover]:
        whole[index] += 1
    return [max(1, value) for value in whole]


def _skewed_layers(ops, loads, peers: int) -> dict[int, tuple[list[int], tuple[float, ...]]]:
    """Decoder layer -> (the operation indices of the EP all-to-alls recorded under its modules, in
    order; its shares), for each layer whose shares differ. However many the dispatcher runs:
    nothing here counts or pairs them.
    """
    all_to_alls: dict[int, list[int]] = {}
    for index, operation in enumerate(ops):
        if operation.collective != CollectiveKind.ALL_TO_ALL:
            continue
        if len(operation.group_ranks) != peers:
            raise ValueError(
                f"all-to-all {index} ({operation.module}) spans {len(operation.group_ranks)} "
                f"ranks, not "
                f"the {peers} expert-parallel peers"
            )
        all_to_alls.setdefault(decoder_layer_index(operation.module), []).append(index)
    if len(all_to_alls) != len(loads):
        raise ValueError(
            f"moe_loads holds {len(loads)} MoE layers; the trace's expert-parallel all-to-alls sit "
            f"in "
            f"{len(all_to_alls)}"
        )
    skewed = {}
    for layer, layer_loads in zip(sorted(all_to_alls), loads):
        shares = expert_shares(layer_loads, peers)
        if len(set(shares)) > 1:
            skewed[layer] = (all_to_alls[layer], shares)
    return skewed


# TE's grouped GEMM, the experts' GEMMs of one MoE layer pass
GROUPED_GEMM_OP_NAME = "transformer_engine_torch.te_general_grouped_gemm"


def _is_grouped_gemm(operation) -> bool:
    return operation.op_name == GROUPED_GEMM_OP_NAME


def _grouped_gemms(ops) -> dict[tuple[int, bool], list[int]]:
    """(decoder layer, backward) -> the operation indices of its grouped GEMMs, in order."""
    found: dict[tuple[int, bool], list[int]] = {}
    for index, operation in enumerate(ops):
        if _is_grouped_gemm(operation):
            found.setdefault(
                (decoder_layer_index(operation.module), operation.backward), []
            ).append(index)
    return found


def _toward_experts(ops, layer: int, all_to_alls: list[int], gemms: list[int]) -> dict[int, bool]:
    """All-to-all index -> whether it runs before its own pass's expert GEMMs (the tokens and their
    probabilities dispatched, the combine's gradient) or after them (the combine, the dispatch's
    gradients), for one layer's all-to-alls and grouped GEMMs of one direction. A `train` trace runs
    the layer's forward twice (without grad, then with): the GEMMs split into passes wherever an
    all-to-all lies between two, and the all-to-alls divide among the passes in equal count, in
    order."""
    if not gemms:
        raise ValueError(
            f"layer {layer} records no grouped GEMM in the direction of all-to-all {all_to_alls[0]}"
        )
    passes = [[gemms[0]]]
    for previous, position in zip(gemms, gemms[1:]):
        if any(previous < index < position for index in all_to_alls):
            passes.append([])
        passes[-1].append(position)
    per_pass, remainder = divmod(len(all_to_alls), len(passes))
    if remainder:
        raise ValueError(
            f"layer {layer} records {len(all_to_alls)} all-to-alls over {len(passes)} passes of "
            f"expert "
            f"GEMMs"
        )
    toward = {}
    for number, index in enumerate(all_to_alls):
        first, last = passes[number // per_pass][0], passes[number // per_pass][-1]
        if first < index < last:
            raise ValueError(
                f"all-to-all {index} ({ops[index].module}) runs between layer {layer}'s expert "
                f"GEMMs"
            )
        toward[index] = index < first
    return toward


def hot_tokens_per_expert(ops, loads, peers: int) -> dict[int, dict[int, int]] | None:
    """Decoder layer -> {an expert's traced tokens: the hottest EP rank's}: each tokens count the
    uniform trace's grouped GEMMs record for an expert (`m_splits`) scaled by peers x F_hot, so
    every rank's grouped GEMM is costed as that rank (spec :138). None when `loads` is None; a
    layer whose shares are equal is absent."""
    if loads is None:
        return None
    layer_to_hot_tokens = {}
    for layer, (_, shares) in _skewed_layers(ops, loads, peers).items():
        scale = peers * max(shares)
        traced_tokens = {
            # each expert's rows (`m_splits`, argument 6), as recorded
            tokens
            for operation in ops
            if _is_grouped_gemm(operation)
            and not operation.backward
            and decoder_layer_index(operation.module) == layer
            for tokens in operation.arguments[0][6]
        }
        layer_to_hot_tokens[layer] = {tokens: round(tokens * scale) for tokens in traced_tokens}
    return layer_to_hot_tokens


def all_to_all_splits(ops, loads, peers: int) -> dict[int, tuple[int, ...]]:
    """Operation index -> matrix at the all-to-all's recorded bytes: a layer's EP all-to-all is
    destination-weighted when it runs toward the experts (before their GEMMs in its direction: the
    tokens and their probabilities dispatched, the combine's gradient) and source-weighted back (the
    combine, the dispatch's gradients) (spec :122-125). `{}` when `loads` is None; no entry for a
    layer whose shares are equal, whose lowering stays main's."""
    if loads is None:
        return {}
    splits = {}
    gemms = _grouped_gemms(ops)
    for layer, (indices, shares) in _skewed_layers(ops, loads, peers).items():
        for backward in (False, True):
            same_direction = [index for index in indices if ops[index].backward == backward]
            if not same_direction:
                continue
            toward = _toward_experts(ops, layer, same_direction, gemms.get((layer, backward), []))
            for index in same_direction:
                weight_side = "destination" if toward[index] else "source"
                splits[index] = all_to_all_matrix(ops[index].bytes, shares, weight_side)
    return splits
