# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The reference's flow identity and the hash its switches route on.

The fabric these name is lowered in `fabric_build.cc`; what stays here is the
arithmetic a single flow's identity is read off, which the library's port of it is read
against.
"""

from __future__ import annotations

# The reference's flow identity, mirrored here so a hash taken in this repository
# lands on the port ns-3 picks. Rank r is addressed at `0x0b000001 + r * 0x100`
# (`node_id_to_ip`, `common.h:146-149`, which spreads the same stride over two octets),
# and SimAI opens a flow on `portNumber[src][dst]++` towards the fixed destination port
# 100 (`entry.h:115,127`), the counter starting at 10,000 for every ordered rank pair
# (`common.h:1021`). A flow's source port therefore counts the flows its own rank
# pair opened before it rather than its position in the program, and
# `RdmaHw::ReceiveUdp` swaps that pair onto the acknowledgement.
ENDPOINT_ADDRESS_BASE = 0x0B000001
ENDPOINT_ADDRESS_STRIDE = 0x100
SOURCE_PORT_BASE = 10000
DESTINATION_PORT = 100
SOURCE_PORT_SPAN = 65536 - SOURCE_PORT_BASE


def endpoint_address(rank: int) -> int:
    """The IPv4 address the reference gives a rank, as a host-order word."""
    return ENDPOINT_ADDRESS_BASE + rank * ENDPOINT_ADDRESS_STRIDE


def flow_ports(pair_flow_index: int) -> tuple[int, int]:
    """The ports the reference opens a rank pair's `pair_flow_index`-th flow on."""
    return SOURCE_PORT_BASE + pair_flow_index % SOURCE_PORT_SPAN, DESTINATION_PORT


def switch_hash_words(
    source_rank: int,
    destination_rank: int,
    source_port: int,
    destination_port: int,
) -> tuple[int, int, int]:
    """The twelve bytes `SwitchNode::GetOutDev` hashes, as three host-order words."""
    return (
        endpoint_address(source_rank),
        endpoint_address(destination_rank),
        source_port | (destination_port << 16),
    )


def ecmp_hash(words: tuple[int, ...], seed: int) -> int:
    """MurmurHash3_x86_32 (public domain) over whole words, seeded by the switch's own node id.

    The hash and the seed choose the same port as ns-3's `SwitchNode::EcmpHash`
    (`switch-node.cc:142-177`). It is stateless and per-packet-deterministic, so the port a
    flow takes is a function of the flow and the topology and of nothing that was drawn.
    """
    mask = 0xFFFFFFFF
    value = seed
    for word in words:
        block = (word * 0xCC9E2D51) & mask
        block = ((block << 15) | (block >> 17)) & mask
        block = (block * 0x1B873593) & mask
        value ^= block
        value = ((value << 13) | (value >> 19)) & mask
        value = (value + (value << 2) + 0xE6546B64) & mask
    value ^= 4 * len(words)
    value ^= value >> 16
    value = (value * 0x85EBCA6B) & mask
    value ^= value >> 13
    value = (value * 0xC2B2AE35) & mask
    value ^= value >> 16
    return value
