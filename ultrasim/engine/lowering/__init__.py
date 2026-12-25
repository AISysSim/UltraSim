# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""How a distributed workload enters UltraSim.

`op_graph.py` writes the `OpGraph` every source becomes, the one form the lowering reads;
`chakra.py` writes and reads Chakra trace files, converted to an `OpGraph` when they are read. This
module is the seam's front door, so every caller names `ultrasim.engine.lowering` and nothing
reaches past it.
"""

from .chakra import read_corpus, read_traces, write_corpus
from .op_graph import (
    CollectiveKind,
    HardwareKind,
    HardwareResource,
    OpGraphBuilder,
    OpGraphBytes,
    read_op_graph,
)

__all__ = [
    "CollectiveKind",
    "HardwareKind",
    "HardwareResource",
    "OpGraphBuilder",
    "OpGraphBytes",
    "read_op_graph",
    "read_corpus",
    "read_traces",
    "write_corpus",
]
