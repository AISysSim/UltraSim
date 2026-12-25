# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The flow engine: a flow-level (fluid) network engine beside the packet kernel.

`FlowEngine().simulate(program, config)` takes the same lowered `SimProgram` the kernel takes and
returns the same `SimTimeline` shape (backend "flow"). `FlowLauncher` is a launcher (the
`issue_launch` protocol: `submit(workload, config, figures, trace_s) -> Future`) that lowers in
this process and runs the flow engine on the host CPU, so a caller picks the engine per program
by the launcher it passes.
"""

from .engine import FlowEngine, FlowLauncher

__all__ = ["FlowEngine", "FlowLauncher"]
