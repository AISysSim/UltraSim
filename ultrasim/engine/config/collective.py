# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

# The ring's per-step cost by protocol and locality is `SimConfig.ring_step_same_server_ns` /
# `ring_step_across_servers_ns`, SimAI's Ring rows its default.

# The sizes SimAI's SimCCL mock changes protocol at for a ring-class collective
# (`MockNcclGroup.cc:2455-2460`): LL up to the first, LL128 up to the second, Simple above.
NCCL_PROTOCOL_MAX_BYTES = (4_194_304, 16_777_216)

# SimAI's memory bus, which a flow crosses on the host before its bytes are handed to the
# network. `Sys::communication_delay` is `10 * injection_scale` (`Sys.cc:188`) and
# `MemBus`'s fast path charges the same 10 (`MemBus.cc:49-59`); a step the collective
# reduces on pays `mem_write` plus two `mem_read` on top (`PacketBundle.cc:78-83`), and
# each of those is 10 again because no memory model is attached (`Sys.cc:633-647`). A Tick
# is a nanosecond: `AstraSimNetwork::sim_get_time` reads `Simulator::Now().GetNanoSeconds()`
# and `sim_schedule` schedules `NanoSeconds(delta)`.
MEMBUS_TICK_NS = 10
