// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The phase engine's contract: N workloads step one epoch loop; each epoch runs six
// phases, each a flat list of (workload, object) items over the whole grid, a grid barrier between
// them. The laws are the trunk kernel's, moved: simulation_kernel.cuh and devices/. A workload's own scalars,
// next-quantum words and result are epoch.h's `Workload`, `WorkloadState` and layout.h's `RunResult`.
#pragma once

#include <cstdint>

namespace mega::phases {

// One item of a phase's list. Every object id is the workload's own id times N plus the
// workload, so a list in id order is object-major and workload-minor: a warp's lanes take the same
// object in consecutive workloads.
struct Item {
  int32_t workload;
  int32_t object;           // a switch node, a port, a link, a NIC port or a metered ingress
};

// An epoch is the quanta [begin, end): no frame sent inside it arrives inside it. Each phase lowers
// `least[0]` to the earliest quantum at or past `end` its item has work in, and `least[1]` to the
// earliest instant a frame its item sends or sets off can arrive, which ends the next epoch.

// Phases 1 and 2: a warp takes (workload, run of at most eight of a switch node's ingress). It
// reads the run's delay-line slots for the epoch's quanta; the count pass adds each port's records to
// the port's word for the run, and the put pass writes them to the port's inbox after every
// earlier run's, in ingress order, the lanes bound for one port taking its next places in lane order.
__device__ void demux_count(Item item, int64_t begin, int64_t end, int64_t* least);
__device__ void demux_put(Item item, int64_t begin, int64_t end, int64_t* least);

// Phase 3: a lane takes (workload, port), its warp ranking every inbox together: the rows staged
// in shared memory, each ranked among its port's by (arrival, flow, sequence) by counting, and
// queued at the tail plus its rank. The lane then runs scalar Lindley from the busy-until carry,
// decides ECN at dequeue, and marks the frames that start inside the epoch with their departures.

// Phase 4, on phase 3's lane (lane 0 of a widened port's warp) after its serve: the port's leaving
// frames onto its link's delay line at their arrival quanta; one writer a link.

// Phase 5: a warp takes (workload, NIC port) of the epoch's list: arrivals, ACKs, DCQCN, window,
// the ring pick and the in-epoch fixed point, the trunk's warp-NIC law, in phase 3's interval. The
// list, built in id order over phases 1 and 2, holds the NIC ports that have work due; a NIC port
// left off it would change nothing, and publishes the quantum it published when last stepped, lowered by what arrives on it.
__device__ void nic(Item item, int64_t begin, int64_t end, int64_t* least);

// Phase 6: a lane takes (workload, metered ingress): exact PFC over the epoch's published
// byte events; pause and resume frames arrive at `end` or later. An ingress that no order of its
// events can pause books their sums; its warp ranks the others' events in shared memory.

}  // namespace mega::phases
