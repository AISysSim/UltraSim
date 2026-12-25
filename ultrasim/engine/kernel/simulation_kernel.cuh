// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The phase engine: one persistent cooperative kernel steps N workloads
// through one epoch loop. An epoch is six phases (phases.h), each a flat list of (workload, object)
// items assigned over every thread or warp of the grid, a grid barrier between them; an item reads
// only what earlier phases of its epoch or earlier epochs wrote, so no result depends on the grid.
// A workload steps exactly the epochs it would step alone: each running workload steps its own
// [start, end) in a round, from its own next quantum to its own next arrival.
//
// Node demux, two passes over runs of a switch's ingress, puts its arrivals at its egress
// ports' inboxes; a port ranks them by (arrival, flow, sequence) behind its queue and serves it
// by Lindley; push puts the frames that left on their delay lines. A NIC port is one warp serving
// its epoch's events: arrivals, acknowledgements, DCQCN, the control queue ahead of data, and
// the ring among its open, paced, in-window flows. Phase two serves each metered ingress's PFC
// books.

#pragma once

#include <cstdint>

#include "devices/device_module.cuh"
#include "fast_math.cuh"
#include "layout.h"
#include "phases.h"

namespace mega::epoch {

constexpr int block_threads = 128;
constexpr int64_t billion = 1000000000LL;

// ---------------------------------------------------------------------------
// Grid words.

__device__ __forceinline__ int64_t ld_relaxed(const int64_t* p) {
  int64_t v;
  asm volatile("ld.global.relaxed.gpu.b64 %0,[%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release(int64_t* p, int64_t v) {
  asm volatile("st.global.release.gpu.b64 [%0],%1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed(int64_t* p, int64_t v) {
  asm volatile("st.global.relaxed.gpu.b64 [%0],%1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ int64_t ld_relaxed_sys(const int64_t* p) {
  int64_t v;
  asm volatile("ld.global.relaxed.sys.b64 %0,[%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_sys(int64_t* p, int64_t v) {
  asm volatile("st.global.relaxed.sys.b64 [%0],%1;" : : "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t global_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// A word another gpu may write is ordered at system scope: on one gpu, at the GPU's.
__device__ __forceinline__ void fence_gpus() {
  if constexpr (kernel_spec::num_gpus > 1) {
    __threadfence_system();
  } else {
    __threadfence();
  }
}

__device__ __forceinline__ void st_release_gpus(int64_t* p, int64_t v) {
  if constexpr (kernel_spec::num_gpus > 1) {
    asm volatile("st.global.release.sys.b64 [%0],%1;" : : "l"(p), "l"(v) : "memory");
  } else {
    st_release(p, v);
  }
}

// A barrier that also crosses the gpus: `cross_plain` alone, or a promise slot whose words
// every gpu lowers to the least over gpus, with each workload's failure.
constexpr int64_t cross_none = -1;
constexpr int64_t cross_plain = 3;

__device__ void fail(int64_t workload, Failure code, int64_t detail);

// One round on the grid barrier's last arriver: this gpu's promise and failures into every other
// gpu's words, then its generation into their flags, then a wait for every gpu's. A gpu that
// does not post within `cross_bound_ns` fails every workload here, and the simulation stops at the
// epoch's end.
__device__ void cross_gpus(int64_t slot) {
  const int64_t me = header.part;
  int64_t* flags = state.peer_flags;
  const int64_t generation = ld_relaxed(flags + me) + 1;
  fence_gpus();
  if (slot != cross_plain) {
    for (int64_t s = 0; s < kernel_spec::num_workloads; ++s) {
      const int64_t quantum = ld_relaxed(&state.workloads[s].next_quantum[slot]);
      const int64_t arrival = ld_relaxed(&state.workloads[s].next_arrival_ns[slot]);
      const int64_t failure = ld_relaxed(&result.run[s].failure);
      for (int64_t gpu = 0; gpu < kernel_spec::num_gpus; ++gpu) {
        if (gpu == me) {
          continue;
        }
        WorkloadState* words = peers[gpu].workloads + s;
        asm volatile("red.relaxed.sys.global.min.s64 [%0],%1;" : : "l"(&words->next_quantum[slot]), "l"(quantum) : "memory");
        asm volatile("red.relaxed.sys.global.min.s64 [%0],%1;" : : "l"(&words->next_arrival_ns[slot]), "l"(arrival) : "memory");
        if (failure != 0) {
          atomicCAS_system(reinterpret_cast<unsigned long long*>(&peers[gpu].run[s].failure), 0ull,
                           static_cast<unsigned long long>(failure));
        }
      }
    }
  }
  fence_gpus();
  for (int64_t gpu = 0; gpu < kernel_spec::num_gpus; ++gpu) {
    if (gpu != me) {
      st_relaxed_sys(peers[gpu].peer_flags + me, generation);
    }
  }
  st_relaxed(flags + me, generation);
  const uint64_t deadline = global_ns() + cross_bound_ns;
  for (int64_t gpu = 0; gpu < kernel_spec::num_gpus; ++gpu) {
    while (gpu != me && ld_relaxed_sys(flags + gpu) < generation) {
      if (global_ns() > deadline) {
        for (int64_t s = 0; s < kernel_spec::num_workloads; ++s) {
          fail(s, Failure::peer_barrier, gpu);
        }
        break;
      }
      __nanosleep(128);
    }
  }
  fence_gpus();
}

// main's grid_barrier: relaxed poll on the generation its last arriver releases. A
// barrier that crosses the gpus fences each block's writes at system scope, since some went to
// another gpu, and its last arriver runs the cross-gpu round before it releases the grid.
__device__ __forceinline__ void grid_barrier(int64_t cross = cross_none) {
  EpochGlobals* g = state.epoch;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int64_t generation = ld_relaxed(&g->barrier_generation);
    if (cross != cross_none) {
      fence_gpus();
    } else {
      __threadfence();
    }
    const unsigned long long arrived =
        atomicAdd(reinterpret_cast<unsigned long long*>(&g->barrier_arrived), 1ull);
    if (arrived == gridDim.x - 1) {
      g->barrier_arrived = 0;
      if constexpr (kernel_spec::num_gpus > 1) {
        if (cross != cross_none) {
          cross_gpus(cross);
        }
      }
      st_release(&g->barrier_generation, generation + 1);
    } else {
      while (ld_relaxed(&g->barrier_generation) == generation) {
        __nanosleep(64);
      }
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }
  __syncthreads();
}

// An object's workload: every id is the workload's own id times N plus the workload.
__device__ __forceinline__ int64_t id_workload(int64_t id) { return id % kernel_spec::num_workloads; }

__device__ __forceinline__ int64_t own_id(int64_t id) { return id / kernel_spec::num_workloads; }

// On more than one gpu a word may be updated from two gpus at once, so its atomics are the
// system's.

// A failure stops its workload alone, at the end of the epoch it was raised in.
__device__ void fail(int64_t workload, Failure code, int64_t detail) {
  RunResult* run = result.run + workload;
  unsigned long long* word = reinterpret_cast<unsigned long long*>(&run->failure);
  unsigned long long was;
  if constexpr (kernel_spec::num_gpus > 1) {
    was = atomicCAS_system(word, 0ull, static_cast<unsigned long long>(code));
  } else {
    was = atomicCAS(word, 0ull, static_cast<unsigned long long>(code));
  }
  if (was == 0ull) {
    run->failure_detail = detail;
  }
}

__device__ __forceinline__ int64_t add_read(int64_t* at, int64_t value) {
  unsigned long long* word = reinterpret_cast<unsigned long long*>(at);
  if constexpr (kernel_spec::num_gpus > 1) {
    return static_cast<int64_t>(atomicAdd_system(word, static_cast<unsigned long long>(value)));
  } else {
    return static_cast<int64_t>(atomicAdd(word, static_cast<unsigned long long>(value)));
  }
}

__device__ __forceinline__ void add(int64_t* at, int64_t value) { add_read(at, value); }

__device__ __forceinline__ void most(int64_t* at, int64_t value) {
  if constexpr (kernel_spec::num_gpus > 1) {
    asm volatile("red.relaxed.sys.global.max.s64 [%0],%1;" : : "l"(at), "l"(value) : "memory");
  } else {
    atomicMax(reinterpret_cast<long long*>(at), static_cast<long long>(value));
  }
}

__device__ __forceinline__ void least_into(long long* at, int64_t value) {
  if constexpr (kernel_spec::num_gpus > 1) {
    asm volatile("red.relaxed.sys.global.min.s64 [%0],%1;" : : "l"(at), "l"(value) : "memory");
  } else {
    atomicMin(at, static_cast<long long>(value));
  }
}

// A bit word another gpu's drain may set (`open_wire`), set or cleared at system scope across gpus.
__device__ __forceinline__ void or_gpus(int64_t* at, unsigned long long bits) {
  unsigned long long* word = reinterpret_cast<unsigned long long*>(at);
  if constexpr (kernel_spec::num_gpus > 1) {
    atomicOr_system(word, bits);
  } else {
    atomicOr(word, bits);
  }
}

__device__ __forceinline__ void and_gpus(int64_t* at, unsigned long long bits) {
  unsigned long long* word = reinterpret_cast<unsigned long long*>(at);
  if constexpr (kernel_spec::num_gpus > 1) {
    atomicAnd_system(word, bits);
  } else {
    atomicAnd(word, bits);
  }
}

__device__ __forceinline__ unsigned long long exchange(int64_t* at) {
  unsigned long long* word = reinterpret_cast<unsigned long long*>(at);
  if constexpr (kernel_spec::num_gpus > 1) {
    return atomicExch_system(word, 0ull);
  } else {
    return atomicExch(word, 0ull);
  }
}

// The gpu a node is homed on, whose copy of its words every gpu writes.
__device__ __forceinline__ const PeerViews& node_home_views(int64_t node) {
  return peers[sim_image.node_parts[node]];
}

// A flow's rows live on its source NIC's gpu, at the row `sim_image.flow_places` names there; one gpu
// holds every row by its id.
__device__ __forceinline__ int64_t place_row(int64_t place) {
  return place & ((int64_t{1} << flow_row_bits) - 1);
}

// A flow's row on this gpu, which homes it: its NIC's ring and its acknowledgements are here.
__device__ __forceinline__ int64_t own_row(int64_t flow) {
  if constexpr (kernel_spec::num_gpus > 1) {
    return place_row(sim_image.flow_places[flow]);
  }
  return flow;
}

// A flow's line, read on its home gpu, over NVLink where that is another.
__device__ __forceinline__ const FlowLine& flow_line(int64_t flow) {
  if constexpr (kernel_spec::num_gpus > 1) {
    const int64_t place = sim_image.flow_places[flow];
    const int64_t home = place >> flow_row_bits;
    return (home == header.part ? sim_image.flows : peers[home].flow_lines)[place_row(place)];
  }
  return sim_image.flows[flow];
}

__device__ __forceinline__ int64_t flow_send_operation(int64_t flow) {
  if constexpr (kernel_spec::num_gpus > 1) {
    const int64_t place = sim_image.flow_places[flow];
    const int64_t home = place >> flow_row_bits;
    return (home == header.part ? sim_image.flow_sent : peers[home].flow_sent)[place_row(place)];
  }
  return sim_image.flow_sent[flow];
}

// A flow's result row, written on its home gpu.
__device__ __forceinline__ FlowResult& flow_result(int64_t flow) {
  if constexpr (kernel_spec::num_gpus > 1) {
    const int64_t place = sim_image.flow_places[flow];
    const int64_t home = place >> flow_row_bits;
    return (home == header.part ? result.flows : peers[home].flow_results)[place_row(place)];
  }
  return result.flows[flow];
}

__device__ __forceinline__ void least_into(int64_t* at, int64_t value) {
  least_into(reinterpret_cast<long long*>(at), value);
}

// ---------------------------------------------------------------------------
// Frames.

__device__ __forceinline__ int64_t wire_bytes(const Packet& packet, const FlowLine& line) {
  if ((packet.kind_flags & kind_mask) == kind_ack) {
    return kernel_spec::ack_wire_bytes;
  }
  const int64_t mtu = kernel_spec::payload_mtu_bytes;
  const int64_t payload =
      packet.sequence + 1 < line.packets ? mtu : line.payload_bytes - (line.packets - 1) * mtu;
  return payload + kernel_spec::header_bytes;
}

// Today's charge (`sim_image.cc` hop charges): the frame's bits at the link's rate, and its gap.
__device__ __forceinline__ int64_t charge_ns(const Link& link, int64_t wire) {
  return 8 * wire * billion / link.bandwidth_bps + link.gap_ns;
}

__device__ __forceinline__ int64_t frame_charge(const Link& link, const Packet& packet,
                                                const FlowLine& line) {
  if ((packet.kind_flags & kind_mask) == kind_ack) {
    return link.charge_ack_ns;
  }
  if (packet.sequence + 1 < line.packets) {
    return link.charge_full_ns;
  }
  return charge_ns(link, wire_bytes(packet, line));
}

// A delay line's words come from another block, so they are read at L2: this SM's L1 may
// still hold the slot's words from the quantum it last carried.
__device__ __forceinline__ Packet load_packet(const int64_t* words) {
  Packet packet;
  *reinterpret_cast<int4*>(&packet) = __ldcg(reinterpret_cast<const int4*>(words));
  return packet;
}

__device__ __forceinline__ void store_packet(int64_t* words, const Packet& packet) {
  *reinterpret_cast<int4*>(words) = *reinterpret_cast<const int4*>(&packet);
}

__device__ __forceinline__ QueueRow* queue_row(int64_t* rows, int64_t at) {
  return reinterpret_cast<QueueRow*>(rows + at * queue_row_words);
}

// The slot of `link`'s delay line that quantum `quantum` reads, and the records it holds for it.
__device__ __forceinline__ int64_t quantum_slot(const Link& link, int64_t quantum) {
  return link.slot_first + quantum - divided(quantum, link.slot_magic, link.slot_shift) * link.slot_count;
}

// Record `k` of `link`'s slot `slot` in `GlobalState::slot_packets`.
__device__ __forceinline__ int64_t slot_record_index(const Link& link, int64_t slot, int64_t k) {
  return link.packet_first + (slot - link.slot_first) * link.slot_capacity + k;
}

// A slot's tag: its quantum, whether it holds a pause, and its record count. The tag is signed, so
// the quantum stays below 2^31 for `>> tag_quantum_shift` to give it back.
constexpr int64_t tag_count_bits = 31;
constexpr int64_t tag_count = (int64_t{1} << tag_count_bits) - 1;
constexpr int64_t tag_pause = int64_t{1} << tag_count_bits;
constexpr int64_t tag_quantum_shift = 32;
constexpr int64_t tag_quantum_max = (int64_t{1} << (63 - tag_quantum_shift)) - 1;

__device__ __forceinline__ int64_t slot_records(int64_t slot, int64_t quantum) {
  const int64_t tag = ld_relaxed(state.slot_tags + slot);
  return (tag >> tag_quantum_shift) == quantum ? (tag & tag_count) : 0;
}

// A slot's records past its link's `slot_capacity` ride a chain of chunks from its link's spill pool, in push
// order: `heads[slot]` is the first, `next[chunk]` the one after. Spilled record `k`'s words.
__device__ __noinline__ int64_t* spill_words(int64_t* heads, int64_t* next, int64_t* packets, int64_t slot,
                                             int64_t k) {
  int64_t chunk = __ldcg(reinterpret_cast<const long long*>(heads + slot));
  for (int64_t hop = k / queue_chunk_rows; hop > 0; --hop) {
    chunk = __ldcg(reinterpret_cast<const long long*>(next + chunk));
  }
  return packets + (chunk * queue_chunk_rows + k % queue_chunk_rows) * packet_words;
}

// Record `k` of `link`'s slot `slot`, as its readers find it.
__device__ __forceinline__ const int64_t* record_words(const Link& link, int64_t slot, int64_t k) {
  if (k < link.slot_capacity) {
    return state.slot_packets + slot_record_index(link, slot, k) * packet_words;
  }
  return spill_words(state.slot_spills, state.spill_next, state.spill_packets, slot, k - link.slot_capacity);
}

// The delay line's spill sections of `link`'s reader, on another gpu where the link is cut.
struct SpillViews {
  int64_t* heads;
  int64_t* next;
  int64_t* pool;
  int64_t* packets;
};

__device__ __forceinline__ SpillViews spill_views(const Link& link) {
  if constexpr (kernel_spec::num_gpus > 1) {
    const PeerViews& home = node_home_views(link.destination_node);
    return {home.slot_spills, home.spill_next, home.spill_pool, home.spill_packets};
  }
  return {state.slot_spills, state.spill_next, state.spill_pool, state.spill_packets};
}

// A free chunk of `link`'s spill pool, or -1. Every step clears a bit of `free` or moves to the next word.
__device__ int64_t spill_claim(int64_t link_id, int64_t* pool) {
  const int64_t first = sim_image.spill_first[link_id];
  unsigned long long* words = reinterpret_cast<unsigned long long*>(pool + first);
  for (int64_t word = 0; word < sim_image.links[link_id].pool_words; ++word) {
    unsigned long long free = __ldcg(words + word);
    while (free != 0) {
      const unsigned long long bit = free & (~free + 1);
      unsigned long long was;
      if constexpr (kernel_spec::num_gpus > 1) {
        was = atomicAnd_system(words + word, ~bit);
      } else {
        was = atomicAnd(words + word, ~bit);
      }
      if (was & bit) {
        return (first + word) * 64 + __ffsll(static_cast<long long>(bit)) - 1;
      }
      free = was & ~bit;
    }
  }
  return -1;
}

// The words of `link`'s slot `slot`'s spilled record `k`, a chunk claimed as `k` enters it, or
// nullptr where the pool has none free.
__device__ int64_t* spill_record(int64_t link_id, int64_t slot, int64_t k) {
  const SpillViews views = spill_views(sim_image.links[link_id]);
  const int64_t offset = k % queue_chunk_rows;
  if (offset != 0) {
    return spill_words(views.heads, views.next, views.packets, slot, k);
  }
  const int64_t chunk = spill_claim(link_id, views.pool);
  if (chunk < 0) {
    return nullptr;
  }
  if (k == 0) {
    views.heads[slot] = chunk;
  } else {
    int64_t last = __ldcg(reinterpret_cast<const long long*>(views.heads + slot));
    for (int64_t hop = k / queue_chunk_rows - 1; hop > 0; --hop) {
      last = __ldcg(reinterpret_cast<const long long*>(views.next + last));
    }
    views.next[last] = chunk;
  }
  return views.packets + chunk * queue_chunk_rows * packet_words;
}

// The chain a slot's last quantum spilled, back to its pool as the slot takes a new quantum: that
// quantum lies before the epoch pushing into the slot, so every reader is done with it.
__device__ __noinline__ void spill_release(int64_t link_id, int64_t slot, int64_t records) {
  const SpillViews views = spill_views(sim_image.links[link_id]);
  int64_t chunk = __ldcg(reinterpret_cast<const long long*>(views.heads + slot));
  for (int64_t left = (records - sim_image.links[link_id].slot_capacity - 1) / queue_chunk_rows + 1; left > 0; --left) {
    const int64_t next = __ldcg(reinterpret_cast<const long long*>(views.next + chunk));
    // The chunk's next is read before another pusher can claim it and write it.
    if constexpr (kernel_spec::num_gpus > 1) {
      __threadfence_system();
    } else {
      __threadfence();
    }
    or_gpus(views.pool + chunk / 64, 1ull << (chunk % 64));
    chunk = next;
  }
}

// Spilled record `k` of `link_id`'s slot `slot` takes `packet`; false where the pool has no chunk free.
// Out of line, so the common push holds no register for it.
__device__ __noinline__ bool spill_push(Packet packet, int64_t link_id, int64_t slot, int64_t k) {
  int64_t* record = spill_record(link_id, slot, k);
  if (record == nullptr) {
    return false;
  }
  store_packet(record, packet);
  return true;
}

__device__ __forceinline__ bool is_pause(const Packet& packet) {
  return (packet.kind_flags & kind_mask) == kind_pause;
}

// A record onto `link`, leaving at `departure_ns` in the epoch that ends at quantum `end`: it arrives a
// wire later, in the slot of the quantum it arrives in, which is past the epoch and meets no slot the
// epoch reads. `least[1]` takes the earliest instant a frame it sets off can arrive. The delay line is
// its reader's, on another gpu where the link is cut.
__device__ void push_record(Packet packet, int64_t link_id, int64_t departure_ns, int hop,
                            int64_t end, int64_t* least) {
  const Link& link = sim_image.links[link_id];
  int64_t* slot_tags = state.slot_tags;
  int64_t* slot_packets = state.slot_packets;
  NicState* nics = state.nics;
  if constexpr (kernel_spec::num_gpus > 1) {
    const PeerViews& home = node_home_views(link.destination_node);
    slot_tags = home.slot_tags;
    slot_packets = home.slot_packets;
    nics = home.nics;
  }
  const int64_t arrival = departure_ns + link.latency_ns;
  const int64_t at_quantum = arrival / kernel_spec::quantum_ns;
  if (at_quantum < end || at_quantum - (end - kernel_spec::epoch_quanta) >= link.slot_count ||
      at_quantum > tag_quantum_max) {
    fail(id_workload(link_id), Failure::window_range, link_id);
    return;
  }
  const int64_t slot = quantum_slot(link, at_quantum);
  const int64_t tag = ld_relaxed(slot_tags + slot);
  const bool filling = (tag >> tag_quantum_shift) == at_quantum;
  const int64_t count = filling ? (tag & tag_count) : 0;
  if (!filling && tag >= 0 && (tag & tag_count) > link.slot_capacity) {
    spill_release(link_id, slot, tag & tag_count);
  }
  packet.arrival_ns = static_cast<int16_t>(arrival - at_quantum * kernel_spec::quantum_ns);
  packet.hop = static_cast<uint8_t>(hop);
  if (count < link.slot_capacity) {
    store_packet(slot_packets + slot_record_index(link, slot, count) * packet_words, packet);
  } else if (!spill_push(packet, link_id, slot, count - link.slot_capacity)) {
    fail(id_workload(link_id), Failure::slot_full, link_id);
    return;
  }
  const int64_t paused = (filling ? (tag & tag_pause) : 0) | (is_pause(packet) ? tag_pause : 0);
  slot_tags[slot] = (at_quantum << tag_quantum_shift) | paused | (count + 1);
  const int64_t next_arrival = arrival + link.onward_ns;
  *least = min(*least, at_quantum);
  least[1] = min(least[1], next_arrival);
  // The NIC it arrives on publishes it while that NIC is not stepped.
  if (link.reader_nic >= 0) {
    least_into(&nics[link.reader_nic].arrival_ns, arrival);
  }
}

// A frame onto `link`, departing (serialization done) at `departure_ns`.
__device__ void push_frame(Packet packet, int64_t link_id, int64_t departure_ns, int hop,
                           int64_t end, int64_t* least) {
  push_record(packet, link_id, departure_ns, hop, end, least);
  most(&result.run[id_workload(link_id)].transport_finish_ns, departure_ns);
}

// A group of frames onto one link, a lane a frame: the lanes of `sent` (a prefix of the warp) in lane
// order, each departing at its `departure_ns`, as `push_frame` puts them on one after another. Every lane
// calls both. `frames_fit` gives each lane of `sent` whether its record lands in its slot's window and
// capacity once the lanes below it are pushed, so a group cut before the first that does not neither fails
// nor spills; `push_frames` then pushes such a prefix with one tag store a slot. The link's one writer
// pushes the group, so its slots' tags hold from the check to the push.
struct GroupedPush {
  int64_t arrival;
  int64_t at_quantum;
  int64_t slot;
  int64_t tag;
  unsigned peers;
};

__device__ __forceinline__ GroupedPush grouped_push_at(const Link& link, int64_t departure_ns, bool sent,
                                                       const int64_t* slot_tags) {
  GroupedPush at{departure_ns + link.latency_ns, 0, -1 - static_cast<int64_t>(threadIdx.x & 31), 0, 0};
  if (sent) {
    at.at_quantum = at.arrival / kernel_spec::quantum_ns;
    at.slot = quantum_slot(link, at.at_quantum);
    at.tag = ld_relaxed(slot_tags + at.slot);
  }
  at.peers = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(at.slot));
  return at;
}

__device__ __forceinline__ int64_t grouped_push_count(const GroupedPush& at) {
  const bool filling = (at.tag >> tag_quantum_shift) == at.at_quantum;
  return (filling ? (at.tag & tag_count) : 0) + __popc(at.peers & ((1u << (threadIdx.x & 31)) - 1u));
}

__device__ bool frames_fit(int64_t link_id, int64_t departure_ns, bool sent, int64_t end) {
  const Link& link = sim_image.links[link_id];
  const int64_t* slot_tags = state.slot_tags;
  if constexpr (kernel_spec::num_gpus > 1) {
    slot_tags = node_home_views(link.destination_node).slot_tags;
  }
  const GroupedPush at = grouped_push_at(link, departure_ns, sent, slot_tags);
  return sent && at.at_quantum >= end && at.at_quantum - (end - kernel_spec::epoch_quanta) < link.slot_count &&
         at.at_quantum <= tag_quantum_max && grouped_push_count(at) < link.slot_capacity;
}

__device__ void push_frames(Packet packet, int64_t link_id, int64_t departure_ns, bool sent, int64_t end,
                            int64_t* least) {
  const Link& link = sim_image.links[link_id];
  int64_t* slot_tags = state.slot_tags;
  int64_t* slot_packets = state.slot_packets;
  NicState* nics = state.nics;
  if constexpr (kernel_spec::num_gpus > 1) {
    const PeerViews& home = node_home_views(link.destination_node);
    slot_tags = home.slot_tags;
    slot_packets = home.slot_packets;
    nics = home.nics;
  }
  const GroupedPush at = grouped_push_at(link, departure_ns, sent, slot_tags);
  const unsigned group = __ballot_sync(0xffffffffu, sent);
  // Every lane has read its slot's tag before a group's last lane stores it.
  __syncwarp();
  if (sent) {
    const int lane = threadIdx.x & 31;
    const int64_t count = grouped_push_count(at);
    const bool filling = (at.tag >> tag_quantum_shift) == at.at_quantum;
    if (lane == __ffs(at.peers) - 1 && !filling && at.tag >= 0 && (at.tag & tag_count) > link.slot_capacity) {
      spill_release(link_id, at.slot, at.tag & tag_count);
    }
    packet.arrival_ns = static_cast<int16_t>(at.arrival - at.at_quantum * kernel_spec::quantum_ns);
    packet.hop = 0;
    store_packet(slot_packets + slot_record_index(link, at.slot, count) * packet_words, packet);
    if (lane == 31 - __clz(at.peers)) {
      slot_tags[at.slot] = (at.at_quantum << tag_quantum_shift) | (filling ? (at.tag & tag_pause) : 0) | (count + 1);
    }
    *least = min(*least, at.at_quantum);
    least[1] = min(least[1], at.arrival + link.onward_ns);
    // The NIC it arrives on publishes the earliest of them while that NIC is not stepped, and the run's
    // transport finish takes the last departure.
    if (lane == 0 && link.reader_nic >= 0) {
      least_into(&nics[link.reader_nic].arrival_ns, at.arrival);
    }
    if (lane == 31 - __clz(group)) {
      most(&result.run[id_workload(link_id)].transport_finish_ns, departure_ns);
    }
  }
  __syncwarp();
}

// ---------------------------------------------------------------------------
// PFC at the upstream port (`pfc_hold`): the pause and resume frames arriving on a port this
// epoch, in arrival order, and whether a pause stands at the instant the serve has reached.
// Every frame that arrives this epoch is in its slot already, so a port held when they run out
// stays held past the epoch's end. The frames are the port's own region of `hold_frames`, a word
// a frame: its arrival, shifted, and whether it resumes.

struct Holds {
  int count;
  int at;
  int64_t* frames;
};

__device__ __forceinline__ Holds link_holds(int64_t link_id) {
  Holds holds;
  holds.count = 0;
  holds.at = 0;
  holds.frames = state.hold_frames + link_id * header.hold_capacity;
  return holds;
}

__device__ __forceinline__ void hold_arrive(Holds& holds, int64_t arrival_ns, bool resume,
                                          int64_t link_id) {
  if (holds.count >= header.hold_capacity) {
    fail(id_workload(link_id), Failure::hold_full, link_id);
    return;
  }
  holds.frames[holds.count] = arrival_ns << 1 | (resume ? 1 : 0);
  holds.count += 1;
}

// The first instant at or after `now` the port may start a frame: `now` where no pause stands,
// the resume's arrival where it is in, `never` where it arrives in a later epoch. A pause arriving
// at `now` holds a start at `now`; a resume arriving at `now` frees it.
__device__ int64_t held_start(Holds& holds, int64_t& held, int64_t now) {
  while (true) {
    while (holds.at < holds.count && holds.frames[holds.at] >> 1 <= now) {
      held = (holds.frames[holds.at] & 1) ? 0 : 1;
      holds.at += 1;
    }
    if (!held) {
      return now;
    }
    if (holds.at >= holds.count) {
      return never;
    }
    now = holds.frames[holds.at] >> 1;
  }
}

// What the port carries into the next epoch: every start there is past every frame arrived here.
__device__ __forceinline__ void hold_settle(Holds& holds, int64_t& held) {
  for (; holds.at < holds.count; ++holds.at) {
    held = (holds.frames[holds.at] & 1) ? 0 : 1;
  }
}

// ---------------------------------------------------------------------------
// The operation graph, traversed by the thread whose arrival completes a flow, as the old
// kernel's drain: countdowns and maxima only, so the order threads run in changes nothing.

constexpr int64_t kind_close = 0;
constexpr int64_t kind_arrive = 1;
constexpr int64_t kind_waiters = 2;

struct DrainFrame {
  int64_t kind, subject, cursor, when;
};

struct Drain {
  DrainFrame frames[drain_stack_frames];
  int top;
  int64_t workload;
  int64_t* least;
};

__device__ __forceinline__ void push(Drain& drain, int64_t kind, int64_t subject, int64_t cursor,
                                     int64_t when) {
  if (drain.top >= drain_stack_frames) {
    fail(drain.workload, Failure::drain_full, subject);
    return;
  }
  drain.frames[drain.top++] = {kind, subject, cursor, when};
}

__device__ __forceinline__ int64_t count_down(int64_t* at) {
  fence_gpus();
  const int64_t was = add_read(at, -1);
  fence_gpus();
  return was;
}

__device__ __forceinline__ int64_t read_word(int64_t* at) { return add_read(at, 0); }

__device__ void join_wait(Drain& drain, int64_t operation, int64_t key) {
  most(state.operation_wait_join_ns + operation, key);
  if (count_down(state.operation_wait_joins_left + operation) == 1) {
    push(drain, kind_close, operation, 0, read_word(state.operation_wait_join_ns + operation));
  }
}

__device__ void ready_operation(Drain& drain, int64_t operation, int64_t when) {
  if (sim_image.operations[operation].kind == collective_wait_kind) {
    join_wait(drain, operation, when);
  } else {
    push(drain, kind_close, operation, 0, when + sim_image.operations[operation].duration_ns);
  }
}

// The output's countdown alone: true for the input that completes it.
__device__ bool output_counted(int64_t output, int64_t when) {
  most(state.operation_output_ns + output, when);
  return count_down(state.operation_outputs_left + output) == 1;
}

__device__ void count_output(Drain& drain, int64_t output, int64_t when) {
  if (output_counted(output, when)) {
    push(drain, kind_waiters, output, 0, read_word(state.operation_output_ns + output));
  }
}

__device__ void release_predecessor(Drain& drain, int64_t operation, int64_t when) {
  most(state.operation_release_ns + operation, when);
  if (count_down(state.operation_predecessors_left + operation) == 1) {
    ready_operation(drain, operation, read_word(state.operation_release_ns + operation));
  }
}

// A flow put on its wire at `when`: its NIC reads the instant once a barrier has passed, and
// every instant a release writes is past the epoch that writes it, because the arrival that
// releases it promised the epoch no later end (`onward_ns`).
// The flow's words are its source NIC's, on another gpu where the drain runs on the receiver's.
__device__ void open_wire(Drain& drain, int64_t flow, int64_t when) {
  FlowResult& flow_out = flow_result(flow);
  flow_out.start_ns = when;
  flow_out.release = (when << 1) | 1;
  const FlowLine& line = flow_line(flow);
  const int64_t egress = line.egress_link;
  int64_t row = flow;
  FlowState* flows = state.flows;
  RingEntry* ring_entries = state.ring_entries;
  RingWord* ring_words = state.ring_words;
  NicState* nics = state.nics;
  int64_t* member_bits = state.member_bits;
  int64_t* live_words = state.live_words;
  if constexpr (kernel_spec::num_gpus > 1) {
    if (egress >= 0) {
      const PeerViews& home = node_home_views(sim_image.links[egress].source_node);
      row = place_row(sim_image.flow_places[flow]);
      flows = home.flows;
      ring_entries = home.ring_entries;
      ring_words = home.ring_words;
      nics = home.nics;
      member_bits = home.member_bits;
      live_words = home.live_words;
    }
  }
  st_relaxed(&flows[row].open_ns, when);
  *drain.least = min(*drain.least, when / kernel_spec::quantum_ns);
  // Its NIC is stepped the next epoch and reads the flow's ring entry again from then on.
  if (egress >= 0) {
    drain.least[1] = min(drain.least[1], when + sim_image.links[egress].latency_ns);
  }
  const int64_t nic = egress >= 0 ? sim_image.links[egress].nic : -1;
  const int64_t entry = line.ring_entry;
  if (nic >= 0 && entry >= 0) {
    if (line.packets > 0) {
      const int64_t member = line.ring_member - entry;
      or_gpus(&member_bits[sim_image.nics[nic].flow_first + entry + member / 64], 1ull << (member % 64));
    }
    // The NIC that consumes the opened bit must read this `open_ns` and member bit, not the
    // ones before them.
    fence_gpus();
    or_gpus(&ring_words[sim_image.nics[nic].word_first + entry / 32].opened_bits, 1ull << (entry % 32));
    // The word's live bit after its opened bit: a `word_read` that clears the live bit and then
    // finds no opened bit has cleared it before this sets it.
    fence_gpus();
    or_gpus(&live_words[sim_image.nics[nic].live_first + entry / 2048], 1ull << (entry / 32 % 64));
    st_release_gpus(&nics[nic].opened, 1);
    least_into(&nics[nic].due_quantum, 0);
  }
  if (line.packets == 0) {
    flow_out.finish_ns = when;
    flow_out.fct_ns = 0;
    const int64_t output = flow_send_operation(flow);
    if (output >= 0) {
      count_output(drain, output, when);
    }
    push(drain, kind_arrive, flow, 0, when);
  }
}

__device__ void run_drain(Drain& drain) {
  while (drain.top > 0) {
    const DrainFrame frame = drain.frames[--drain.top];
    const int64_t subject = frame.subject;
    const int64_t when = frame.when;
    if (frame.kind == kind_arrive) {
      const FlowLine& line = flow_line(subject);
      if (line.successor_flow >= 0) {
        open_wire(drain, line.successor_flow,
                  when + flow_line(line.successor_flow).launch_latency_ns);
      }
      if (line.completion_operation >= 0) {
        release_predecessor(drain, line.completion_operation, when);
      }
      if (line.output_operation >= 0) {
        count_output(drain, line.output_operation, when);
      }
    } else if (frame.kind == kind_waiters) {
      const Range waiters = sim_image.operations[subject].waiters;
      const int64_t at = waiters.first + frame.cursor;
      if (at < waiters.end) {
        if (at + 1 < waiters.end) {
          push(drain, kind_waiters, subject, frame.cursor + 1, when);
        }
        join_wait(drain, sim_image.operation_waiters[at], when);
      }
    } else {
      const Operation& closing = sim_image.operations[subject];
      if (frame.cursor == 0) {
        result.operations[subject].finish_ns = when;
        most(&result.run[drain.workload].program_finish_ns, when);
      }
      const int64_t named = closing.successors.end - closing.successors.first;
      const int64_t opened = closing.released_flows.end - closing.released_flows.first;
      const int64_t cursor = frame.cursor;
      if (cursor < named + opened) {
        if (cursor + 1 < named + opened) {
          push(drain, kind_close, subject, cursor + 1, when);
        }
        if (cursor < named) {
          release_predecessor(drain, sim_image.operation_successors[closing.successors.first + cursor],
                              when);
        } else {
          const int64_t flow = sim_image.released_flows[closing.released_flows.first + cursor - named];
          open_wire(drain, flow, when + flow_line(flow).launch_latency_ns);
        }
      }
    }
  }
}

// The sender's side of the graph: the flow's last data frame off its NIC, where SimAI's
// `send_finish` counts the flow sent. Only the operation's last input builds the drain.
__device__ void flow_sent(int32_t flow, int64_t sent_ns, int64_t* least) {
  const int64_t output = flow_send_operation(flow);
  if (!output_counted(output, sent_ns)) {
    return;
  }
  Drain drain;
  drain.top = 0;
  drain.workload = id_workload(flow);
  drain.least = least;
  push(drain, kind_waiters, output, 0, read_word(state.operation_output_ns + output));
  run_drain(drain);
}

// The arrival that answers the graph: the flow's last data frame reaching its receiver, where
// the acknowledgement that closes it starts back (the old kernel's first ACK hop of the last
// packet).
__device__ void close_flow(int32_t flow, int64_t close_ns, int64_t* least) {
  Drain drain;
  drain.top = 0;
  drain.workload = id_workload(flow);
  drain.least = least;
  push(drain, kind_arrive, flow, 0, close_ns);
  run_drain(drain);
}

// ---------------------------------------------------------------------------
// PFC at the switch ingress, `SwitchMmu`'s books (main's `pfc_book`, `pfc_took`): the port
// phase publishes each metered ingress's byte events of the epoch, and phase two serves them in
// time order, one owner a link, admitting arrivals and taking releases at their instants. A pause
// or resume it raises rides the reverse wire and arrives that wire's charge of the frame
// (`pause_charge_ns`) and a wire after it is raised -- past the epoch, which ends no later than a
// wire after any raise (`onward_ns`, `pfc_phase`). The frame neither waits behind the frame the
// reverse port has on the wire nor holds that port.

// A metered ingress's pool chunk entry: unset, being written by the warp that claimed it, or past
// the pool; else the chunk's index in its node's pool.
constexpr int64_t chunk_unset = -1;

// Event `at` of a metered ingress: its own run first, then its node's pool chunks in the order it
// took them.
__device__ __forceinline__ PfcEvent* pfc_event_at(const Link& link, int64_t at) {
  if (at < link.event_capacity) {
    return state.pfc_events + link.event_first + at;
  }
  const int64_t beyond = at - link.event_capacity;
  const int64_t chunk = ld_relaxed(state.pfc_chunks + link.event_chunk_first + beyond / pfc_chunk_events);
  return state.pfc_events + link.event_pool_first + chunk * pfc_chunk_events + beyond % pfc_chunk_events;
}

// A phase's event reads, decided once a link (once a warp in pfc_rank): `event_at(link, event_first,
// at)` straight into the link's own run where every event it reads is in it, else through
// pfc_event_at.
template <typename Body>
__device__ __forceinline__ void pfc_events_read(bool own_runs, Body body) {
  if (own_runs) {
    body([](const Link&, int64_t event_first, int64_t at) { return state.pfc_events + event_first + at; });
  } else {
    body([](const Link& link, int64_t, int64_t at) { return pfc_event_at(link, at); });
  }
}

__device__ void pfc_frame(int64_t link_id, int64_t when_ns, bool resume, int64_t end,
                          int64_t* least) {
  Packet packet;
  packet.flow = static_cast<int32_t>(link_id);
  packet.sequence = 0;
  packet.arrival_ns = 0;
  packet.hop = 0;
  packet.kind_flags = kind_pause | (resume ? flag_resume : 0);
  packet.sent_ns = 0;
  const Link& link = sim_image.links[link_id];
  push_record(packet, link.reverse_link, when_ns + link.pause_charge_ns, 0, end, least);
  RunResult& run = result.run[id_workload(link_id)];
  add(resume ? &run.pfc_resumes : &run.pfc_pauses, 1);
}

// `SendToDev`: the admission test, the books, then the pause decision, at the arrival.
__device__ void pfc_book(PfcBooks& books, int64_t link_id, const Link& link, int64_t bytes,
                         int64_t when_ns, int64_t end, int64_t* least) {
  const int64_t reserve = kernel_spec::reserve_bytes;
  const int64_t threshold = link.t0_bytes;
  const bool quiet = books.paused == 0 && books.headroom_used_bytes == 0 &&
                     books.outstanding_bytes + bytes < reserve + threshold;
  if (!quiet) {
    const int64_t ingress = books.outstanding_bytes - books.headroom_used_bytes;
    const int64_t used = ingress > reserve ? ingress - reserve : 0;
    if (bytes + books.headroom_used_bytes > link.headroom_bytes && bytes + used > threshold) {
      fail(id_workload(link_id), Failure::pfc_admission_refused, link_id);
      return;
    }
    if (ingress + bytes > reserve && ingress + bytes - reserve > threshold) {
      books.headroom_used_bytes += bytes;
    }
  }
  books.outstanding_bytes += bytes;
  if (quiet) {
    return;
  }
  const int64_t ingress = books.outstanding_bytes - books.headroom_used_bytes;
  const int64_t used = ingress > reserve ? ingress - reserve : 0;
  if (books.paused == 0 && (books.headroom_used_bytes > 0 || used >= threshold)) {
    books.paused = 1;
    pfc_frame(link_id, when_ns, false, end, least);
  }
}

// `RemoveFromIngressAdmission` at a frame's start, from the headroom first, and the resume
// `CheckAndSendResume` raises behind it.
__device__ void pfc_took(PfcBooks& books, int64_t link_id, const Link& link, int64_t bytes,
                         int64_t when_ns, int64_t end, int64_t* least) {
  const int64_t from_headroom_bytes = min(books.headroom_used_bytes, bytes);
  books.headroom_used_bytes -= from_headroom_bytes;
  books.outstanding_bytes -= bytes;
  if (books.outstanding_bytes < 0) {
    fail(id_workload(link_id), Failure::pfc_books_negative, link_id);
    return;
  }
  if (books.paused == 0 || books.headroom_used_bytes != 0) {
    return;
  }
  const int64_t ingress = books.outstanding_bytes;
  const int64_t used = ingress > kernel_spec::reserve_bytes ? ingress - kernel_spec::reserve_bytes : 0;
  if (used == 0 || used + kernel_spec::resume_offset_bytes <= link.t0_bytes) {
    books.paused = 0;
    pfc_frame(link_id, when_ns, true, end, least);
  }
}

__device__ __forceinline__ PfcEvent load_event(const PfcEvent* at) {
  const long long* words = reinterpret_cast<const long long*>(at);
  return PfcEvent{__ldcg(words), __ldcg(words + 1), __ldcg(words + 2)};
}

__device__ __forceinline__ void store_event(PfcEvent* at, const PfcEvent& event) {
  long long* words = reinterpret_cast<long long*>(at);
  __stcg(words, event.order);
  __stcg(words + 1, event.key);
  __stcg(words + 2, event.bytes);
}

__device__ __forceinline__ bool event_before(const PfcEvent& a, const PfcEvent& b) {
  return a.order < b.order || (a.order == b.order && a.key < b.key);
}

// The events published that the run and the chunks taken hold: past a chunk the pool refused,
// none (the epoch has failed).
__device__ int64_t pfc_events_held(const Link& link, int64_t count) {
  const int64_t most = link.event_capacity + link.event_pool_chunks * pfc_chunk_events;
  int64_t held = min(count, most);
  for (int64_t at = link.event_capacity; at < held; at += pfc_chunk_events) {
    const int64_t chunk_at = (at - link.event_capacity) / pfc_chunk_events;
    if (ld_relaxed(state.pfc_chunks + link.event_chunk_first + chunk_at) < 0) {
      held = at;
    }
  }
  return held;
}

// The epoch's events served: the ingress's chunk entries unset and its node's pool emptied, which no
// one takes from before the next port phase.
__device__ void pfc_clear(PfcBooks& books, const Link& link) {
  const int64_t beyond = ld_relaxed(&books.event_count) - link.event_capacity;
  st_relaxed(&books.event_count, 0);
  if (beyond <= 0) {
    return;
  }
  const int64_t chunks = min((beyond + pfc_chunk_events - 1) / pfc_chunk_events, link.event_pool_chunks);
  for (int64_t chunk_at = 0; chunk_at < chunks; ++chunk_at) {
    st_relaxed(state.pfc_chunks + link.event_chunk_first + chunk_at, chunk_unset);
  }
  st_relaxed(state.pfc_pools + link.event_pool, 0);
}

// The events a metered ingress serves this epoch, none where no order of them can pause it: it is
// not paused, holds nothing in headroom, and its books plus every arrival of the epoch stay under
// its pause threshold. Every arrival then books quietly whatever comes before it, and every
// release, its own arrival booked before it, only lowers the books, so their sums book them.
__device__ int64_t pfc_settle(int64_t link_id) {
  PfcBooks& books = state.pfc_books[link_id];
  const int64_t count = ld_relaxed(&books.event_count);
  if (count == 0) {
    return 0;
  }
  const Link& link = sim_image.links[link_id];
  const int64_t events_held = pfc_events_held(link, count);
  if (books.paused != 0 || books.headroom_used_bytes != 0) {
    return events_held;
  }
  int64_t arrived = 0;
  int64_t released = 0;
  pfc_events_read(events_held <= link.event_capacity, [&](auto event_at) {
    const int64_t first = link.event_first;
    for (int64_t i = 0; i < events_held; ++i) {
      const PfcEvent event = load_event(event_at(link, first, i));
      if (event.order & 1) {
        released += event.bytes;
      } else {
        arrived += event.bytes;
      }
    }
  });
  if (books.outstanding_bytes + arrived >= kernel_spec::reserve_bytes + link.t0_bytes) {
    return events_held;
  }
  books.outstanding_bytes += arrived - released;
  if (books.outstanding_bytes < 0) {
    fail(id_workload(link_id), Failure::pfc_books_negative, link_id);
  }
  pfc_clear(books, link);
  return 0;
}

// ponytail: insertion sort in global memory, only for an ingress with more events than a warp
// stages; a chunked rank if one ever binds.
__device__ void pfc_sort(int64_t link_id, int64_t events_held) {
  const Link& link = sim_image.links[link_id];
  pfc_events_read(events_held <= link.event_capacity, [&](auto event_at) {
    const int64_t first = link.event_first;
    for (int64_t i = 1; i < events_held; ++i) {
      const PfcEvent moving = load_event(event_at(link, first, i));
      int64_t j = i;
      while (j > 0) {
        const PfcEvent before = load_event(event_at(link, first, j - 1));
        if (!event_before(moving, before)) {
          break;
        }
        store_event(event_at(link, first, j), before);
        --j;
      }
      store_event(event_at(link, first, j), moving);
    }
  });
}

// A metered ingress's events, ranked in (instant, arrival before release, flow, sequence) order,
// which is the order the shared-buffer split depends on, served at their instants.
__device__ void pfc_serve(int64_t link_id, int64_t events_held, int64_t begin, int64_t end, int64_t* least) {
  const int64_t epoch_start = begin * kernel_spec::quantum_ns;
  PfcBooks& books = state.pfc_books[link_id];
  const Link& link = sim_image.links[link_id];
  pfc_events_read(events_held <= link.event_capacity, [&](auto event_at) {
    const int64_t first = link.event_first;
    for (int64_t i = 0; i < events_held; ++i) {
      const PfcEvent event = load_event(event_at(link, first, i));
      const int64_t when_ns = epoch_start + (event.order >> 1);
      if (event.order & 1) {
        pfc_took(books, link_id, link, event.bytes, when_ns, end, least);
      } else {
        pfc_book(books, link_id, link, event.bytes, when_ns, end, least);
      }
    }
  });
  pfc_clear(books, link);
}

// ---------------------------------------------------------------------------
// A switch's epoch: demux, then each egress port, then its wire.

__device__ __forceinline__ InboxRow* inbox_row(int64_t at) {
  return reinterpret_cast<InboxRow*>(state.inbox_rows + at * inbox_row_words);
}

// Every record still riding `link_id` past the epoch ending at quantum `end`, published again each
// epoch, its quantum and the earliest arrival it sets off: a departure's own publication names the
// epoch after it and nothing past that. A slot's first record arrives first, as its link's one owner
// pushes in departure order, but for a pause the PFC phase raised after them, where the slot
// takes its quantum's start. One lane a slot of `lanes` (32 or 1).
__device__ void pending_on(int64_t link_id, int64_t end, int64_t* least, int lanes = 32) {
  const Link& link = sim_image.links[link_id];
  for (int64_t slot = link.slot_first + (threadIdx.x & (lanes - 1)); slot < link.slot_first + link.slot_count;
       slot += lanes) {
    const int64_t tag = ld_relaxed(state.slot_tags + slot);
    const int64_t pending = tag >> tag_quantum_shift;
    if (pending >= end) {
      *least = min(*least, pending);
      int64_t arrival = pending * kernel_spec::quantum_ns;
      if ((tag & tag_pause) == 0) {
        arrival += load_packet(state.slot_packets + slot_record_index(link, slot, 0) * packet_words).arrival_ns;
      }
      least[1] = min(least[1], arrival + link.onward_ns);
    }
  }
}

constexpr int64_t inbox_wait_polls = 1 << 20;

// Node demux, two passes of one warp a run of at most eight of a switch node's ingress. The
// count pass adds each port's records of the run to the port's word for the run; the put
// pass puts them in its inbox after every earlier run's, the lanes bound for one port in lane
// order, so a port's inbox is in the node's ingress order. A pause goes to the port it holds.
// A lane reads one (ingress, quantum) slot's count of the epoch [begin, end), and chunks of 32
// take the run's records by flat index in (ingress, quantum, index) order, each put with its
// arrival offset from the epoch's start.
template <bool putting>
__device__ void demux_run(int64_t item, int64_t begin, int64_t end, int64_t* least) {
  const Range run = sim_image.demux_runs[item];
  const int64_t r = sim_image.links[sim_image.node_ingress[run.first]].demux_run;
  const int lane = threadIdx.x & 31;
  const int64_t quanta = end - begin;
  const int64_t slots = (run.end - run.first) * quanta;
  for (int64_t first_slot = 0; first_slot < slots; first_slot += 32) {
    const int64_t s = first_slot + lane;
    int64_t ingress = -1;
    int64_t quantum = begin;
    int64_t slot = 0;
    int64_t records = 0;
    if (s < slots) {
      ingress = sim_image.node_ingress[run.first + quotient_u32(s, quanta)];
      quantum = begin + remainder_u32(s, quanta);
      slot = quantum_slot(sim_image.links[ingress], quantum);
      records = slot_records(slot, quantum);
    }
    int64_t before = records;
    for (int distance = 1; distance < 32; distance <<= 1) {
      const int64_t below = __shfl_up_sync(0xffffffffu, static_cast<long long>(before), distance);
      if (lane >= distance) {
        before += below;
      }
    }
    const int64_t pass_records = __shfl_sync(0xffffffffu, static_cast<long long>(before), 31);
    before -= records;
    for (int64_t first = 0; first < pass_records; first += 32) {
      const int64_t flat = first + lane;
      const unsigned owners = __ballot_sync(0xffffffffu, records > 0 && before < first + 32 &&
                                                             before + records > first);
      int64_t own_slot = 0;
      int64_t own_ingress = -1;
      int64_t own_quantum = begin;
      int64_t i = -1;
      for (unsigned left = owners; left != 0; left &= left - 1) {
        const int owner = __ffs(left) - 1;
        const int64_t owner_before = __shfl_sync(0xffffffffu, static_cast<long long>(before), owner);
        const int64_t owner_records = __shfl_sync(0xffffffffu, static_cast<long long>(records), owner);
        const int64_t owner_slot = __shfl_sync(0xffffffffu, static_cast<long long>(slot), owner);
        const int64_t owner_ingress = __shfl_sync(0xffffffffu, static_cast<long long>(ingress), owner);
        const int64_t owner_quantum = __shfl_sync(0xffffffffu, static_cast<long long>(quantum), owner);
        if (flat >= owner_before && flat < owner_before + owner_records) {
          own_slot = owner_slot;
          own_ingress = owner_ingress;
          own_quantum = owner_quantum;
          i = flat - owner_before;
        }
      }
      int64_t port_link = -1;
      Packet packet;
      if (i >= 0) {
        packet = load_packet(record_words(sim_image.links[own_ingress], own_slot, i));
        if (is_pause(packet)) {
          port_link = packet.flow;
        } else {
          const FlowLine& line = flow_line(packet.flow);
          const bool ack = (packet.kind_flags & kind_mask) == kind_ack;
          port_link = sim_image.routes[(ack ? line.ack_route : line.data_route) + packet.hop + 1];
        }
      }
      const unsigned same = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(port_link));
      const int leader = __ffs(same) - 1;
      long long base = 0;
      if (port_link >= 0 && lane == leader) {
        const Link& port = sim_image.links[port_link];
        int64_t* counts = state.demux_counts + port.count_first;
        if (putting) {
          // The list wrote this run's first place in the node's pool + 1; 0 = not yet.
          int64_t* cursor = counts + port.count_runs + r;
          int64_t at = ld_relaxed(cursor);
          for (int64_t poll = 0; at == 0; ++poll) {
            if (poll == inbox_wait_polls) {
              fail(id_workload(port_link), Failure::inbox_unlisted, port_link);
              at = port.inbox_capacity + 1;
              break;
            }
            __nanosleep(32);
            at = ld_relaxed(cursor);
          }
          base = at - 1;
          st_relaxed(cursor, at + __popc(same));
        } else {
          st_relaxed(counts + r, ld_relaxed(counts + r) + __popc(same));
        }
      }
      // The next leader for the same port may be another lane: it reads the word this one wrote.
      __syncwarp();
      if (putting) {
        base = __shfl_sync(0xffffffffu, base, leader);
        if (port_link >= 0) {
          const Link& port = sim_image.links[port_link];
          const int64_t place = base + __popc(same & ((1u << lane) - 1u));
          if (place >= port.inbox_capacity) {
            fail(id_workload(port_link), Failure::inbox_full, port_link);
          } else {
            InboxRow* row = inbox_row(port.inbox_first + place);
            packet.arrival_ns = static_cast<int16_t>(packet.arrival_ns + (own_quantum - begin) * kernel_spec::quantum_ns);
            store_packet(reinterpret_cast<int64_t*>(&row->packet), packet);
            __stcg(reinterpret_cast<long long*>(&row->ingress), own_ingress);
            __stcg(reinterpret_cast<long long*>(&row->next_link), port_link);
          }
        }
      }
    }
  }
  if (!putting && r == 0 && lane == 0) {
    const int64_t ingress = sim_image.node_ingress[run.first];
    st_relaxed(state.inbox_cursors + sim_image.links[ingress].destination_node * kernel_spec::num_workloads +
                   id_workload(ingress), 0);
  }
  if (!putting) {
    for (int64_t at = run.first; at < run.end; ++at) {
      pending_on(sim_image.node_ingress[at], end, least);
    }
  }
}

// The records demux put in a port's inbox this epoch and its first row, its words cleared for the next.
__device__ int64_t take_inbox(int64_t link_id, int64_t* inbox_at) {
  const Link& link = sim_image.links[link_id];
  int64_t* counts = state.demux_counts + link.count_first;
  // Run 0's cursor ends at the port's first place + 1 + run 0's records.
  const int64_t first = link.count_runs > 0 ? ld_relaxed(counts + link.count_runs) - 1 - ld_relaxed(counts) : 0;
  int64_t arrived = 0;
  for (int64_t r = 0; r < link.count_runs; ++r) {
    arrived += ld_relaxed(counts + r);
    st_relaxed(counts + r, 0);
    st_relaxed(counts + link.count_runs + r, 0);
  }
  *inbox_at = link.inbox_first + first;
  return min(arrived, max(link.inbox_capacity - first, int64_t{0}));
}

// A warp's ports' rows of the epoch placed in their nodes' pools before demux put reads them, a lane
// a port (`node` -1 for none) with `arrived` rows, contiguous in its node's pool: one add a node
// among the warp's lanes. Every lane of the warp calls it.
__device__ __forceinline__ void place_inbox(int64_t link_id, int64_t node, int64_t arrived) {
  const int lane = threadIdx.x & 31;
  const unsigned peers = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(node));
  const int rows = static_cast<int>(arrived);
  int below = 0;
  int total = 0;
  for (int source = 0; source < 32; ++source) {
    const int theirs = __shfl_sync(0xffffffffu, rows, source);
    if ((peers >> source) & 1u) {
      total += theirs;
      below += source < lane ? theirs : 0;
    }
  }
  const int peer_leader = __ffs(peers) - 1;
  long long pool_at = 0;
  if (node >= 0 && lane == peer_leader) {
    pool_at = add_read(state.inbox_cursors + node, total);
  }
  pool_at = __shfl_sync(0xffffffffu, pool_at, peer_leader);
  if (node >= 0) {
    const Link& link = sim_image.links[link_id];
    int64_t* counts = state.demux_counts + link.count_first;
    int64_t start = pool_at + below;
    if (arrived > 0 && start + arrived > link.inbox_capacity) {
      fail(id_workload(link_id), Failure::inbox_full, link_id);
    }
    for (int64_t r = 0; r < link.count_runs; ++r) {
      st_relaxed(counts + link.count_runs + r, start + 1);
      start += ld_relaxed(counts + r);
    }
  }
}

// A port's chunks taken from its node's pool until its rows reach `rows_end` or the pool has none
// free; the rows they reach. Ring slot 0 holds the port's pinned chunk, taken again once the rows
// it held a lap before are pushed. Every step clears a bit of `free` or moves to the next word.
__device__ int64_t queue_grow(const Link& link, PortState* port, int64_t rows_end) {
  unsigned long long* words = reinterpret_cast<unsigned long long*>(state.queue_pool + link.pool_first);
  const int64_t slots = 64 * link.pool_words;
  int64_t end = port->queue_end;
  int64_t word = -1;
  unsigned long long free = 0;
  while (end < rows_end) {
    const int64_t slot = remainder_u32(end / queue_chunk_rows, slots);
    if (slot == 0) {
      if (port->pushed < end - (slots - 1) * queue_chunk_rows) {
        break;
      }
      end += queue_chunk_rows;
      continue;
    }
    if (free == 0) {
      word += 1;
      if (word == link.pool_words) {
        break;
      }
      free = __ldcg(words + word);
      continue;
    }
    const unsigned long long bit = free & (~free + 1);
    const unsigned long long was = atomicAnd(words + word, ~bit);
    free = was & ~bit;
    if ((was & bit) == 0) {
      continue;
    }
    const int64_t chunk = (link.pool_first + word) * 64 + __ffsll(static_cast<long long>(bit)) - 1;
    state.queue_chunks[link.queue_first + slot] = chunk;
    end += queue_chunk_rows;
  }
  port->queue_end = end;
  return end;
}

// A port's inbox as its warp ranks it: a row's (arrival << 32 | flow), its sequence, and its
// wire bytes, or pause_row and resume_row for a PFC frame. A merging port's row keeps its run's
// first row in the top 16 bits of `order` and its run's bytes through it in `bytes`.
struct StagedRow {
  unsigned long long order;
  int32_t sequence;
  int32_t bytes;
};

// The rows one warp stages at once; a port with more is enqueued by the warp a chunk at a time.
constexpr int64_t warp_rows = inbox_most;

// The lane in [first, end) whose run of a chunk's rows holds row `g`: the last whose first row is
// at or before it. Every lane of the warp calls it.
__device__ __forceinline__ int row_owner(int64_t relative, int64_t g, int first, int end) {
  int owner = first;
  for (int step = 16; step > 0; step >>= 1) {
    const int probe = owner + step;
    const int64_t at = __shfl_sync(0xffffffffu, static_cast<long long>(relative), probe < 32 ? probe : 31);
    if (probe < end && at <= g) {
      owner = probe;
    }
  }
  return owner;
}

__device__ __forceinline__ int64_t warp_least(int64_t value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = min(value, static_cast<int64_t>(__shfl_xor_sync(0xffffffffu, static_cast<long long>(value), offset)));
  }
  return value;
}

}  // namespace mega::epoch

namespace mega::phases {

using namespace mega::epoch;

__device__ void demux_count(Item item, int64_t begin, int64_t end, int64_t* least) {
  demux_run<false>(item.object, begin, end, least);
}

__device__ void demux_put(Item item, int64_t begin, int64_t end, int64_t* least) {
  demux_run<true>(item.object, begin, end, least);
}

// What every block reads at a round's start: each workload's epoch [start, end) and which
// workloads step; and the block's own words for the NIC ports it lists and the ones it does not step.
struct Round {
  int64_t slot;             // the next-quantum word this round's publications go to
  int64_t start[workload_most];
  int64_t end[workload_most];
  bool active[workload_most];
  uint8_t stepping[workload_most];  // the workloads that step the round, in workload order
  int64_t stepping_count;
  int64_t nics_stepped;     // the NIC ports the grid steps this epoch
  int64_t warp_sums[block_threads / 32];
  long long least[workload_most];
  long long least_arrival[workload_most];
  unsigned long long nic_epochs[workload_most];
};

// An item's next quantum, never inside the epoch, and its earliest next arrival.
__device__ __forceinline__ void publish(const Round& round, int64_t workload, const int64_t* least) {
  WorkloadState& words = state.workloads[workload];
  if (least[1] < never) {
    least_into(reinterpret_cast<long long*>(&words.next_arrival_ns[round.slot]), least[1]);
  }
  if (least[0] >= never) {
    return;
  }
  if (least[0] < round.end[workload]) {
    fail(workload, Failure::window_range, round.start[workload]);
    return;
  }
  least_into(reinterpret_cast<long long*>(&words.next_quantum[round.slot]), least[0]);
}

// A list of every workload's objects in id order assigns only the stepping workloads' items: assigned
// item `at` is object at / |S| of workload S[at mod |S|], so every thread draws from every
// workload that steps the epoch.
__device__ __forceinline__ int64_t assigned_count(const Round& round, int64_t count) {
  return count / kernel_spec::num_workloads * round.stepping_count;
}

// The NIC ports this gpu steps: every one on one gpu, the part's own list on several.
__device__ __forceinline__ int64_t listed_nics() {
  if constexpr (kernel_spec::num_gpus > 1) {
    return sim_image.part_nics_count;
  } else {
    return header.nic_count;
  }
}

// A warp's rank in the grid. The top 4 * ceil(N / 4) ranks, N the NIC ports listed, are warp-major
// on the grid's last blocks, a block's four warps four consecutive ranks, so the NIC phase, taking
// ranks from the top, serves four consecutive NICs a block; the ranks below are block-major over the
// other blocks (rank r is warp r / L of block r mod L), so port and demux tasks spread over every
// one of them before any takes a second.
__shared__ int warp_low_blocks;

__device__ __forceinline__ int warp_rank() {
  const int block = blockIdx.x;
  const int warp = threadIdx.x / 32;
  const int low_blocks = warp_low_blocks;
  if (block < low_blocks) {
    return warp * low_blocks + block;
  }
  return 4 * block + warp;
}

__device__ __forceinline__ int64_t assigned_index(const Round& round, int64_t at) {
  if constexpr (kernel_spec::num_workloads == 1) {
    return at;
  }
  const int64_t object = quotient_u32(at, round.stepping_count);
  const int64_t workload = round.stepping[at - object * round.stepping_count];
  return object * kernel_spec::num_workloads + workload;
}

// One phase: its items assigned over every lane of the grid, or over every warp where an item is a
// warp's. A list of every object is assigned over the stepping workloads; the NIC list holds only
// theirs. `from_last` assigns from the grid's last thread down, so a phase sharing an interval with
// one assigned from the first up stacks on another's warps only once both outnumber them.
template <bool warp_items, bool every_object, void (*step)(Item, int64_t, int64_t, int64_t*), bool from_last = false>
__device__ __forceinline__ void run_phase(const Round& round, const int64_t* objects, int64_t count) {
  const int64_t lanes = warp_items ? 32 : 1;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x / lanes;
  const int64_t own = warp_items ? warp_rank() : static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t first = from_last ? stride - 1 - own : own;
  const int64_t items = every_object ? assigned_count(round, count) : count;
  for (int64_t at = first; at < items; at += stride) {
    const int64_t index = every_object ? assigned_index(round, at) : at;
    const int64_t object = objects == nullptr ? index : __ldcg(reinterpret_cast<const long long*>(objects + index));
    const Item item{static_cast<int32_t>(id_workload(object)), static_cast<int32_t>(object)};
    int64_t least[2] = {never, never};
    step(item, round.start[item.workload], round.end[item.workload], least);
    // A warp's item publishes once: its lanes' words met at one address one atomic each.
    if (warp_items) {
      least[0] = warp_least(least[0]);
      least[1] = warp_least(least[1]);
      if ((threadIdx.x & 31) != 0) {
        continue;
      }
    }
    publish(round, item.workload, least);
  }
}

// A metered ingress's event as its warp ranks it, in the staged rows' shared memory.
struct StagedEvent {
  long long key;
  int32_t order;
  int32_t bytes;
};

// The events of a warp's metered ingress, a lane one with `ranked` events: staged in shared
// memory as many consecutive lanes' as `warp_rows` holds, each ranked among its own ingress's by
// counting the events before it in `event_before` order, ties in publication order, and written
// back at its rank. `own_runs`: every ingress of the warp holds its events in its own run.
template <bool own_runs>
__device__ void pfc_rank(int64_t link_id, int64_t ranked, StagedEvent* staged) {
  const int lane = threadIdx.x & 31;
  const int64_t event_first = ranked > 0 ? sim_image.links[link_id].event_first : 0;
  const auto event_at = [](int64_t owner_link, int64_t owner_events, int64_t at) {
    if constexpr (own_runs) {
      return state.pfc_events + owner_events + at;
    } else {
      return pfc_event_at(sim_image.links[owner_link], at);
    }
  };

  int64_t offset = ranked;
  for (int distance = 1; distance < 32; distance <<= 1) {
    const int64_t below = __shfl_up_sync(0xffffffffu, static_cast<long long>(offset), distance);
    if (lane >= distance) {
      offset += below;
    }
  }
  offset -= ranked;
  int first = 0;
  while (true) {
    const unsigned pending = __ballot_sync(0xffffffffu, lane >= first && ranked > 0);
    if (pending == 0) {
      break;
    }
    first = __ffs(pending) - 1;
    const int64_t origin = __shfl_sync(0xffffffffu, static_cast<long long>(offset), first);
    const unsigned beyond =
        __ballot_sync(0xffffffffu, lane >= first && offset + ranked - origin > warp_rows);
    const int end = beyond == 0 ? 32 : __ffs(beyond) - 1;
    const int64_t rows =
        __shfl_sync(0xffffffffu, static_cast<long long>(offset + ranked), end - 1) - origin;
    const int64_t relative = offset - origin;

    for (int64_t g0 = 0; g0 < rows; g0 += 32) {
      const int64_t g = g0 + lane;
      const int owner = row_owner(relative, g, first, end);
      const int64_t owner_first = __shfl_sync(0xffffffffu, static_cast<long long>(relative), owner);
      const int64_t owner_link = __shfl_sync(0xffffffffu, static_cast<long long>(link_id), owner);
      const int64_t owner_events = __shfl_sync(0xffffffffu, static_cast<long long>(event_first), owner);
      if (g < rows) {
        const PfcEvent event = load_event(event_at(owner_link, owner_events, g - owner_first));
        staged[g] = StagedEvent{event.key, static_cast<int32_t>(event.order),
                                static_cast<int32_t>(event.bytes)};
      }
    }
    __syncwarp();

    for (int64_t g0 = 0; g0 < rows; g0 += 32) {
      const int64_t g = g0 + lane;
      const int owner = row_owner(relative, g, first, end);
      const int64_t owner_first = __shfl_sync(0xffffffffu, static_cast<long long>(relative), owner);
      const int64_t owner_rows = __shfl_sync(0xffffffffu, static_cast<long long>(ranked), owner);
      const int64_t owner_link = __shfl_sync(0xffffffffu, static_cast<long long>(link_id), owner);
      const int64_t owner_events = __shfl_sync(0xffffffffu, static_cast<long long>(event_first), owner);
      if (g >= rows) {
        continue;
      }
      const StagedEvent mine = staged[g];
      int64_t rank = 0;
      for (int64_t j = owner_first; j < owner_first + owner_rows; ++j) {
        const StagedEvent other = staged[j];
        const bool before = other.order < mine.order ||
                            (other.order == mine.order &&
                             (other.key < mine.key || (other.key == mine.key && j < g)));
        rank += before ? 1 : 0;
      }
      store_event(event_at(owner_link, owner_events, rank), PfcEvent{mine.order, mine.key, mine.bytes});
    }
    __syncwarp();
    first = end;
  }
}

// Phase two: a lane a metered ingress. One that no order of its events can pause books them by
// sum; the warp ranks the others' events together, and each serves its own in that order. A paused
// one resumes no earlier than a frame it fed starts, in the next epoch or later, and its resume
// arrives a reverse wire after that.
__device__ void pfc_phase(const Round& round, StagedRow* staged_rows) {
  StagedEvent* staged = reinterpret_cast<StagedEvent*>(staged_rows);
  const int lane = threadIdx.x & 31;
  const int64_t warp = warp_rank();
  const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
  const int64_t count = assigned_count(round, sim_image.metered_links_count);
  for (int64_t base = warp * 32; base < count; base += warps * 32) {
    const int64_t at = base + lane;
    const bool stepping = at < count;
    const int64_t link_id = stepping ? sim_image.metered_links[assigned_index(round, at)] : -1;
    const int64_t events_held = stepping ? pfc_settle(link_id) : 0;
    if (events_held > warp_rows) {
      pfc_sort(link_id, events_held);
    }
    const int64_t ranked = events_held > warp_rows ? 0 : events_held;
    if (__all_sync(0xffffffffu, ranked <= (stepping ? sim_image.links[link_id].event_capacity : 0))) {
      pfc_rank<true>(link_id, ranked, staged);
    } else {
      pfc_rank<false>(link_id, ranked, staged);
    }
    if (events_held > 0) {
      int64_t least[2] = {never, never};
      const int64_t workload = id_workload(link_id);
      pfc_serve(link_id, events_held, round.start[workload], round.end[workload], least);
      publish(round, workload, least);
    }
    if (stepping && state.pfc_books[link_id].paused != 0) {
      const int64_t workload = id_workload(link_id);
      const Link& reverse = sim_image.links[sim_image.links[link_id].reverse_link];
      const int64_t least[2] = {never, round.end[workload] * kernel_spec::quantum_ns + reverse.latency_ns};
      publish(round, workload, least);
    }
  }
}

#ifdef ultrasim_profile
// The profile build's lap: block 0's clock from one barrier's end to the next, the phase's time
// with the wait for its slowest item.
#define ultrasim_lap(phase)                                         \
  do {                                                             \
    if (blockIdx.x == 0 && threadIdx.x == 0) {                     \
      const uint64_t now = global_ns();                            \
      result.phase_ns[phase] += static_cast<int64_t>(now - lap);   \
      lap = now;                                                   \
    }                                                              \
  } while (false)
#else
#define ultrasim_lap(phase) \
  do {                     \
  } while (false)
#endif

// The block's shared memory beside `Round`: the PFC phase's staged rows and each module's own,
// one over another, since no two phases of an interval hold theirs at once.
template <class... Devices>
union DeviceStorage {};

template <class First, class... Rest>
union DeviceStorage<First, Rest...> {
  typename First::SharedStorage first;
  DeviceStorage<Rest...> rest;
};

template <class... Devices>
union KernelStorage {
  StagedRow staged[block_threads / 32][warp_rows];
  DeviceStorage<Devices...> devices;
};

// The UltraSim kernel over its device modules: each interval's hooks folded in declared order.
template <class... Devices>
__device__ __forceinline__ void simulation_kernel_impl() {
  __shared__ Round round;
  __shared__ KernelStorage<Devices...> shared;
  if (threadIdx.x == 0) {
    const int nic_blocks = static_cast<int>(min(static_cast<int64_t>(gridDim.x), (listed_nics() + 3) / 4));
    warp_low_blocks = static_cast<int>(gridDim.x) - nic_blocks;
  }
  const int64_t workloads = kernel_spec::num_workloads;
  // The roots, released at nought before any epoch steps, strided over the grid's threads.
  const int64_t grid_threads = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t first_root = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  // On several gpus the first gpu releases every root; the barrier gives the others its promise.
  const int64_t roots = kernel_spec::num_gpus == 1 || header.part == 0 ? sim_image.root_operations_count : 0;
  for (int64_t index = first_root; index < roots; index += grid_threads) {
    const int64_t operation = sim_image.root_operations[index];
    Drain drain;
    drain.top = 0;
    drain.workload = id_workload(operation);
    int64_t least[2] = {never, never};
    drain.least = least;
    ready_operation(drain, operation, 0);
    run_drain(drain);
    WorkloadState& words = state.workloads[drain.workload];
    least_into(reinterpret_cast<long long*>(&words.next_quantum[0]), least[0]);
    least_into(reinterpret_cast<long long*>(&words.next_arrival_ns[0]), least[1]);
  }
  grid_barrier(0);
#ifdef ultrasim_profile
  uint64_t lap = global_ns();
#endif
  for (int64_t epoch = 0;; ++epoch) {
    if (threadIdx.x == 0) {
      // A workload runs while it has a next quantum, no failure and its own epochs under the limit,
      // and every running workload steps the round from its own next epoch. Every block reads
      // the same epoch counts: block 0 adds to them only after the round's first barrier. A
      // workload's epoch runs to the quantum its next arrival falls in, one quantum at least and
      // `epoch_quanta` at most.
      int64_t next[workload_most];
      bool limited[workload_most];
      int64_t stepping = 0;
      for (int64_t s = 0; s < workloads; ++s) {
        next[s] = ld_relaxed(&state.workloads[s].next_quantum[epoch % 3]);
        const int64_t arrival = ld_relaxed(&state.workloads[s].next_arrival_ns[epoch % 3]);
        if (ld_relaxed(&result.run[s].failure) != 0) {
          next[s] = never;
        }
        limited[s] = next[s] < never && ld_relaxed(&result.run[s].epochs) >= header.epoch_limit;
        round.active[s] = next[s] < never && !limited[s];
        if (round.active[s]) {
          round.stepping[stepping++] = static_cast<uint8_t>(s);
          round.start[s] = next[s];
          round.end[s] = min(next[s] + kernel_spec::epoch_quanta, max(arrival / kernel_spec::quantum_ns, next[s] + 1));
        }
      }
      round.slot = (epoch + 1) % 3;
      round.stepping_count = stepping;
      if (blockIdx.x == 0) {
        (Devices::begin_epoch(), ...);
        for (int64_t s = 0; s < workloads; ++s) {
          WorkloadState& words = state.workloads[s];
          st_relaxed(&words.next_quantum[(epoch + 2) % 3], never);
          st_relaxed(&words.next_arrival_ns[(epoch + 2) % 3], never);
          if (limited[s]) {
            fail(s, Failure::epoch_limit, next[s]);
          }
        }
      }
    }
    __syncthreads();
    if (round.stepping_count == 0) {
      break;
    }
    run_phase<true, true, demux_count>(round, nullptr, sim_image.demux_runs_count);
    (Devices::count(round), ...);
    grid_barrier();
    ultrasim_lap(0);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      for (int64_t s = 0; s < workloads; ++s) {
        if (round.active[s]) {
          st_relaxed(&result.run[s].epochs, ld_relaxed(&result.run[s].epochs) + 1);
        }
      }
    }
    (Devices::before_put(round), ...);
    run_phase<true, true, demux_put>(round, nullptr, sim_image.demux_runs_count);
    (Devices::after_put(round), ...);
    // No gpu pushes this epoch until every gpu has read what rides its links into the epoch.
    grid_barrier(cross_plain);
    ultrasim_lap(1);
    (Devices::serve(round, reinterpret_cast<typename Devices::SharedStorage&>(shared)), ...);
    grid_barrier();
    ultrasim_lap(2);
    pfc_phase(round, shared.staged[threadIdx.x / 32]);
    grid_barrier(round.slot);
    ultrasim_lap(5);
  }
}

}  // namespace mega::phases
