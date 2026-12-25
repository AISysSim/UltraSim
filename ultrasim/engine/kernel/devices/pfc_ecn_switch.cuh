// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// PfcEcnSwitch: a switch's egress ports -- one FIFO queue a link ranked by (arrival, flow,
// sequence), Lindley service, ECN at dequeue, the PFC events' publication -- and the epoch's list
// of ports widened to a warp.
#pragma once

#include "max_plus_scan.cuh"
#include "simulation_kernel.cuh"

namespace mega::epoch {

// ---------------------------------------------------------------------------
// ECN at a fabric switch's egress (`settle_mark`): above Kmax it marks, at or under Kmin
// never, and between the two the frame's keyed coin draws it.

__device__ __forceinline__ int64_t band_draw(int64_t packet, int64_t link) {
  unsigned long long word =
      (unsigned long long)packet * 0x9E3779B97F4A7C15ull + (unsigned long long)link;
  word = (word ^ (word >> 30)) * 0xBF58476D1CE4E5B9ull;
  word = (word ^ (word >> 27)) * 0x94D049BB133111EBull;
  word ^= word >> 31;
  return (int64_t)(word >> 32);
}

// `packet` and `link` are the workload's own ids, so the coin is the one it draws alone.
__device__ __forceinline__ bool settle_mark(const Workload& sc, int64_t depth, int64_t packet,
                                            int64_t link) {
  const int64_t kmin = sc.ecn_kmin_bytes;
  const int64_t kmax = sc.ecn_kmax_bytes;
  bool marked = depth > kmax;
  if (!marked && depth > kmin) {
    const int64_t threshold = (((depth - kmin) << 32) / (kmax - kmin)) * sc.ecn_pmax_ppm / 1000000;
    marked = band_draw(2 * packet, link) < threshold;
  }
  return marked;
}

constexpr int64_t chunk_claimed = -2;
constexpr int64_t chunk_exhausted = -3;
constexpr int64_t chunk_wait_tries = 1 << 20;
// The chunk an entry names, claimed by the first warp to reach it and taken from the node's pool;
// a later warp waits for that write, never a lane of its own warp.
__device__ int64_t pfc_chunk(int64_t link_id, const Link& link, int64_t* entry) {
  int64_t chunk = ld_relaxed(entry);
  if (chunk == chunk_unset) {
    unsigned long long* word = reinterpret_cast<unsigned long long*>(entry);
    const unsigned long long unset = static_cast<unsigned long long>(chunk_unset);
    const unsigned long long claimed = static_cast<unsigned long long>(chunk_claimed);
    if (atomicCAS(word, unset, claimed) == unset) {
      chunk = add_read(state.pfc_pools + link.event_pool, 1);
      if (chunk >= link.event_pool_chunks) {
        chunk = chunk_exhausted;
      }
      st_relaxed(entry, chunk);
      return chunk;
    }
    chunk = ld_relaxed(entry);
  }
  for (int64_t tries = 0; chunk == chunk_unset || chunk == chunk_claimed; ++tries) {
    if (tries == chunk_wait_tries) {
      fail(id_workload(link_id), Failure::pfc_chunk_unwritten, link_id);
      return chunk_exhausted;
    }
    __nanosleep(64);
    chunk = ld_relaxed(entry);
  }
  return chunk;
}

__device__ void pfc_publish(int64_t link_id, int64_t offset, int64_t release,
                            const Packet& packet, int64_t bytes) {
  const Link& link = sim_image.links[link_id];
  if (!link.pfc_metered) {
    return;
  }
  const int64_t at = add_read(&state.pfc_books[link_id].event_count, 1);
  PfcEvent* event = nullptr;
  if (at < link.event_capacity) {
    event = state.pfc_events + link.event_first + at;
  } else {
    const int64_t beyond = at - link.event_capacity;
    const int64_t chunk_at = beyond / pfc_chunk_events;
    int64_t* entry = chunk_at < link.event_pool_chunks
                         ? state.pfc_chunks + link.event_chunk_first + chunk_at
                         : nullptr;
    // The lanes of this warp in one chunk elect one to claim it, and share what it took.
    const unsigned active = __activemask();
    const unsigned same = __match_any_sync(active, reinterpret_cast<unsigned long long>(entry));
    const int leader = __ffs(same) - 1;
    int64_t chunk = chunk_exhausted;
    if (entry != nullptr && (threadIdx.x & 31) == leader) {
      chunk = pfc_chunk(link_id, link, entry);
    }
    chunk = __shfl_sync(same, static_cast<long long>(chunk), leader);
    if (chunk >= 0) {
      event = state.pfc_events + link.event_pool_first + chunk * pfc_chunk_events + beyond % pfc_chunk_events;
    }
  }
  if (event == nullptr) {
    fail(id_workload(link_id), Failure::pfc_events_full, link_id);
    return;
  }
  __stcg(reinterpret_cast<long long*>(&event->order), (offset << 1) | release);
  __stcg(reinterpret_cast<long long*>(&event->key),
         (static_cast<long long>(packet.flow) << 32) | static_cast<uint32_t>(packet.sequence));
  __stcg(reinterpret_cast<long long*>(&event->bytes), bytes);
}

// An inbox row comes from another block, so it is read at L2.
__device__ __forceinline__ InboxRow load_inbox(const InboxRow* row) {
  InboxRow copy;
  copy.packet = load_packet(reinterpret_cast<const int64_t*>(&row->packet));
  copy.ingress = __ldcg(reinterpret_cast<const long long*>(&row->ingress));
  copy.next_link = __ldcg(reinterpret_cast<const long long*>(&row->next_link));
  return copy;
}

// A switch port's row `q`: the chunk its ring of `slots` chunk ids at `queue_first` names, and the
// row within it.
__device__ __forceinline__ QueueRow* queue_at(int64_t queue_first, int64_t slots, int64_t q) {
  const int64_t chunk = state.queue_chunks[queue_first + remainder_u32(q / queue_chunk_rows, slots)];
  return queue_row(state.queue_rows, chunk * queue_chunk_rows + q % queue_chunk_rows);
}

__device__ __forceinline__ QueueRow* port_row(const Link& link, int64_t q) {
  return queue_at(link.queue_first, 64 * link.pool_words, q);
}

// The first row of the chunk a port's row `q` is in.
__device__ __forceinline__ int64_t chunk_base(int64_t queue_first, int64_t slots, int64_t q) {
  return state.queue_chunks[queue_first + remainder_u32(q / queue_chunk_rows, slots)] * queue_chunk_rows;
}

// A port's rows read through the chunk last looked up, so the table is read once a chunk.
struct ChunkCache {
  int64_t index = -1;
  int64_t base = 0;
};

__device__ __forceinline__ QueueRow* cached_row(const Link& link, ChunkCache& cache, int64_t q) {
  const int64_t index = q / queue_chunk_rows;
  if (index != cache.index) {
    cache.index = index;
    cache.base = chunk_base(link.queue_first, 64 * link.pool_words, q);
  }
  return queue_row(state.queue_rows, cache.base + q % queue_chunk_rows);
}

// Row `q` at or past a port's tail, through the tail chunk's first row where it is in that chunk.
__device__ __forceinline__ QueueRow* tail_row(int64_t queue_first, int64_t slots, int64_t tail,
                                              int64_t tail_base, int64_t q) {
  if (q / queue_chunk_rows == tail / queue_chunk_rows) {
    return queue_row(state.queue_rows, tail_base + q % queue_chunk_rows);
  }
  return queue_at(queue_first, slots, q);
}

// The first row of a port's tail chunk once `queue_grow` has claimed it: the row's, unless the
// tail starts a chunk.
__device__ __forceinline__ int64_t tail_chunk_base(const Link& link, const PortState* port, int64_t tail) {
  if (tail % queue_chunk_rows != 0) {
    return port->tail_base;
  }
  return chunk_base(link.queue_first, 64 * link.pool_words, tail);
}

// A port's tail moved by `rows` rows from `tail`, whose chunk starts at `tail_base`: the head's
// base where the queue was empty, and the tail's where it lands inside a new chunk.
__device__ __forceinline__ void tail_settle(const Link& link, PortState* port, int64_t tail, int64_t tail_base,
                                            int64_t rows) {
  const int64_t moved = tail + rows;
  port->queue_tail = moved;
  if (rows == 0) {
    return;
  }
  if (port->queue_head == tail) {
    port->head_base = tail_base;
  }
  if (moved % queue_chunk_rows == 0) {
    return;
  }
  const bool same = moved / queue_chunk_rows == tail / queue_chunk_rows;
  port->tail_base = same ? tail_base : chunk_base(link.queue_first, 64 * link.pool_words, moved);
}

// A frame leaving `link` at `start_abs`: ECN at a fabric switch's egress reads the bytes queued
// behind it that arrived before its dequeue (`SwitchNotifyDequeue`). The row keeps the frame as
// it leaves and its departure over its arrival, for push.
__device__ void leave_port(int64_t link_id, const Link& link, QueueRow* row,
                           uint32_t through_bytes, int64_t start_abs,
                           int64_t departure_abs) {
  const FlowLine& line = flow_line(row->packet.flow);
  if (link.marks_ecn) {
    const int64_t depth =
        static_cast<uint32_t>(through_bytes - row->through_bytes);
    const int64_t workload = id_workload(link_id);
    if (settle_mark(sim_image.workloads[workload], depth, line.first_packet + row->packet.sequence,
                    own_id(link_id))) {
      row->packet.kind_flags |= flag_ce;
      add(&result.run[workload].ce_marked, 1);
    }
  }
  row->instant_ns = departure_abs;
}

constexpr int32_t pause_row = -1;
constexpr int32_t resume_row = -2;
// The fewest rows a staged port ranks by merging its runs; under it, counting costs less.
constexpr int64_t merge_rows = 16;
// The bits of `order` that hold (arrival << 32 | flow).
constexpr unsigned long long order_bits = (1ull << 48) - 1;
constexpr int run_first_shift = 48;
// Equal rows break their tie by row index, so no two take one slot.
__device__ __forceinline__ bool staged_before(const StagedRow& a, int64_t a_row, const StagedRow& b,
                                              int64_t b_row) {
  const unsigned long long a_order = a.order & order_bits;
  const unsigned long long b_order = b.order & order_bits;
  if (a_order != b_order) {
    return a_order < b_order;
  }
  if (a.sequence != b.sequence) {
    return a.sequence < b.sequence;
  }
  return a_row < b_row;
}

// An inbox row as the warp ranks it.
__device__ __forceinline__ StagedRow staged_row(int64_t at) {
  const Packet packet = load_packet(reinterpret_cast<const int64_t*>(&inbox_row(at)->packet));
  StagedRow row;
  row.order = (static_cast<unsigned long long>(static_cast<uint16_t>(packet.arrival_ns)) << 32) |
              static_cast<uint32_t>(packet.flow);
  row.sequence = packet.sequence;
  if (is_pause(packet)) {
    row.bytes = (packet.kind_flags & flag_resume) ? resume_row : pause_row;
  } else {
    row.bytes = static_cast<int32_t>(wire_bytes(packet, flow_line(packet.flow)));
  }
  return row;
}

// The staged row `at`'s run's first row.
__device__ __forceinline__ int64_t run_first(const StagedRow* staged, int64_t at) {
  return static_cast<int64_t>(staged[at].order >> run_first_shift);
}

// Staged row `at`'s own bytes; a merging port's (`merged`) holds its run's bytes through it.
__device__ __forceinline__ int32_t own_bytes(const StagedRow* staged, int64_t at, bool merged) {
  const int32_t bytes = staged[at].bytes;
  if (!merged || bytes < 0 || run_first(staged, at) == at) {
    return bytes;
  }
  return bytes - staged[at - 1].bytes;
}

// The last staged row of the warp's previous 32, for the next 32's first lane.
struct RunCarry {
  StagedRow row;
  int64_t ingress;
  int32_t through_bytes;
  int32_t first;
};

// Staged row `at` (`valid`, from `ingress`) into its run (demux puts each ingress's rows of a
// port together, so a data row continues the run of the data row before it when both came in on
// one ingress); `opens` when it is its port's first. Returns whether it is ordered before the row
// its run holds before it, and `run`, the row as a merging port stages it. Every lane calls it.
__device__ __forceinline__ bool stage_run(int64_t at, bool valid, bool opens, const StagedRow& mine,
                                          int64_t ingress, RunCarry& carry, StagedRow* run) {
  const int lane = threadIdx.x & 31;
  StagedRow last;
  last.order = __shfl_up_sync(0xffffffffu, mine.order, 1);
  last.sequence = __shfl_up_sync(0xffffffffu, mine.sequence, 1);
  last.bytes = __shfl_up_sync(0xffffffffu, mine.bytes, 1);
  int64_t last_ingress = __shfl_up_sync(0xffffffffu, static_cast<long long>(ingress), 1);
  if (lane == 0) {
    last = carry.row;
    last_ingress = carry.ingress;
  }
  const bool head = !valid || opens || mine.bytes < 0 || last.bytes < 0 || last_ingress != ingress;
  const bool unordered = !head && !staged_before(last, at - 1, mine, at);
  int32_t through_bytes = valid && mine.bytes >= 0 ? mine.bytes : 0;
  int32_t first = head ? static_cast<int32_t>(at) : -1;
  int closed = head ? 1 : 0;
  for (int distance = 1; distance < 32; distance <<= 1) {
    const int32_t through_below =
        __shfl_up_sync(0xffffffffu, through_bytes, distance);
    const int closed_below = __shfl_up_sync(0xffffffffu, closed, distance);
    const int32_t first_below = __shfl_up_sync(0xffffffffu, first, distance);
    if (lane >= distance) {
      through_bytes += closed ? 0 : through_below;
      closed |= closed_below;
      first = max(first, first_below);
    }
  }
  if (!closed) {
    through_bytes += carry.through_bytes;
    first = carry.first;
  }
  *run = mine;
  run->order |= static_cast<unsigned long long>(first) << run_first_shift;
  if (mine.bytes >= 0) {
    run->bytes = through_bytes;
  }
  carry.row.order = __shfl_sync(0xffffffffu, mine.order, 31);
  carry.row.sequence = __shfl_sync(0xffffffffu, mine.sequence, 31);
  carry.row.bytes = __shfl_sync(0xffffffffu, mine.bytes, 31);
  carry.ingress = __shfl_sync(0xffffffffu, static_cast<long long>(ingress), 31);
  carry.through_bytes = __shfl_sync(0xffffffffu, through_bytes, 31);
  carry.first = __shfl_sync(0xffffffffu, first, 31);
  return unordered;
}

// The data rows among a merging port's staged rows [first, end), every run in order, ordered
// before `mine`, row `at`, and their bytes: a binary search in each run, its own run's at its
// place. Staged row k is row `base` + k.
__device__ __forceinline__ void merged_rank(const StagedRow* staged, int64_t first, int64_t end,
                                            int64_t base, const StagedRow& mine, int64_t at,
                                            int64_t* rank, int64_t* before) {
  const int64_t own = at - base;
  int64_t run_end = end;
  while (run_end > first) {
    const int64_t run_start = run_first(staged, run_end - 1);
    if (staged[run_start].bytes >= 0) {
      int64_t low = run_start;
      int64_t high = run_end;
      if (own >= run_start && own < run_end) {
        low = own;
      } else {
        while (low < high) {
          const int64_t middle = (low + high) / 2;
          if (staged_before(staged[middle], base + middle, mine, at)) {
            low = middle + 1;
          } else {
            high = middle;
          }
        }
      }
      *rank += low - run_start;
      *before += low > run_start ? staged[low - 1].bytes : 0;
    }
    run_end = run_start;
  }
}

// A port whose inbox is past what a warp stages, the lane `owner`'s, enqueued by the whole warp
// exactly as it enqueues a staged one: its rows in groups of 32, a row a lane, each ranked among
// the port's data and ACK rows over its inbox staged `warp_rows` at a time and written at the
// port's tail plus its rank. The owner then takes the port's pauses in inbox order, its tail and
// its bytes. Every lane of the warp calls it.
__device__ void port_enqueue_wide(int64_t link_id, int64_t inbox_rows, int64_t inbox_at, int owner, int64_t begin,
                                  Holds& holds, StagedRow* staged) {
  const int lane = threadIdx.x & 31;
  // The owner's epoch start: in a batch each lane's port is its own workload's.
  const int64_t epoch_start = __shfl_sync(0xffffffffu, static_cast<long long>(begin * kernel_spec::quantum_ns), owner);
  int64_t inbox_first = 0, queue_first = 0, slots = 1, room = 0, tail = 0,
          tail_base = 0, through_bytes = 0;
  if (lane == owner) {
    const Link& link = sim_image.links[link_id];
    PortState* port = state.ports + link_id;
    inbox_first = inbox_at;
    queue_first = link.queue_first;
    slots = 64 * link.pool_words;
    tail = port->queue_tail;
    through_bytes = port->enqueued_bytes;
    room = queue_grow(link, port, tail + inbox_rows) - tail;
    tail_base = tail_chunk_base(link, port, tail);
  }
  const int64_t port_link = __shfl_sync(0xffffffffu, static_cast<long long>(link_id), owner);
  const int64_t rows = __shfl_sync(0xffffffffu, static_cast<long long>(inbox_rows), owner);
  const int64_t port_inbox = __shfl_sync(0xffffffffu, static_cast<long long>(inbox_first), owner);
  const int64_t port_queue = __shfl_sync(0xffffffffu, static_cast<long long>(queue_first), owner);
  const int64_t port_slots = __shfl_sync(0xffffffffu, static_cast<long long>(slots), owner);
  const int64_t port_room = __shfl_sync(0xffffffffu, static_cast<long long>(room), owner);
  const int64_t port_tail = __shfl_sync(0xffffffffu, static_cast<long long>(tail), owner);
  const int64_t port_tail_base = __shfl_sync(0xffffffffu, static_cast<long long>(tail_base), owner);
  const int64_t port_through_bytes =
      __shfl_sync(0xffffffffu, static_cast<long long>(through_bytes), owner);
  int64_t taken = 0;
  for (int64_t group = 0; group < rows; group += 32) {
    const int64_t j = group + lane;
    StagedRow mine = {0, 0, pause_row};
    if (j < rows) {
      mine = staged_row(port_inbox + j);
    }
    int64_t rank = 0;
    int64_t before = 0;
    for (int64_t chunk = 0; chunk < rows; chunk += warp_rows) {
      const int64_t chunk_rows = min(warp_rows, rows - chunk);
      RunCarry carry = {};
      bool unordered = false;
      for (int64_t k0 = 0; k0 < chunk_rows; k0 += 32) {
        const int64_t k = k0 + lane;
        StagedRow row = {0, 0, pause_row};
        int64_t ingress = -1;
        if (k < chunk_rows) {
          const InboxRow* at = inbox_row(port_inbox + chunk + k);
          row = staged_row(port_inbox + chunk + k);
          ingress = __ldcg(reinterpret_cast<const long long*>(&at->ingress));
        }
        StagedRow run;
        const bool late = stage_run(k, k < chunk_rows, k == 0, row, ingress, carry, &run);
        if (k < chunk_rows) {
          staged[k] = run;
        }
        unordered = __any_sync(0xffffffffu, late) || unordered;
      }
      __syncwarp();
      if (mine.bytes >= 0 && !unordered) {
        merged_rank(staged, 0, chunk_rows, chunk, mine, j, &rank, &before);
      } else if (mine.bytes >= 0) {
        for (int64_t k = 0; k < chunk_rows; ++k) {
          const StagedRow other = staged[k];
          if (other.bytes >= 0 && staged_before(other, chunk + k, mine, j)) {
            rank += 1;
            before += own_bytes(staged, k, true);
          }
        }
      }
      __syncwarp();
    }
    if (mine.bytes < 0) {
      continue;
    }
    // A full queue takes only the rows ranked under its room.
    if (rank >= port_room) {
      fail(id_workload(port_link), Failure::queue_full, port_link);
      continue;
    }
    taken += mine.bytes;
    const InboxRow arrival = load_inbox(inbox_row(port_inbox + j));
    Packet packet = arrival.packet;
    packet.hop += 1;
    QueueRow* row = tail_row(port_queue, port_slots, port_tail, port_tail_base, port_tail + rank);
    row->packet = packet;
    row->instant_ns = epoch_start + arrival.packet.arrival_ns;
    row->ingress = static_cast<int32_t>(arrival.ingress);
    row->through_bytes = static_cast<uint32_t>(port_through_bytes + before + mine.bytes);
    pfc_publish(arrival.ingress, arrival.packet.arrival_ns, 0, packet, mine.bytes);
  }
  for (int distance = 16; distance > 0; distance >>= 1) {
    taken += __shfl_xor_sync(0xffffffffu, static_cast<long long>(taken), distance);
  }
  if (lane == owner) {
    int64_t records = 0;
    for (int64_t j = 0; j < rows; ++j) {
      const StagedRow row = staged_row(inbox_first + j);
      if (row.bytes < 0) {
        hold_arrive(holds, epoch_start + static_cast<int64_t>(row.order >> 32), row.bytes == resume_row,
                  link_id);
      } else {
        records += 1;
      }
    }
    PortState* port = state.ports + link_id;
    tail_settle(sim_image.links[link_id], port, tail, tail_base, min(records, room));
    port->enqueued_bytes = through_bytes + taken;
  }
}

// The enqueue of a warp's ports, a lane a port with `arrived` rows in its inbox. The warp stages
// the rows of as many consecutive lanes' inboxes as `warp_rows` holds in shared memory, ranks
// every data or ACK row among its own port's by counting the rows before it in (arrival, flow,
// sequence), and writes it at its port's tail plus its rank with the bytes queued through it.
// Each lane then takes its own pauses in inbox order, its tail and its bytes.
__device__ void port_enqueue(int64_t link_id, int64_t inbox_rows, int64_t inbox_at, int64_t begin, Holds& holds,
                             StagedRow* staged) {
  const int lane = threadIdx.x & 31;
  // A port past what the warp stages takes no part in its rounds and is enqueued after them.
  const int64_t arrived = inbox_rows > warp_rows ? 0 : inbox_rows;
  const int64_t epoch_start = begin * kernel_spec::quantum_ns;
  int64_t inbox_first = 0, queue_first = 0, slots = 1, room = 0, tail = 0,
          tail_base = 0, through_bytes = 0;
  if (arrived > 0) {
    const Link& link = sim_image.links[link_id];
    PortState* port = state.ports + link_id;
    inbox_first = inbox_at;
    queue_first = link.queue_first;
    slots = 64 * link.pool_words;
    tail = port->queue_tail;
    through_bytes = port->enqueued_bytes;
    room = queue_grow(link, port, tail + arrived) - tail;
    tail_base = tail_chunk_base(link, port, tail);
  }
  int64_t offset = arrived;
  for (int distance = 1; distance < 32; distance <<= 1) {
    const int64_t below = __shfl_up_sync(0xffffffffu, static_cast<long long>(offset), distance);
    if (lane >= distance) {
      offset += below;
    }
  }
  offset -= arrived;
  int first = 0;
  while (true) {
    const unsigned pending = __ballot_sync(0xffffffffu, lane >= first && arrived > 0);
    if (pending == 0) {
      break;
    }
    first = __ffs(pending) - 1;
    const int64_t origin = __shfl_sync(0xffffffffu, static_cast<long long>(offset), first);
    const unsigned beyond =
        __ballot_sync(0xffffffffu, lane >= first && offset + arrived - origin > warp_rows);
    const int end = beyond == 0 ? 32 : __ffs(beyond) - 1;
    const int64_t rows =
        __shfl_sync(0xffffffffu, static_cast<long long>(offset + arrived), end - 1) - origin;
    const int64_t relative = offset - origin;

    // The lanes whose port has `merge_rows` rows and its runs in order rank it by merging.
    const unsigned merging =
        __ballot_sync(0xffffffffu, lane >= first && lane < end && arrived >= merge_rows);
    unsigned unordered = 0;
    RunCarry carry = {};
    for (int64_t g0 = 0; g0 < rows; g0 += 32) {
      const int64_t g = g0 + lane;
      const int owner = row_owner(relative, g, first, end);
      const int64_t owner_first = __shfl_sync(0xffffffffu, static_cast<long long>(relative), owner);
      const int64_t owner_inbox = __shfl_sync(0xffffffffu, static_cast<long long>(inbox_first), owner);
      if (merging == 0) {
        if (g < rows) {
          staged[g] = staged_row(owner_inbox + g - owner_first);
        }
        continue;
      }
      StagedRow row = {0, 0, pause_row};
      int64_t ingress = -1;
      if (g < rows) {
        const InboxRow* at = inbox_row(owner_inbox + g - owner_first);
        row = staged_row(owner_inbox + g - owner_first);
        ingress = __ldcg(reinterpret_cast<const long long*>(&at->ingress));
      }
      StagedRow run;
      const bool late = stage_run(g, g < rows, g == owner_first, row, ingress, carry, &run);
      if (g < rows) {
        staged[g] = (merging >> owner & 1u) != 0 ? run : row;
      }
      unordered |= __reduce_or_sync(0xffffffffu, late ? 1u << owner : 0u);
    }
    __syncwarp();

    for (int64_t g0 = 0; g0 < rows; g0 += 32) {
      const int64_t g = g0 + lane;
      const int owner = row_owner(relative, g, first, end);
      const int64_t owner_link = __shfl_sync(0xffffffffu, static_cast<long long>(link_id), owner);
      const int64_t owner_first = __shfl_sync(0xffffffffu, static_cast<long long>(relative), owner);
      const int64_t owner_rows = __shfl_sync(0xffffffffu, static_cast<long long>(arrived), owner);
      const int64_t owner_inbox = __shfl_sync(0xffffffffu, static_cast<long long>(inbox_first), owner);
      const int64_t owner_queue = __shfl_sync(0xffffffffu, static_cast<long long>(queue_first), owner);
      const int64_t owner_slots = __shfl_sync(0xffffffffu, static_cast<long long>(slots), owner);
      const int64_t owner_room = __shfl_sync(0xffffffffu, static_cast<long long>(room), owner);
      const int64_t owner_tail = __shfl_sync(0xffffffffu, static_cast<long long>(tail), owner);
      const int64_t owner_tail_base = __shfl_sync(0xffffffffu, static_cast<long long>(tail_base), owner);
      const int64_t owner_through_bytes = __shfl_sync(
          0xffffffffu, static_cast<long long>(through_bytes), owner);
      const int64_t owner_start = __shfl_sync(0xffffffffu, static_cast<long long>(epoch_start), owner);
      if (g >= rows || staged[g].bytes < 0) {
        continue;
      }
      const StagedRow mine = staged[g];
      const bool merged = (merging >> owner & 1u) != 0;
      const int32_t mine_bytes = own_bytes(staged, g, merged);
      int64_t rank = 0;
      int64_t before = 0;
      if (((merging & ~unordered) >> owner & 1u) != 0) {
        merged_rank(staged, owner_first, owner_first + owner_rows, 0, mine, g, &rank, &before);
      } else {
        for (int64_t j = owner_first; j < owner_first + owner_rows; ++j) {
          const StagedRow other = staged[j];
          if (other.bytes >= 0 && staged_before(other, j, mine, g)) {
            rank += 1;
            before += own_bytes(staged, j, merged);
          }
        }
      }
      if (rank >= owner_room) {
        fail(id_workload(owner_link), Failure::queue_full, owner_link);
        continue;
      }
      const InboxRow arrival = load_inbox(inbox_row(owner_inbox + g - owner_first));
      Packet packet = arrival.packet;
      packet.hop += 1;
      QueueRow* row = tail_row(owner_queue, owner_slots, owner_tail, owner_tail_base, owner_tail + rank);
      row->packet = packet;
      row->instant_ns = owner_start + arrival.packet.arrival_ns;
      row->ingress = static_cast<int32_t>(arrival.ingress);
      row->through_bytes = static_cast<uint32_t>(owner_through_bytes + before + mine_bytes);
      pfc_publish(arrival.ingress, arrival.packet.arrival_ns, 0, packet, mine_bytes);
    }

    if (lane >= first && lane < end && arrived > 0) {
      PortState* port = state.ports + link_id;
      const bool merged = (merging >> lane & 1u) != 0;
      int64_t records = 0;
      int64_t bytes = 0;
      for (int64_t j = relative; j < relative + arrived; ++j) {
        const StagedRow row = staged[j];
        if (row.bytes < 0) {
          hold_arrive(holds, epoch_start + static_cast<int64_t>((row.order & order_bits) >> 32),
                    row.bytes == resume_row, link_id);
        } else {
          records += 1;
          bytes += own_bytes(staged, j, merged);
        }
      }
      // A full queue took only the rows ranked under its room.
      if (records > room) {
        bytes = 0;
        for (int64_t j = relative; j < relative + arrived; ++j) {
          int64_t rank = 0;
          for (int64_t k = relative; k < relative + arrived; ++k) {
            rank += staged[k].bytes >= 0 && staged_before(staged[k], k, staged[j], j) ? 1 : 0;
          }
          bytes += staged[j].bytes >= 0 && rank < room ? own_bytes(staged, j, merged) : 0;
        }
      }
      tail_settle(sim_image.links[link_id], port, tail, tail_base, min(records, room));
      port->enqueued_bytes = through_bytes + bytes;
    }
    __syncwarp();
    first = end;
  }
  unsigned oversized = __ballot_sync(0xffffffffu, inbox_rows > warp_rows);
  while (oversized != 0) {
    const int owner = __ffs(oversized) - 1;
    oversized &= oversized - 1;
    port_enqueue_wide(link_id, inbox_rows, inbox_at, owner, begin, holds, staged);
  }
}

// The last row from `behind` on that arrived before `start`, `behind` itself never tested: gallop,
// then bisect inside the last step, so a deep queue pays log of the distance moved.
__device__ __forceinline__ int64_t row_behind(const Link& link, ChunkCache& cache, int64_t behind,
                                              int64_t tail, int64_t start) {
  int64_t step = 1;
  while (behind + step < tail && cached_row(link, cache, behind + step)->instant_ns < start) {
    behind += step;
    step *= 2;
  }
  int64_t high = min(behind + step, tail) - 1;
  while (behind < high) {
    const int64_t middle = (behind + high + 1) / 2;
    if (cached_row(link, cache, middle)->instant_ns < start) {
      behind = middle;
    } else {
      high = middle - 1;
    }
  }
  return behind;
}

// A switch port's epoch [begin, end) after its enqueue: Lindley from its carry over its queue, its
// pauses holding it, every frame that starts inside the epoch leaving.
__device__ void port_serve(int64_t link_id, int64_t begin, int64_t end, int64_t arrived, Holds& holds,
                           int64_t* least) {
  const int64_t quantum_ns = kernel_spec::quantum_ns;
  const int64_t epoch_start = begin * quantum_ns;
  const int64_t epoch_end = end * quantum_ns;
  const int64_t workload = id_workload(link_id);
  const Link& link = sim_image.links[link_id];
  PortState* port = state.ports + link_id;
  const int64_t tail = port->queue_tail;
  if (arrived == 0 && tail == port->queue_head) {
    return;
  }
  int64_t held = port->held;
  if (tail > port->queue_head) add(&result.run[workload].port_epochs, 1);

  // Lindley: a row starts at the latest of its arrival, the port's busy-until and the epoch's
  // start, and leaves a charge later, while it starts inside the epoch.
  int64_t cursor = port->queue_head;
  // The last row behind that arrived before the dequeue: the queue is in arrival order and a
  // serve's starts never fall, so it only moves forward.
  int64_t behind = cursor;
  int64_t busy = port->busy_until_ns;
  ChunkCache head_cache{cursor / queue_chunk_rows, port->head_base};
  ChunkCache behind_cache = head_cache;
  while (cursor < tail && busy < epoch_end) {
    QueueRow* row = cached_row(link, head_cache, cursor);
    const int64_t start = max(max(row->instant_ns, busy), epoch_start);
    if (start >= epoch_end) {
      break;
    }
    // A pause holds the port: the row restarts from its resume.
    const int64_t allowed = held_start(holds, held, start);
    if (allowed != start) {
      busy = min(allowed, epoch_end);
      continue;
    }
    const FlowLine& line = flow_line(row->packet.flow);
    const int64_t departure = start + frame_charge(link, row->packet, line);
    if (row->ingress >= 0) {
      pfc_publish(row->ingress, start - epoch_start, 1, row->packet, wire_bytes(row->packet, line));
    }
    uint32_t through_bytes = 0;
    if (link.marks_ecn) {
      behind = row_behind(link, behind_cache, max(behind, cursor), tail, start);
      through_bytes = cached_row(link, behind_cache, behind)->through_bytes;
    }
    leave_port(link_id, link, row, through_bytes, start, departure);
    busy = departure;
    ++cursor;
  }

  // Carry, the next quantum the port has work in, and the earliest its next frame can arrive.
  port->queue_head = cursor;
  port->busy_until_ns = busy;
  hold_settle(holds, held);
  port->held = held;
  // A held port wakes on the resume's arrival, which its delay line publishes.
  if (!held && cursor < tail) {
    const QueueRow* row = cached_row(link, head_cache, cursor);
    const int64_t start = max(busy, row->instant_ns);
    *least = min(*least, max(start / quantum_ns, end));
    least[1] = min(least[1], max(start, epoch_end) + link.latency_ns);
  }
}

// Whether a switch port is served by its whole warp this epoch: its servable rows -- arrived and
// queued, but no more than its link can start in an epoch -- past 128. A held port never is.
__device__ __forceinline__ bool port_widened(int64_t link_id, int64_t arrived, int64_t epoch_ns) {
  const PortState* port = state.ports + link_id;
  const int64_t rows = arrived + port->queue_tail - port->queue_head;
  if (rows <= 128 || port->held) {
    return false;
  }
  const int64_t startable = quotient_u32(epoch_ns, sim_image.links[link_id].charge_least_ns) + 1;
  return startable > 128;
}

// A listed port, served by a group of `width` lanes of its warp (`mask`) once enqueued: a row's
// Lindley step is one max-plus step, so the scan of the group's rows from the carry gives `width`
// rows' starts at once (`max_plus_start`). Starts never fall, so the rows starting inside the
// epoch are a prefix; each leaves on its own lane as the serial loop leaves it.
// No lane writes what another lane of the group reads, so the group needs no sync of its own.
__device__ void port_serve_group(int64_t link_id, int64_t begin, int64_t end, int width, unsigned mask,
                                 int64_t* least) {
  const int lane = (threadIdx.x & 31) & (width - 1);
  const int64_t quantum_ns = kernel_spec::quantum_ns;
  const int64_t epoch_start = begin * quantum_ns;
  const int64_t epoch_end = end * quantum_ns;
  const Link& link = sim_image.links[link_id];
  PortState* port = state.ports + link_id;
  const int64_t tail = port->queue_tail;
  int64_t head = port->queue_head;
  int64_t busy = port->busy_until_ns;
  if (lane == 0 && tail > head) {
    add(&result.run[id_workload(link_id)].port_epochs, 1);
  }
  while (head < tail) {
    const int64_t q = head + lane;
    const bool queued = q < tail;
    QueueRow* row = port_row(link, q);
    int64_t charge = 0;
    int64_t release = -never;
    if (queued) {
      charge = frame_charge(link, row->packet, flow_line(row->packet.flow));
      release = max(row->instant_ns, epoch_start);
    }
    const int64_t start = max_plus_start(busy, release, charge, width, mask);
    const int64_t departure = start + charge;
    const bool served = queued && start < epoch_end;
    const int count = __popc(__ballot_sync(mask, served) & mask);
    uint32_t through_bytes = 0;
    if (served) {
      const FlowLine& line = flow_line(row->packet.flow);
      if (row->ingress >= 0) {
        pfc_publish(row->ingress, start - epoch_start, 1, row->packet, wire_bytes(row->packet, line));
      }
      if (link.marks_ecn) {
        ChunkCache cache;
        through_bytes =
            cached_row(link, cache, row_behind(link, cache, q, tail, start))
                ->through_bytes;
      }
    }
    // A departure overwrites its row's arrival, which another lane's `row_behind` may still read.
    __syncwarp(mask);
    if (served) {
      leave_port(link_id, link, row, through_bytes, start, departure);
    }
    if (count == 0) {
      break;
    }
    busy = __shfl_sync(mask, static_cast<long long>(departure), count - 1, width);
    head += count;
    if (count < width) {
      break;
    }
  }
  if (lane != 0) {
    return;
  }
  port->queue_head = head;
  port->busy_until_ns = busy;
  if (head < tail) {
    const QueueRow* row = port_row(link, head);
    const int64_t start = max(busy, row->instant_ns);
    *least = min(*least, max(start / quantum_ns, end));
    least[1] = min(least[1], max(start, epoch_end) + link.latency_ns);
  }
}

// Push: the frames that left the port this epoch onto its wire, in the order they left.
__device__ void push_serve(int64_t link_id, int64_t end, int64_t* least) {
  const Link& link = sim_image.links[link_id];
  PortState* port = state.ports + link_id;
  // A serve starts where the last push ended, so the pushed rows start in the head's chunk.
  ChunkCache cache{port->pushed / queue_chunk_rows, port->head_base};
  for (int64_t q = port->pushed; q < port->queue_head; ++q) {
    const QueueRow* row = cached_row(link, cache, q);
    push_frame(row->packet, link_id, row->instant_ns, row->packet.hop, end, least);
  }
  // The chunks every row of which is on the wire go back to the node's pool, read first; the
  // pinned chunk in slot 0 stays.
  const int64_t slots = 64 * link.pool_words;
  const int64_t done = port->queue_head / queue_chunk_rows;
  int64_t chunk_at = port->pushed / queue_chunk_rows;
  if (chunk_at < done) {
    __threadfence();
  }
  for (; chunk_at < done; ++chunk_at) {
    const int64_t slot = remainder_u32(chunk_at, slots);
    if (slot == 0) {
      continue;
    }
    const int64_t chunk = state.queue_chunks[link.queue_first + slot];
    atomicOr(reinterpret_cast<unsigned long long*>(state.queue_pool) + chunk / 64, 1ull << (chunk % 64));
  }
  if (port->pushed < port->queue_head && port->queue_head < port->queue_tail) {
    cached_row(link, cache, port->queue_head);
    port->head_base = cache.base;
  }
  port->pushed = port->queue_head;
}

}  // namespace mega::epoch

namespace mega::phases {

// The port phase: a lane a stepping workload's port, assigned as `run_phase` assigns, its warp ranking
// every inbox together, so every lane of the warp runs each pass and a lane past the last stages
// nothing. A port listed as widened this epoch takes no part in the batches: after them a warp
// enqueues it on lane 0 and serves it with all 32 lanes, or lane 0 alone where a pause or resume
// arrived.
__device__ void port_phase(const Round& round, StagedRow* staged) {
  const int lane = threadIdx.x & 31;
  const int64_t warp = warp_rank();
  const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
  const int64_t count = assigned_count(round, sim_image.port_links_count);
  for (int64_t base = warp * 32; base < count; base += warps * 32) {
    const int64_t at = base + lane;
    const bool stepping = at < count;
    const int64_t link_id = stepping ? sim_image.port_links[assigned_index(round, at)] : -1;
    const int64_t workload = stepping ? id_workload(link_id) : 0;
    const int64_t begin = round.start[workload];
    const int64_t end = round.end[workload];
    const bool batched = stepping && ld_relaxed(state.wide_quanta + link_id) != begin + 1;
    int64_t inbox_at = 0;
    const int64_t arrived = batched ? take_inbox(link_id, &inbox_at) : 0;
    Holds holds = link_holds(link_id);
    port_enqueue(link_id, arrived, inbox_at, begin, holds, staged);
    if (batched) {
      int64_t least[2] = {never, never};
      port_serve(link_id, begin, end, arrived, holds, least);
      push_serve(link_id, end, least);
      publish(round, workload, least);
    }
  }
  const int64_t ports = ld_relaxed(state.wide_counts);
  for (int64_t at = warp; at < ports; at += warps) {
    const int64_t link_id = ld_relaxed(state.wide_ports + at);
    const int64_t workload = id_workload(link_id);
    const int64_t begin = round.start[workload];
    const int64_t end = round.end[workload];
    int64_t inbox_at = 0;
    const int64_t arrived = lane == 0 ? take_inbox(link_id, &inbox_at) : 0;
    Holds holds = link_holds(link_id);
    // Staged and ranked as a batch's, the port on lane 0 and no rows on the other lanes; an
    // inbox past `warp_rows` goes alone as a batch's does.
    port_enqueue(link_id, arrived, inbox_at, begin, holds, staged);
    // Lane 0's tail and bytes, and every lane's rows, before the warp reads them.
    __syncwarp();
    int64_t least[2] = {never, never};
    if (__shfl_sync(0xffffffffu, holds.count, 0) == 0) {
      port_serve_group(link_id, begin, end, 32, 0xffffffffu, least);
    } else if (lane == 0) {
      port_serve(link_id, begin, end, arrived, holds, least);
    }
    // Every lane's departures and lane 0's head before lane 0 pushes them.
    __syncwarp();
    if (lane == 0) {
      push_serve(link_id, end, least);
    }
    publish(round, workload, least);
  }
}

// The stepping switch ports widened this epoch, stamped with its first quantum and listed, assigned as the port
// phase assigns them; demux has counted, so a port's arrivals are known. The list's order is the
// order its warps reach it, which no result reads: each port is served by its own warp. A port
// not widened writes nothing. It also places every port's rows of the epoch in its node's pool before
// the put reads them; warps are taken from the grid's last, so on most cells they carry no put.
__device__ void list_ports(const Round& round) {
  const int lane = threadIdx.x & 31;
  const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
  const int64_t warp = warps - 1 - warp_rank();
  const int64_t count = assigned_count(round, sim_image.port_links_count);
  for (int64_t base = warp * 32; base < count; base += warps * 32) {
    const int64_t at = base + lane;
    int64_t link_id = -1;
    bool widened = false;
    int64_t begin = 0;
    int64_t node = -1;
    int64_t arrived = 0;
    if (at < count) {
      link_id = sim_image.port_links[assigned_index(round, at)];
      const int64_t workload = id_workload(link_id);
      begin = round.start[workload];
      const Link& link = sim_image.links[link_id];
      const int64_t* counts = state.demux_counts + link.count_first;
      for (int64_t r = 0; r < link.count_runs; ++r) {
        arrived += ld_relaxed(counts + r);
      }
      widened = port_widened(link_id, min(arrived, link.inbox_capacity),
                             (round.end[workload] - begin) * kernel_spec::quantum_ns);
      node = link.source_node * kernel_spec::num_workloads + workload;
    }
    place_inbox(link_id, node, arrived);
    const unsigned listed = __ballot_sync(0xffffffffu, widened);
    if (listed == 0) {
      continue;
    }
    const int leader = __ffs(listed) - 1;
    long long first = 0;
    if (lane == leader) {
      first = static_cast<long long>(
          atomicAdd(reinterpret_cast<unsigned long long*>(state.wide_counts),
                    static_cast<unsigned long long>(__popc(listed))));
    }
    first = __shfl_sync(0xffffffffu, first, leader);
    if (widened) {
      // Quantum + 1: the word starts at 0, which quantum 0 would read as widened.
      st_relaxed(state.wide_quanta + link_id, begin + 1);
      st_relaxed(state.wide_ports + first + __popc(listed & ((1u << lane) - 1u)), link_id);
    }
  }
}

}  // namespace mega::phases

namespace mega {

struct PfcEcnSwitch : NoHooks {
  static constexpr DeviceClass device_class = DeviceClass::switch_;
  // The port phase's staged rows, the PFC phase's own.
  struct SharedStorage {
    epoch::StagedRow staged[epoch::block_threads / 32][epoch::warp_rows];
  };
  static __device__ __forceinline__ void begin_epoch() { epoch::st_relaxed(state.wide_counts, 0); }
  static __device__ __forceinline__ void before_put(const Round& round) { phases::list_ports(round); }
  static __device__ __forceinline__ void serve(const Round& round, SharedStorage& shared) {
    phases::port_phase(round, shared.staged[threadIdx.x / 32]);
  }
};

}  // namespace mega
