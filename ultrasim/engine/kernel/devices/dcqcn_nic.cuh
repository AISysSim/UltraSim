// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// DcqcnNic: a host NIC port, one warp a port -- its arrivals, ACKs, DCQCN, the control queue and
// the ring among its flows -- and the epoch's list of NIC ports with work due.
#pragma once

#include "max_plus_scan.cuh"
#include "simulation_kernel.cuh"

namespace mega::epoch {

__device__ __forceinline__ void hold_add(Holds& holds, const Packet& packet, int64_t epoch_start,
                                         int64_t link_id) {
  hold_arrive(holds, epoch_start + packet.arrival_ns, (packet.kind_flags & flag_resume) != 0, link_id);
}

// ---------------------------------------------------------------------------
// DCQCN, today's laws as per-flow functions.

__device__ __forceinline__ double flow_alpha(const FlowState& flow) {
  return __longlong_as_double((long long)flow.alpha_bits);
}

// `IsWinBound`'s window in packets: the declared one scaled by the rate over the line rate and
// never under a byte.
__device__ __forceinline__ int64_t window_packets_at(const Workload& sc, int64_t rate_bps,
                                                   int64_t initial_rate_bps) {
  int64_t window = sc.window_bytes * rate_bps / initial_rate_bps;
  window = window > 0 ? window : 1;
  return (window + kernel_spec::payload_mtu_bytes - 1) / kernel_spec::payload_mtu_bytes;
}

// `UpdateAlphaMlx`, every `AlphaResumInterval`.
__device__ void update_alpha(const Workload& sc, FlowState& flow, int64_t fire_ns) {
  const double gain = __longlong_as_double((long long)sc.ewma_gain_bits);
  double alpha = __dmul_rn(__dsub_rn(1.0, gain), flow_alpha(flow));
  const int64_t arrived = flow.alpha_cnp_ns;
  if (arrived >= 0 && arrived <= fire_ns) {
    alpha = __dadd_rn(alpha, gain);
    flow.alpha_cnp_ns = -1;
  }
  flow.alpha_bits = __double_as_longlong(alpha);
  flow.alpha_next_ns = fire_ns + sc.alpha_resume_interval_ns;
}

// `CheckRateDecreaseMlx`: reschedule first, then cut and re-arm the increase where a CNP
// arrived since the last check.
__device__ void check_rate_decrease(const Workload& sc, FlowState& flow, int64_t fire_ns) {
  flow.decrease_next_ns = fire_ns + sc.rate_decrease_interval_ns;
  const int64_t arrived = flow.decrease_cnp_ns;
  if (arrived < 0 || arrived > fire_ns) {
    return;
  }
  if (sc.clamp_target_rate != 0 || flow.rp_stage != 0) {
    flow.target_rate_bps = flow.rate_bps;
  }
  const double factor = __dsub_rn(1.0, __ddiv_rn(flow_alpha(flow), 2.0));
  const int64_t cut = (int64_t)__dmul_rn((double)flow.rate_bps, factor);
  const int64_t floor_bps = sc.minimum_rate_bps;
  flow.rate_bps = cut > floor_bps ? cut : floor_bps;
  flow.rp_stage = 0;
  flow.decrease_cnp_ns = -1;
  flow.rp_next_ns = fire_ns + sc.rp_timer_ns;
}

// `RateIncEventTimerMlx`: reschedule, then fast recovery, additive or hyper increase by the
// stage, then age the stage. The ceiling is the flow's own line rate.
__device__ void rate_increase(const Workload& sc, FlowState& flow, int64_t line_rate,
                              int64_t fire_ns) {
  flow.rp_next_ns = fire_ns + sc.rp_timer_ns;
  const int64_t stage = flow.rp_stage;
  if (stage > sc.fast_recovery_times) {
    flow.target_rate_bps += sc.rate_hai_bps;
  } else if (stage == sc.fast_recovery_times) {
    flow.target_rate_bps += sc.rate_ai_bps;
  }
  if (flow.target_rate_bps > line_rate) {
    flow.target_rate_bps = line_rate;
  }
  flow.rate_bps = flow.rate_bps / 2 + flow.target_rate_bps / 2;
  flow.rp_stage = stage + 1;
}

// `cnp_received_mlx`: the carriers are armed on the first CNP alone, and that first one cuts
// nothing. The decrease's extra nanosecond keeps the decrease chain off the alpha chain's grid.
__device__ void cnp_received(int64_t workload, FlowState& flow, int64_t time_ns) {
  const Workload& sc = sim_image.workloads[workload];
  if (flow.alpha_cnp_ns < 0) {
    flow.alpha_cnp_ns = time_ns;
  }
  if (flow.decrease_cnp_ns < 0) {
    flow.decrease_cnp_ns = time_ns;
  }
  if (flow.first_cnp != 0) {
    return;
  }
  flow.first_cnp = 1;
  flow.alpha_bits = __double_as_longlong(1.0);
  flow.alpha_cnp_ns = -1;
  flow.alpha_next_ns = time_ns + sc.alpha_resume_interval_ns;
  flow.decrease_next_ns = time_ns + sc.rate_decrease_interval_ns + 1;
  flow.target_rate_bps = flow.rate_bps;
  add(&result.run[workload].congestion_timers_armed, 1);
}

// The three carriers fired in time order up to and including `bound`; at one instant the one
// armed earliest runs first, as `run_dcqcn` orders them (increase, decrease, alpha).
__device__ void fire_timers(int64_t workload, FlowState& flow, int64_t line_rate, int64_t bound) {
  const Workload& sc = sim_image.workloads[workload];
  int64_t decreases = 0;
  int64_t increases = 0;
  while (true) {
    int due = -1;
    int64_t fire_ns = 0;
    const int64_t armed[3] = {flow.rp_next_ns, flow.decrease_next_ns, flow.alpha_next_ns};
#pragma unroll
    for (int index = 0; index < 3; ++index) {
      const int64_t at_ns = armed[index];
      if (at_ns < 0 || at_ns > bound) {
        continue;
      }
      if (due < 0 || at_ns < fire_ns) {
        due = index;
        fire_ns = at_ns;
      }
    }
    if (due < 0) {
      break;
    }
    const int64_t before = flow.rate_bps;
    if (due == 2) {
      update_alpha(sc, flow, fire_ns);
    } else if (due == 1) {
      check_rate_decrease(sc, flow, fire_ns);
    } else {
      rate_increase(sc, flow, line_rate, fire_ns);
    }
    if (flow.rate_bps < before) {
      ++decreases;
    } else if (flow.rate_bps > before) {
      ++increases;
    }
    if (flow.rate_bps != before) {
      flow.window_packets = window_packets_at(sc, flow.rate_bps, line_rate);
    }
  }
  if (decreases > 0) {
    add(&result.run[workload].rate_decreases, decreases);
  }
  if (increases > 0) {
    add(&result.run[workload].rate_increases, increases);
  }
}

// ---------------------------------------------------------------------------
// A NIC's epoch: one warp a port. Every lane follows the serve of its arrivals and its wire in
// time order and lane 0 makes its writes. Each ring entry keeps its keys in `ring_entries` and a
// bit in `ring_words`, read again only where its flow changes or the clock reaches one of its
// instants, so the pick, the pass's plan and the wake read words, 32 entries a lane's load.

// A flow's open instant, read once an item: it moves only through the item's own `close_flow`
// or an opener that `ring_opened` sees.
struct OpenCache {
  int64_t flow = -1;
  int64_t open_ns;
};

struct NicServe {
  int64_t nic;
  int64_t workload;
  int64_t end;
  int64_t egress;
  int64_t flow_first, flow_count;
  int64_t word_first, words;
  int64_t live_first;
  bool planned;
  int passes;
  int64_t* least;
  OpenCache open;
#ifdef ultrasim_profile
  int64_t words_scanned = 0;
  int64_t words_live = 0;
#endif
};

__device__ __forceinline__ int64_t flow_open_ns(NicServe& serve, int64_t flow) {
  if (serve.open.flow != flow) {
    serve.open.flow = flow;
    serve.open.open_ns = ld_relaxed(&state.flows[own_row(flow)].open_ns);
  }
  return serve.open.open_ns;
}

// A ring entry's flow: a chain step's VOQ is one FIFO entry, served by its member opened
// earliest that has a packet left (`ring_entry` gave its members one entry); any other entry
// is one flow. -1 where none has a packet left. The head changes only when a member opens or
// the held head runs out, so a held head still open with a packet left stands unless one opened.
// A scan reads only the members whose bit `open_wire` set and their last send has not cleared.
__device__ int64_t ring_entry_flow(NicServe& serve, int64_t entry, int64_t end, bool opened, int64_t held) {
  const int64_t first = sim_image.nic_flows[serve.flow_first + entry];
  if (end - entry == 1) {
    return first;
  }
  if (!opened && held >= 0) {
    const int64_t held_open = flow_open_ns(serve, held);
    if (held_open >= 0 && state.flows[own_row(held)].next_sequence < sim_image.flows[own_row(held)].packets) {
      return held;
    }
  }
  int64_t head = -1;
  int64_t head_open = never;
  for (int64_t word = 0; word * 64 < end - entry; ++word) {
    const int64_t* bits_at = state.member_bits + serve.flow_first + entry + word;
    uint64_t bits = static_cast<uint64_t>(__ldcg(reinterpret_cast<const long long*>(bits_at)));
    for (; bits != 0; bits &= bits - 1) {
      const int64_t flow = sim_image.nic_flows[serve.flow_first + entry + word * 64 + __ffsll(bits) - 1];
      const int64_t open = ld_relaxed(&state.flows[own_row(flow)].open_ns);
      const bool exhausted = state.flows[own_row(flow)].next_sequence >= sim_image.flows[own_row(flow)].packets;
      if (open < 0 || exhausted) continue;
      if (open < head_open) {
        head = flow;
        head_open = open;
      }
    }
  }
  return head;
}

__device__ __forceinline__ int64_t ring_entry_end(const NicServe& serve, int64_t entry) {
  return sim_image.nic_entry_ends[serve.flow_first + entry];
}

__device__ __forceinline__ RingWord* ring_word(const NicServe& serve, int64_t word) {
  return state.ring_words + serve.word_first + word;
}

// The keys of an entry `head` stands at, open at `open` with a packet left: instants only, so
// they hold until the flow's state next changes.
__device__ RingEntry flow_keys(int64_t workload, int64_t head, const FlowState& flow, int64_t open) {
  RingEntry keys{head, max(open, flow.next_send_ns), never, 0};
  const Workload& sc = sim_image.workloads[workload];
  if (sc.window_bytes > 0) {
    keys.full = flow.next_sequence - flow.acked >= flow.window_packets ? 1 : 0;
    if (sc.congestion_paces_flows) {
      const int64_t armed[3] = {flow.rp_next_ns, flow.decrease_next_ns, flow.alpha_next_ns};
      for (int index = 0; index < 3; ++index) {
        if (armed[index] >= 0) {
          keys.due_ns = min(keys.due_ns, armed[index]);
        }
      }
    }
  }
  return keys;
}

// An entry's keys from its flow's state as it stands, firing nothing: eligible at `clock`
// where ready_ns <= clock, due_ns > clock and the window is not full, and due to fire a timer
// where ready_ns and due_ns are both at or before it.
__device__ RingEntry ring_entry_keys(NicServe& serve, int64_t entry, bool opened, const RingEntry& kept) {
  const int64_t head = ring_entry_flow(serve, entry, ring_entry_end(serve, entry), opened, kept.head);
  RingEntry keys{head, never, never, 0};
  if (keys.head < 0) {
    return keys;
  }
  const FlowState& flow = state.flows[own_row(keys.head)];
  const int64_t open = flow_open_ns(serve, keys.head);
  if (open < 0 || flow.next_sequence >= sim_image.flows[own_row(keys.head)].packets) {
    return keys;
  }
  return flow_keys(serve.workload, keys.head, flow, open);
}

// An entry's keys into its row.
__device__ __forceinline__ void ring_entry_store(RingEntry* at, const RingEntry& keys) {
  *at = keys;
}

// A word's bits at `clock` and the least instants its entries wait on, a lane an entry.
__device__ void word_read(const NicServe& serve, int64_t word, int64_t clock) {
  const int lane = threadIdx.x & 31;
  const int64_t entry = word * 32 + lane;
  int64_t ready = never;
  int64_t due = never;
  bool full = false;
  if (entry < serve.flow_count) {
    const RingEntry& keys = state.ring_entries[serve.flow_first + entry];
    ready = keys.ready_ns;
    due = keys.due_ns;
    full = keys.full != 0;
  }
  const unsigned ready_bits = __ballot_sync(0xffffffffu, ready <= clock);
  const unsigned due_bits = __ballot_sync(0xffffffffu, due <= clock);
  const unsigned full_bits = __ballot_sync(0xffffffffu, full);
  const int64_t unready = warp_least(ready <= clock ? never : ready);
  const int64_t undue = warp_least(due <= clock ? never : due);
  const int64_t wake = warp_least(full ? never : ready);
  const int64_t timer = warp_least(full ? max(ready, due) : never);
  const bool dead = __ballot_sync(0xffffffffu, ready < never) == 0;
  if (lane == 0) {
    RingWord* at = ring_word(serve, word);
    at->ready_bits = ready_bits;
    at->due_bits = due_bits;
    at->full_bits = full_bits;
    at->unready_ns = unready;
    at->undue_ns = undue;
    at->wake_ns = wake;
    at->timer_ns = timer;
    // A word no entry can send from leaves the scans until `open_wire` sets its bit again; an
    // opening that landed before the clear is found by the read after it. Its plan bits are
    // read by no pick: only a ready entry is picked, and an item's first pick plans again.
    if (dead && at->dirty_bits == 0) {
      at->plan_bits = 0;
      int64_t* live = state.live_words + serve.live_first + word / 64;
      const unsigned long long bit = 1ull << (word % 64);
      and_gpus(live, ~bit);
      fence_gpus();
      if (__ldcg(reinterpret_cast<const long long*>(&at->opened_bits)) != 0) {
        or_gpus(live, bit);
      }
    }
  }
}

// The ring's live words in [first, end) in ring order, a round each 32 words that hold one:
// `visit(base, live)` with this lane's word `base + lane` and whether it is live, until it
// returns true. A dead word's bits are zero and its instants never, so it adds nothing to a scan.
template <class Visit>
__device__ __forceinline__ void ring_live_each(NicServe& serve, int64_t first, int64_t end, Visit visit) {
  const int lane = threadIdx.x & 31;
  const int64_t mask_end = (end + 63) / 64;
#ifdef ultrasim_profile
  serve.words_scanned += end - first;
#endif
  for (int64_t chunk = first / 64; chunk < mask_end; chunk += 32) {
    const int64_t at = chunk + lane;
    unsigned long long bits = 0;
    if (at < mask_end) {
      bits = __ldcg(reinterpret_cast<const unsigned long long*>(state.live_words + serve.live_first + at));
      const int64_t low = at * 64;
      if (first > low) bits &= ~0ull << (first - low);
      if (end < low + 64) bits &= (1ull << (end - low)) - 1ull;
    }
#ifdef ultrasim_profile
    serve.words_live += __reduce_add_sync(0xffffffffu, static_cast<unsigned>(__popcll(bits)));
#endif
    for (unsigned lanes = __ballot_sync(0xffffffffu, bits != 0); lanes != 0; lanes &= lanes - 1) {
      const int k = __ffs(lanes) - 1;
      const unsigned long long word_bits = __shfl_sync(0xffffffffu, bits, k);
      for (int half = 0; half < 2; ++half) {
        const unsigned round = static_cast<unsigned>(word_bits >> (32 * half));
        if (round != 0 && visit((chunk + k) * 64 + 32 * half, ((round >> lane) & 1u) != 0)) {
          return;
        }
      }
    }
  }
}

// Past a word's 32 entry bits in `dirty_bits`: its rows are fresh and only its bits and instants
// are stale.
constexpr int64_t word_stale = int64_t{1} << 32;

// Where `flow`'s own NIC changed its state: while the flow still heads its entry open with a packet
// left, a refresh would keep it as head and take its keys from this state, so they are written now
// and the word is read again for its aggregates alone; otherwise the entry is stale. The bits of its
// word's `dirty_bits` that say which.
__device__ __forceinline__ int64_t ring_entry_marks(const NicServe& serve, int64_t flow, const FlowLine& line,
                                                    const FlowState& flow_state, int64_t open) {
  RingEntry* at = state.ring_entries + serve.flow_first + line.ring_entry;
  if (at->head == flow && open >= 0 && flow_state.next_sequence < line.packets) {
    ring_entry_store(at, flow_keys(serve.workload, flow, flow_state, open));
    return word_stale;
  }
  return int64_t{1} << (line.ring_entry % 32);
}

// Lane 0: `ring_entry_marks` into the entry's word.
__device__ void ring_entry_changed(const NicServe& serve, int64_t flow, const FlowLine& line,
                                   const FlowState& flow_state, int64_t open) {
  ring_word(serve, line.ring_entry / 32)->dirty_bits |= ring_entry_marks(serve, flow, line, flow_state, open);
}

// One word's entries whose flow changed or a flow opened at, a lane an entry: each its keys,
// then the word read once. An entry's keys read only its own members' state and its own row, so
// this leaves the rows and the word that refreshing the entries one by one would. A plan holds an
// entry's flow, so another flow standing at it is not planned.
__device__ void ring_entries_refresh(NicServe& serve, int64_t word, unsigned entries, int64_t clock,
                                     bool opened) {
  const int lane = threadIdx.x & 31;
  const int64_t entry = word * 32 + lane;
  bool moved = false;
  if ((entries >> lane) & 1u) {
    RingEntry* at = state.ring_entries + serve.flow_first + entry;
    const RingEntry keys = ring_entry_keys(serve, entry, opened, *at);
    moved = keys.head != at->head;
    ring_entry_store(at, keys);
  }
  const unsigned unplanned = __ballot_sync(0xffffffffu, moved);
  if (lane == 0) {
    RingWord* at = ring_word(serve, word);
    at->plan_bits &= ~static_cast<int64_t>(unplanned);
    at->dirty_bits &= ~(static_cast<int64_t>(entries) | word_stale);
  }
  __syncwarp();
  word_read(serve, word, clock);
  __syncwarp();
}

// The entries another NIC opened a flow at since this port last stepped. The flag is taken
// before the scan, so an opening during it sets the flag again for the next epoch.
__device__ void ring_opened(NicServe& serve, int64_t clock) {
  const int lane = threadIdx.x & 31;
  int64_t flagged = 0;
  if (lane == 0) {
    int64_t* flag = &state.nics[serve.nic].opened;
    if (ld_relaxed(flag) != 0) {
      flagged = static_cast<int64_t>(exchange(flag));
      fence_gpus();
    }
  }
  if (__shfl_sync(0xffffffffu, static_cast<long long>(flagged), 0) == 0) {
    return;
  }
  serve.open.flow = -1;
  ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
    unsigned opened = 0;
    if (live) {
      int64_t* bits = &ring_word(serve, base + lane)->opened_bits;
      if (__ldcg(reinterpret_cast<const long long*>(bits)) != 0) {
        opened = static_cast<unsigned>(exchange(bits));
      }
    }
    for (unsigned words = __ballot_sync(0xffffffffu, opened != 0); words != 0; words &= words - 1) {
      const int k = __ffs(words) - 1;
      ring_entries_refresh(serve, base + k, __shfl_sync(0xffffffffu, opened, k), clock, true);
    }
    return false;
  });
}

// An entry whose DCQCN timer has fallen due decides by firing it, its keys again at once.
__device__ void ring_entry_settle(NicServe& serve, int64_t entry, int64_t clock) {
  if ((threadIdx.x & 31) == 0) {
    const int64_t flow = state.ring_entries[serve.flow_first + entry].head;
    fire_timers(serve.workload, state.flows[own_row(flow)], sim_image.flows[own_row(flow)].rate_bps, clock);
  }
  __syncwarp();
  ring_entries_refresh(serve, entry / 32, 1u << (entry % 32), clock, false);
}

// Every word with a stale entry, its stale keys again, and where `reached` asks, every word one of
// whose entries' instants is at or before `clock`; each read at it.
__device__ void ring_advance(NicServe& serve, int64_t clock, bool reached) {
  const int lane = threadIdx.x & 31;
  ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
    unsigned dirty = 0;
    bool due = false;
    if (live) {
      const RingWord& word = *ring_word(serve, base + lane);
      dirty = static_cast<unsigned>(word.dirty_bits);
      due = word.dirty_bits != 0 || (reached && min(word.unready_ns, word.undue_ns) <= clock);
    }
    for (unsigned words = __ballot_sync(0xffffffffu, due); words != 0; words &= words - 1) {
      const int k = __ffs(words) - 1;
      const unsigned entries = __shfl_sync(0xffffffffu, dirty, k);
      if (entries != 0) {
        ring_entries_refresh(serve, base + k, entries, clock, false);
      } else {
        if (lane == 0) ring_word(serve, base + k)->dirty_bits = 0;
        __syncwarp();
        word_read(serve, base + k, clock);
      }
    }
    return false;
  });
  __syncwarp();
}

// A new pass: every entry whose timer is due fires it, and every entry eligible then is the plan.
__device__ void ring_plan(NicServe& serve, int64_t clock) {
  const int lane = threadIdx.x & 31;
  ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
    const int64_t word = base + lane;
    unsigned dues = 0;
    if (live) {
      const RingWord& at = *ring_word(serve, word);
      dues = static_cast<unsigned>(at.ready_bits & at.due_bits);
    }
    for (unsigned words = __ballot_sync(0xffffffffu, dues != 0); words != 0; words &= words - 1) {
      const int k = __ffs(words) - 1;
      for (unsigned entries = __shfl_sync(0xffffffffu, dues, k); entries != 0; entries &= entries - 1) {
        ring_entry_settle(serve, (base + k) * 32 + __ffs(entries) - 1, clock);
      }
    }
    if (live) {
      RingWord& at = *ring_word(serve, word);
      at.plan_bits = at.ready_bits & ~at.due_bits & ~at.full_bits;
    }
    return false;
  });
  __syncwarp();
}

// `GetNextQindex`: the first eligible entry around the ring past the last one served, 32
// entries a word in ring order. An entry whose DCQCN timer falls due decides by firing it, and
// only the entries the ring reads up to its pick fire, one at a time in ring order: a timer
// fired early would run ahead of an ACK that arrives later at an earlier instant.
// An entry picked that the pass's plan did not hold eligible turned so mid-epoch, and starts a
// new pass. The entry picked, or -1 with the least instant one could be.
__device__ int64_t pick(NicServe& serve, NicState& nic, int64_t clock, int64_t* next_when) {
  const int lane = threadIdx.x & 31;
  *next_when = never;
  ring_advance(serve, clock, true);
  // A ring end is in (entry, flow_count] (`sim_image.cc`), so only the last wraps.
  const int64_t ring_end = nic.ring_last < 0 ? 0 : ring_entry_end(serve, nic.ring_last);
  const int64_t cursor = ring_end == serve.flow_count ? 0 : ring_end;
  const int64_t cursor_word = cursor / 32;
  const unsigned below = (1u << (cursor % 32)) - 1u;
  int64_t picked = -1;
  // The ring from the cursor: the cursor's word from it, every other word in order, then the
  // cursor's word below it.
  auto search = [&](int64_t base, bool live, bool wrapped) {
    unsigned candidates = 0;
    unsigned dues = 0;
    if (live) {
      const RingWord& word = *ring_word(serve, base + lane);
      const unsigned ready = static_cast<unsigned>(word.ready_bits);
      const unsigned due = static_cast<unsigned>(word.due_bits);
      candidates = ready & (due | ~static_cast<unsigned>(word.full_bits));
      dues = ready & due;
      if (base + lane == cursor_word) candidates &= wrapped ? below : ~below;
    }
    for (unsigned runs = __ballot_sync(0xffffffffu, candidates != 0); runs != 0 && picked < 0;
         runs &= runs - 1) {
      const int k = __ffs(runs) - 1;
      const int64_t word = base + k;
      const unsigned due = __shfl_sync(0xffffffffu, dues, k);
      for (unsigned entries = __shfl_sync(0xffffffffu, candidates, k); entries != 0; entries &= entries - 1) {
        const int bit = __ffs(entries) - 1;
        if ((due >> bit & 1u) == 0) {
          picked = word * 32 + bit;
          break;
        }
        ring_entry_settle(serve, word * 32 + bit, clock);
        const RingWord& settled = *ring_word(serve, word);
        if ((settled.ready_bits & ~settled.due_bits & ~settled.full_bits) >> bit & 1) {
          picked = word * 32 + bit;
          break;
        }
      }
    }
    return picked >= 0;
  };
  ring_live_each(serve, cursor_word, serve.words, [&](int64_t base, bool live) { return search(base, live, false); });
  if (picked < 0) {
    ring_live_each(serve, 0, cursor_word + 1, [&](int64_t base, bool live) { return search(base, live, true); });
  }
  if (picked < 0) {
    int64_t when = never;
    ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
      if (live) when = min(when, ring_word(serve, base + lane)->unready_ns);
      return false;
    });
    *next_when = warp_least(when);
    return -1;
  }
  if (!serve.planned || (ring_word(serve, picked / 32)->plan_bits >> (picked % 32) & 1) == 0) {
    serve.planned = true;
    serve.passes += 1;
    ring_plan(serve, clock);
  }
  if (lane == 0) nic.ring_last = picked;
  return picked;
}

// The next frame of `flow` at `clock`: its flow's state, its member bit, its sent count and its ring
// entry's mark. The serial loop's leader (`lap` false) pushes it; a lap's lane (`lap` true) leaves the
// frame to the lap's grouped push and marks its entry by an atomic, beside the lanes of the same word.
template <bool lap = false>
__device__ Packet send_data(NicServe& serve, int64_t flow, int64_t clock, int64_t* finish) {
  FlowState& flow_state = state.flows[own_row(flow)];
  const FlowLine& line = sim_image.flows[own_row(flow)];
  const Link& link = sim_image.links[serve.egress];
  const Workload& sc = sim_image.workloads[serve.workload];
  if (sc.congestion_paces_flows) {
    fire_timers(serve.workload, flow_state, line.rate_bps, clock);
  }
  Packet packet;
  packet.flow = static_cast<int32_t>(flow);
  packet.sequence = static_cast<int32_t>(flow_state.next_sequence);
  packet.arrival_ns = 0;
  packet.hop = 0;
  packet.kind_flags = kind_data | (packet.sequence + 1 == line.packets ? flag_last : 0);
  const int64_t open = ld_relaxed(&flow_state.open_ns);
  // The send time from the flow's open, kept modulo 2^32 ns so Packet stays 16 B. A flow may stay open
  // past 2^32 ns, but an RTT never does, so `arrive` recovers the exact RTT by unsigned subtraction.
  packet.sent_ns = static_cast<int32_t>(static_cast<uint32_t>(clock - open));
  flow_state.next_sequence += 1;
  if (flow_state.next_sequence == line.packets) {
    const int64_t member = line.ring_member - line.ring_entry;
    and_gpus(&state.member_bits[serve.flow_first + line.ring_entry + member / 64], ~(1ull << (member % 64)));
  }
  const int64_t wire = wire_bytes(packet, line);
  *finish = clock + frame_charge(link, packet, line);
  if (!lap) {
    push_frame(packet, serve.egress, *finish, 0, serve.end, serve.least);
  }
  if ((packet.kind_flags & flag_last) && sim_image.flow_sent[own_row(flow)] >= 0) {
    flow_sent(packet.flow, *finish - link.gap_ns, serve.least);
  }
  if (sc.congestion_paces_flows) {
    // `UpdateNextAvail`: the gap and the frame at the rate the flow has at its start, by the line
    // rate's magic while DCQCN has not moved the rate off it.
    const int64_t bits_ns = wire * 8000000000LL;
    const int64_t rate_bps = flow_state.rate_bps;
    const Divisor& line_rate = sim_image.flow_rate_divisors[own_row(flow)];
    const int64_t frame_ns =
        rate_bps == line.rate_bps ? divided(bits_ns, line_rate.magic, line_rate.shift) : bits_ns / rate_bps;
    flow_state.next_send_ns = clock + line.gap_ns + frame_ns;
  }
  // A staged flow (`sim_image.flow_fill`, empty where no flow has one): the source fills the queue at
  // its own rate from the flow's opening, whatever the NIC did meanwhile, so the next packet is
  // there once that many packets' bytes are.
  const int64_t fill_bps = sim_image.flow_fill_count > 0 ? sim_image.flow_fill[own_row(flow)] : 0;
  if (fill_bps > 0) {
    const double bits = __dmul_rn(static_cast<double>(flow_state.next_sequence), static_cast<double>(wire) * 8e9);
    const int64_t filled = open + static_cast<int64_t>(bits / static_cast<double>(fill_bps));
    flow_state.next_send_ns = max(flow_state.next_send_ns, filled);
  }
  if (lap) {
    atomicOr(reinterpret_cast<unsigned long long*>(&ring_word(serve, line.ring_entry / 32)->dirty_bits),
             static_cast<unsigned long long>(ring_entry_marks(serve, flow, line, flow_state, open)));
  } else {
    ring_entry_changed(serve, flow, line, flow_state, open);
  }
  return packet;
}

// A NIC's control positions wrap at its chunk slots: those its capacity takes and one more.
__device__ __forceinline__ int64_t control_span(const Nic& port) {
  return ((port.control_capacity + queue_chunk_rows - 1) / queue_chunk_rows + 1) * queue_chunk_rows;
}

// A NIC's control row at its head, while it holds one.
__device__ __forceinline__ QueueRow* control_head_row(const NicState& nic) {
  return queue_row(state.control_rows, nic.control_head_base + nic.control_head % queue_chunk_rows);
}

// A free chunk of the part's control pool, searched from a word of the NIC's own, or -1. Every
// step clears a bit of `free` or moves to the next word.
__device__ int64_t control_claim(int64_t nic_id) {
  unsigned long long* words = reinterpret_cast<unsigned long long*>(state.control_pool);
  const int64_t count = state.control_pool_count;
  for (int64_t step = 0; step < count; ++step) {
    const int64_t word = remainder_u32(nic_id + step, count);
    unsigned long long free = __ldcg(words + word);
    while (free != 0) {
      const unsigned long long bit = free & (~free + 1);
      const unsigned long long was = atomicAnd(words + word, ~bit);
      if (was & bit) {
        return word * 64 + __ffsll(static_cast<long long>(bit)) - 1;
      }
      free = was & ~bit;
    }
  }
  return -1;
}

// The control row of data `packet` arriving at `at`: its acknowledgement, queued at that instant.
__device__ __forceinline__ void control_row_store(QueueRow* row, const Packet& packet, int64_t at) {
  Packet ack = packet;
  ack.hop = 0;
  ack.arrival_ns = 0;
  ack.kind_flags = kind_ack | ((packet.kind_flags & flag_ce) ? flag_echo : 0) | (packet.kind_flags & flag_last);
  row->packet = ack;
  row->instant_ns = at;
  row->ingress = -1;
  row->through_bytes = 0;
}

// One record arriving on the NIC at `at`.
__device__ void arrive(NicServe& serve, NicState& nic, const Packet& packet, int64_t at) {
  const int64_t flow = packet.flow;
  const FlowLine& line = flow_line(flow);
  if ((packet.kind_flags & kind_mask) == kind_data) {
    // The receiver: an acknowledgement a data packet, queued as control at its arrival.
    const Nic& port = sim_image.nics[serve.nic];
    if (nic.control_count >= port.control_capacity) {
      fail(serve.workload, Failure::control_full, serve.egress);
      return;
    }
    const int64_t span = control_span(port);
    int64_t tail = nic.control_head + nic.control_count;
    if (tail >= span) {
      tail -= span;
    }
    int64_t base = nic.control_tail_base;
    if (tail % queue_chunk_rows == 0) {
      // Slot 0 is pinned; any other chunk is claimed as the tail enters it.
      int64_t chunk = state.control_chunks[port.control_first];
      if (tail > 0) {
        chunk = control_claim(serve.nic);
        if (chunk < 0) {
          fail(serve.workload, Failure::control_full, serve.egress);
          return;
        }
        state.control_chunks[port.control_first + tail / queue_chunk_rows] = chunk;
      }
      base = chunk * queue_chunk_rows;
      nic.control_tail_base = base;
    }
    if (nic.control_count == 0) {
      nic.control_head_base = base;
    }
    control_row_store(queue_row(state.control_rows, base + tail % queue_chunk_rows), packet, at);
    nic.control_count += 1;
    if (packet.sequence + 1 == line.packets) {
      close_flow(static_cast<int32_t>(flow), at, serve.least);
    }
    return;
  }
  // The sender: the acknowledgement's accounting, its CNP, and the flow's close.
  FlowState& flow_state = state.flows[own_row(flow)];
  if (packet.kind_flags & flag_echo) {
    if (sim_image.workloads[serve.workload].congestion_paces_flows) {
      fire_timers(serve.workload, flow_state, line.rate_bps, at);
      cnp_received(serve.workload, flow_state, at);
    }
    add(&result.run[serve.workload].cnp_sent, 1);
  }
  if (packet.sequence != flow_state.acked) {
    fail(serve.workload, Failure::ack_out_of_order, (own_id(flow) << 32) | packet.sequence);
  }
  flow_state.acked = packet.sequence + 1;
  const int64_t open = ld_relaxed(&flow_state.open_ns);
  if (header.keeps_packets) {
    const int64_t packet_id = (line.first_packet + packet.sequence) * kernel_spec::num_workloads + serve.workload;
    // Modulo 2^32 on both sides (see `send_data`): exact for any RTT below 4.29 s.
    result.packet_rtt_ns[packet_id] =
        static_cast<uint32_t>(static_cast<uint32_t>(at - open) - static_cast<uint32_t>(packet.sent_ns));
  }
  if (packet.sequence + 1 == line.packets) {
    result.flows[own_row(flow)].finish_ns = at;
    result.flows[own_row(flow)].fct_ns = at - open;
  }
  ring_entry_changed(serve, flow, line, flow_state, open);
}

// The earliest instant a DCQCN timer can free a full window at the NIC.
__device__ int64_t ring_timer(NicServe& serve) {
  int64_t timer = never;
  ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
    if (live) timer = min(timer, ring_word(serve, base + (threadIdx.x & 31))->timer_ns);
    return false;
  });
  return warp_least(timer);
}

// The position in the packet records arriving on a NIC in an epoch, a delay-line slot a quantum:
// record `index` of the `records` in `slot`, the slot of arrival quantum `quantum`, with `end` the
// quantum past the last one read. Every form of the NIC item reads the records through it, so one
// continues where another stopped.
struct RecordCursor {
  int64_t quantum;
  int64_t end;
  int64_t slot;
  int64_t records;
  int64_t index;
};

// The cursor at the first record arriving from `ingress` in quanta [begin, end); `end` is `begin`
// where the NIC has no ingress.
__device__ __forceinline__ RecordCursor record_cursor(int64_t ingress, int64_t begin, int64_t end) {
  RecordCursor cursor{begin, end, 0, 0, 0};
  if (begin < end) {
    cursor.slot = quantum_slot(sim_image.links[ingress], begin);
    cursor.records = slot_records(cursor.slot, begin);
  }
  return cursor;
}

// Moves the cursor to the next record that is not a pause frame, the pause frames being taken at
// the item head, and returns its arrival instant, or `never` past the epoch's last record. `next`
// holds record `loaded` of the cursor's slot, so each record is read once.
__device__ __forceinline__ int64_t record_seek(RecordCursor& cursor, int64_t ingress, Packet& next,
                                               int64_t& loaded) {
  while (true) {
    if (cursor.index < cursor.records) {
      if (loaded != cursor.index) {
        next = load_packet(record_words(sim_image.links[ingress], cursor.slot, cursor.index));
        loaded = cursor.index;
      }
      if (!is_pause(next)) {
        return cursor.quantum * kernel_spec::quantum_ns + next.arrival_ns;
      }
      ++cursor.index;
      continue;
    }
    if (cursor.quantum + 1 >= cursor.end) {
      return never;
    }
    cursor.quantum += 1;
    cursor.slot = quantum_slot(sim_image.links[ingress], cursor.quantum);
    cursor.records = slot_records(cursor.slot, cursor.quantum);
    cursor.index = 0;
    loaded = -1;
  }
}

// ---------------------------------------------------------------------------
// The burst form of a NIC item, in front of its event loop: on a quiet NIC it does part of the item
// lane-parallel, and the loop runs the rest from the record cursor the form leaves. It never raises a
// failure: it stops before an event that would fail, and the loop raises it at the same record.

// Whether the burst form applies to the item, from its state at the head: a window of 0, no pause
// frame in the epoch's slots and no pause carried in. A window lets an ACK change which entry may
// send, and a pause sets when the wire may start.
__device__ __forceinline__ bool burst_applies(const NicServe& serve, unsigned paused_quanta, int64_t held) {
  return sim_image.workloads[serve.workload].window_bytes == 0 && paused_quanta == 0 && held == 0;
}

// The least flow positions a NIC's ring holds for its laps to be chosen (`Nic::flow_count`, a position
// a member flow): one ring word. A lap's gather, scan and commit cost several serial decisions whatever
// it keeps, and a lap holds an entry once, so a lap pays only where many entries send in it; a ring
// under one word holds under 32 entries, too few a lap to pay its cost. The test counts positions, not
// entries, so a ring of a few multi-member entries meets it too.
constexpr int64_t laps_min_flow_positions = 32;

// Whether a NIC's item takes the wire laps, from what holds before the item: `burst_applies` with the
// pause frames of the epoch left to the item's own test, and a ring of at least
// `laps_min_flow_positions` flow positions. Either choice gives the same result; it changes only the
// time.
__device__ __forceinline__ bool laps_may_apply(int64_t nic_id) {
  const Nic& port = sim_image.nics[nic_id];
  return port.flow_count >= laps_min_flow_positions && sim_image.workloads[id_workload(nic_id)].window_bytes == 0 &&
         state.ports[port.egress].held == 0;
}

// The burst arrivals: the epoch's records from the cursor, a lane a record and 32 a round, up to the
// first that the serial loop does not apply as a plain ACK or a plain data arrival: an ACK with a CNP
// echo, an ACK out of its flow's order (which the loop fails), a flow's last data (which closes it), a
// data record the control queue has no row for (at its capacity, which the loop fails, or at a chunk the
// loop claims) or a record past its slot's capacity. The cursor is left at that record.
//
// Where `burst_applies`, an ACK changes no entry's eligibility: it writes its flow's acked count and its
// results by its own instant, and marks its ring entry for a refresh. A refresh at any instant of the
// item gives each decision the same entries: only the item's own sends change a flow's keys, and a flow
// opened in the epoch is not ready before its end. A data record's control row is fixed by the record
// and queued in record order, which is arrival order (a link has one writer): the loop starts a control
// frame only from the queue's head at or before the clock, so a row queued early waits behind every row
// the serial loop would have queued, and its instant stands for the record's in the loop's wake. So the
// records applied before the loop's decisions at earlier instants leave each of them as the serial loop
// makes it. The burst arrivals claim no control chunk, so the pool's claims stay the loop's.
__device__ void burst_arrivals(const NicServe& serve, NicState& nic, RecordCursor& cursor, int64_t ingress) {
  const int lane = threadIdx.x & 31;
  const unsigned below = (1u << lane) - 1u;
  const Nic& port = sim_image.nics[serve.nic];
  const int64_t span = control_span(port);
  while (true) {
    if (cursor.index >= cursor.records) {
      if (cursor.quantum + 1 >= cursor.end) {
        return;
      }
      cursor.quantum += 1;
      cursor.slot = quantum_slot(sim_image.links[ingress], cursor.quantum);
      cursor.records = slot_records(cursor.slot, cursor.quantum);
      cursor.index = 0;
      continue;
    }
    const Link& link = sim_image.links[ingress];
    const int64_t unspilled = min(cursor.records, link.slot_capacity) - cursor.index;
    if (unspilled <= 0) {
      return;
    }
    const int64_t round = min(unspilled, int64_t{32});
    Packet packet{};
    if (lane < round) {
      const int64_t record = slot_record_index(link, cursor.slot, cursor.index + lane);
      packet = load_packet(state.slot_packets + record * packet_words);
    }
    const uint8_t kind = packet.kind_flags & kind_mask;
    const bool ack = lane < round && kind == kind_ack && (packet.kind_flags & flag_echo) == 0;
    const bool data = lane < round && kind == kind_data && packet.sequence + 1 != flow_line(packet.flow).packets;
    const unsigned others = __ballot_sync(0xffffffffu, !ack && !data);
    const int plain = others == 0 ? 32 : __ffs(others) - 1;
    // Each ACK follows its flow's ACK in the nearest earlier lane, else the flow's acked count.
    const unsigned peers = __match_any_sync(0xffffffffu, lane < plain && ack ? packet.flow : -1 - lane);
    const unsigned earlier = peers & below;
    const int32_t previous = __shfl_sync(0xffffffffu, packet.sequence, earlier != 0 ? 31 - __clz(earlier) : lane);
    const bool ordered = lane >= plain || !ack ||
                         packet.sequence == (earlier != 0 ? previous + 1 : state.flows[own_row(packet.flow)].acked);
    // Each data record's row follows the rows of the data records in earlier lanes.
    const unsigned rows = __ballot_sync(0xffffffffu, lane < plain && data);
    const int64_t rank = __popc(rows & below);
    const int64_t tail0 = nic.control_head + nic.control_count < span ? nic.control_head + nic.control_count
                                                                       : nic.control_head + nic.control_count - span;
    int64_t tail = tail0 + rank;
    tail = tail < span ? tail : tail - span;
    const bool queued = lane >= plain || !data ||
                        (nic.control_count + rank < port.control_capacity && (tail % queue_chunk_rows != 0 || tail == 0));
    const unsigned stops = __ballot_sync(0xffffffffu, !ordered || !queued);
    const int taken = stops == 0 ? plain : min(plain, __ffs(stops) - 1);
    const unsigned taken_lanes = taken == 32 ? 0xffffffffu : (1u << taken) - 1u;
    // A row past the span's wrap, or the first at an empty tail of slot 0, is in the pinned chunk.
    const int64_t base = tail < tail0 || tail0 == 0 ? state.control_chunks[port.control_first] * queue_chunk_rows
                                                    : nic.control_tail_base;
    const int64_t at = cursor.quantum * kernel_spec::quantum_ns + packet.arrival_ns;
    if (lane < taken && data) {
      control_row_store(queue_row(state.control_rows, base + tail % queue_chunk_rows), packet, at);
    }
    if (lane < taken && ack) {
      const int64_t flow = packet.flow;
      FlowState& flow_state = state.flows[own_row(flow)];
      const FlowLine& line = flow_line(flow);
      const int64_t open = ld_relaxed(&flow_state.open_ns);
      if (header.keeps_packets) {
        const int64_t packet_id = (line.first_packet + packet.sequence) * kernel_spec::num_workloads + serve.workload;
        // Modulo 2^32 on both sides (see `send_data`): exact for any RTT below 4.29 s.
        result.packet_rtt_ns[packet_id] =
            static_cast<uint32_t>(static_cast<uint32_t>(at - open) - static_cast<uint32_t>(packet.sent_ns));
      }
      if (packet.sequence + 1 == line.packets) {
        result.flows[own_row(flow)].finish_ns = at;
        result.flows[own_row(flow)].fct_ns = at - open;
      }
      // The flow's last ACK taken in the round writes its count and marks its entry, once a flow.
      if ((peers & taken_lanes & ~below & ~(1u << lane)) == 0) {
        flow_state.acked = packet.sequence + 1;
        atomicOr(reinterpret_cast<unsigned long long*>(&ring_word(serve, line.ring_entry / 32)->dirty_bits),
                 static_cast<unsigned long long>(ring_entry_marks(serve, flow, line, flow_state, open)));
      }
    }
    const unsigned taken_rows = rows & taken_lanes;
    const int64_t first_base = __shfl_sync(0xffffffffu, static_cast<long long>(base), __ffs(taken_rows | 0x80000000u) - 1);
    const int64_t last_base = __shfl_sync(0xffffffffu, static_cast<long long>(base), 31 - __clz(taken_rows | 1u));
    __syncwarp();
    if (lane == 0 && taken_rows != 0) {
      if (nic.control_count == 0) {
        nic.control_head_base = first_base;
      }
      nic.control_tail_base = last_base;
      nic.control_count += __popc(taken_rows);
    }
    cursor.index += taken;
    __syncwarp();
    if (taken < round) {
      return;
    }
  }
}

// The wire laps. A lap's jobs are the unsent wire jobs the serial loop would choose from at the lap's
// clock: the control rows from the queue's head and the ring entries with a packet ready before the
// lap's horizon (the next record the loop applies, or the epoch's end), an entry once. A job key orders them
// by release past the clock, then control before data, then a row's place behind the head or an entry's
// ring distance from the cursor; `lap_unset` is past every job. A lap holds each instant as its offset
// past the lap's clock: an epoch is shorter than 2^31 ns, and `lap_never` stands past every offset.
constexpr unsigned long long lap_unset = ~0ull;
constexpr uint32_t lap_never = 0xffffffffu;
static_assert(kernel_spec::epoch_quanta * kernel_spec::quantum_ns < (int64_t{1} << 31), "a lap offset holds an epoch");

// An instant's offset past `clock`: 0 at or before it, `lap_never` from 2^31 on.
__device__ __forceinline__ uint32_t lap_offset(int64_t at_ns, int64_t clock) {
  return at_ns <= clock ? 0u : at_ns - clock >= (int64_t{1} << 31) ? lap_never : static_cast<uint32_t>(at_ns - clock);
}

__device__ __forceinline__ unsigned long long lap_key(uint32_t release, bool data, int64_t order) {
  return static_cast<unsigned long long>(release) << 32 | (data ? 1ull << 31 : 0ull) |
         static_cast<unsigned long long>(order);
}

__device__ __forceinline__ bool lap_data(unsigned long long key) {
  return key != lap_unset && ((key >> 31) & 1) != 0;
}

__device__ __forceinline__ uint32_t lap_release(unsigned long long key) {
  return static_cast<uint32_t>(key >> 32);
}

__device__ __forceinline__ int32_t lap_order(unsigned long long key) {
  return static_cast<int32_t>(key & 0x7fffffffull);
}

// A key a lane, ascending across the warp (a bitonic sort).
__device__ __forceinline__ unsigned long long warp_sort(unsigned long long key) {
  const int lane = threadIdx.x & 31;
  for (int size = 2; size <= 32; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const unsigned long long other = __shfl_xor_sync(0xffffffffu, key, stride);
      key = (((lane & size) == 0) == ((lane & stride) == 0)) ? min(key, other) : max(key, other);
    }
  }
  return key;
}

// The least 32 keys of two ascending lists, ascending; `dropped` takes the other 32.
__device__ __forceinline__ unsigned long long warp_merge(unsigned long long kept, unsigned long long other,
                                                         unsigned long long* dropped) {
  const int lane = threadIdx.x & 31;
  const unsigned long long reversed = __shfl_sync(0xffffffffu, other, 31 - lane);
  unsigned long long key = min(kept, reversed);
  *dropped = max(kept, reversed);
  for (int stride = 16; stride > 0; stride >>= 1) {
    const unsigned long long theirs = __shfl_xor_sync(0xffffffffu, key, stride);
    key = (lane & stride) == 0 ? min(key, theirs) : max(key, theirs);
  }
  return key;
}

// The data entries a lap leaves out of its jobs: their least release, and the least one past it.
struct LapOutside {
  uint32_t least = lap_never;
  uint32_t next = lap_never;
};

__device__ __forceinline__ void lap_outside_add(LapOutside& outside, unsigned long long key) {
  const uint32_t release = lap_data(key) ? lap_release(key) : lap_never;
  const uint32_t first = __reduce_min_sync(0xffffffffu, release);
  const uint32_t second = __reduce_min_sync(0xffffffffu, release > first ? release : lap_never);
  const uint32_t least = min(outside.least, first);
  auto past = [least](uint32_t at) { return at > least ? at : lap_never; };
  outside.next = min(min(past(outside.least), past(outside.next)), min(past(first), past(second)));
  outside.least = least;
}

// Row `offset` behind the control queue's head, for an offset below its count.
__device__ __forceinline__ QueueRow* control_row_at(const NicState& nic, const Nic& port, int64_t span,
                                                    int64_t offset) {
  int64_t position = nic.control_head + offset;
  position = position < span ? position : position - span;
  const int64_t base = position / queue_chunk_rows == nic.control_head / queue_chunk_rows
                           ? nic.control_head_base
                           : state.control_chunks[port.control_first + position / queue_chunk_rows] * queue_chunk_rows;
  return queue_row(state.control_rows, base + position % queue_chunk_rows);
}

// Lane 0: `popped` rows off the control queue's head as the serial loop pops them, one at a time.
__device__ void control_pop(NicState& nic, const Nic& port, int64_t span, int64_t popped) {
  int64_t head = nic.control_head;
  int64_t count = nic.control_count;
  int64_t base = nic.control_head_base;
  for (int64_t k = 0; k < popped; ++k) {
    const int64_t next = head + 1 == span ? 0 : head + 1;
    count -= 1;
    // A chunk the head leaves goes back to the pool, its rows read first; the pinned slot 0 stays.
    if (head % queue_chunk_rows == queue_chunk_rows - 1 && head >= queue_chunk_rows) {
      const int64_t chunk = base / queue_chunk_rows;
      __threadfence();
      atomicOr(reinterpret_cast<unsigned long long*>(state.control_pool) + chunk / 64, 1ull << (chunk % 64));
    }
    if (next % queue_chunk_rows == 0 && count > 0) {
      base = state.control_chunks[port.control_first + next / queue_chunk_rows] * queue_chunk_rows;
    }
    head = next;
  }
  nic.control_head = head;
  nic.control_count = count;
  nic.control_head_base = base;
}

__device__ __forceinline__ int32_t ring_distance(int32_t entry, int32_t start,
                                                 int32_t entries) {
  return entry >= start ? entry - start : entry - start + entries;
}

// A lap job's facts beside its key: a data lane's ring entry, the end of its entry (wrapped at the
// ring's end), its frame's charge, and whether that frame is its flow's last, its entry has more than
// one member, and its entry is in the pass's plan.
struct LapJob {
  int32_t entry = -1;
  int32_t entry_end = 0;
  uint32_t charge = 0;
  bool last = false;
  bool multi = false;
  bool planned = false;
};

// When the entry of the data job at lane `job`, sent at `start`, may send again, past `clock`: exact
// but where DCQCN paces it, where it is the least its next send can be.
__device__ __forceinline__ uint32_t lap_again(const NicServe& serve, const LapJob& job, int64_t clock, int64_t start) {
  const int64_t flow = state.ring_entries[serve.flow_first + job.entry].head;
  const FlowState& flow_state = state.flows[own_row(flow)];
  const FlowLine& line = sim_image.flows[own_row(flow)];
  const int64_t open = ld_relaxed(&flow_state.open_ns);
  int64_t next_send = sim_image.workloads[serve.workload].congestion_paces_flows ? start + line.gap_ns
                                                                             : flow_state.next_send_ns;
  const int64_t fill_bps = sim_image.flow_fill_count > 0 ? sim_image.flow_fill[own_row(flow)] : 0;
  if (fill_bps > 0) {
    Packet next{};
    next.sequence = static_cast<int32_t>(flow_state.next_sequence);
    next.kind_flags = kind_data;
    const double bits = __dmul_rn(static_cast<double>(flow_state.next_sequence + 1),
                                  static_cast<double>(wire_bytes(next, line)) * 8e9);
    next_send = max(next_send, open + static_cast<int64_t>(bits / static_cast<double>(fill_bps)));
  }
  return lap_offset(max(open, next_send), clock);
}

// The burst form's wire laps from `clock`, where the burst form applies and every record before the
// cursor is in; the clock the serial loop continues from. A lap scans its jobs' starts
// (`max_plus_start`) and keeps the prefix of its jobs each of which the serial law chooses at its start:
// - nothing it waits for frees the wire before its start: an entry sent earlier in the lap, ready
//   again, would be chosen in the gap;
// - a control row is the queue's next, and a data entry is chosen with no control row released by its
//   start, and is the first entry in ring order past the previous data entry among the unsent ones
//   ready then -- the lap's jobs, ones sent earlier in the lap and ready again, and the ones left out,
//   whose least releases cut it where they could stand before it;
// - it starts before the horizon, and its frame fits its delay-line slot.
// The lap stops after the last packet of a multi-member head, whose successor the next lap's
// `ring_advance` refreshes. A data job its pass's plan does not hold starts a new pass at its start as
// `pick` starts it: the jobs before it are sent, and the ring is read and planned there. Each kept lane
// does its own send, and the frames go on the wire in key order. The laps end at the first that keeps
// under 2 jobs, which writes nothing.
__device__ int64_t burst_laps(NicServe& serve, NicState& nic, RecordCursor& cursor, int64_t ingress, int64_t clock,
                              int64_t epoch_end, bool& decided) {
  const unsigned full = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const unsigned below = (1u << lane) - 1u;
  const Nic& port = sim_image.nics[serve.nic];
  const Link& link = sim_image.links[serve.egress];
  const int64_t span = control_span(port);
  const int32_t entries = static_cast<int32_t>(serve.flow_count);
  Packet record;
  int64_t loaded = -1;
  const int64_t horizon_ns = min(record_seek(cursor, ingress, record, loaded), epoch_end);
  while (clock < horizon_ns) {
    ring_advance(serve, clock, true);
    const uint32_t horizon = lap_offset(horizon_ns, clock);
    const int64_t ring_end = nic.ring_last < 0 ? 0 : ring_entry_end(serve, nic.ring_last);
    const int32_t ring_cursor = ring_end == entries ? 0 : static_cast<int32_t>(ring_end);
    // The jobs: the ring's candidates, 32 at a time into `buffer` and merged into the least 32, then
    // the control rows, already in key order.
    unsigned long long job_key = lap_unset;
    unsigned long long buffer = lap_unset;
    int filled = 0;
    LapOutside outside;
    ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
      for (unsigned words = __ballot_sync(full, live); words != 0; words &= words - 1) {
        const int64_t entry = (base + __ffs(words) - 1) * 32 + lane;
        unsigned long long key = lap_unset;
        if (entry < entries) {
          const RingEntry& keys = state.ring_entries[serve.flow_first + entry];
          const uint32_t release = lap_offset(keys.ready_ns, clock);
          if (keys.head >= 0 && release < horizon) {
            key = lap_key(release, true, ring_distance(static_cast<int32_t>(entry), ring_cursor, entries));
          }
        }
        const unsigned found = __ballot_sync(full, key != lap_unset);
        for (int placed = 0; placed < __popc(found);) {
          const int take = min(__popc(found) - placed, 32 - filled);
          const int index = lane - filled;
          const bool taker = index >= 0 && index < take;
          const unsigned long long theirs =
              __shfl_sync(full, key, taker ? static_cast<int>(__fns(found, 0, placed + index + 1)) : lane);
          if (taker) buffer = theirs;
          filled += take;
          placed += take;
          if (filled == 32) {
            unsigned long long dropped;
            job_key = warp_merge(job_key, warp_sort(buffer), &dropped);
            lap_outside_add(outside, dropped);
            buffer = lap_unset;
            filled = 0;
          }
        }
      }
      return false;
    });
    unsigned long long dropped;
    if (filled > 0) {
      job_key = warp_merge(job_key, warp_sort(buffer), &dropped);
      lap_outside_add(outside, dropped);
    }
    const int64_t queued = nic.control_count;
    unsigned long long control_key = lap_unset;
    if (lane < queued) {
      const uint32_t release = lap_offset(control_row_at(nic, port, span, lane)->instant_ns, clock);
      if (release < horizon) control_key = lap_key(release, false, lane);
    }
    job_key = warp_merge(job_key, control_key, &dropped);
    lap_outside_add(outside, dropped);
    // A lap of under 2 jobs keeps under 2: the laps end before the scan.
    if (__popc(__ballot_sync(full, job_key != lap_unset)) < 2) {
      break;
    }

    // Each lane's job.
    const bool valid = job_key != lap_unset;
    const bool data = lap_data(job_key);
    const unsigned controls = __ballot_sync(full, valid && !data);
    const unsigned datas = __ballot_sync(full, data);
    const int64_t control_jobs = __popc(controls);
    const uint32_t outside_control =
        control_jobs < queued ? lap_offset(control_row_at(nic, port, span, control_jobs)->instant_ns, clock)
                              : lap_never;
    LapJob job;
    if (valid) job.charge = static_cast<uint32_t>(link.charge_ack_ns);
    if (data) {
      const int32_t order = lap_order(job_key);
      job.entry = ring_cursor + order < entries ? ring_cursor + order : ring_cursor + order - entries;
      const int64_t flow = state.ring_entries[serve.flow_first + job.entry].head;
      const FlowLine& line = sim_image.flows[own_row(flow)];
      Packet next{};
      next.sequence = static_cast<int32_t>(state.flows[own_row(flow)].next_sequence);
      next.kind_flags = kind_data;
      job.last = next.sequence + 1 == line.packets;
      job.charge = static_cast<uint32_t>(frame_charge(link, next, line));
      const int64_t end_at = ring_entry_end(serve, job.entry);
      job.multi = end_at - job.entry > 1;
      job.entry_end = end_at == entries ? 0 : static_cast<int32_t>(end_at);
      job.planned = serve.planned && ((ring_word(serve, job.entry / 32)->plan_bits >> (job.entry % 32)) & 1) != 0;
    }
    const uint32_t start = static_cast<uint32_t>(
        max_plus_start(0, valid ? lap_release(job_key) : -never, job.charge, 32, full));
    const uint32_t finish = start + job.charge;
    const uint32_t again = data && !job.last ? lap_again(serve, job, clock, clock + start) : lap_never;

    // The verify.
    uint32_t finish_below = __shfl_up_sync(full, finish, 1);
    finish_below = lane == 0 ? 0u : finish_below;
    uint32_t again_below = again;
    for (int distance = 1; distance < 32; distance <<= 1) {
      const uint32_t theirs = __shfl_up_sync(full, again_below, distance);
      if (lane >= distance) again_below = min(again_below, theirs);
    }
    again_below = __shfl_up_sync(full, again_below, 1);
    again_below = lane == 0 ? lap_never : again_below;
    bool kept = valid && start < horizon && (start == finish_below || again_below >= start);
    const unsigned controls_above = controls & ~below & ~(1u << lane);
    const uint32_t control_above =
        __shfl_sync(full, lap_release(job_key), controls_above != 0 ? __ffs(controls_above) - 1 : lane);
    const unsigned datas_below = datas & below;
    const int32_t previous_end = __shfl_sync(full, job.entry_end, datas_below != 0 ? 31 - __clz(datas_below) : lane);
    const int32_t data_cursor = datas_below != 0 ? previous_end : ring_cursor;
    const int32_t own_distance = ring_distance(job.entry, data_cursor, entries);
    bool chosen = (controls_above != 0 ? control_above : outside_control) > start;
    for (unsigned others = datas; others != 0; others &= others - 1) {
      const int other = __ffs(others) - 1;
      const int32_t their_entry = __shfl_sync(full, job.entry, other);
      const uint32_t their_again = __shfl_sync(full, again, other);
      const uint32_t their_release = __shfl_sync(full, lap_release(job_key), other);
      const uint32_t ready_at = other < lane ? their_again : their_release;
      if (other != lane && ready_at <= start && ring_distance(their_entry, data_cursor, entries) < own_distance) {
        chosen = false;
      }
    }
    // A left-out entry with this entry's release stands past it in ring order unless the data cursor
    // wrapped past the ring cursor.
    const bool wrapped = ring_distance(data_cursor, ring_cursor, entries) > lap_order(job_key);
    const uint32_t outside_ready = !wrapped && outside.least == lap_release(job_key) ? outside.next : outside.least;
    chosen = chosen && outside_ready > start;
    kept = kept && (!data || chosen);
    kept = frames_fit(serve.egress, clock + finish, valid, serve.end) && kept;
    const unsigned failed = __ballot_sync(full, !kept);
    const unsigned exhausted = __ballot_sync(full, data && job.multi && job.last);
    int count = failed != 0 ? __ffs(failed) - 1 : 32;
    count = exhausted != 0 ? min(count, __ffs(exhausted)) : count;
    if (count < 2) {
      break;
    }
    const unsigned sent = count == 32 ? full : (1u << count) - 1u;

    // The passes: before the lap's first new pass a job is in the pass's plan by its bit; after one
    // started at a job's start, the entries ready then are.
    unsigned passes = 0;
    for (unsigned next = __ballot_sync(full, data && !job.planned) & sent; next != 0;) {
      const int at = __ffs(next) - 1;
      passes |= 1u << at;
      const uint32_t started = __shfl_sync(full, start, at);
      next = __ballot_sync(full, data && lane > at && lap_release(job_key) > started) & sent;
    }

    // The commit, a pass at a time: each data lane its send, the control lanes their rows, then the
    // frames onto the wire in key order.
    Packet packet{};
    for (int first = 0; first < count;) {
      if ((passes >> first) & 1u) {
        const int64_t started = clock + __shfl_sync(full, start, first);
        ring_advance(serve, started, true);
        serve.planned = true;
        serve.passes += 1;
        ring_plan(serve, started);
      }
      const unsigned later = passes & ~((2u << first) - 1u);
      const int end_lane = later != 0 ? __ffs(later) - 1 : count;
      if (data && lane >= first && lane < end_lane) {
        int64_t departure;
        packet = send_data<true>(serve, state.ring_entries[serve.flow_first + job.entry].head, clock + start,
                                 &departure);
      }
      __syncwarp();
      first = end_lane;
    }
    if (valid && !data && lane < count) {
      packet = control_row_at(nic, port, span, lap_order(job_key))->packet;
    }
    __syncwarp();
    if (lane == 0) {
      control_pop(nic, port, span, __popc(controls & sent));
    }
    push_frames(packet, serve.egress, clock + finish, lane < count, serve.end, serve.least);
    const unsigned sent_datas = datas & sent;
    if (sent_datas != 0) {
      const int32_t last_entry = __shfl_sync(full, job.entry, 31 - __clz(sent_datas));
      if (lane == 0) nic.ring_last = last_entry;
    }
    // The serial loop decides wherever no control row is due: at a data job, and where the wire waits.
    decided = decided || (entries > 0 && __ballot_sync(full, lane < count && (data || start > finish_below)) != 0);
    clock += __shfl_sync(full, finish, count - 1);
    __syncwarp();
  }
  return clock;
}

// The NIC's item. `laps` instantiates the burst form's wire laps; the instantiation without them
// holds the serial loop alone, compiled free of the laps' registers and stack.
template <bool laps>
__device__ void nic_serve(int64_t nic_id, int64_t begin, int64_t end, int64_t* least) {
  const Nic& port = sim_image.nics[nic_id];
  const int64_t egress = port.egress;
  const bool leader = (threadIdx.x & 31) == 0;
  const int64_t quantum_ns = kernel_spec::quantum_ns;
  const int64_t epoch_start = begin * quantum_ns;
  const int64_t epoch_end = end * quantum_ns;
  NicState& nic = state.nics[nic_id];
  NicServe serve;
  serve.nic = nic_id;
  serve.workload = id_workload(nic_id);
  serve.end = end;
  serve.egress = egress;
  serve.flow_first = port.flow_first;
  serve.flow_count = port.flow_count;
  serve.word_first = port.word_first;
  serve.words = (port.flow_count + 31) / 32;
  serve.live_first = port.live_first;
  serve.planned = false;
  serve.passes = 0;
  serve.least = least;

  // The records arriving on this NIC in the epoch.
  const int64_t ingress = port.ingress;
  const int64_t arrival_end = ingress >= 0 ? end : begin;
  RecordCursor arrivals = record_cursor(ingress, begin, arrival_end);
  // The pause and resume frames arriving on this NIC's wire, which ride its delay line beside
  // the data in the order the switch raised them.
  Holds holds = link_holds(egress);
  int64_t held = state.ports[egress].held;
  // A lane a quantum of the epoch reads its slot's tag; only a slot whose tag holds a pause is visited.
  const int64_t lane_quantum = begin + (threadIdx.x & 31);
  int64_t lane_tag = 0;
  if (lane_quantum < arrival_end) {
    lane_tag = ld_relaxed(state.slot_tags + quantum_slot(sim_image.links[ingress], lane_quantum));
    lane_tag = (lane_tag >> tag_quantum_shift) == lane_quantum ? lane_tag : 0;
  }
  const unsigned arrived = __ballot_sync(0xffffffffu, (lane_tag & tag_count) != 0);
  const unsigned paused_quanta = __ballot_sync(0xffffffffu, (lane_tag & tag_pause) != 0);
  for (unsigned paused = paused_quanta; paused != 0; paused &= paused - 1) {
    const int64_t at = begin + __ffs(paused) - 1;
    const int64_t at_slot = quantum_slot(sim_image.links[ingress], at);
    const int64_t at_records = slot_records(at_slot, at);
    for (int64_t k = 0; k < at_records; ++k) {
      const Packet packet = load_packet(record_words(sim_image.links[ingress], at_slot, k));
      if (is_pause(packet) && packet.flow == egress) {
        hold_add(holds, packet, at * quantum_ns, egress);
      }
    }
  }
  const int64_t span = control_span(port);
  const Link& link = sim_image.links[egress];
  int64_t clock = max(nic.busy_until_ns, epoch_start);
  ring_opened(serve, clock);
  bool decided = false;
  // The serial instantiation takes the burst arrivals once, at the head. The laps instantiation runs the
  // burst form at the head and again after each record the loop applies: `burst_arrivals` leaves to the
  // loop only a record it stops at, so the loop applies that one and the form goes on past it.
  const bool burst = burst_applies(serve, paused_quanta, held);
  if constexpr (!laps) {
    if (burst) burst_arrivals(serve, nic, arrivals, ingress);
  }
  [[maybe_unused]] bool resume = burst;
  // The least instant the last empty `pick` gave, 0 while none holds. Where the window is 0, no
  // entry turns eligible before it until the NIC sends data or takes a flow's last data, so `pick`
  // is not walked again while the clock is before it; where the window is above 0 it holds only
  // for the wake it sets. A flow another NIC opens is seen at the next item's `ring_opened`.
  int64_t next_when = 0;
  // No one writes the slot during the item: `next` is record `loaded`, read once.
  Packet next;
  int64_t loaded = -1;
  while (true) {
    if constexpr (laps) {
      if (resume) {
        // The form moves the cursor and may send data: the loop reads its record and walks `pick` again.
        burst_arrivals(serve, nic, arrivals, ingress);
        clock = burst_laps(serve, nic, arrivals, ingress, clock, epoch_end, decided);
        resume = false;
        next_when = 0;
        loaded = -1;
      }
    }
    __syncwarp();
    const int64_t event = record_seek(arrivals, ingress, next, loaded);
    if (event < never && (event <= clock || clock >= epoch_end)) {
      if (leader) arrive(serve, nic, next, event);
      if ((next.kind_flags & kind_mask) != kind_ack && next.sequence + 1 == flow_line(next.flow).packets) {
        // The close may open flows here, and every lane computes keys.
        serve.open.flow = -1;
        next_when = 0;
      }
      ++arrivals.index;
      if constexpr (laps) resume = burst;
      continue;
    }
    if (clock >= epoch_end) {
      break;
    }
    // A pause holds the wire, control included, until its resume arrives; the serve then picks
    // again among whatever stands there, and DCQCN paces from that instant.
    const int64_t allowed = held_start(holds, held, clock);
    if (allowed != clock) {
      clock = min(allowed, epoch_end);
      continue;
    }
    // The wire is free at `clock` and every arrival at or before it is in.
    if (nic.control_count > 0) {
      QueueRow* row = control_head_row(nic);
      if (row->instant_ns <= clock) {
        const int64_t finish = clock + link.charge_ack_ns;
        __syncwarp();
        if (leader) {
          push_frame(row->packet, egress, finish, 0, end, least);
          const int64_t head = nic.control_head;
          const int64_t next = head + 1 == span ? 0 : head + 1;
          nic.control_head = next;
          nic.control_count -= 1;
          // A chunk the head leaves goes back to the pool, read first; the pinned slot 0 stays.
          if (head % queue_chunk_rows == queue_chunk_rows - 1 && head >= queue_chunk_rows) {
            const int64_t chunk = nic.control_head_base / queue_chunk_rows;
            __threadfence();
            atomicOr(reinterpret_cast<unsigned long long*>(state.control_pool) + chunk / 64,
                     1ull << (chunk % 64));
          }
          if (next % queue_chunk_rows == 0 && nic.control_count > 0) {
            nic.control_head_base = state.control_chunks[port.control_first + next / queue_chunk_rows] * queue_chunk_rows;
          }
        }
        clock = finish;
        continue;
      }
    }
    const int64_t entry =
        serve.flow_count > 0 && clock >= next_when ? pick(serve, nic, clock, &next_when) : -1;
    decided = decided || serve.flow_count > 0;
    if (entry >= 0) {
      int64_t finish = 0;
      if (leader) send_data(serve, state.ring_entries[serve.flow_first + entry].head, clock, &finish);
      clock = __shfl_sync(0xffffffffu, static_cast<long long>(finish), 0);
      next_when = 0;
      continue;
    }
    int64_t wake = serve.flow_count > 0 ? min(event, next_when) : event;
    if (sim_image.workloads[serve.workload].window_bytes != 0) next_when = 0;
    if (nic.control_count > 0) {
      const QueueRow* row = control_head_row(nic);
      wake = min(wake, row->instant_ns);
    }
    // A full window's DCQCN timer fires where the NIC next decides, and a NIC decides at the start
    // of every quantum its timer has it stepped in: the serve stops at the next quantum's start for it.
    const int64_t boundary = (clock / quantum_ns + 1) * quantum_ns;
    if (wake > boundary && boundary < epoch_end && serve.flow_count > 0 && ring_timer(serve) <= boundary) {
      wake = boundary;
    }
    clock = wake < epoch_end ? max(wake, clock) : epoch_end;
  }
  hold_settle(holds, held);
  __syncwarp();
  ring_advance(serve, clock, false);
  if (leader) {
    nic.busy_until_ns = clock;
    state.ports[egress].held = held;
    if (serve.passes > 0) {
      const int64_t bin = min(serve.passes, (int)pass_histogram_width - 1);
      add(result.pass_histogram + bin * kernel_spec::num_workloads + serve.workload, 1);
    }
    if (decided || arrived > 0) {
      add(&result.run[serve.workload].nic_epochs, 1);
    }
  }
  __syncwarp();
  // The next quantum this NIC has work in: its control queue, or a flow it could start. A flow its
  // window holds only steps it where a DCQCN timer can fire first, which publishes nothing.
  int64_t wake = never;
  if (nic.control_count > 0) {
    const QueueRow* row = control_head_row(nic);
    wake = max(clock, row->instant_ns);
  }
  int64_t open_ready = never;
  int64_t full_timer = never;
  ring_live_each(serve, 0, serve.words, [&](int64_t base, bool live) {
    if (live) {
      const RingWord& word = *ring_word(serve, base + (threadIdx.x & 31));
      open_ready = min(open_ready, word.wake_ns);
      full_timer = min(full_timer, word.timer_ns);
    }
    return false;
  });
#ifdef ultrasim_profile
  if (leader) {
    add(result.phase_ns + 6, serve.words_scanned);
    add(result.phase_ns + 7, serve.words_live);
  }
#endif
  wake = min(wake, max(clock, warp_least(open_ready)));
  const int64_t timer = max(clock, warp_least(full_timer));
  // What the NIC publishes, stepped or not, and the earliest its next frame can arrive: a start
  // its wake or a DCQCN timer opening a full window allows, a wire later. A held NIC wakes on the
  // resume's arrival, which its delay line publishes.
  int64_t own = never;
  int64_t next_arrival = never;
  if (wake < never && !held) {
    own = max(wake / quantum_ns, end);
  }
  if (min(wake, timer) < never && !held) {
    next_arrival = min(wake, timer) + link.latency_ns;
  }
  own = warp_least(own);
  next_arrival = warp_least(next_arrival);
  *least = min(*least, own);
  least[1] = min(least[1], next_arrival);
  if (leader) {
    least_into(&nic.publish_quantum, own);
    least_into(&nic.next_arrival_ns, next_arrival);
    if (timer < never && !held) {
      least_into(&nic.due_quantum, max(timer / quantum_ns, end));
    }
  }
}

struct NicLeast {
  int64_t publish_quantum, arrival_ns;
};

// The item with the wire laps, out of line: the least words go in and out by value, so the caller's
// stay in registers.
__device__ __noinline__ NicLeast nic_serve_laps(int64_t nic_id, int64_t begin, int64_t end, NicLeast in) {
  int64_t least[2] = {in.publish_quantum, in.arrival_ns};
  nic_serve<true>(nic_id, begin, end, least);
  return {least[0], least[1]};
}

}  // namespace mega::epoch

namespace mega::phases {

__device__ void nic(Item item, int64_t begin, int64_t end, int64_t* least) {
  if (laps_may_apply(item.object)) {
    const NicLeast out = nic_serve_laps(item.object, begin, end, {least[0], least[1]});
    least[0] = out.publish_quantum;
    least[1] = out.arrival_ns;
  } else {
    nic_serve<false>(item.object, begin, end, least);
  }
}

// ---------------------------------------------------------------------------
// The NIC ports an epoch steps: those with records arriving, a wake or publication due, a DCQCN
// timer due or a flow another NIC opened, by `publish_quantum` and `due_quantum`. A NIC port not
// stepped would change nothing but its count of epochs it decides in, which is kept here, and it
// publishes its `publish_quantum`. Each block lists its own contiguous run of NIC ports, the runs in
// block order, so the list is in id order. `count_nics` and `list_nics` read the words in the demux
// phases, which write none of them; the NIC phase and push lower them later, and never to the quantum
// being stepped.

__device__ __forceinline__ bool nic_due(const Round& round, int64_t nic) {
  const int64_t workload = id_workload(nic);
  if (!round.active[workload]) {
    return false;
  }
  const NicState& words = state.nics[nic];
  const int64_t arrival_quantum = ld_relaxed(&words.arrival_ns) / kernel_spec::quantum_ns;
  return min(min(ld_relaxed(&words.publish_quantum), ld_relaxed(&words.due_quantum)), arrival_quantum) < round.end[workload];
}

__device__ __forceinline__ int64_t listed_nic(int64_t at) {
  if constexpr (kernel_spec::num_gpus > 1) {
    return sim_image.part_nics[at];
  } else {
    return at;
  }
}

__device__ __forceinline__ void block_nics(int64_t* first, int64_t* end) {
  const int64_t nics = listed_nics();
  const int64_t run = (nics + gridDim.x - 1) / gridDim.x;
  *first = min(static_cast<int64_t>(blockIdx.x) * run, nics);
  *end = min(*first + run, nics);
}

// The block's sum of every thread's `value`, read by every thread.
__device__ int64_t block_sum(Round& round, int64_t value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, static_cast<long long>(value), offset);
  }
  if ((threadIdx.x & 31) == 0) {
    round.warp_sums[threadIdx.x / 32] = value;
  }
  __syncthreads();
  int64_t total = 0;
  for (int warp = 0; warp < block_threads / 32; ++warp) {
    total += round.warp_sums[warp];
  }
  __syncthreads();
  return total;
}

// The count: the block's count of the NIC ports it steps.
__device__ void count_nics(Round& round) {
  int64_t first, end;
  block_nics(&first, &end);
  int64_t due = 0;
  for (int64_t at = first + threadIdx.x; at < end; at += blockDim.x) {
    due += nic_due(round, listed_nic(at)) ? 1 : 0;
  }
  due = block_sum(round, due);
  if (threadIdx.x == 0) {
    st_relaxed(state.nic_block_counts + blockIdx.x, due);
  }
}

// The list: the block's NIC ports to step at its place in the list, their words cleared
// for the epoch to set again; the others publish and count the epoch where they would decide.
__device__ void list_nics(Round& round) {
  int64_t before = 0;
  int64_t total = 0;
  for (int64_t block = threadIdx.x; block < gridDim.x; block += blockDim.x) {
    const int64_t due = ld_relaxed(state.nic_block_counts + block);
    total += due;
    before += block < blockIdx.x ? due : 0;
  }
  before = block_sum(round, before);
  total = block_sum(round, total);
  if (threadIdx.x < workload_most) {
    round.least[threadIdx.x] = never;
    round.least_arrival[threadIdx.x] = never;
    round.nic_epochs[threadIdx.x] = 0;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31;
  int64_t first, end;
  block_nics(&first, &end);
  for (int64_t base = first; base < end; base += blockDim.x) {
    const bool listed = base + threadIdx.x < end;
    const int64_t nic = listed ? listed_nic(base + threadIdx.x) : -1;
    const bool due = listed && nic_due(round, nic);
    const unsigned dues = __ballot_sync(0xffffffffu, due);
    if (lane == 0) {
      round.warp_sums[threadIdx.x / 32] = __popc(dues);
    }
    __syncthreads();
    int64_t place = before + __popc(dues & ((1u << lane) - 1u));
    for (int warp = 0; warp < block_threads / 32; ++warp) {
      place += warp < static_cast<int>(threadIdx.x / 32) ? round.warp_sums[warp] : 0;
      before += round.warp_sums[warp];
    }
    if (due) {
      NicState& words = state.nics[nic];
      st_relaxed(state.nic_list + place, nic);
      // What still rides its ingress past the epoch: no tag is written before the port phase.
      int64_t pending[2] = {never, never};
      const int64_t ingress = sim_image.nics[nic].ingress;
      if (ingress >= 0) {
        pending_on(ingress, round.end[id_workload(nic)], pending, 1);
      }
      if (pending[0] < never) {
        atomicMin(&round.least[id_workload(nic)], static_cast<long long>(pending[0]));
      }
      if (pending[1] < never) {
        atomicMin(&round.least_arrival[id_workload(nic)], static_cast<long long>(pending[1]));
      }
      // A slot's earliest arrival is its next arrival less its link's onward bound.
      const int64_t arrival = pending[1] < never ? pending[1] - sim_image.links[ingress].onward_ns : never;
      st_relaxed(&words.arrival_ns, arrival);
      st_relaxed(&words.publish_quantum, never);
      st_relaxed(&words.next_arrival_ns, never);
      st_relaxed(&words.due_quantum, never);
    } else if (listed && round.active[id_workload(nic)]) {
      const int64_t workload = id_workload(nic);
      const Nic& port = sim_image.nics[nic];
      int64_t published = ld_relaxed(&state.nics[nic].publish_quantum);
      int64_t next_arrival = ld_relaxed(&state.nics[nic].next_arrival_ns);
      const int64_t arrival = ld_relaxed(&state.nics[nic].arrival_ns);
      if (arrival < never) {
        published = min(published, arrival / kernel_spec::quantum_ns);
        next_arrival = min(next_arrival, arrival + sim_image.links[port.ingress].onward_ns);
      }
      if (published < never) {
        atomicMin(&round.least[workload], static_cast<long long>(published));
      }
      if (next_arrival < never) {
        atomicMin(&round.least_arrival[workload], static_cast<long long>(next_arrival));
      }
      const int64_t epoch_end = round.end[workload] * kernel_spec::quantum_ns;
      if (port.flow_count > 0 && ld_relaxed(&state.nics[nic].busy_until_ns) < epoch_end &&
          ld_relaxed(&state.ports[port.egress].held) == 0) {
        atomicAdd(&round.nic_epochs[workload], 1ull);
      }
    }
    __syncthreads();
  }
  if (threadIdx.x < kernel_spec::num_workloads) {
    const int64_t least[2] = {round.least[threadIdx.x], round.least_arrival[threadIdx.x]};
    publish(round, threadIdx.x, least);
    if (round.nic_epochs[threadIdx.x] > 0) {
      add(&result.run[threadIdx.x].nic_epochs, static_cast<int64_t>(round.nic_epochs[threadIdx.x]));
    }
  }
  if (threadIdx.x == 0) {
    round.nics_stepped = total;
  }
}

}  // namespace mega::phases

namespace mega {

struct DcqcnNic : NoHooks {
  static constexpr DeviceClass device_class = DeviceClass::nic;
  static __device__ __forceinline__ void count(Round& round) { phases::count_nics(round); }
  static __device__ __forceinline__ void after_put(Round& round) { phases::list_nics(round); }
  static __device__ __forceinline__ void serve(const Round& round, SharedStorage&) {
    phases::run_phase<true, false, phases::nic, true>(round, state.nic_list, round.nics_stepped);
  }
};

}  // namespace mega
