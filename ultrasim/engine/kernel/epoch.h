// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The kernel's contract: time in quanta of T ns, six phases an epoch over
// every running workload (phases.h), packet records on per-link delay lines. The host's sim image
// build and the kernel both read these types.
#pragma once

#include <cstdint>

namespace mega::epoch {

constexpr uint8_t kind_data = 0;
constexpr uint8_t kind_ack = 1;
constexpr uint8_t kind_pause = 2;         // a PFC frame: `flow` names the link it holds
constexpr uint8_t kind_mask = 3;
constexpr uint8_t flag_ce = 4;            // this frame was marked on its way
constexpr uint8_t flag_echo = 8;          // an ACK whose data was marked: its arrival is a CNP
constexpr uint8_t flag_last = 16;         // the flow's last data frame, or its ACK
constexpr uint8_t flag_resume = 32;       // a PFC frame that lifts its link's pause

// A packet as it rides a link and waits in a queue: 16 B, its identity explicit.
struct alignas(16) Packet {
  int32_t flow;
  int32_t sequence;         // the packet's index in its flow; an ACK carries the data's
  int16_t arrival_ns;       // offset in the quantum it arrives in, [0, T); in an inbox, in its epoch
  uint8_t hop;              // index into the route it rides (data 2f, ACK 2f+1)
  uint8_t kind_flags;       // kind (data, ack) | ce mark | echo | last frame
  int32_t sent_ns;          // the data frame's first send from its flow's start, modulo 2^32 ns: the RTT's origin
};

// A link (= the egress port that feeds it) as the kernel reads it; one per directed link of a
// workload. Every id the kernel reads is a workload's own id times the batch's N plus the
// workload: object-major, workload-minor.
struct alignas(8) Link {
  int64_t source_node, destination_node;
  int64_t latency_ns;
  int64_t bandwidth_bps, gap_ns;                // a frame of w bytes charges 8 w / bandwidth + gap
  int64_t charge_full_ns, charge_ack_ns;
  int64_t charge_least_ns;   // the least any frame charges, at least `least_charge_ns`
  int64_t slot_first;       // its delay line's first slot in `GlobalState::slot_tags`
  int64_t slot_count;       // enough slots that no arrival quantum meets the one being read
  int64_t slot_magic, slot_shift;   // `slot_count`'s divisor magic (`layout.h` `Divisor`)
  int64_t slot_capacity;    // the records one of its slots holds
  int64_t packet_first;     // its first slot's first record in `GlobalState::slot_packets`
  // Its egress queue: chunks of `queue_chunk_rows` rows from its node's pool, whose free bitmap is
  // `pool_words` words at `pool_first` in `GlobalState::queue_pool`, and its chunk ring of
  // 64 `pool_words` slots at `queue_first` in `GlobalState::queue_chunks`.
  int64_t queue_first, pool_first, pool_words;
  int64_t marks_ecn;        // a fabric switch's egress; NIC and NVSwitch do not
  // PFC at the switch ingress it fills (`SwitchMmu`): its threshold t0 and headroom, the link
  // its pause frames ride back on and what that link charges a pause frame, and its byte events'
  // run in `GlobalState::pfc_events`: its own `event_capacity`, then chunks of its destination
  // node's pool, listed from `event_chunk_first` in `GlobalState::pfc_chunks` and counted in
  // `GlobalState::pfc_pools[event_pool]`.
  int64_t pfc_metered;
  int64_t t0_bytes, headroom_bytes;
  int64_t reverse_link;
  int64_t pause_charge_ns;  // 0 on a row that is not metered
  int64_t event_first, event_capacity;
  int64_t event_chunk_first, event_pool_first, event_pool_chunks, event_pool;
  int64_t inbox_first;      // its switch's inbox pool in `GlobalState::inbox_rows`
  int64_t inbox_capacity;   // the records the pool takes in an epoch
  // A switch port's demux counts in `GlobalState::demux_counts`: a word a run of its node's
  // ingress, then a cursor a run.
  int64_t count_first, count_runs;
  int64_t demux_run;        // a link into a switch: its run in the node's ingress, else -1
  // The NIC port this link leaves, and the one it arrives on (as its ingress), else -1.
  int64_t nic, reader_nic;
  // The least time past an arrival on it at which a frame the arrival sets off can arrive: over
  // the links its routes take next, the reverse wire of its metered ingress, the link a pause it
  // carries holds, and at a NIC that NIC's own wire.
  int64_t onward_ns;
};

// A NIC port (a GPU's NVLink and rail NIC are a port each): its wire, the link back into it from
// its peer (-1 for none), its own flows in ring order, its ring's words in
// `GlobalState::ring_words`, a word 32 entries, their live bits in `GlobalState::live_words`, and
// its control queue: the unsent ACKs its incoming flows' windows allow, in chunks of its part's
// pool in `GlobalState::control_rows` listed from `control_first` in
// `GlobalState::control_chunks`, one slot past its capacity.
struct alignas(8) Nic {
  int64_t egress;
  int64_t ingress;
  int64_t flow_first, flow_count;
  int64_t word_first;
  int64_t live_first;
  int64_t control_first, control_capacity;
};

// One workload's own scalars: the congestion words `DcqcnSettings` lowers to and its window.
// A program under another congestion rule leaves `congestion_paces_flows` at zero.
struct alignas(8) Workload {
  int64_t ecn_kmin_bytes;
  int64_t ecn_kmax_bytes;
  int64_t ecn_pmax_ppm;
  int64_t congestion_paces_flows;
  int64_t minimum_rate_bps;
  int64_t ewma_gain_bits;
  int64_t rate_ai_bps;
  int64_t rate_hai_bps;
  int64_t rp_timer_ns;
  int64_t rate_decrease_interval_ns;
  int64_t alpha_resume_interval_ns;
  int64_t fast_recovery_times;
  int64_t clamp_target_rate;
  // The window every queue pair holds in flight at its line rate, zero where none is declared.
  int64_t window_bytes;
};

// A workload's place in the epoch loop: the three rotating next-quantum words of `GlobalState`, and
// beside them the earliest instant any frame can next arrive, which ends the next epoch.
struct alignas(8) WorkloadState {
  int64_t next_quantum[3];
  int64_t next_arrival_ns[3];
};

// Mutable per-port carry between quanta.
struct alignas(8) PortState {
  int64_t busy_until_ns;    // absolute; a carry
  int64_t queue_head, queue_tail;
  int64_t enqueued_bytes;   // every byte ever queued: ECN's depth is a difference of two
  int64_t held;             // a pause has arrived and the resume that answers it has not
  int64_t pushed;           // the queue rows already on the delay line
  int64_t queue_end;        // the rows its chunks reach
  // The first row of the head's chunk while the queue holds a row, and of the tail's chunk while
  // the tail is inside one: kept at the crossings so an item reads no chunk table.
  int64_t head_base, tail_base;
};

// One record demux put at a switch port this epoch, and the link it came in by.
struct InboxRow {
  Packet packet;
  int64_t ingress;
  int64_t next_link;
};

// A metered ingress's books, `SwitchMmu`'s: its bytes (ingress plus headroom), the headroom's
// share, whether it has paused its sender, and the byte events the epoch published.
struct alignas(8) PfcBooks {
  int64_t outstanding_bytes;
  int64_t headroom_used_bytes;
  int64_t paused;
  int64_t event_count;
};

// One byte event at a metered ingress: an arrival, or the start of a frame that came in by it.
// `order` is (offset in the epoch << 1 | release), so at one instant an arrival is booked
// before a release (`SendToDev` before `SwitchSend`); `key` is (flow << 32 | sequence).
struct alignas(8) PfcEvent {
  int64_t order;
  int64_t key;
  int64_t bytes;
};

// Mutable per-flow state, owned by the flow's source NIC unit (ACK arrivals, pacing, ring).
struct alignas(8) FlowState {
  int64_t open_ns;          // set by the release that opens it; -1 until then
  int64_t next_sequence, acked;
  int64_t next_send_ns;     // DCQCN pacing
  // DCQCN words, today's `FlowCongestionState` fields, ported unchanged
  int64_t rate_bps, target_rate_bps, alpha_bits;
  int64_t alpha_cnp_ns, decrease_cnp_ns;
  int64_t alpha_next_ns, decrease_next_ns, rp_next_ns;
  int64_t first_cnp, rp_stage;
  int64_t window_packets;
};

// A ring entry's keys as its flow's state last left them: the flow standing at it, the instant
// it may start a frame (never where it is not open or has no packet left), its earliest armed
// DCQCN timer where its window is paced (else never) and whether its window is full.
struct alignas(8) RingEntry {
  int64_t head;
  int64_t ready_ns;
  int64_t due_ns;
  int64_t full;
};

// 32 ring entries: a bit an entry, as of the instant its word was last read -- ready, timer due,
// window full, in the pass's plan, opened by another NIC, keys stale since its flow changed -- and
// the least instants they wait on.
struct alignas(8) RingWord {
  int64_t ready_bits, due_bits, full_bits, plan_bits, opened_bits, dirty_bits;
  int64_t unready_ns;       // the least ready_ns of an entry not ready
  int64_t undue_ns;         // the least due_ns of an entry whose timer is not due
  int64_t wake_ns;          // the least ready_ns of an entry whose window is not full
  int64_t timer_ns;         // the least max(ready_ns, due_ns) of an entry whose window is full
};

// One queued frame: the record, when it reached the port and, once it has started, when it
// leaves in the same word; the link it came in by (-1 for a NIC's own) and the port's bytes
// through it modulo 2^32, which the lowering keeps above any queue's bytes. It leaves by its port.
struct QueueRow {
  Packet packet;
  int64_t instant_ns;
  int32_t ingress;
  uint32_t through_bytes;
};

// One NIC's carry: its wire, its ring cursor and its control queue; the quantum its wake publishes
// while it is not stepped, and the quantum a DCQCN timer, or a flow another NIC opened, has it
// stepped by; whether a word of its ring has an opened bit; the earliest instant a frame it sends
// can arrive; and the earliest arrival of the records riding to it, which it publishes with its
// ingress's onward bound.
struct alignas(8) NicState {
  int64_t busy_until_ns;
  int64_t ring_last;
  int64_t control_head, control_count;
  int64_t publish_quantum, due_quantum;
  int64_t opened;
  int64_t next_arrival_ns;
  int64_t arrival_ns;
  // The control queue's head chunk's first row while it holds a row, and its tail chunk's while
  // the tail is inside one.
  int64_t control_head_base, control_tail_base;
};

#ifdef __CUDACC__
// The operation graph, by atomics: a flow's close counts down its operation; the last
// arrival computes ready = max(inputs) and opens successors at ready + launch latency
// (>= 36 quanta), compute operations at ready + duration. `least` takes the earliest quantum it opens
// and the earliest instant an opened flow's first frame can arrive.
__device__ void close_flow(int32_t flow, int64_t close_ns, int64_t* least);
#endif

}  // namespace mega::epoch
