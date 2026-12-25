// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The layout of the one buffer the kernel reads: its header, its records and the sections of
// its three memories. The kernel includes this header, the host library includes it and
// describes it to Python (`ultrasim_layout_describe`), so this file is the layout's one source.
#pragma once

#include <cstdint>

#include "epoch.h"

namespace mega {

using epoch::InboxRow;
using epoch::Link;
using epoch::Nic;
using epoch::NicState;
using epoch::PfcBooks;
using epoch::PfcEvent;
using epoch::PortState;
using epoch::RingEntry;
using epoch::RingWord;
using epoch::Workload;
using epoch::WorkloadState;
using FlowState = epoch::FlowState;

// The header's scalars, placed in constant memory before the launch; a count is the batch's,
// every workload's objects together.
struct SimImageHeader {
  // T, this topology's quantum.
  int64_t quantum_ns;
  // N, the workloads of the batch.
  int64_t num_workloads;
  int64_t nic_count;
  int64_t link_count;
  int64_t flow_count;
  int64_t operation_count;
  int64_t data_packet_count;
  // A ceiling on the epochs a launch steps, which a healthy simulation never reaches.
  int64_t epoch_limit;
  int64_t profile;
  // A debug launch keeps every packet's round trip.
  int64_t keeps_packets;
  // The frame's payload and header bytes.
  int64_t payload_mtu_bytes;
  int64_t header_bytes;
  int64_t ack_wire_bytes;
  // `SwitchMmu`'s per-ingress reserve and the offset below t0 a paused ingress resumes at.
  int64_t reserve_bytes;
  int64_t resume_offset_bytes;
  int64_t hold_capacity;
  // The most quanta one epoch takes.
  int64_t epoch_quanta;
  // The GPUs one simulation spans and this sim image's part of them; one GPU is part 0 of 1.
  int64_t num_gpus;
  int64_t part;
};

enum class Failure : int64_t {
  // Not a timeout: a ceiling a healthy simulation never reaches. Raise it, never wait on it.
  epoch_limit = 1,
  // A bounded structure the build sized and the simulation outgrew.
  slot_full = 2,
  queue_full = 3,
  control_full = 4,
  inbox_full = 5,
  // A record arriving outside its delay line's window or past the quantum its slot tag holds, or a
  // next quantum not past the one stepped.
  window_range = 6,
  // A frame past both the headroom and the threshold, which the reference drops.
  pfc_admission_refused = 7,
  // The operation graph's traversal outgrew its stack.
  drain_full = 8,
  // An acknowledgement arrived out of its flow's order.
  ack_out_of_order = 9,
  // More byte events at one metered ingress in one epoch than its run and its node's pool hold.
  pfc_events_full = 13,
  hold_full = 14,
  // A metered ingress released more bytes than it admitted.
  pfc_books_negative = 15,
  // Another gpu did not reach the cross-gpu barrier within `cross_bound_ns`.
  peer_barrier = 16,
  // A metered ingress's pool chunk another warp claimed was not written within the bound.
  pfc_chunk_unwritten = 17,
  // A port's inbox place was not listed within `inbox_wait_polls` polls.
  inbox_unlisted = 18,
};

constexpr int64_t section_guard_base = 0x51DE0000;
constexpr int64_t collective_wait_kind = 5;
constexpr int64_t threads_per_block = 128;
constexpr int64_t never = 1LL << 60;
constexpr int64_t pass_histogram_width = 64;
// The most workloads one batch steps: each block keeps a byte a workload in shared memory.
constexpr int64_t workload_most = 64;
// The most quanta an epoch takes: a delay line holds the arrivals of departures over that many quanta.
constexpr int64_t epoch_quanta_most = 4;
// The phases of an epoch, each one lap of the profile build's clock; then the profile build's
// ring words its NIC scans covered and the live words among them.
constexpr int64_t phase_count = 8;
// The ingress links one demux item reads.
constexpr int64_t demux_run_links = 8;
// The most blocks a launch takes: a word each for the NIC ports it steps.
constexpr int64_t blocks_most = 1024;
// A flow's place in a simulation across gpus: its home gpu above this many bits, its row there
// below.
constexpr int64_t flow_row_bits = 40;
// How long a gpu waits at the cross-gpu barrier before it fails the simulation: far past any epoch.
constexpr int64_t cross_bound_ns = 60'000'000'000;
// The inbox rows one warp stages at once.
constexpr int64_t inbox_most = 512;
// The events a metered ingress takes from its node's pool at once.
constexpr int64_t pfc_chunk_events = 32;
constexpr int64_t drain_stack_frames = 64;
// The least charge a frame takes on a link.
constexpr int64_t least_charge_ns = 1;
constexpr int64_t queue_row_words = sizeof(epoch::QueueRow) / 8;
// A switch port's queue takes its node's pool in chunks of this many rows.
constexpr int64_t queue_chunk_rows = 256;
constexpr int64_t inbox_row_words = sizeof(epoch::InboxRow) / 8;
constexpr int64_t packet_words = sizeof(epoch::Packet) / 8;

// A run of a CSR payload: its first place and the place past its last.
struct alignas(8) Range {
  int64_t first;
  int64_t end;
};

// A divisor d >= 2 the lowering fixes, as floor(n / d) == __umul64hi(n, magic) >> shift for every
// 0 <= n < 2^63: shift = ceil(log2 d) - 1 and magic = ceil(2^(63 + ceil(log2 d)) / d).
struct alignas(8) Divisor {
  int64_t magic;
  int64_t shift;
};

// A flow as the kernel reads it: its routes, its frames, its rate and its edges in the
// operation graph.
struct alignas(8) FlowLine {
  int64_t egress_link;
  int64_t data_route;
  int64_t data_hops;
  int64_t ack_route;
  int64_t ack_hops;
  int64_t packets;
  int64_t payload_bytes;
  int64_t first_packet;
  int64_t rate_bps;
  int64_t gap_ns;
  int64_t launch_latency_ns;
  int64_t successor_flow;
  int64_t completion_operation;
  int64_t output_operation;
  int64_t ring_entry;       // the entry it stands at on its NIC's ring, from the ring's first; -1 off any
  int64_t ring_member;      // its own member index on that ring, from the ring's first; -1 off any
};

// An operation: its rank, its kind, its duration, and its runs of successors, released
// flows and waiters.
struct alignas(8) Operation {
  int64_t rank;
  int64_t kind;
  int64_t duration_ns;
  Range successors;
  Range released_flows;
  Range waiters;
};

// The grid's shared words: the barrier.
struct alignas(8) EpochGlobals {
  int64_t barrier_arrived;
  int64_t barrier_generation;
};

// A workload's own scalars, which the kernel seals and the host reads back.
struct alignas(8) RunResult {
  int64_t failure;
  int64_t failure_detail;
  int64_t ce_marked;
  int64_t cnp_sent;
  int64_t rate_decreases;
  int64_t rate_increases;
  int64_t congestion_timers_armed;
  int64_t program_finish_ns;
  int64_t transport_finish_ns;
  // The epochs the workload stepped, its switch port-epochs that queued anything and its NIC-epochs.
  int64_t epochs;
  int64_t port_epochs;
  int64_t nic_epochs;
  int64_t pfc_pauses;
  int64_t pfc_resumes;
};

// What the simulation answers a flow and an operation with.
struct alignas(8) FlowResult {
  int64_t start_ns;
  int64_t finish_ns;
  int64_t fct_ns;
  int64_t release;
};

struct alignas(8) OperationResult {
  int64_t finish_ns;
};

// One view a memory object, each section a typed pointer off that memory's own allocation.
struct SimImage {
  const Link* links;
  int64_t links_count;
  const Workload* workloads;
  int64_t workloads_count;
  const Nic* nics;
  int64_t nics_count;
  // A run of at most `demux_run_links` of a switch node's ingress in `node_ingress`.
  const Range* demux_runs;
  int64_t demux_runs_count;
  const int64_t* node_ingress;
  int64_t node_ingress_count;
  const int64_t* port_links;
  int64_t port_links_count;
  const int64_t* nic_flows;
  int64_t nic_flows_count;
  const int64_t* nic_entry_ends;
  int64_t nic_entry_ends_count;
  const FlowLine* flows;
  int64_t flows_count;
  // A flow's source rank launch its last packet sent counts down; -1 for none. Off `FlowLine`,
  // which it would push past two cache lines, since only a flow's last send reads it.
  const int64_t* flow_sent;
  int64_t flow_sent_count;
  // A flow's line rate as a `Divisor`, which only its pacing reads, beside `FlowLine` for the same reason.
  const Divisor* flow_rate_divisors;
  int64_t flow_rate_divisors_count;
  // A flow's source fill rate, which only `send_data`'s staged fill reads, beside `FlowLine` for the
  // same reason; empty where no flow has one.
  const int64_t* flow_fill;
  int64_t flow_fill_count;
  const int64_t* routes;
  int64_t routes_count;
  const Operation* operations;
  int64_t operations_count;
  const int64_t* operation_successors;
  int64_t operation_successors_count;
  const int64_t* released_flows;
  int64_t released_flows_count;
  const int64_t* operation_waiters;
  int64_t operation_waiters_count;
  const int64_t* root_operations;
  int64_t root_operations_count;
  const int64_t* metered_links;
  int64_t metered_links_count;
  // Each node's part, and this part's NIC ports in id order (every NIC port on one gpu).
  const int64_t* node_parts;
  int64_t node_parts_count;
  const int64_t* part_nics;
  int64_t part_nics_count;
  // Each flow's home gpu and its row there (num_gpus > 1; one gpu holds every row by its id).
  const int64_t* flow_places;
  int64_t flow_places_count;
  // A link's first free-bitmap word in its reader's `GlobalState::spill_pool`, off `Link` since
  // only a spill reads it.
  const int64_t* spill_first;
  int64_t spill_first_count;
};

struct GlobalState {
  EpochGlobals* epoch;
  int64_t epoch_count;
  WorkloadState* workloads;
  int64_t workloads_count;
  PortState* ports;
  int64_t ports_count;
  NicState* nics;
  int64_t nics_count;
  FlowState* flows;
  int64_t flows_count;
  RingEntry* ring_entries;
  int64_t ring_entries_count;
  RingWord* ring_words;
  int64_t ring_words_count;
  // A ring entry's members open with a packet left, a bit a member from its first, in
  // ceil(members / 64) words from the entry's own slot: an entry of M members owns M slots.
  int64_t* member_bits;
  int64_t member_bits_count;
  int64_t* live_words;
  int64_t live_words_count;
  int64_t* slot_tags;
  int64_t slot_tags_count;
  int64_t* slot_packets;
  int64_t slot_packets_count;
  int64_t* hold_frames;
  int64_t hold_frames_count;
  int64_t* queue_rows;
  int64_t queue_rows_count;
  int64_t* queue_chunks;
  int64_t queue_chunks_count;
  int64_t* queue_pool;
  int64_t queue_pool_count;
  int64_t* control_rows;
  int64_t control_rows_count;
  int64_t* control_chunks;
  int64_t control_chunks_count;
  int64_t* control_pool;
  int64_t control_pool_count;
  int64_t* inbox_rows;
  int64_t inbox_rows_count;
  int64_t* inbox_cursors;
  int64_t inbox_cursors_count;
  int64_t* demux_counts;
  int64_t demux_counts_count;
  int64_t* nic_list;
  int64_t nic_list_count;
  int64_t* nic_block_counts;
  int64_t nic_block_counts_count;
  int64_t* wide_ports;
  int64_t wide_ports_count;
  int64_t* wide_counts;
  int64_t wide_counts_count;
  int64_t* wide_quanta;
  int64_t wide_quanta_count;
  PfcBooks* pfc_books;
  int64_t pfc_books_count;
  PfcEvent* pfc_events;
  int64_t pfc_events_count;
  int64_t* pfc_chunks;
  int64_t pfc_chunks_count;
  int64_t* pfc_pools;
  int64_t pfc_pools_count;
  int64_t* operation_predecessors_left;
  int64_t operation_predecessors_left_count;
  int64_t* operation_release_ns;
  int64_t operation_release_ns_count;
  int64_t* operation_wait_joins_left;
  int64_t operation_wait_joins_left_count;
  int64_t* operation_wait_join_ns;
  int64_t operation_wait_join_ns_count;
  int64_t* operation_outputs_left;
  int64_t operation_outputs_left_count;
  int64_t* operation_output_ns;
  int64_t operation_output_ns_count;
  // The cross-gpu barrier: word c is the last generation gpu c posted here.
  int64_t* peer_flags;
  int64_t peer_flags_count;
  // A slot's records past its capacity, after every other section so none moves: its first spill
  // chunk, each chunk's next, the spill pools' free bitmaps and their chunks' records.
  int64_t* slot_spills;
  int64_t slot_spills_count;
  int64_t* spill_next;
  int64_t spill_next_count;
  int64_t* spill_pool;
  int64_t spill_pool_count;
  int64_t* spill_packets;
  int64_t spill_packets_count;
};

// A gpu's sections another gpu writes into, as every gpu addresses them (num_gpus > 1): a cut
// link's delay line, a flow opened by another gpu's drain, the barrier's flags and the promise;
// then the rows of the flows it homes, which every other gpu reads or writes there. The host
// places one a gpu at `peers`, in this order (`msk_engine.peer_sections`).
struct PeerViews {
  WorkloadState* workloads;
  RunResult* run;
  NicState* nics;
  FlowState* flows;
  RingEntry* ring_entries;
  RingWord* ring_words;
  int64_t* member_bits;
  int64_t* live_words;
  int64_t* slot_tags;
  int64_t* slot_packets;
  int64_t* peer_flags;
  int64_t* slot_spills;
  int64_t* spill_next;
  int64_t* spill_pool;
  int64_t* spill_packets;
  const FlowLine* flow_lines;
  const int64_t* flow_sent;
  FlowResult* flow_results;
};

struct SimResult {
  RunResult* run;
  int64_t run_count;
  FlowResult* flows;
  int64_t flows_count;
  OperationResult* operations;
  int64_t operations_count;
  int64_t* packet_rtt_ns;
  int64_t packet_rtt_ns_count;
  int64_t* phase_ns;
  int64_t phase_ns_count;
  int64_t* pass_histogram;
  int64_t pass_histogram_count;
};

}  // namespace mega

#ifdef __CUDACC__

using namespace mega;

// Where the host places the header and the three views before the launch, each
// found by its plain name.
extern "C" {
__constant__ SimImageHeader header;
__constant__ SimImage sim_image;
__constant__ GlobalState state;
__constant__ SimResult result;
}

// The kernel spec, the header fields fixed by the build: `msk_build` passes each as a -D constant, a
// cubin is built for one spec, and the host refuses a launch whose header disagrees.
namespace kernel_spec {
constexpr int64_t quantum_ns = ultrasim_spec_quantum_ns;
constexpr int64_t num_workloads = ultrasim_spec_num_workloads;
constexpr int64_t epoch_quanta = ultrasim_spec_epoch_quanta;
constexpr int64_t payload_mtu_bytes = ultrasim_spec_payload_mtu_bytes;
constexpr int64_t header_bytes = ultrasim_spec_header_bytes;
constexpr int64_t ack_wire_bytes = ultrasim_spec_ack_wire_bytes;
constexpr int64_t reserve_bytes = ultrasim_spec_reserve_bytes;
constexpr int64_t resume_offset_bytes = ultrasim_spec_resume_offset_bytes;
constexpr int64_t num_gpus = ultrasim_spec_num_gpus;
}  // namespace kernel_spec

extern "C" __constant__ PeerViews peers[kernel_spec::num_gpus];

#else

#include <cstddef>
#include <iterator>
#include <type_traits>

// What the host library describes to Python: every table above, each entry checked against the
// struct it names, so a field added, dropped or moved in one and not the other does not compile.
namespace mega::described {

struct Scalar {
  const char* name;
  int64_t value;
};

// A field of a record: its first word, its words, its extent (0 where it is not an array) and
// the record it nests ("" where it is words).
struct Field {
  const char* name;
  int64_t first_word;
  int64_t words;
  int64_t extent;
  const char* record;
};

struct Record {
  const char* name;
  const Field* fields;
  size_t count;
  int64_t words;
  size_t shipped_fields;
};

// A section: its place in its memory's view, what one element is -- a record, or a word and
// what it means -- and what the section's length scales with.
struct Section {
  const char* name;
  int64_t place;
  const char* element;
  const char* unit;
  bool typed;
};

struct Layer {
  const char* name;
  const char* path;
  const char* symbol;
  const Section* sections;
  size_t count;
  int64_t view_bytes;
};

#define ultrasim_scalar(name) Scalar{#name, static_cast<int64_t>(name)}
#define ultrasim_failure(name) Scalar{#name, static_cast<int64_t>(Failure::name)}
#define ultrasim_field(record, member)                                                  \
  Field{#member, static_cast<int64_t>(offsetof(record, member) / 8),                 \
        static_cast<int64_t>(sizeof(record::member) / 8),                            \
        static_cast<int64_t>(std::extent_v<decltype(record::member)>), ""}
#define ultrasim_nested(record, member, nested)                                         \
  Field{#member, static_cast<int64_t>(offsetof(record, member) / 8),                 \
        static_cast<int64_t>(sizeof(record::member) / 8),                            \
        static_cast<int64_t>(std::extent_v<decltype(record::member)>), #nested}
#define ultrasim_record(record, fields) \
  Record{#record, fields, std::size(fields), sizeof(record) / 8, std::size(fields)}
#define ultrasim_section(view, member, record, unit)                                        \
  Section{#member, static_cast<int64_t>(offsetof(view, member) / 16), #record, unit,     \
          std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(view::member)>>, \
                         record>}
#define ultrasim_word_section(view, member, element, unit)                                  \
  Section{#member, static_cast<int64_t>(offsetof(view, member) / 16), element, unit,     \
          std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(view::member)>>, \
                         int64_t>}
#define ultrasim_layer(view, path, symbol, sections) \
  Layer{#view, path, symbol, sections, std::size(sections), sizeof(view)}

constexpr Scalar scalars[] = {
    ultrasim_scalar(section_guard_base),
    ultrasim_scalar(collective_wait_kind),
    ultrasim_scalar(threads_per_block),
    ultrasim_scalar(never),
    ultrasim_scalar(pass_histogram_width),
    ultrasim_scalar(inbox_most),
    ultrasim_scalar(workload_most),
    ultrasim_scalar(epoch_quanta_most),
    ultrasim_scalar(phase_count),
    ultrasim_scalar(drain_stack_frames),
    ultrasim_scalar(demux_run_links),
    ultrasim_scalar(blocks_most),
    ultrasim_scalar(flow_row_bits),
    ultrasim_scalar(queue_row_words),
    ultrasim_scalar(inbox_row_words),
    ultrasim_scalar(packet_words),
};

constexpr Scalar failures[] = {
    ultrasim_failure(epoch_limit), ultrasim_failure(slot_full), ultrasim_failure(queue_full),
    ultrasim_failure(control_full), ultrasim_failure(inbox_full), ultrasim_failure(window_range),
    ultrasim_failure(pfc_admission_refused), ultrasim_failure(drain_full),
    ultrasim_failure(ack_out_of_order),
    ultrasim_failure(pfc_events_full),
    ultrasim_failure(hold_full), ultrasim_failure(pfc_books_negative),
    ultrasim_failure(peer_barrier), ultrasim_failure(pfc_chunk_unwritten),
    ultrasim_failure(inbox_unlisted),
};

constexpr Field header_fields[] = {
    ultrasim_field(SimImageHeader, quantum_ns), ultrasim_field(SimImageHeader, num_workloads),
    ultrasim_field(SimImageHeader, nic_count), ultrasim_field(SimImageHeader, link_count),
    ultrasim_field(SimImageHeader, flow_count), ultrasim_field(SimImageHeader, operation_count),
    ultrasim_field(SimImageHeader, data_packet_count), ultrasim_field(SimImageHeader, epoch_limit),
    ultrasim_field(SimImageHeader, profile), ultrasim_field(SimImageHeader, keeps_packets),
    ultrasim_field(SimImageHeader, payload_mtu_bytes),
    ultrasim_field(SimImageHeader, header_bytes), ultrasim_field(SimImageHeader, ack_wire_bytes),
    ultrasim_field(SimImageHeader, reserve_bytes), ultrasim_field(SimImageHeader, resume_offset_bytes),
    ultrasim_field(SimImageHeader, hold_capacity),
    ultrasim_field(SimImageHeader, epoch_quanta), ultrasim_field(SimImageHeader, num_gpus),
    ultrasim_field(SimImageHeader, part),
};

constexpr Field range_fields[] = {ultrasim_field(Range, first), ultrasim_field(Range, end)};
constexpr Field divisor_fields[] = {ultrasim_field(Divisor, magic), ultrasim_field(Divisor, shift)};
constexpr Field link_fields[] = {
    ultrasim_field(Link, source_node), ultrasim_field(Link, destination_node),
    ultrasim_field(Link, latency_ns),
    ultrasim_field(Link, bandwidth_bps), ultrasim_field(Link, gap_ns),
    ultrasim_field(Link, charge_full_ns), ultrasim_field(Link, charge_ack_ns),
    ultrasim_field(Link, charge_least_ns),
    ultrasim_field(Link, slot_first), ultrasim_field(Link, slot_count),
    ultrasim_field(Link, slot_magic), ultrasim_field(Link, slot_shift),
    ultrasim_field(Link, slot_capacity), ultrasim_field(Link, packet_first),
    ultrasim_field(Link, queue_first), ultrasim_field(Link, pool_first), ultrasim_field(Link, pool_words),
    ultrasim_field(Link, marks_ecn), ultrasim_field(Link, pfc_metered),
    ultrasim_field(Link, t0_bytes), ultrasim_field(Link, headroom_bytes),
    ultrasim_field(Link, reverse_link), ultrasim_field(Link, pause_charge_ns),
    ultrasim_field(Link, event_first),
    ultrasim_field(Link, event_capacity), ultrasim_field(Link, event_chunk_first),
    ultrasim_field(Link, event_pool_first), ultrasim_field(Link, event_pool_chunks),
    ultrasim_field(Link, event_pool), ultrasim_field(Link, inbox_first),
    ultrasim_field(Link, inbox_capacity), ultrasim_field(Link, count_first),
    ultrasim_field(Link, count_runs), ultrasim_field(Link, demux_run),
    ultrasim_field(Link, nic), ultrasim_field(Link, reader_nic), ultrasim_field(Link, onward_ns),
};
constexpr Field nic_fields[] = {
    ultrasim_field(Nic, egress), ultrasim_field(Nic, ingress), ultrasim_field(Nic, flow_first),
    ultrasim_field(Nic, flow_count), ultrasim_field(Nic, word_first), ultrasim_field(Nic, live_first),
    ultrasim_field(Nic, control_first), ultrasim_field(Nic, control_capacity),
};
constexpr Field workload_fields[] = {
    ultrasim_field(Workload, ecn_kmin_bytes), ultrasim_field(Workload, ecn_kmax_bytes),
    ultrasim_field(Workload, ecn_pmax_ppm), ultrasim_field(Workload, congestion_paces_flows),
    ultrasim_field(Workload, minimum_rate_bps), ultrasim_field(Workload, ewma_gain_bits),
    ultrasim_field(Workload, rate_ai_bps), ultrasim_field(Workload, rate_hai_bps),
    ultrasim_field(Workload, rp_timer_ns), ultrasim_field(Workload, rate_decrease_interval_ns),
    ultrasim_field(Workload, alpha_resume_interval_ns),
    ultrasim_field(Workload, fast_recovery_times), ultrasim_field(Workload, clamp_target_rate),
    ultrasim_field(Workload, window_bytes),
};
constexpr Field workload_state_fields[] = {ultrasim_field(WorkloadState, next_quantum),
                                           ultrasim_field(WorkloadState, next_arrival_ns)};
constexpr Field flow_line_fields[] = {
    ultrasim_field(FlowLine, egress_link), ultrasim_field(FlowLine, data_route),
    ultrasim_field(FlowLine, data_hops), ultrasim_field(FlowLine, ack_route),
    ultrasim_field(FlowLine, ack_hops), ultrasim_field(FlowLine, packets),
    ultrasim_field(FlowLine, payload_bytes), ultrasim_field(FlowLine, first_packet),
    ultrasim_field(FlowLine, rate_bps), ultrasim_field(FlowLine, gap_ns),
    ultrasim_field(FlowLine, launch_latency_ns), ultrasim_field(FlowLine, successor_flow),
    ultrasim_field(FlowLine, completion_operation), ultrasim_field(FlowLine, output_operation),
    ultrasim_field(FlowLine, ring_entry), ultrasim_field(FlowLine, ring_member),
};
constexpr Field operation_fields[] = {
    ultrasim_field(Operation, rank), ultrasim_field(Operation, kind),
    ultrasim_field(Operation, duration_ns), ultrasim_nested(Operation, successors, Range),
    ultrasim_nested(Operation, released_flows, Range), ultrasim_nested(Operation, waiters, Range),
};
constexpr Field epoch_globals_fields[] = {
    ultrasim_field(EpochGlobals, barrier_arrived), ultrasim_field(EpochGlobals, barrier_generation),
};
constexpr Field port_state_fields[] = {
    ultrasim_field(PortState, busy_until_ns), ultrasim_field(PortState, queue_head),
    ultrasim_field(PortState, queue_tail), ultrasim_field(PortState, enqueued_bytes),
    ultrasim_field(PortState, held), ultrasim_field(PortState, pushed),
    ultrasim_field(PortState, queue_end), ultrasim_field(PortState, head_base),
    ultrasim_field(PortState, tail_base),
};
constexpr Field pfc_books_fields[] = {
    ultrasim_field(PfcBooks, outstanding_bytes), ultrasim_field(PfcBooks, headroom_used_bytes),
    ultrasim_field(PfcBooks, paused), ultrasim_field(PfcBooks, event_count),
};
constexpr Field pfc_event_fields[] = {
    ultrasim_field(PfcEvent, order), ultrasim_field(PfcEvent, key), ultrasim_field(PfcEvent, bytes),
};
constexpr Field nic_state_fields[] = {
    ultrasim_field(NicState, busy_until_ns), ultrasim_field(NicState, ring_last),
    ultrasim_field(NicState, control_head), ultrasim_field(NicState, control_count),
    ultrasim_field(NicState, publish_quantum), ultrasim_field(NicState, due_quantum),
    ultrasim_field(NicState, opened),
    ultrasim_field(NicState, next_arrival_ns), ultrasim_field(NicState, arrival_ns),
    ultrasim_field(NicState, control_head_base), ultrasim_field(NicState, control_tail_base),
};
constexpr Field flow_state_fields[] = {
    ultrasim_field(FlowState, open_ns), ultrasim_field(FlowState, next_sequence),
    ultrasim_field(FlowState, acked), ultrasim_field(FlowState, next_send_ns),
    ultrasim_field(FlowState, rate_bps), ultrasim_field(FlowState, target_rate_bps),
    ultrasim_field(FlowState, alpha_bits), ultrasim_field(FlowState, alpha_cnp_ns),
    ultrasim_field(FlowState, decrease_cnp_ns), ultrasim_field(FlowState, alpha_next_ns),
    ultrasim_field(FlowState, decrease_next_ns), ultrasim_field(FlowState, rp_next_ns),
    ultrasim_field(FlowState, first_cnp), ultrasim_field(FlowState, rp_stage),
    ultrasim_field(FlowState, window_packets),
};
constexpr Field ring_entry_fields[] = {
    ultrasim_field(RingEntry, head), ultrasim_field(RingEntry, ready_ns),
    ultrasim_field(RingEntry, due_ns), ultrasim_field(RingEntry, full),
};
constexpr Field ring_word_fields[] = {
    ultrasim_field(RingWord, ready_bits), ultrasim_field(RingWord, due_bits),
    ultrasim_field(RingWord, full_bits), ultrasim_field(RingWord, plan_bits),
    ultrasim_field(RingWord, opened_bits), ultrasim_field(RingWord, dirty_bits),
    ultrasim_field(RingWord, unready_ns),
    ultrasim_field(RingWord, undue_ns), ultrasim_field(RingWord, wake_ns),
    ultrasim_field(RingWord, timer_ns),
};
constexpr Field run_result_fields[] = {
    ultrasim_field(RunResult, failure), ultrasim_field(RunResult, failure_detail),
    ultrasim_field(RunResult, ce_marked), ultrasim_field(RunResult, cnp_sent),
    ultrasim_field(RunResult, rate_decreases), ultrasim_field(RunResult, rate_increases),
    ultrasim_field(RunResult, congestion_timers_armed),
    ultrasim_field(RunResult, program_finish_ns), ultrasim_field(RunResult, transport_finish_ns),
    ultrasim_field(RunResult, epochs), ultrasim_field(RunResult, port_epochs),
    ultrasim_field(RunResult, nic_epochs), ultrasim_field(RunResult, pfc_pauses),
    ultrasim_field(RunResult, pfc_resumes),
};
constexpr Field flow_result_fields[] = {
    ultrasim_field(FlowResult, start_ns), ultrasim_field(FlowResult, finish_ns),
    ultrasim_field(FlowResult, fct_ns), ultrasim_field(FlowResult, release),
};
constexpr Field operation_result_fields[] = {ultrasim_field(OperationResult, finish_ns)};

constexpr Record records[] = {
    ultrasim_record(Range, range_fields),
    ultrasim_record(Divisor, divisor_fields),
    ultrasim_record(Link, link_fields),
    ultrasim_record(Nic, nic_fields),
    ultrasim_record(Workload, workload_fields),
    ultrasim_record(WorkloadState, workload_state_fields),
    ultrasim_record(FlowLine, flow_line_fields),
    ultrasim_record(Operation, operation_fields),
    ultrasim_record(EpochGlobals, epoch_globals_fields),
    ultrasim_record(PortState, port_state_fields),
    ultrasim_record(PfcBooks, pfc_books_fields),
    ultrasim_record(PfcEvent, pfc_event_fields),
    ultrasim_record(NicState, nic_state_fields),
    ultrasim_record(FlowState, flow_state_fields),
    ultrasim_record(RingEntry, ring_entry_fields),
    ultrasim_record(RingWord, ring_word_fields),
    ultrasim_record(RunResult, run_result_fields),
    ultrasim_record(FlowResult, flow_result_fields),
    ultrasim_record(OperationResult, operation_result_fields),
};

constexpr Section sim_image_sections[] = {
    ultrasim_section(SimImage, links, Link, "link"),
    ultrasim_section(SimImage, workloads, Workload, "workload"),
    ultrasim_section(SimImage, nics, Nic, "nic"),
    ultrasim_section(SimImage, demux_runs, Range, "demux run"),
    ultrasim_word_section(SimImage, node_ingress, "link", "switch ingress"),
    ultrasim_word_section(SimImage, port_links, "link", "switch port"),
    ultrasim_word_section(SimImage, nic_flows, "flow", "flow"),
    ultrasim_word_section(SimImage, nic_entry_ends, "entry end", "flow"),
    ultrasim_section(SimImage, flows, FlowLine, "flow"),
    ultrasim_word_section(SimImage, flow_sent, "operation", "flow"),
    ultrasim_section(SimImage, flow_rate_divisors, Divisor, "flow"),
    ultrasim_word_section(SimImage, flow_fill, "rate", "flow"),
    ultrasim_word_section(SimImage, routes, "link", "route hop"),
    ultrasim_section(SimImage, operations, Operation, "operation"),
    ultrasim_word_section(SimImage, operation_successors, "operation", "edge"),
    ultrasim_word_section(SimImage, released_flows, "flow", "flow"),
    ultrasim_word_section(SimImage, operation_waiters, "operation", "edge"),
    ultrasim_word_section(SimImage, root_operations, "operation", "operation"),
    ultrasim_word_section(SimImage, metered_links, "link", "metered link"),
    ultrasim_word_section(SimImage, node_parts, "part", "node"),
    ultrasim_word_section(SimImage, part_nics, "nic", "nic of the part"),
    ultrasim_word_section(SimImage, flow_places, "part and row", "flow"),
    ultrasim_word_section(SimImage, spill_first, "spill pool word", "link"),
};
constexpr Section global_state_sections[] = {
    ultrasim_section(GlobalState, epoch, EpochGlobals, "run"),
    ultrasim_section(GlobalState, workloads, WorkloadState, "workload"),
    ultrasim_section(GlobalState, ports, PortState, "link"),
    ultrasim_section(GlobalState, nics, NicState, "nic"),
    ultrasim_section(GlobalState, flows, FlowState, "flow"),
    ultrasim_section(GlobalState, ring_entries, RingEntry, "flow"),
    ultrasim_section(GlobalState, ring_words, RingWord, "ring word"),
    ultrasim_word_section(GlobalState, member_bits, "member bits", "flow"),
    ultrasim_word_section(GlobalState, live_words, "ring word bits", "nic and 64 ring words"),
    ultrasim_word_section(GlobalState, slot_tags, "epoch and count", "delay-line slot"),
    ultrasim_word_section(GlobalState, slot_packets, "packet word", "delay-line record"),
    ultrasim_word_section(GlobalState, hold_frames, "arrival and resume", "link and frame"),
    ultrasim_word_section(GlobalState, queue_rows, "queue row word", "queue row"),
    ultrasim_word_section(GlobalState, queue_chunks, "chunk", "switch port and chunk slot"),
    ultrasim_word_section(GlobalState, queue_pool, "free chunk bits", "switch node and word"),
    ultrasim_word_section(GlobalState, control_rows, "queue row word", "control row"),
    ultrasim_word_section(GlobalState, control_chunks, "chunk", "nic and chunk slot"),
    ultrasim_word_section(GlobalState, control_pool, "free chunk bits", "word"),
    ultrasim_word_section(GlobalState, inbox_rows, "inbox row word", "inbox row"),
    ultrasim_word_section(GlobalState, inbox_cursors, "rows taken", "node"),
    ultrasim_word_section(GlobalState, demux_counts, "count", "switch port and run"),
    ultrasim_word_section(GlobalState, nic_list, "nic", "nic"),
    ultrasim_word_section(GlobalState, nic_block_counts, "count", "block"),
    ultrasim_word_section(GlobalState, wide_ports, "link", "switch port"),
    ultrasim_word_section(GlobalState, wide_counts, "count", "list"),
    ultrasim_word_section(GlobalState, wide_quanta, "epoch + 1", "link"),
    ultrasim_section(GlobalState, pfc_books, PfcBooks, "link"),
    ultrasim_section(GlobalState, pfc_events, PfcEvent, "metered link and event"),
    ultrasim_word_section(GlobalState, pfc_chunks, "pool chunk", "metered link and chunk"),
    ultrasim_word_section(GlobalState, pfc_pools, "chunks taken", "node pool"),
    ultrasim_word_section(GlobalState, operation_predecessors_left, "count", "operation"),
    ultrasim_word_section(GlobalState, operation_release_ns, "ns", "operation"),
    ultrasim_word_section(GlobalState, operation_wait_joins_left, "count", "operation"),
    ultrasim_word_section(GlobalState, operation_wait_join_ns, "ns", "operation"),
    ultrasim_word_section(GlobalState, operation_outputs_left, "count", "operation"),
    ultrasim_word_section(GlobalState, operation_output_ns, "ns", "operation"),
    ultrasim_word_section(GlobalState, peer_flags, "generation", "gpu"),
    ultrasim_word_section(GlobalState, slot_spills, "chunk", "delay-line slot"),
    ultrasim_word_section(GlobalState, spill_next, "chunk", "spill chunk"),
    ultrasim_word_section(GlobalState, spill_pool, "free chunk bits", "workload, reader part and word"),
    ultrasim_word_section(GlobalState, spill_packets, "packet word", "spilled record"),
};
constexpr Section result_sections[] = {
    ultrasim_section(SimResult, run, RunResult, "workload"),
    ultrasim_section(SimResult, flows, FlowResult, "flow"),
    ultrasim_section(SimResult, operations, OperationResult, "operation"),
    ultrasim_word_section(SimResult, packet_rtt_ns, "ns", "packet"),
    ultrasim_word_section(SimResult, phase_ns, "ns", "phase"),
    ultrasim_word_section(SimResult, pass_histogram, "count", "passes"),
};
constexpr Layer layers[] = {
    ultrasim_layer(SimImage, "sim_image", "sim_image", sim_image_sections),
    ultrasim_layer(GlobalState, "global_state", "state", global_state_sections),
    ultrasim_layer(SimResult, "result", "result", result_sections),
};
constexpr const char* header_view = "SimImageHeader";
constexpr const char* header_symbol = "header";

// What only debug keeps: the per-packet round trip, placed at nothing in normal.
constexpr const char* debug_only_sections[] = {"result.packet_rtt_ns"};

constexpr bool fields_tile(const Field* fields, size_t count, int64_t words) {
  int64_t word = 0;
  for (size_t index = 0; index < count; ++index) {
    if (fields[index].first_word != word) {
      return false;
    }
    word += fields[index].words;
  }
  return word == words;
}

constexpr bool records_tile() {
  for (const Record& record : records) {
    if (!fields_tile(record.fields, record.count, record.words)) {
      return false;
    }
  }
  return true;
}

constexpr bool layers_tile() {
  for (const Layer& layer : layers) {
    for (size_t index = 0; index < layer.count; ++index) {
      const Section& section = layer.sections[index];
      if (section.place != static_cast<int64_t>(index) || !section.typed) {
        return false;
      }
    }
    if (static_cast<int64_t>(16 * layer.count) != layer.view_bytes) {
      return false;
    }
  }
  return true;
}

static_assert(fields_tile(header_fields, std::size(header_fields), sizeof(SimImageHeader) / 8),
              "the header's table does not tile SimImageHeader");
static_assert(records_tile(), "a record's table does not tile its struct");
static_assert(layers_tile(), "a memory's sections do not tile its view");

}  // namespace mega::described

#endif
