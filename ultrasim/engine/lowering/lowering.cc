// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The lowering: an `OpGraph`'s bytes, the fabric's columns and the declared
// placement in, the program's columns, its routes and its interleaved rows out.
// The result lives in one `Lowering` the caller holds by handle and reads
// section by section: the traversal over nine million flows and thirty-seven
// million hops is too expensive to run a second time only to size its own
// output, which is what a two-pass entry would ask for.
//
// Built out of band by `python -m ultrasim.build` and reached through ctypes.

#include "lowering.h"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lowering {

namespace {

// A ring's steps to one peer ride one connection, as NCCL holds one connection
// per peer per channel, so they leave in release order one at a time. It is a
// fact of NCCL's transport and not of a workload, so no input sets it. The
// kernel reads it as one header word rather than a word a flow, which a
// 2,048-rank step would pay nearly two hundred million times.
constexpr int64_t STEPS_RIDE_ONE_PEER_CONNECTION = 1;

bool lower_workload(Lowering& out, const uint8_t* op_graph_bytes,
                    int64_t op_graph_length, const int64_t* placement,
                    int64_t placement_count, const int64_t* same_server_ns,
                    const int64_t* across_servers_ns,
                    const int64_t* base_same_server_ns,
                    const int64_t* base_across_servers_ns,
                    const int64_t* direct_same_server_ns,
                    const int64_t* direct_across_servers_ns,
                    const NcclTuner& tuner, const CollectiveTable& vllm_table,
                    const int64_t* protocol_max_bytes, int64_t membus_tick_ns) {
  OpGraph graph;
  if (!decode_op_graph(op_graph_bytes, op_graph_length, graph, &out.failure)) {
    return false;
  }
  out.world_size = graph.rank_count;
  if (out.world_size < 2) {
    return out.refuse(RAISE_PROGRAM_ERROR,
                      "UltraSim requires at least two ranks");
  }
  const std::vector<int64_t> rank_servers(placement,
                                          placement + placement_count);
  out.rank_servers = rank_servers;

  std::vector<int64_t> operation_indices;
  lower_operations(out, graph, &operation_indices);
  std::vector<CollectiveDeclaration> collectives;
  lower_collectives(graph, operation_indices, &collectives);
  lower_matched_flows(out, graph, operation_indices, rank_servers,
                      direct_same_server_ns, direct_across_servers_ns,
                      protocol_max_bytes);
  graph = OpGraph();
  operation_indices.clear();
  operation_indices.shrink_to_fit();
  if (!apply_tuner(out, tuner, vllm_table, rank_servers, collectives)) {
    return false;
  }

  std::vector<CollectiveDeclaration> ring;
  std::vector<CollectiveDeclaration> direct;
  std::vector<CollectiveDeclaration> nvls;
  std::vector<CollectiveDeclaration> tree;
  if (!split_by_realization(out, collectives, rank_servers, tuner.channels,
                            &ring, &direct, &nvls, &tree)) {
    return false;
  }
  collectives.clear();
  collectives.shrink_to_fit();

  out.scopes.assign(1, 0);
  const int64_t matched = out.flow_count();
  std::vector<int64_t> starts;
  if (!lower_ring_flows(out, ring, rank_servers, same_server_ns,
                        across_servers_ns, base_same_server_ns,
                        base_across_servers_ns, protocol_max_bytes,
                        membus_tick_ns, &starts)) {
    return false;
  }
  for (const int64_t start : starts) {
    out.scopes.push_back(matched + start);
  }
  const int64_t after_ring = out.flow_count();
  starts.clear();
  if (!lower_direct_flows(out, direct, rank_servers, direct_same_server_ns,
                          direct_across_servers_ns, protocol_max_bytes,
                          membus_tick_ns, &starts)) {
    return false;
  }
  for (const int64_t start : starts) {
    out.scopes.push_back(after_ring + start);
  }
  const int64_t after_direct = out.flow_count();
  starts.clear();
  if (!lower_nvls_flows(out, nvls, tuner, membus_tick_ns, &starts)) {
    return false;
  }
  for (const int64_t start : starts) {
    out.scopes.push_back(after_direct + start);
  }
  const int64_t after_nvls = out.flow_count();
  starts.clear();
  if (!lower_tree_flows(out, tree, rank_servers, membus_tick_ns, &starts)) {
    return false;
  }
  for (const int64_t start : starts) {
    out.scopes.push_back(after_nvls + start);
  }
  restore_rank_major_order(out);

  // `_successor_table`: the predecessor lists inverted, by counting sort.
  const int64_t operation_count = out.operation_count();
  out.successor_offsets.assign(static_cast<size_t>(operation_count) + 1, 0);
  for (const int64_t predecessor : out.pred_indices) {
    ++out.successor_offsets[static_cast<size_t>(predecessor) + 1];
  }
  for (int64_t index = 0; index < operation_count; ++index) {
    out.successor_offsets[static_cast<size_t>(index) + 1] +=
        out.successor_offsets[static_cast<size_t>(index)];
  }
  out.successor_indices.resize(out.pred_indices.size());
  std::vector<int64_t> cursor(out.successor_offsets);
  for (int64_t index = 0; index < operation_count; ++index) {
    for (int64_t at = out.pred_offsets[static_cast<size_t>(index)];
         at < out.pred_offsets[static_cast<size_t>(index) + 1]; ++at) {
      const int64_t predecessor = out.pred_indices[static_cast<size_t>(at)];
      out.successor_indices[static_cast<size_t>(
          cursor[static_cast<size_t>(predecessor)]++)] = index;
    }
  }
  return true;
}

}  // namespace

// The source port every route is then hashed on, and
// `_refuse_shared_queue_pairs` with it. SimAI opens a flow on
// `portNumber[src][dst]++` counting from 10,000 (`entry.h:115`,
// `common.h:1021`), so a flow's port counts the flows its own rank pair opened
// before it; the count is taken in flow order, which is the order `SendFlow` is
// called for a pair. Those counts are consecutive inside a window, so the
// counter can only wrap onto a live queue pair -- two live flows of one rank
// pair answering to one `RdmaHw::GetQpKey` -- when a window opens more than
// `source_port_span` of one pair, and a window no longer than that span cannot.
bool assign_pair_flows(Lowering& out, int64_t source_port_base,
                       int64_t source_port_span) {
  const int64_t flow_count = out.flow_count();
  const int64_t world_size = out.rank_space();
  out.tf_pair_flow.assign(static_cast<size_t>(flow_count), 0);
  std::vector<int64_t> opened(static_cast<size_t>(world_size * world_size), 0);
  std::vector<int64_t> bounds(out.scopes);
  bounds.push_back(flow_count);
  std::unordered_map<int64_t, std::pair<int64_t, int64_t>> first_of_pair;
  for (size_t window = 0; window + 1 < bounds.size(); ++window) {
    const int64_t start = bounds[window];
    const int64_t end = bounds[window + 1];
    const bool can_wrap = end - start > source_port_span;
    first_of_pair.clear();
    for (int64_t index = start; index < end; ++index) {
      const int64_t pair =
          out.tf_source[static_cast<size_t>(index)] * world_size +
          out.tf_destination[static_cast<size_t>(index)];
      const int64_t flow = opened[static_cast<size_t>(pair)]++;
      out.tf_pair_flow[static_cast<size_t>(index)] = flow;
      if (!can_wrap) {
        continue;
      }
      const auto found =
          first_of_pair.emplace(pair, std::make_pair(flow, index));
      if (flow - found.first->second.first < source_port_span) {
        continue;
      }
      return out.refuse(
          RAISE_PROGRAM_ERROR,
          "flows " + std::to_string(found.first->second.second) + " and " +
              std::to_string(index) +
              " run between the same two ranks on source port " +
              std::to_string(source_port_base + flow % source_port_span) +
              " while both are live, so the reference gives them one queue "
              "pair");
    }
  }
  return true;
}

// One traversal lowers the program: its flows, routes, wait joins and the
// scalars the sim image reads.
bool lower_program(Lowering& out, const Fabric& fabric, const Config& config) {
  const int64_t flow_count = out.flow_count();
  const int64_t operation_count = out.operation_count();
  const int64_t fabric_nodes = flow_count ? fabric.node_count : 0;
  const int64_t link_count = flow_count ? fabric.link_count : 0;

  if (!refuse_malformed_declarations(out, fabric, link_count)) {
    return false;
  }
  if (!refuse_what_built_in_modules_do_not_run(out, config)) {
    return false;
  }

  if (flow_count) {
    if (!assign_pair_flows(out, config.source_port_base,
                           config.source_port_span)) {
      return false;
    }
    std::map<int64_t, std::vector<int64_t>> nic_links;
    if (!assign_nic_routes(out, fabric, config, &nic_links)) {
      return false;
    }
    const int64_t offender = traverse_routes(out, fabric, config, nic_links);
    if (offender) {
      const int64_t route = offender - 1;
      const int64_t flow = route / 2;
      int64_t from = out.tf_source[static_cast<size_t>(flow)];
      int64_t to = out.tf_destination[static_cast<size_t>(flow)];
      if (route % 2) {
        std::swap(from, to);
      }
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "the declared topology has no route " +
                            std::to_string(from) + "->" + std::to_string(to));
    }
    if (!refuse_unreleased_flows(out)) {
      return false;
    }
    // A queue pair paces at its own egress line rate, which is its route's
    // first hop, or below it at the bus bandwidth its tuned collective
    // declares.
    for (int64_t flow = 0; flow < flow_count; ++flow) {
      const int64_t line_rate =
          fabric.link_bandwidth[out.route_links[static_cast<size_t>(
              out.route_offsets[static_cast<size_t>(2 * flow)])]];
      int64_t& rate = out.tf_rate[static_cast<size_t>(flow)];
      rate = rate > 0 ? std::min(rate, line_rate) : line_rate;
    }
    if (config.has_congestion && !refuse_disagreeing_flow_rates(out, config)) {
      return false;
    }
  } else {
    out.route_offsets.clear();
    out.route_links.clear();
  }
  // The wait joins, inverted: a launch's own row names every wait its output
  // releases.
  out.waiter_offsets.assign(static_cast<size_t>(operation_count) + 1, 0);
  for (int64_t target : out.wait_indices) {
    ++out.waiter_offsets[static_cast<size_t>(target) + 1];
  }
  for (int64_t operation = 0; operation < operation_count; ++operation) {
    out.waiter_offsets[static_cast<size_t>(operation) + 1] +=
        out.waiter_offsets[static_cast<size_t>(operation)];
  }
  out.waiter_indices.resize(out.wait_indices.size());
  std::vector<int64_t> waiter_cursor = out.waiter_offsets;
  for (int64_t waiter = 0; waiter < operation_count; ++waiter) {
    const int64_t begin = out.wait_offsets[static_cast<size_t>(waiter)];
    const int64_t end = out.wait_offsets[static_cast<size_t>(waiter) + 1];
    for (int64_t cursor = begin; cursor < end; ++cursor) {
      const int64_t target = out.wait_indices[static_cast<size_t>(cursor)];
      out.waiter_indices[static_cast<size_t>(
          waiter_cursor[static_cast<size_t>(target)]++)] = waiter;
    }
  }

  out.predecessor_counts.assign(static_cast<size_t>(operation_count), 0);
  for (int64_t index = 0; index < operation_count; ++index) {
    out.predecessor_counts[static_cast<size_t>(index)] =
        out.pred_offsets[static_cast<size_t>(index) + 1] -
        out.pred_offsets[static_cast<size_t>(index)];
  }
  for (int64_t flow = 0; flow < flow_count; ++flow) {
    const int64_t completion = out.tf_completion[static_cast<size_t>(flow)];
    if (completion >= 0) {
      ++out.predecessor_counts[static_cast<size_t>(completion)];
    }
  }
  if (!refuse_dependency_cycles(out)) {
    return false;
  }

  int64_t data_packets = 0;
  for (int64_t flow = 0; flow < flow_count; ++flow) {
    const int64_t payload = out.tf_payload[static_cast<size_t>(flow)];
    data_packets +=
        (payload + config.payload_mtu_bytes - 1) / config.payload_mtu_bytes;
  }

  out.scalars = {
      2 * data_packets,
      fabric_nodes,
      flow_count,
      operation_count,
      STEPS_RIDE_ONE_PEER_CONNECTION,
      out.peer_connection_count,
      flow_count
          ? largest_pair_bdp_bytes(out.fabric_store, config.payload_mtu_bytes)
          : 0,
  };
  return true;
}

namespace {

// The program's columns, named so the caller reads one at a time rather than
// passing two dozen buffers into an entry that would have to traverse twice to
// size them.
const std::vector<int64_t>* section_values(const Lowering& lowering,
                                           int64_t section) {
  switch (section) {
    case 0:
      return &lowering.op_rank;
    case 1:
      return &lowering.op_position;
    case 2:
      return &lowering.op_duration_ns;
    case 3:
      return &lowering.op_kind;
    case 4:
      return &lowering.successor_offsets;
    case 5:
      return &lowering.successor_indices;
    case 6:
      return &lowering.wait_offsets;
    case 7:
      return &lowering.wait_indices;
    case 8:
      return &lowering.predecessor_counts;
    case 10:
      return &lowering.route_offsets;
    case 11:
      return &lowering.route_links;
    case 12:
      return &lowering.tuner_choices;
    case 14:
      return &lowering.scalars;
    case 16:
      return &lowering.fabric_store.node_kinds;
    case 17:
      return &lowering.fabric_store.switch_memory;
    case 18:
      return &lowering.fabric_store.nexthop_offsets;
    case 19:
      return &lowering.fabric_store.nexthop_links;
    case 20:
      return &lowering.waiter_offsets;
    case 21:
      return &lowering.waiter_indices;
    case 22:
      return &lowering.tf_queued_on_connection;
    case 23:
      return &lowering.tf_fill;
    case 24:
      return &lowering.fabric_store.does_node_mark_ecn;
    case 25:
      return &lowering.fabric_store.does_node_send_pfc;
    case 26:
      return &lowering.fabric_store.can_node_be_spine;
    default:
      return nullptr;
  }
}

constexpr int64_t SECTION_FLOW_FIELDS = 9;
// `DirectedLinkDeclaration`'s fields: the two nodes a directed link crosses,
// its wire, the gap the configuration gave it, and the physical link it is one
// end of.
constexpr int64_t SECTION_LINK_FIELDS = 15;
constexpr int64_t LINK_FIELD_COUNT = 6;

}  // namespace

}  // namespace lowering

using namespace lowering;

// An `OpGraph`'s bytes, the declared placement and NCCL's launch latencies in;
// the operation graph and the flows every collective realization lowers to,
// held under the returned handle. Returns 0 on refusal, with `status[0]` naming
// the exception Python raises and `error_text` carrying its message.
extern "C" int64_t ultrasim_lower_workload(
    const uint8_t* op_graph_bytes, int64_t op_graph_length,
    const int64_t* placement, int64_t placement_count,
    const int64_t* same_server_ns, const int64_t* across_servers_ns,
    const int64_t* base_same_server_ns, const int64_t* base_across_servers_ns,
    const int64_t* direct_same_server_ns,
    const int64_t* direct_across_servers_ns, const int64_t* tuner_words,
    int64_t tuner_word_count, const double* nccl_rows, int64_t nccl_row_count,
    const double* vllm_rows, int64_t vllm_row_count,
    const int64_t* protocol_max_bytes, int64_t membus_tick_ns, int64_t* status,
    uint8_t* error_text, int64_t error_capacity_bytes) {
  Lowering* lowering = new Lowering();
  const NcclTuner tuner = decode_tuner(tuner_words, tuner_word_count, nccl_rows,
                                       nccl_row_count, membus_tick_ns);
  const CollectiveTable vllm_table =
      read_collective_table(vllm_rows, vllm_row_count);
  int64_t tuned_step_ns[3];
  int64_t tuned_base_ns[3];
  if (tuner.declared && !tuner.ring_rows_declared) {
    ring_rows_from_tables(tuner, tuned_step_ns, tuned_base_ns);
    same_server_ns = tuned_step_ns;
    base_same_server_ns = tuned_base_ns;
  }
  if (!lower_workload(*lowering, op_graph_bytes, op_graph_length, placement,
                      placement_count, same_server_ns, across_servers_ns,
                      base_same_server_ns, base_across_servers_ns,
                      direct_same_server_ns, direct_across_servers_ns, tuner,
                      vllm_table, protocol_max_bytes, membus_tick_ns)) {
    report(lowering->failure, status, error_text, error_capacity_bytes);
    delete lowering;
    return 0;
  }
  status[0] = 0;
  return reinterpret_cast<int64_t>(lowering);
}

// The declared physical topology in; the directed links, the node table, the
// next-hop rows every route hashes over and `SwitchMmu`'s books, added to the
// same handle. `settings` is the scalar block `library.FABRIC_SETTINGS` names.
extern "C" int64_t ultrasim_lower_fabric(
    int64_t handle, const int64_t* link_source_id,
    const int64_t* link_destination_id, const int64_t* link_bandwidth,
    const int64_t* link_wire_delay_ns, const int64_t* link_scale_up,
    int64_t link_count, const int64_t* node_id, const int64_t* node_kind,
    const int64_t* does_node_mark_ecn, const int64_t* does_node_send_pfc,
    const int64_t* can_node_be_spine, int64_t node_count,
    const int64_t* rank_node_id, const int64_t* rank_server, int64_t world_size,
    const int64_t* settings, int64_t* status, uint8_t* error_text,
    int64_t error_capacity_bytes) {
  Lowering& lowering = *reinterpret_cast<Lowering*>(handle);
  Topology topology;
  topology.link_source_id = link_source_id;
  topology.link_destination_id = link_destination_id;
  topology.link_bandwidth = link_bandwidth;
  topology.link_wire_delay_ns = link_wire_delay_ns;
  topology.link_scale_up = link_scale_up;
  topology.link_count = link_count;
  topology.node_id = node_id;
  topology.node_kind = node_kind;
  topology.does_node_mark_ecn = does_node_mark_ecn;
  topology.does_node_send_pfc = does_node_send_pfc;
  topology.can_node_be_spine = can_node_be_spine;
  topology.node_count = node_count;
  topology.rank_node_id = rank_node_id;
  topology.rank_server = rank_server;
  topology.world_size = world_size;
  FabricSettings fabric_settings;
  fabric_settings.interframe_gap_ns = settings[0];
  fabric_settings.pfc_enabled = settings[1];
  fabric_settings.switch_buffer_bytes = settings[2];
  fabric_settings.switch_reserve_bytes = settings[3];
  fabric_settings.pfc_threshold_shift = settings[4];
  if (!build_fabric(lowering, topology, fabric_settings)) {
    report(lowering.failure, status, error_text, error_capacity_bytes);
    return -1;
  }
  status[0] = 0;
  return 0;
}

// The transport settings in; the routes, the pacing, the closed-form
// classification and everything the sizing traversal counts, added to the same
// handle. `settings` is the scalar block `library.LOWER_SETTINGS` names.
extern "C" int64_t ultrasim_lower_program(int64_t handle,
                                          const int64_t* settings,
                                          int64_t* status, uint8_t* error_text,
                                          int64_t error_capacity_bytes) {
  Lowering& lowering = *reinterpret_cast<Lowering*>(handle);
  const Fabric fabric = fabric_view(lowering);
  Config config;
  config.payload_mtu_bytes = settings[0];
  config.data_header_bytes = settings[1];
  config.ack_wire_bytes = settings[2];
  config.source_port_base = settings[3];
  config.source_port_span = settings[4];
  config.destination_port_base = settings[5];
  config.address_base = settings[6];
  config.address_stride = settings[7];
  config.has_congestion = settings[8];
  config.long_lived_flows = settings[9];
  config.rows_per_flow = settings[10];
  config.timers_per_arming = settings[11];
  config.minimum_rate_bps = settings[12];
  config.pfc_enabled = settings[13];
  config.pause_wire_bytes = settings[14];
  if (!lower_program(lowering, fabric, config)) {
    report(lowering.failure, status, error_text, error_capacity_bytes);
    return -1;
  }
  status[0] = 0;
  return 0;
}

// NCCL's network device choice by rank, before `ultrasim_lower_program`:
// `pix[r]` 1 where rank r's GPU has a PIX NIC of its own, `home[r]` the rank on
// r's server whose NIC NCCL gives r when no PXN peer proxies it
// (`assign_nic_routes`).
// `staged_bps[k]` is the wire rate of collective kind k's flows with no
// GPUDirect RDMA at one end (`nic_staged_bps`), `staged_count` entries.
extern "C" int64_t ultrasim_set_nic_plan(
    int64_t handle, const int64_t* pix, const int64_t* home, int64_t count,
    const int64_t* staged_bps, int64_t staged_count, const int64_t* p2p,
    int64_t p2p_count, int64_t is_pxn_disabled, int64_t* status,
    uint8_t* error_text, int64_t error_capacity_bytes) {
  Lowering& lowering = *reinterpret_cast<Lowering*>(handle);
  if (count != lowering.world_size) {
    lowering.refuse(RAISE_VALUE_ERROR, "the NIC plan names " +
                                           std::to_string(count) +
                                           " ranks, but the workload has " +
                                           std::to_string(lowering.world_size));
    report(lowering.failure, status, error_text, error_capacity_bytes);
    return -1;
  }
  for (int64_t rank = 0; rank < count; ++rank) {
    const int64_t at = home[rank];
    const bool placed = !lowering.rank_servers.empty();
    if (at < 0 || at >= count ||
        (placed && lowering.rank_servers[static_cast<size_t>(at)] !=
                       lowering.rank_servers[static_cast<size_t>(rank)]) ||
        (pix[rank] != 0 && at != rank)) {
      lowering.refuse(RAISE_VALUE_ERROR,
                      "rank " + std::to_string(rank) + "'s NIC home " +
                          std::to_string(at) +
                          " is not a rank of its server (a PIX rank is its "
                          "own home)");
      report(lowering.failure, status, error_text, error_capacity_bytes);
      return -1;
    }
  }
  lowering.nic_pix.assign(pix, pix + count);
  lowering.nic_home.assign(home, home + count);
  lowering.nic_staged_bps.assign(staged_bps, staged_bps + staged_count);
  if (p2p_count != 0 && p2p_count != 4 * count) {
    lowering.refuse(RAISE_VALUE_ERROR, "the NIC plan's p2p table has " +
                                           std::to_string(p2p_count) +
                                           " entries, not 4 a rank");
    report(lowering.failure, status, error_text, error_capacity_bytes);
    return -1;
  }
  for (int64_t at = 0; at < p2p_count; ++at) {
    const int64_t rank = at / 4;
    const int64_t nic_rank = p2p[at];
    const bool first_of_arm = at % 2 == 0;
    if ((first_of_arm && nic_rank < 0) || nic_rank >= count ||
        (nic_rank >= 0 && !lowering.rank_servers.empty() &&
         lowering.rank_servers[static_cast<size_t>(nic_rank)] !=
             lowering.rank_servers[static_cast<size_t>(rank)]) ||
        (nic_rank >= 0 && pix[nic_rank] == 0)) {
      lowering.refuse(RAISE_VALUE_ERROR,
                      "rank " + std::to_string(rank) + "'s p2p NIC rank " +
                          std::to_string(nic_rank) +
                          " is not a PIX rank of its server");
      report(lowering.failure, status, error_text, error_capacity_bytes);
      return -1;
    }
  }
  lowering.nic_p2p.assign(p2p, p2p + p2p_count);
  lowering.is_nic_pxn_disabled = is_pxn_disabled;
  status[0] = 0;
  return 0;
}

// How many int64 values one named column holds.
extern "C" int64_t ultrasim_lower_size(int64_t handle, int64_t section) {
  const Lowering& lowering = *reinterpret_cast<Lowering*>(handle);
  if (section == SECTION_FLOW_FIELDS) {
    return 11 * lowering.flow_count();
  }
  if (section == SECTION_LINK_FIELDS) {
    return LINK_FIELD_COUNT *
           static_cast<int64_t>(lowering.fabric_store.link_source.size());
  }
  const std::vector<int64_t>* values = section_values(lowering, section);
  return values == nullptr ? -1 : static_cast<int64_t>(values->size());
}

// One named column copied into the caller's buffer. Returns 0, or -1 when the
// buffer is short of what `ultrasim_lower_size` reports.
extern "C" int64_t ultrasim_lower_read(int64_t handle, int64_t section,
                                       int64_t* out, int64_t capacity) {
  const Lowering& lowering = *reinterpret_cast<Lowering*>(handle);
  if (section == SECTION_FLOW_FIELDS) {
    const int64_t count = lowering.flow_count();
    if (capacity < 11 * count) {
      return -1;
    }
    const std::vector<int64_t>* columns[11] = {
        &lowering.tf_source,     &lowering.tf_destination,
        &lowering.tf_payload,    &lowering.tf_rate,
        &lowering.tf_release,    &lowering.tf_completion,
        &lowering.tf_successor,  &lowering.tf_output,
        &lowering.tf_latency_ns, &lowering.tf_connection,
        &lowering.tf_sent};
    for (int64_t column = 0; column < 11; ++column) {
      copy_words(out + column * count, columns[column]->data(), count);
    }
    return 0;
  }
  if (section == SECTION_LINK_FIELDS) {
    const FabricStore& store = lowering.fabric_store;
    const int64_t count = static_cast<int64_t>(store.link_source.size());
    if (capacity < LINK_FIELD_COUNT * count) {
      return -1;
    }
    const std::vector<int64_t>* columns[LINK_FIELD_COUNT] = {
        &store.link_source,    &store.link_destination,
        &store.link_bandwidth, &store.link_wire_delay_ns,
        &store.link_gap,       &store.link_physical};
    for (int64_t column = 0; column < LINK_FIELD_COUNT; ++column) {
      copy_words(out + column * count, columns[column]->data(), count);
    }
    return 0;
  }
  const std::vector<int64_t>* values = section_values(lowering, section);
  if (values == nullptr || capacity < static_cast<int64_t>(values->size())) {
    return -1;
  }
  copy_words(out, values->data(), static_cast<int64_t>(values->size()));
  return 0;
}

// Column-major words turned into the rows the arena carries. A row is a cache
// line or two, so filling the rows one field at a time dirties every line of
// them once per field; this writes each row once, and on every core.
extern "C" int64_t ultrasim_pack_rows(const int64_t* const* columns,
                                      int64_t field_count, int64_t count,
                                      int64_t* rows) {
  parallel_ranges(count, worker_count(count, 1 << 16),
                  [&](int64_t, int64_t begin, int64_t end) {
                    for (int64_t row = begin; row < end; ++row) {
                      int64_t* at = rows + row * field_count;
                      for (int64_t field = 0; field < field_count; ++field) {
                        at[field] = columns[field][row];
                      }
                    }
                  });
  return 0;
}

extern "C" void ultrasim_lower_free(int64_t handle) {
  delete reinterpret_cast<Lowering*>(handle);
}

// The queue-pair refusal on its own flow columns, so the scenario that provokes
// it needs no workload to lower. Returns 0, or -1 with the refusal's message;
// the lowering runs the same check over the flows it built.
extern "C" int64_t ultrasim_refuse_shared_queue_pairs(
    const int64_t* flow_source, const int64_t* flow_destination,
    int64_t flow_count, const int64_t* scopes, int64_t scope_count,
    int64_t world_size, int64_t source_port_base, int64_t source_port_span,
    int64_t* status, uint8_t* error_text, int64_t error_capacity_bytes) {
  Lowering lowering;
  lowering.world_size = world_size;
  lowering.tf_source.assign(flow_source, flow_source + flow_count);
  lowering.tf_destination.assign(flow_destination,
                                 flow_destination + flow_count);
  lowering.scopes.assign(scopes, scopes + scope_count);
  if (!assign_pair_flows(lowering, source_port_base, source_port_span)) {
    report(lowering.failure, status, error_text, error_capacity_bytes);
    return -1;
  }
  status[0] = 0;
  return 0;
}
