// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// What the lowering's files share: the `Lowering` a handle holds, the fabric's
// views and each stage's entry. Private to the library; `engine.h` holds what
// the other files of the library read.

#pragma once

#include "engine.h"

namespace lowering {

constexpr int64_t OP_COMPUTE = 1;
constexpr int64_t OP_COLLECTIVE_WAIT = 5;
// One host operation: a compute operation on the host, lasting its time.
constexpr int64_t OP_HOST = 8;

// The operation kind that launches a collective of `kind` (`COLLECTIVE_*`).
inline int64_t launch_kind(int64_t kind) {
  switch (kind) {
    case COLLECTIVE_ALL_REDUCE:
      return 2;
    case COLLECTIVE_ALL_GATHER:
      return 3;
    case COLLECTIVE_REDUCE_SCATTER:
      return 4;
    case COLLECTIVE_ALL_TO_ALL:
      return 6;
    default:
      return 7;
  }
}

// An operation of the program, named by its rank and its position in that
// rank's operation list.
inline std::string position_repr(int64_t rank, int64_t position) {
  return "(rank " + std::to_string(rank) + ", position " +
         std::to_string(position) + ")";
}

// A Chakra node, named by its rank and its node id.
inline std::string operation_repr(int64_t rank, int64_t node_id) {
  return "OperationId(rank=" + std::to_string(rank) +
         ", node_id=" + std::to_string(node_id) + ")";
}

inline std::string tuple_repr(const std::vector<int64_t>& values) {
  if (values.empty()) {
    return "()";
  }
  std::string text = "(";
  for (size_t index = 0; index < values.size(); ++index) {
    text += std::to_string(values[index]);
    if (index + 1 < values.size()) {
      text += ", ";
    }
  }
  return text + (values.size() == 1 ? ",)" : ")");
}

inline std::string list_repr(const std::vector<int64_t>& values) {
  std::string text = "[";
  for (size_t index = 0; index < values.size(); ++index) {
    text += std::to_string(values[index]);
    if (index + 1 < values.size()) {
      text += ", ";
    }
  }
  return text + "]";
}

// The fabric the library lowers the declared topology into: one directed link a
// wire end, the node table the routes hash over, and `SwitchMmu`'s per-port
// books. The next-hop rows are what a 2,048-rank all-to-all pays for -- four
// million rank pairs asking the same question of the same destination -- so
// they are built once a destination here rather than once a pair.
struct FabricStore {
  std::vector<int64_t> link_source, link_destination, link_bandwidth;
  std::vector<int64_t> link_wire_delay_ns, link_gap, link_scale_up,
      link_physical;
  std::vector<int64_t> node_kinds;
  // What each node's type declares, 0 or 1 a node.
  std::vector<int64_t> does_node_mark_ecn, does_node_send_pfc;
  std::vector<int64_t> can_node_be_spine;
  std::vector<int64_t> nexthop_offsets, nexthop_links;
  // Per link the headroom and the threshold shift, then per node the shared
  // budget, or empty where the scenario leaves `QbbEnabled` clear.
  std::vector<int64_t> switch_memory;
  int64_t node_count = 0;
  int64_t rank_count = 0;
};

struct Lowering {
  Failure failure;
  int64_t world_size = 0;

  std::vector<int64_t> op_rank, op_position, op_duration_ns, op_kind;
  std::vector<int64_t> pred_offsets, pred_indices;
  std::vector<int64_t> successor_offsets, successor_indices;
  std::vector<int64_t> wait_offsets, wait_indices;
  // The same joins read from the other end: the waits each collective launch
  // releases when its output is ready.
  std::vector<int64_t> waiter_offsets, waiter_indices;
  std::vector<int64_t> predecessor_counts;

  std::vector<int64_t> tf_source, tf_destination, tf_payload, tf_rate;
  std::vector<int64_t> tf_release, tf_completion, tf_successor, tf_output,
      tf_latency_ns;
  // The source rank's launch, whose wait also counts this flow's last packet
  // leaving the NIC: SimAI's `NcclFlowModel::iteratable` holds a rank on its
  // sends as well as its receives.
  std::vector<int64_t> tf_sent;
  // How many flows a flow's own rank pair opened before it, which is what
  // SimAI's `portNumber[src][dst]++` counts and what its source port carries.
  std::vector<int64_t> tf_pair_flow;
  // The peer connection each flow rides, numbered per program over the
  // (source rank, destination rank, channel) triple SimAI's `peer_wating_tasks`
  // keys on. A flow that is not a ring step rides none and carries -1.
  std::vector<int64_t> tf_connection;
  // 1 where the flow queues on its peer connection's one NIC ring entry: a
  // broadcast's chunk chains, pipelined over one connection, and an NVLS
  // participant's inbound chunks; 0 elsewhere.
  std::vector<int64_t> tf_queued_on_connection;
  // The rate each flow's source fills its NIC queue at, where something before
  // the NIC holds it (a GPU staging through host memory); 0 for none, and empty
  // when no flow has one. The NIC sends a filled packet at its own pace, and
  // one not yet filled waits for it, so a flow that loses its turn catches up.
  std::vector<int64_t> tf_fill;
  int64_t peer_connection_count = 0;
  std::vector<int64_t> scopes;
  // Each ring or direct collective's flows and its participants: (first flow,
  // end flow, index into `flow_groups`, collective kind, 1 for a direct
  // realization), for the NIC routes (`assign_nic_routes`).
  std::vector<std::array<int64_t, 5>> flow_group_ranges;
  std::vector<std::vector<int64_t>> flow_groups;
  // Each rank's server, as the workload placed it.
  std::vector<int64_t> rank_servers;
  // NCCL's network device choice by rank (`ultrasim_set_nic_plan`), empty when
  // the machine declares none: `nic_pix` 1 where the GPU has a PIX NIC of its
  // own, `nic_home` the rank whose NIC NCCL gives the GPU when no PXN peer
  // proxies it (the rank itself for a PIX GPU).
  std::vector<int64_t> nic_pix, nic_home;
  // The wire rate, by collective kind (index `COLLECTIVE_*`), of a flow with no
  // GPUDirect RDMA at one end: a member alone on its server whose GPU has no
  // PIX NIC stages its traffic through host memory. 0 where the machine
  // measured none.
  std::vector<int64_t> nic_staged_bps;
  // A direct all-to-all's NICs by rank, as NCCL's p2p transport picks them:
  // entries 4r, 4r + 1 the ranks whose NICs carry rank r's traffic with PXN
  // (by r's local index, on every server), 4r + 2, 4r + 3 those it sends and
  // receives by with PXN off; -1 past a rank's NICs, empty when the machine
  // measured none. `is_nic_pxn_disabled` is NCCL_PXN_DISABLE.
  std::vector<int64_t> nic_p2p;
  int64_t is_nic_pxn_disabled = 0;
  // NCCL's tuner's choice, a row a collective (kind, bytes, participants,
  // algorithm, protocol, realization); empty when the config declares no tuner.
  std::vector<int64_t> tuner_choices;
  // NVLS's virtual host NICs: entry k is the participant rank whose virtual NIC
  // is rank `world_size + k`; `build_fabric` links each to that participant's
  // switch. Empty when no collective lowers as NVLS, so every other program's
  // fabric is unchanged.
  std::vector<int64_t> nvls_virtual_participants;
  // Entry k is the largest participant count of virtual NIC k's collectives.
  std::vector<int64_t> nvls_virtual_participant_counts;

  FabricStore fabric_store;

  std::vector<int64_t> route_offsets, route_links;
  std::vector<int64_t> scalars;

  int64_t flow_count() const { return static_cast<int64_t>(tf_source.size()); }
  int64_t operation_count() const {
    return static_cast<int64_t>(op_rank.size());
  }
  // The ranks a flow may name: the declared world and NVLS's virtual NICs after
  // it.
  int64_t rank_space() const {
    return world_size + static_cast<int64_t>(nvls_virtual_participants.size());
  }

  bool refuse(int64_t kind, std::string text) {
    failure.kind = kind;
    failure.text = std::move(text);
    return false;
  }
};

struct Fabric {
  const int64_t* link_source = nullptr;
  const int64_t* link_destination = nullptr;
  const int64_t* link_bandwidth = nullptr;
  const int64_t* link_wire_delay_ns = nullptr;
  const int64_t* link_gap = nullptr;
  const int64_t* link_scale_up = nullptr;
  int64_t link_count = 0;
  const int64_t* does_node_mark_ecn = nullptr;
  const int64_t* does_node_send_pfc = nullptr;
  const int64_t* can_node_be_spine = nullptr;
  const int64_t* node_kinds = nullptr;
  int64_t node_count = 0;
  const int64_t* nexthop_offsets = nullptr;
  const int64_t* nexthop_links = nullptr;
  int64_t rank_count = 0;
};

struct Config {
  int64_t payload_mtu_bytes = 0;
  int64_t data_header_bytes = 0;
  int64_t ack_wire_bytes = 0;
  int64_t source_port_base = 0;
  int64_t source_port_span = 0;
  int64_t destination_port_base = 0;
  int64_t address_base = 0;
  int64_t address_stride = 0;
  int64_t has_congestion = 0;
  int64_t long_lived_flows = 0;
  int64_t rows_per_flow = 0;
  int64_t timers_per_arming = 0;
  int64_t minimum_rate_bps = 0;
  // `QbbEnabled`, and the bytes `SendPfc`'s frame stands on a wire for. Both
  // are read only where the pause channels below are declared.
  int64_t pfc_enabled = 0;
  int64_t pause_wire_bytes = 0;
};

// The declared physical topology as the caller marshals it: one row a physical
// link, one a declared node, and each rank's node and server.
struct Topology {
  const int64_t* link_source_id = nullptr;
  const int64_t* link_destination_id = nullptr;
  const int64_t* link_bandwidth = nullptr;
  const int64_t* link_wire_delay_ns = nullptr;
  const int64_t* link_scale_up = nullptr;
  int64_t link_count = 0;
  const int64_t* node_id = nullptr;
  const int64_t* node_kind = nullptr;
  const int64_t* does_node_mark_ecn = nullptr;
  const int64_t* does_node_send_pfc = nullptr;
  const int64_t* can_node_be_spine = nullptr;
  int64_t node_count = 0;
  const int64_t* rank_node_id = nullptr;
  const int64_t* rank_server = nullptr;
  int64_t world_size = 0;
};

// `ultrasim_lower_fabric`'s scalar block.
struct FabricSettings {
  int64_t interframe_gap_ns = 0;
  int64_t pfc_enabled = 0;
  int64_t switch_buffer_bytes = 0;
  int64_t switch_reserve_bytes = 0;
  int64_t pfc_threshold_shift = 0;
};

// operation_lowering.cc
void lower_operations(Lowering& out, const OpGraph& graph,
                      std::vector<int64_t>* operation_indices);

// flow_generation.cc
void lower_collectives(const OpGraph& graph,
                       const std::vector<int64_t>& operation_indices,
                       std::vector<CollectiveDeclaration>* collectives);
void lower_matched_flows(Lowering& out, const OpGraph& graph,
                         const std::vector<int64_t>& operation_indices,
                         const std::vector<int64_t>& rank_servers,
                         const int64_t* same_server_ns,
                         const int64_t* across_servers_ns,
                         const int64_t* protocol_max_bytes);
bool lower_ring_flows(
    Lowering& out, const std::vector<CollectiveDeclaration>& collectives,
    const std::vector<int64_t>& rank_servers, const int64_t* same_server_ns,
    const int64_t* across_servers_ns, const int64_t* base_same_server_ns,
    const int64_t* base_across_servers_ns, const int64_t* protocol_max_bytes,
    int64_t membus_tick_ns, std::vector<int64_t>* starts);
bool lower_direct_flows(Lowering& out,
                        const std::vector<CollectiveDeclaration>& collectives,
                        const std::vector<int64_t>& rank_servers,
                        const int64_t* same_server_ns,
                        const int64_t* across_servers_ns,
                        const int64_t* protocol_max_bytes,
                        int64_t membus_tick_ns, std::vector<int64_t>* starts);
bool apply_tuner(Lowering& out, const NcclTuner& tuner,
                 const CollectiveTable& vllm_table,
                 const std::vector<int64_t>& rank_servers,
                 std::vector<CollectiveDeclaration>& collectives);
bool lower_nvls_flows(Lowering& out,
                      const std::vector<CollectiveDeclaration>& collectives,
                      const NcclTuner& tuner, int64_t membus_tick_ns,
                      std::vector<int64_t>* starts);
bool lower_tree_flows(Lowering& out,
                      const std::vector<CollectiveDeclaration>& collectives,
                      const std::vector<int64_t>& rank_servers,
                      int64_t membus_tick_ns, std::vector<int64_t>* starts);
void restore_rank_major_order(Lowering& out);
bool split_by_realization(Lowering& out,
                          const std::vector<CollectiveDeclaration>& collectives,
                          const std::vector<int64_t>& rank_servers,
                          int64_t nvls_channels,
                          std::vector<CollectiveDeclaration>* ring,
                          std::vector<CollectiveDeclaration>* direct,
                          std::vector<CollectiveDeclaration>* nvls,
                          std::vector<CollectiveDeclaration>* tree);

// fabric_build.cc
bool build_fabric(Lowering& out, const Topology& declared,
                  const FabricSettings& settings);
Fabric fabric_view(const Lowering& out);
int64_t largest_pair_bdp_bytes(const FabricStore& fabric,
                               int64_t payload_mtu_bytes);

// flow_routing.cc
int64_t traverse_routes(
    Lowering& out, const Fabric& fabric, const Config& config,
    const std::map<int64_t, std::vector<int64_t>>& nic_links);
bool assign_nic_routes(Lowering& out, const Fabric& fabric,
                       const Config& config,
                       std::map<int64_t, std::vector<int64_t>>* nic_links);

// program_validation.cc
bool refuse_unreleased_flows(Lowering& out);
bool refuse_dependency_cycles(Lowering& out);
bool refuse_malformed_declarations(Lowering& out, const Fabric& fabric,
                                   int64_t link_count);
bool refuse_disagreeing_flow_rates(Lowering& out, const Config& config);
bool refuse_what_built_in_modules_do_not_run(Lowering& out,
                                             const Config& config);

}  // namespace lowering
