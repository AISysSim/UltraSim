// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The fabric's build: the declared topology lowered to directed links and the
// next-hop rows every destination's routes are read off.

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "lowering.h"

namespace lowering {

namespace {

// One destination rank's rows of `SwitchNode::m_rtTable`, and the refusal the
// traversal that built them raised. `begin` carries one more offset than `node`
// has rows.
struct DestinationRows {
  std::vector<int64_t> node;
  std::vector<int64_t> begin{0};
  std::vector<int64_t> links;
  int64_t refused_kind = 0;
  std::string refused_text;

  void refuse(int64_t kind, std::string text) {
    refused_kind = kind;
    refused_text = std::move(text);
  }
};

// Scratch one worker reuses across the destinations it visits.
struct TraversalScratch {
  std::vector<int64_t> distance;
  std::vector<int64_t> queue;
  std::vector<int64_t> reached;
  std::vector<int64_t> row_of_slot;
  std::vector<char> queued;
  std::vector<char> is_source;
  std::vector<int64_t> candidates;

  explicit TraversalScratch(int64_t slots)
      : distance(static_cast<size_t>(slots)),
        row_of_slot(static_cast<size_t>(slots)),
        queued(static_cast<size_t>(slots)),
        is_source(static_cast<size_t>(slots)) {}
};

// Every node an equal-cost path towards `destination_rank` can reach from one
// of `sources`, and the egress links it offers there. Restricting the search to
// one tier is `RdmaHw::GetNicIdxOfQp`'s rule -- the NVSwitch table serves a
// co-resident pair and the fabric table every other -- and a node off the
// default route still needs a row, because the reference hashes over what its
// table holds.
//
// The rows depend on the destination and the tier alone, so one traversal
// answers every source that shares them. Traversing them once a (source,
// destination) pair is what made a 2,048 rank all-to-all's four million pairs
// too slow.
void traverse_destination_tier(
    const Topology& topology,
    const std::vector<std::vector<std::pair<int64_t, int64_t>>>& adjacency,
    const std::vector<int64_t>& index_of_slot,
    const std::vector<int64_t>& rank_of_slot,
    const std::vector<int64_t>& sources, int64_t destination_rank,
    int64_t destination_slot, bool scale_up, TraversalScratch& scratch,
    DestinationRows& rows) {
  std::vector<int64_t>& distance = scratch.distance;
  std::fill(distance.begin(), distance.end(), -1);
  distance[static_cast<size_t>(destination_slot)] = 0;
  scratch.queue.assign(1, destination_slot);
  for (size_t at = 0; at < scratch.queue.size(); ++at) {
    const int64_t current = scratch.queue[at];
    for (const auto& edge : adjacency[static_cast<size_t>(current)]) {
      if ((topology.link_scale_up[edge.second] != 0) != scale_up ||
          distance[static_cast<size_t>(edge.first)] >= 0) {
        continue;
      }
      distance[static_cast<size_t>(edge.first)] =
          distance[static_cast<size_t>(current)] + 1;
      scratch.queue.push_back(edge.first);
    }
  }

  std::fill(scratch.queued.begin(), scratch.queued.end(), 0);
  std::fill(scratch.is_source.begin(), scratch.is_source.end(), 0);
  scratch.reached.clear();
  for (const int64_t source : sources) {
    if (scratch.queued[static_cast<size_t>(source)]) {
      continue;
    }
    scratch.queued[static_cast<size_t>(source)] = 1;
    scratch.is_source[static_cast<size_t>(source)] = 1;
    scratch.reached.push_back(source);
  }
  for (size_t at = 0; at < scratch.reached.size(); ++at) {
    const int64_t slot = scratch.reached[at];
    if (slot == destination_slot) {
      continue;
    }
    const int64_t here = distance[static_cast<size_t>(slot)];
    if (here <= 0) {
      rows.refuse(RAISE_VALUE_ERROR,
                  "node " + std::to_string(topology.node_id[slot]) +
                      " cannot reach rank " + std::to_string(destination_rank));
      return;
    }
    scratch.candidates.clear();
    for (const auto& edge : adjacency[static_cast<size_t>(slot)]) {
      if ((topology.link_scale_up[edge.second] != 0) != scale_up ||
          distance[static_cast<size_t>(edge.first)] != here - 1) {
        continue;
      }
      // Both ends of a wire are separate entities, declared source end first,
      // so the link leaving this node is the even index where the node declared
      // the source.
      const bool leaves_source =
          topology.link_source_id[edge.second] == topology.node_id[slot];
      scratch.candidates.push_back(2 * edge.second + (leaves_source ? 0 : 1));
    }
    if (scratch.is_source[static_cast<size_t>(slot)] &&
        scratch.candidates.size() > 1) {
      rows.refuse(RAISE_VALUE_ERROR,
                  "rank " +
                      std::to_string(rank_of_slot[static_cast<size_t>(slot)]) +
                      " declares more than one egress towards rank " +
                      std::to_string(destination_rank) +
                      "; a NIC is chosen by `RdmaHw::GetNicIdxOfQp`, not by "
                      "the switch hash");
      return;
    }
    const int64_t existing = scratch.row_of_slot[static_cast<size_t>(slot)];
    if (existing >= 0) {
      const int64_t from = rows.begin[static_cast<size_t>(existing)];
      const int64_t to = rows.begin[static_cast<size_t>(existing) + 1];
      const bool agree =
          to - from == static_cast<int64_t>(scratch.candidates.size()) &&
          std::equal(rows.links.begin() + from, rows.links.begin() + to,
                     scratch.candidates.begin());
      if (!agree) {
        rows.refuse(RAISE_VALUE_ERROR,
                    "node " + std::to_string(topology.node_id[slot]) +
                        " reaches rank " + std::to_string(destination_rank) +
                        " over two different next-hop sets");
        return;
      }
    } else {
      scratch.row_of_slot[static_cast<size_t>(slot)] =
          static_cast<int64_t>(rows.node.size());
      rows.node.push_back(index_of_slot[static_cast<size_t>(slot)]);
      rows.links.insert(rows.links.end(), scratch.candidates.begin(),
                        scratch.candidates.end());
      rows.begin.push_back(static_cast<int64_t>(rows.links.size()));
    }
    for (const auto& edge : adjacency[static_cast<size_t>(slot)]) {
      if ((topology.link_scale_up[edge.second] != 0) != scale_up ||
          distance[static_cast<size_t>(edge.first)] != here - 1 ||
          scratch.queued[static_cast<size_t>(edge.first)]) {
        continue;
      }
      scratch.queued[static_cast<size_t>(edge.first)] = 1;
      scratch.reached.push_back(edge.first);
    }
  }
}

// `SwitchMmu`'s per-port books, kept for a node that sends PFC.
// `common.h:861-868` gives a port three bandwidth-delay products of headroom
// and starts its threshold shift at the declared one, halving the rate until
// the port is no faster than a host NIC, which is the first rank's own port.
// NVLS's virtual links (physical index past the declared links) stand for the
// reduce engine, not a port.
void resolve_switch_memory(FabricStore& fabric, const FabricSettings& settings,
                           int64_t declared_link_count) {
  const int64_t link_count = static_cast<int64_t>(fabric.link_source.size());
  if (!settings.pfc_enabled || link_count == 0) {
    return;
  }
  int64_t nic_rate_bps = 0;
  for (int64_t link = 0; link < link_count; ++link) {
    if (fabric.link_source[static_cast<size_t>(link)] == 0) {
      nic_rate_bps = fabric.link_bandwidth[static_cast<size_t>(link)];
      break;
    }
  }
  fabric.switch_memory.assign(
      static_cast<size_t>(2 * link_count + fabric.node_count), 0);
  int64_t* headroom_bytes = fabric.switch_memory.data();
  int64_t* shift = headroom_bytes + link_count;
  int64_t* budget = shift + link_count;
  std::vector<int64_t> ports_of_node(static_cast<size_t>(fabric.node_count), 0);
  std::vector<int64_t> headroom_of_node(static_cast<size_t>(fabric.node_count),
                                        0);
  for (int64_t link = 0; link < link_count; ++link) {
    const int64_t node = fabric.link_destination[static_cast<size_t>(link)];
    const bool virtual_link =
        fabric.link_physical[static_cast<size_t>(link)] >= declared_link_count;
    if (virtual_link ||
        fabric.does_node_send_pfc[static_cast<size_t>(node)] == 0) {
      headroom_bytes[link] = -1;
      shift[link] = -1;
      continue;
    }
    const int64_t bandwidth = fabric.link_bandwidth[static_cast<size_t>(link)];
    headroom_bytes[link] =
        bandwidth * fabric.link_wire_delay_ns[static_cast<size_t>(link)] / 8 /
        1000000000 * 3;
    int64_t port_shift = settings.pfc_threshold_shift;
    int64_t rate_bps = bandwidth;
    while (rate_bps > nic_rate_bps && port_shift > 0) {
      port_shift -= 1;
      rate_bps /= 2;
    }
    shift[link] = port_shift;
    ports_of_node[static_cast<size_t>(node)] += 1;
    headroom_of_node[static_cast<size_t>(node)] += headroom_bytes[link];
  }
  for (int64_t node = 0; node < fabric.node_count; ++node) {
    if (fabric.does_node_send_pfc[static_cast<size_t>(node)] == 0) {
      continue;
    }
    budget[node] = settings.switch_buffer_bytes -
                   headroom_of_node[static_cast<size_t>(node)] -
                   settings.switch_reserve_bytes *
                       ports_of_node[static_cast<size_t>(node)];
  }
}

// The declared topology with NVLS's virtual NICs appended: virtual rank
// `world_size + k` is a fresh node id past the declared ones, on participant
// k's first declared scale-up link (wire delay, scale-up flag) to that link's
// other end at n x its bandwidth, since it stands for the switch's reduce
// engine, which ingests all n ports at once; it takes the participant's node
// kind, its three properties and its server.
struct ExtendedTopology {
  std::vector<int64_t> link_source_id, link_destination_id, link_bandwidth;
  std::vector<int64_t> link_wire_delay_ns, link_scale_up;
  std::vector<int64_t> node_id, node_kind, rank_node_id, rank_server;
  std::vector<int64_t> does_node_mark_ecn, does_node_send_pfc;
  std::vector<int64_t> can_node_be_spine;
  Topology view;
};

std::string format_id_list(std::vector<int64_t> ids) {
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::string text = "[";
  for (size_t index = 0; index < ids.size(); ++index) {
    text += (index ? ", " : "") + std::to_string(ids[index]);
  }
  return text + "]";
}

// The sim image pairs the ports of a NIC node through its one scale-up switch,
// so a scale-up link between two switches or a NIC node with two scale-up
// links to switches is refused, not resolved. A scale-up link between two NIC
// nodes is not counted. A link whose end no node declares is `build_fabric`'s
// to refuse.
bool refuse_unpaired_scale_up_links(Lowering& out, const Topology& declared) {
  std::unordered_map<int64_t, int64_t> id_to_slot;
  for (int64_t slot = 0; slot < declared.node_count; ++slot) {
    id_to_slot[declared.node_id[slot]] = slot;
  }
  std::vector<int64_t> scale_up_link_counts(
      static_cast<size_t>(declared.node_count), 0);
  std::vector<int64_t> switch_link_sources;
  for (int64_t link = 0; link < declared.link_count; ++link) {
    if (declared.link_scale_up[link] == 0) {
      continue;
    }
    const auto source = id_to_slot.find(declared.link_source_id[link]);
    const auto destination =
        id_to_slot.find(declared.link_destination_id[link]);
    if (source == id_to_slot.end() || destination == id_to_slot.end()) {
      continue;
    }
    const bool is_source_nic = is_nic_kind(declared.node_kind[source->second]);
    const bool is_destination_nic =
        is_nic_kind(declared.node_kind[destination->second]);
    if (!is_source_nic && !is_destination_nic) {
      switch_link_sources.push_back(declared.link_source_id[link]);
    }
    if (is_source_nic && !is_destination_nic) {
      scale_up_link_counts[static_cast<size_t>(source->second)] += 1;
    }
    if (is_destination_nic && !is_source_nic) {
      scale_up_link_counts[static_cast<size_t>(destination->second)] += 1;
    }
  }
  if (!switch_link_sources.empty()) {
    return out.refuse(RAISE_PROGRAM_ERROR,
                      "a scale-up link must not join two switches: " +
                          format_id_list(std::move(switch_link_sources)));
  }
  std::vector<int64_t> crowded;
  for (int64_t slot = 0; slot < declared.node_count; ++slot) {
    if (scale_up_link_counts[static_cast<size_t>(slot)] > 1) {
      crowded.push_back(declared.node_id[slot]);
    }
  }
  if (!crowded.empty()) {
    return out.refuse(RAISE_PROGRAM_ERROR,
                      "a node must declare at most one scale-up link: " +
                          format_id_list(std::move(crowded)));
  }
  return true;
}

bool extend_with_virtual_nics(Lowering& out, const Topology& declared,
                              ExtendedTopology& extended) {
  auto copy = [](const int64_t* values, int64_t count) {
    return std::vector<int64_t>(values, values + count);
  };
  extended.link_source_id = copy(declared.link_source_id, declared.link_count);
  extended.link_destination_id =
      copy(declared.link_destination_id, declared.link_count);
  extended.link_bandwidth = copy(declared.link_bandwidth, declared.link_count);
  extended.link_wire_delay_ns =
      copy(declared.link_wire_delay_ns, declared.link_count);
  extended.link_scale_up = copy(declared.link_scale_up, declared.link_count);
  extended.node_id = copy(declared.node_id, declared.node_count);
  extended.node_kind = copy(declared.node_kind, declared.node_count);
  extended.does_node_mark_ecn =
      copy(declared.does_node_mark_ecn, declared.node_count);
  extended.does_node_send_pfc =
      copy(declared.does_node_send_pfc, declared.node_count);
  extended.can_node_be_spine =
      copy(declared.can_node_be_spine, declared.node_count);
  extended.rank_node_id = copy(declared.rank_node_id, declared.world_size);
  extended.rank_server = copy(declared.rank_server, declared.world_size);
  int64_t next_id = 0;
  for (int64_t slot = 0; slot < declared.node_count; ++slot) {
    next_id = std::max(next_id, declared.node_id[slot] + 1);
  }
  for (size_t virtual_nic = 0;
       virtual_nic < out.nvls_virtual_participants.size(); ++virtual_nic) {
    const int64_t participant = out.nvls_virtual_participants[virtual_nic];
    const int64_t participant_count =
        out.nvls_virtual_participant_counts[virtual_nic];
    const int64_t participant_id = declared.rank_node_id[participant];
    int64_t first_link = -1;
    for (int64_t link = 0; link < declared.link_count && first_link < 0;
         ++link) {
      const bool touches = declared.link_source_id[link] == participant_id ||
                           declared.link_destination_id[link] == participant_id;
      if (touches && declared.link_scale_up[link] != 0) {
        first_link = link;
      }
    }
    if (first_link < 0) {
      return out.refuse(RAISE_VALUE_ERROR,
                        "rank " + std::to_string(participant) +
                            " declares no scale-up link, and NVLS needs a "
                            "scale-up switch link for its "
                            "virtual NIC");
    }
    int64_t participant_slot = -1;
    for (int64_t slot = 0; slot < declared.node_count && participant_slot < 0;
         ++slot) {
      if (declared.node_id[slot] == participant_id) {
        participant_slot = slot;
      }
    }
    if (participant_slot < 0) {
      return out.refuse(
          RAISE_VALUE_ERROR,
          "rank " + std::to_string(participant) +
              " declares no node and link for its NVLS virtual NIC");
    }
    const int64_t first_switch =
        declared.link_source_id[first_link] == participant_id
            ? declared.link_destination_id[first_link]
            : declared.link_source_id[first_link];
    const int64_t virtual_id = next_id++;
    extended.link_source_id.push_back(virtual_id);
    extended.link_destination_id.push_back(first_switch);
    extended.link_bandwidth.push_back(participant_count *
                                      declared.link_bandwidth[first_link]);
    extended.link_wire_delay_ns.push_back(
        declared.link_wire_delay_ns[first_link]);
    extended.link_scale_up.push_back(declared.link_scale_up[first_link]);
    extended.node_id.push_back(virtual_id);
    extended.node_kind.push_back(declared.node_kind[participant_slot]);
    extended.does_node_mark_ecn.push_back(
        declared.does_node_mark_ecn[participant_slot]);
    extended.does_node_send_pfc.push_back(
        declared.does_node_send_pfc[participant_slot]);
    extended.can_node_be_spine.push_back(
        declared.can_node_be_spine[participant_slot]);
    extended.rank_node_id.push_back(virtual_id);
    extended.rank_server.push_back(declared.rank_server[participant]);
  }
  Topology& view = extended.view;
  view.link_source_id = extended.link_source_id.data();
  view.link_destination_id = extended.link_destination_id.data();
  view.link_bandwidth = extended.link_bandwidth.data();
  view.link_wire_delay_ns = extended.link_wire_delay_ns.data();
  view.link_scale_up = extended.link_scale_up.data();
  view.link_count = static_cast<int64_t>(extended.link_source_id.size());
  view.node_id = extended.node_id.data();
  view.node_kind = extended.node_kind.data();
  view.does_node_mark_ecn = extended.does_node_mark_ecn.data();
  view.does_node_send_pfc = extended.does_node_send_pfc.data();
  view.can_node_be_spine = extended.can_node_be_spine.data();
  view.node_count = static_cast<int64_t>(extended.node_id.size());
  view.rank_node_id = extended.rank_node_id.data();
  view.rank_server = extended.rank_server.data();
  view.world_size = static_cast<int64_t>(extended.rank_node_id.size());
  return true;
}

}  // namespace

// The declared topology as the fabric the routes are hashed over: one directed
// link a wire end, one device kind a node, the next-hop table every route
// reads, and the switch books.
bool build_fabric(Lowering& out, const Topology& declared,
                  const FabricSettings& settings) {
  FabricStore& fabric = out.fabric_store;
  ExtendedTopology extended;
  if (!refuse_unpaired_scale_up_links(out, declared)) {
    return false;
  }
  const bool has_virtual_nics = !out.nvls_virtual_participants.empty();
  if (has_virtual_nics && !extend_with_virtual_nics(out, declared, extended)) {
    return false;
  }
  const Topology& topology = has_virtual_nics ? extended.view : declared;
  const int64_t directed_count = 2 * topology.link_count;
  std::unordered_map<int64_t, int64_t> slot_of_id;
  for (int64_t slot = 0; slot < topology.node_count; ++slot) {
    slot_of_id[topology.node_id[slot]] = slot;
  }
  // Nodes are ranks below `world_size` and the switches the wires name above
  // it, in the order the declaration reaches them, so an Endpoint entity index
  // alone names its node. NVLS's virtual NICs are ranks too, so they take the
  // indices after the declared ranks and the switches follow them; with none,
  // every index is the declared fabric's.
  std::unordered_map<int64_t, int64_t> index_of_id;
  for (int64_t rank = 0; rank < topology.world_size; ++rank) {
    index_of_id[topology.rank_node_id[rank]] = rank;
  }
  auto place = [&index_of_id](int64_t node_id) {
    const int64_t next = static_cast<int64_t>(index_of_id.size());
    index_of_id.emplace(node_id, next);
  };
  for (int64_t link = 0; link < topology.link_count; ++link) {
    place(topology.link_source_id[link]);
    place(topology.link_destination_id[link]);
    place(topology.link_destination_id[link]);
    place(topology.link_source_id[link]);
  }
  fabric.node_count = static_cast<int64_t>(index_of_id.size());

  fabric.link_source.resize(static_cast<size_t>(directed_count));
  fabric.link_destination.resize(static_cast<size_t>(directed_count));
  fabric.link_bandwidth.resize(static_cast<size_t>(directed_count));
  fabric.link_wire_delay_ns.resize(static_cast<size_t>(directed_count));
  fabric.link_gap.resize(static_cast<size_t>(directed_count));
  fabric.link_scale_up.resize(static_cast<size_t>(directed_count));
  fabric.link_physical.resize(static_cast<size_t>(directed_count));
  for (int64_t index = 0; index < directed_count; ++index) {
    const int64_t physical = index / 2;
    const bool reverse = index % 2;
    const int64_t from = reverse ? topology.link_destination_id[physical]
                                 : topology.link_source_id[physical];
    const int64_t to = reverse ? topology.link_source_id[physical]
                               : topology.link_destination_id[physical];
    const size_t at = static_cast<size_t>(index);
    fabric.link_source[at] = index_of_id[from];
    fabric.link_destination[at] = index_of_id[to];
    fabric.link_bandwidth[at] = topology.link_bandwidth[physical];
    fabric.link_wire_delay_ns[at] = topology.link_wire_delay_ns[physical];
    fabric.link_gap[at] = settings.interframe_gap_ns;
    fabric.link_scale_up[at] = topology.link_scale_up[physical];
    fabric.link_physical[at] = physical;
  }

  fabric.node_kinds.assign(static_cast<size_t>(fabric.node_count), 0);
  fabric.does_node_mark_ecn.assign(static_cast<size_t>(fabric.node_count), 0);
  fabric.does_node_send_pfc.assign(static_cast<size_t>(fabric.node_count), 0);
  fabric.can_node_be_spine.assign(static_cast<size_t>(fabric.node_count), 0);
  std::vector<int64_t> index_of_slot(static_cast<size_t>(topology.node_count),
                                     -1);
  for (const auto& entry : index_of_id) {
    const auto found = slot_of_id.find(entry.first);
    if (found == slot_of_id.end()) {
      return out.refuse(RAISE_VALUE_ERROR, "the topology declares no node " +
                                               std::to_string(entry.first));
    }
    index_of_slot[static_cast<size_t>(found->second)] = entry.second;
    fabric.node_kinds[static_cast<size_t>(entry.second)] =
        topology.node_kind[found->second];
    fabric.does_node_mark_ecn[static_cast<size_t>(entry.second)] =
        topology.does_node_mark_ecn[found->second];
    fabric.does_node_send_pfc[static_cast<size_t>(entry.second)] =
        topology.does_node_send_pfc[found->second];
    fabric.can_node_be_spine[static_cast<size_t>(entry.second)] =
        topology.can_node_be_spine[found->second];
  }

  // `RoutingTable`'s own adjacency, in link declaration order, which is the
  // order the reference's table is filled in.
  std::vector<std::vector<std::pair<int64_t, int64_t>>> adjacency(
      static_cast<size_t>(topology.node_count));
  for (int64_t link = 0; link < topology.link_count; ++link) {
    const int64_t source = slot_of_id[topology.link_source_id[link]];
    const int64_t destination = slot_of_id[topology.link_destination_id[link]];
    adjacency[static_cast<size_t>(source)].emplace_back(destination, link);
    adjacency[static_cast<size_t>(destination)].emplace_back(source, link);
  }
  bool scale_up_tier = false;
  for (int64_t link = 0; link < topology.link_count; ++link) {
    scale_up_tier = scale_up_tier || topology.link_scale_up[link] != 0;
  }
  std::vector<int64_t> slot_of_rank(static_cast<size_t>(topology.world_size),
                                    -1);
  std::vector<int64_t> rank_of_slot(static_cast<size_t>(topology.node_count),
                                    -1);
  for (int64_t rank = topology.world_size - 1; rank >= 0; --rank) {
    const auto found = slot_of_id.find(topology.rank_node_id[rank]);
    if (found == slot_of_id.end()) {
      return out.refuse(
          RAISE_VALUE_ERROR,
          "the topology declares no node for rank " + std::to_string(rank));
    }
    slot_of_rank[static_cast<size_t>(rank)] = found->second;
    rank_of_slot[static_cast<size_t>(found->second)] = rank;
  }

  // Both directions of every rank pair a flow crosses, marked in one sweep.
  const int64_t world = topology.world_size;
  std::vector<char> pairs(
      static_cast<size_t>(world) * static_cast<size_t>(world), 0);
  for (int64_t flow = 0; flow < out.flow_count(); ++flow) {
    const int64_t source = out.tf_source[static_cast<size_t>(flow)];
    const int64_t destination = out.tf_destination[static_cast<size_t>(flow)];
    pairs[static_cast<size_t>(source * world + destination)] = 1;
    pairs[static_cast<size_t>(destination * world + source)] = 1;
  }

  std::vector<DestinationRows> rows_of_destination(static_cast<size_t>(world));
  const int64_t workers = worker_count(world, 1);
  parallel_ranges(world, workers, [&](int64_t, int64_t begin, int64_t end) {
    TraversalScratch scratch(topology.node_count);
    std::vector<int64_t> fabric_sources;
    std::vector<int64_t> scale_up_sources;
    for (int64_t destination = begin; destination < end; ++destination) {
      fabric_sources.clear();
      scale_up_sources.clear();
      for (int64_t source = 0; source < world; ++source) {
        if (!pairs[static_cast<size_t>(source * world + destination)]) {
          continue;
        }
        const bool co_resident =
            topology.rank_server[source] == topology.rank_server[destination];
        if (scale_up_tier && co_resident) {
          scale_up_sources.push_back(slot_of_rank[static_cast<size_t>(source)]);
        } else {
          fabric_sources.push_back(slot_of_rank[static_cast<size_t>(source)]);
        }
      }
      if (fabric_sources.empty() && scale_up_sources.empty()) {
        continue;
      }
      DestinationRows& rows =
          rows_of_destination[static_cast<size_t>(destination)];
      std::fill(scratch.row_of_slot.begin(), scratch.row_of_slot.end(), -1);
      const int64_t destination_slot =
          slot_of_rank[static_cast<size_t>(destination)];
      if (!fabric_sources.empty()) {
        traverse_destination_tier(topology, adjacency, index_of_slot,
                                  rank_of_slot, fabric_sources, destination,
                                  destination_slot, false, scratch, rows);
      }
      if (!scale_up_sources.empty() && rows.refused_kind == 0) {
        traverse_destination_tier(topology, adjacency, index_of_slot,
                                  rank_of_slot, scale_up_sources, destination,
                                  destination_slot, true, scratch, rows);
      }
    }
  });
  for (const DestinationRows& rows : rows_of_destination) {
    if (rows.refused_kind != 0) {
      return out.refuse(rows.refused_kind, rows.refused_text);
    }
  }

  int64_t rank_count = 0;
  for (int64_t destination = 0; destination < world; ++destination) {
    if (!rows_of_destination[static_cast<size_t>(destination)].node.empty()) {
      rank_count = destination + 1;
    }
  }
  fabric.rank_count = rank_count;
  // A program with no flows routes nothing, but its switches still hold their
  // buffers.
  resolve_switch_memory(fabric, settings, declared.link_count);
  if (rank_count == 0) {
    return true;
  }
  const size_t slots =
      static_cast<size_t>(fabric.node_count) * static_cast<size_t>(rank_count);
  fabric.nexthop_offsets.assign(slots + 1, 0);
  for (int64_t destination = 0; destination < world; ++destination) {
    const DestinationRows& rows =
        rows_of_destination[static_cast<size_t>(destination)];
    for (size_t row = 0; row < rows.node.size(); ++row) {
      fabric.nexthop_offsets[static_cast<size_t>(rows.node[row] * rank_count +
                                                 destination) +
                             1] = rows.begin[row + 1] - rows.begin[row];
    }
  }
  for (size_t slot = 0; slot < slots; ++slot) {
    fabric.nexthop_offsets[slot + 1] += fabric.nexthop_offsets[slot];
  }
  fabric.nexthop_links.resize(
      static_cast<size_t>(fabric.nexthop_offsets[slots]));
  for (int64_t destination = 0; destination < world; ++destination) {
    const DestinationRows& rows =
        rows_of_destination[static_cast<size_t>(destination)];
    for (size_t row = 0; row < rows.node.size(); ++row) {
      const int64_t at = fabric.nexthop_offsets[static_cast<size_t>(
          rows.node[row] * rank_count + destination)];
      std::copy(rows.links.begin() + rows.begin[row],
                rows.links.begin() + rows.begin[row + 1],
                fabric.nexthop_links.begin() + at);
    }
  }
  return true;
}

// The fabric the lowering traverses, over the columns the library built for
// this handle.
Fabric fabric_view(const Lowering& out) {
  const FabricStore& store = out.fabric_store;
  Fabric fabric;
  fabric.link_source = store.link_source.data();
  fabric.link_destination = store.link_destination.data();
  fabric.link_bandwidth = store.link_bandwidth.data();
  fabric.link_wire_delay_ns = store.link_wire_delay_ns.data();
  fabric.link_gap = store.link_gap.data();
  fabric.link_scale_up = store.link_scale_up.data();
  fabric.link_count = static_cast<int64_t>(store.link_source.size());
  fabric.does_node_mark_ecn = store.does_node_mark_ecn.data();
  fabric.does_node_send_pfc = store.does_node_send_pfc.data();
  fabric.can_node_be_spine = store.can_node_be_spine.data();
  fabric.node_kinds = store.node_kinds.data();
  fabric.node_count = store.node_count;
  fabric.nexthop_offsets = store.nexthop_offsets.data();
  fabric.nexthop_links = store.nexthop_links.data();
  fabric.rank_count = store.rank_count;
  return fabric;
}

// SimAI's `maxBdp` (`common.h`, `CalculateRoute`): the largest bandwidth-delay
// product over every pair of hosts, each pair on the first path a breadth-first
// traversal from its source finds through switches alone, a hop's serialization
// charged at the payload MTU.
int64_t largest_pair_bdp_bytes(const FabricStore& fabric,
                               int64_t payload_mtu_bytes) {
  const int64_t nodes = fabric.node_count;
  std::vector<std::vector<int64_t>> source_node_to_links(
      static_cast<size_t>(nodes));
  for (size_t link = 0; link < fabric.link_source.size(); ++link) {
    source_node_to_links[static_cast<size_t>(fabric.link_source[link])]
        .push_back(static_cast<int64_t>(link));
  }
  std::vector<char> reached(static_cast<size_t>(nodes));
  std::vector<int64_t> delay_ns(static_cast<size_t>(nodes));
  std::vector<int64_t> serialization_ns(static_cast<size_t>(nodes));
  std::vector<int64_t> bandwidth(static_cast<size_t>(nodes));
  std::vector<int64_t> queue;
  int64_t largest = 0;
  for (int64_t host = 0; host < nodes; ++host) {
    if (!is_nic_kind(fabric.node_kinds[static_cast<size_t>(host)])) {
      continue;
    }
    std::fill(reached.begin(), reached.end(), 0);
    reached[static_cast<size_t>(host)] = 1;
    delay_ns[static_cast<size_t>(host)] = 0;
    serialization_ns[static_cast<size_t>(host)] = 0;
    bandwidth[static_cast<size_t>(host)] = INT64_MAX;
    queue.assign(1, host);
    for (size_t at = 0; at < queue.size(); ++at) {
      const size_t now = static_cast<size_t>(queue[at]);
      for (const int64_t link : source_node_to_links[now]) {
        const size_t next = static_cast<size_t>(fabric.link_destination[link]);
        if (reached[next]) {
          continue;
        }
        reached[next] = 1;
        const int64_t rate = fabric.link_bandwidth[static_cast<size_t>(link)];
        delay_ns[next] = delay_ns[now] +
                         fabric.link_wire_delay_ns[static_cast<size_t>(link)];
        serialization_ns[next] =
            serialization_ns[now] + payload_mtu_bytes * 1000000000 * 8 / rate;
        bandwidth[next] = std::min(bandwidth[now], rate);
        if (!is_nic_kind(fabric.node_kinds[next])) {
          queue.push_back(static_cast<int64_t>(next));
          continue;
        }
        const int64_t rtt_ns = 2 * delay_ns[next] + serialization_ns[next];
        largest = std::max(largest, rtt_ns * bandwidth[next] / 1000000000 / 8);
      }
    }
  }
  return largest;
}

}  // namespace lowering
