// SPDX-FileCopyrightText: Copyright (c) 2024, Alibaba Group
// SPDX-FileCopyrightText: Copyright (c) 2016-2020, NVIDIA CORPORATION.
// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// SimCCL's ring flow model, migrated from
// `SimCCL/src/mock/v2.20/MockNcclGroup.cc` at the pinned SimAI submodule:
// `gen_local_ring`, `genringchannels` and the ring bodies of `genFlowModels`
// (`genAllReduceRingFlowModels`, `genAllGatherFlowModels`,
// `genReduceScatterFlowModels`). The loops, the round numbering, the chunk
// arithmetic and the parent edges are SimCCL's; only the names and the
// interfaces are this tree's, so the two simulators lower a collective by one
// generator rather than two kept in step.
//
// Both arms of the comparison run with `AS_PXN_ENABLE=0`, so the two PXN
// branches of each round are dead in SimCCL and are not migrated; a rank's row
// therefore keeps only
// `{prev, next}` and drops the `node_recv` / `node_send` entries the PXN
// branches read.
//
// NCCL's tree across servers follows the ring code: `ncclGetBtree` and
// `ncclGetDtree` are NCCL 2.27.3's `trees.cc`, and each channel's plan is the
// chain and double binary tree its `connect.cc` builds.

#include "engine.h"

namespace {

// A broadcast's message is cut into this many chunks a channel, which the ring
// pipelines: the count a probe of NCCL's ring broadcast to four ranks on one
// H20 NVSwitch node chose.
constexpr int64_t broadcast_chunk_count = 8;

// A channel's ring as SimCCL holds it: one row per rank, `{prev, next}`, keyed
// ascending.
using RingRows = std::map<int64_t, std::array<int64_t, 2>>;

// `gen_local_ring`: the first server's members, one rotation of them per
// channel.
void build_local_rings(const std::vector<int64_t>& ranks, int64_t node_count,
                       std::vector<std::vector<int64_t>>* local_rings) {
  const int64_t local_rank_count =
      static_cast<int64_t>(ranks.size()) / node_count;
  local_rings->assign(static_cast<size_t>(local_rank_count), {});
  for (int64_t channel = 0; channel < local_rank_count; ++channel) {
    std::vector<int64_t>& ring = (*local_rings)[static_cast<size_t>(channel)];
    for (int64_t offset = 0; offset < local_rank_count; ++offset) {
      ring.push_back(
          ranks[static_cast<size_t>((channel + offset) % local_rank_count)]);
    }
  }
}

// `genringchannels`: each local ring repeated at every server's rank stride and
// closed from the last server's tail back to the first server's head.
void build_ring_channels(const std::vector<int64_t>& ranks, int64_t node_count,
                         std::map<int64_t, RingRows>* channels) {
  std::vector<std::vector<int64_t>> local_rings;
  build_local_rings(ranks, node_count, &local_rings);
  const int64_t local_rank_count =
      static_cast<int64_t>(ranks.size()) / node_count;
  const int64_t delta =
      node_count > 1 ? ranks[static_cast<size_t>(local_rank_count)] - ranks[0]
                     : 0;
  channels->clear();
  for (size_t channel = 0; channel < local_rings.size(); ++channel) {
    const std::vector<int64_t>& ring = local_rings[channel];
    RingRows& rows = (*channels)[static_cast<int64_t>(channel)];
    int64_t previous = -1;
    for (int64_t node = 0; node < node_count; ++node) {
      for (int64_t position = 0; position < local_rank_count; ++position) {
        const int64_t current =
            ring[static_cast<size_t>(position)] + node * delta;
        const int64_t next =
            position == local_rank_count - 1
                ? ring[0] + (node + 1) * delta
                : ring[static_cast<size_t>(position + 1)] + node * delta;
        rows[current] = {previous, next};
        previous = current;
      }
    }
    const int64_t end_rank = ring[static_cast<size_t>(local_rank_count - 1)] +
                             (node_count - 1) * delta;
    rows[ring[0]][0] = end_rank;
    rows[end_rank][1] = ring[0];
  }
}

// One round of one channel: every rank sends to its ring successor, ranks
// ascending, and each flow is the child of the round before it on the rank
// behind — SimCCL's `task_list[rank_it->second[0]].flow_id`.
void append_ring_round(const RingRows& rows, int64_t channel, int64_t bytes,
                       int64_t chunk_id, int64_t chunk_count,
                       const std::map<int64_t, int64_t>& task_list,
                       std::map<int64_t, int64_t>* next_task_list,
                       std::vector<RingFlow>* flows) {
  next_task_list->clear();
  for (const auto& row : rows) {
    RingFlow flow;
    flow.source = row.first;
    flow.destination = row.second[1];
    flow.bytes = bytes;
    flow.channel = channel;
    flow.chunk_id = chunk_id;
    flow.chunk_count = chunk_count;
    if (!task_list.empty()) {
      flow.parent = task_list.at(row.second[0]);
    }
    (*next_task_list)[row.first] = static_cast<int64_t>(flows->size());
    flows->push_back(flow);
  }
}

// A fixture with no declared placement has no servers for SimCCL's `nNodes` to
// count and no rank stride for its ring to visit, so the tree's existing
// fallback stands: one channel, the ring in participant order.
void build_single_channel(const std::vector<int64_t>& participants,
                          std::map<int64_t, RingRows>* channels) {
  const int64_t rank_count = static_cast<int64_t>(participants.size());
  RingRows& rows = (*channels)[0];
  for (int64_t position = 0; position < rank_count; ++position) {
    const int64_t behind = (position - 1 + rank_count) % rank_count;
    const int64_t ahead = (position + 1) % rank_count;
    rows[participants[static_cast<size_t>(position)]] = {
        participants[static_cast<size_t>(behind)],
        participants[static_cast<size_t>(ahead)]};
  }
}

// A communicator's ranks by server, as NCCL numbers its nodes: the servers in
// the order of their lowest rank, each server's ranks ascending.
std::vector<std::vector<int64_t>> group_ranks_by_server(
    const std::vector<int64_t>& participants,
    const std::vector<int64_t>& rank_servers) {
  std::vector<int64_t> ranks(participants);
  std::sort(ranks.begin(), ranks.end());
  std::vector<std::vector<int64_t>> groups;
  std::map<int64_t, size_t> group_of_server;
  for (const int64_t rank : ranks) {
    const int64_t server = rank_servers[static_cast<size_t>(rank)];
    const auto found = group_of_server.emplace(server, groups.size());
    if (found.second) {
      groups.emplace_back();
    }
    groups[found.first->second].push_back(rank);
  }
  return groups;
}

bool groups_are_even(const std::vector<std::vector<int64_t>>& groups) {
  for (const std::vector<int64_t>& group : groups) {
    if (group.size() != groups[0].size()) {
      return false;
    }
  }
  return true;
}

// NCCL's rings over servers that hold unequal rank counts: as many channels as
// the server with the fewest ranks holds (NCCL keeps the minimum over every
// rank's search), and on channel `c` each server's ranks rotated by `c`, the
// servers in node order, every server's last rank sending to the next
// server's first (`connectRings`). On equal servers this is
// `build_ring_channels` wherever SimCCL's stride finds each server's ranks.
void build_server_ring_channels(const std::vector<std::vector<int64_t>>& groups,
                                std::map<int64_t, RingRows>* channels) {
  size_t channel_count = groups[0].size();
  size_t rank_count = 0;
  for (const std::vector<int64_t>& group : groups) {
    channel_count = std::min(channel_count, group.size());
    rank_count += group.size();
  }
  channels->clear();
  std::vector<int64_t> ring;
  ring.reserve(rank_count);
  for (size_t channel = 0; channel < channel_count; ++channel) {
    ring.clear();
    for (const std::vector<int64_t>& group : groups) {
      for (size_t offset = 0; offset < group.size(); ++offset) {
        ring.push_back(group[(channel + offset) % group.size()]);
      }
    }
    RingRows& rows = (*channels)[static_cast<int64_t>(channel)];
    for (size_t position = 0; position < rank_count; ++position) {
      rows[ring[position]] = {ring[(position + rank_count - 1) % rank_count],
                              ring[(position + 1) % rank_count]};
    }
  }
}

}  // namespace

// `ringchannels.size()`, which `gen_local_ring` makes a server's rank count,
// the fewest any server of the communicator holds.
int64_t count_ring_channels(const std::vector<int64_t>& participants,
                            const std::vector<int64_t>& rank_servers) {
  if (rank_servers.empty()) {
    return 1;
  }
  size_t channel_count = participants.size();
  for (const std::vector<int64_t>& group :
       group_ranks_by_server(participants, rank_servers)) {
    channel_count = std::min(channel_count, group.size());
  }
  return static_cast<int64_t>(channel_count);
}

// SimCCL's `chunkcout` / `chunkcount`, which is also how many rounds each
// generator runs: the all-reduce opens one round, then `nranks - 1`, then
// `nranks - 2`; the all-gather and the reduce-scatter open one round and then
// run `nranks - 2`.
int64_t count_ring_chunks(int64_t kind, int64_t participant_count) {
  if (kind == COLLECTIVE_BROADCAST) {
    return broadcast_chunk_count;
  }
  if (kind == COLLECTIVE_ALL_REDUCE) {
    return 2 * (participant_count - 1);
  }
  return participant_count - 1;
}

bool generate_ring_flows(const std::vector<int64_t>& participants,
                         const std::vector<int64_t>& rank_servers, int64_t kind,
                         int64_t message_bytes, std::vector<RingFlow>* flows) {
  std::vector<int64_t> ranks(participants);
  std::sort(ranks.begin(), ranks.end());
  const int64_t rank_count = static_cast<int64_t>(ranks.size());
  std::map<int64_t, RingRows> channels;
  if (rank_servers.empty()) {
    build_single_channel(participants, &channels);
  } else {
    const std::vector<std::vector<int64_t>> groups =
        group_ranks_by_server(ranks, rank_servers);
    // SimCCL's `nlocalranks = ranks.size() / nNodes` holds only for servers of
    // equal rank counts; the ns-3 arm lowers those by it, so they keep it.
    if (groups_are_even(groups)) {
      build_ring_channels(ranks, static_cast<int64_t>(groups.size()),
                          &channels);
    } else {
      build_server_ring_channels(groups, &channels);
    }
  }
  // `chunksize = data_size / nranks / ringchannels.size()`, and `data_size` is
  // then set to the same value, so the `while (send_size < data_size)` loop
  // runs exactly once and every flow of the collective carries the floor of
  // that double division.
  const int64_t bytes =
      message_bytes / rank_count / static_cast<int64_t>(channels.size());
  if (bytes < 1) {
    return false;
  }
  const int64_t chunk_count = count_ring_chunks(kind, rank_count);
  flows->clear();
  flows->reserve(
      static_cast<size_t>(channels.size() * rank_count * chunk_count));
  std::map<int64_t, int64_t> task_list;
  std::map<int64_t, int64_t> next_task_list;
  for (const auto& channel : channels) {
    task_list.clear();
    for (int64_t chunk_id = 0; chunk_id < chunk_count; ++chunk_id) {
      append_ring_round(channel.second, channel.first, bytes, chunk_id,
                        chunk_count, task_list, &next_task_list, flows);
      task_list = next_task_list;
    }
  }
  return true;
}

// NCCL's ring broadcast: the group in rank order from the root, each chunk
// passed hop by hop from the root to the last rank. Round `t` carries chunk `t
// - hop` on hop `hop`, so a channel runs `chunks + ranks - 2` rounds, and each
// flow is the child of its chunk's previous hop.
bool generate_broadcast_flows(const std::vector<int64_t>& participants,
                              const std::vector<int64_t>& rank_servers,
                              int64_t root, int64_t message_bytes,
                              std::vector<RingFlow>* flows) {
  std::vector<int64_t> ranks(participants);
  std::sort(ranks.begin(), ranks.end());
  const auto root_position = std::find(ranks.begin(), ranks.end(), root);
  if (root_position == ranks.end()) {
    return false;
  }
  std::rotate(ranks.begin(), root_position, ranks.end());
  const int64_t hop_count = static_cast<int64_t>(ranks.size()) - 1;
  const int64_t channel_count = count_ring_channels(participants, rank_servers);
  const int64_t bytes = message_bytes / channel_count / broadcast_chunk_count;
  if (hop_count < 1 || bytes < 1) {
    return false;
  }
  const int64_t round_count = broadcast_chunk_count + hop_count - 1;
  flows->clear();
  flows->reserve(
      static_cast<size_t>(channel_count * hop_count * broadcast_chunk_count));
  // The flow carrying each chunk on the hop before, the next flow's parent.
  std::vector<int64_t> previous_hop(static_cast<size_t>(broadcast_chunk_count),
                                    -1);
  for (int64_t channel = 0; channel < channel_count; ++channel) {
    for (int64_t round = 0; round < round_count; ++round) {
      for (int64_t hop = 0; hop < hop_count; ++hop) {
        const int64_t chunk = round - hop;
        if (chunk < 0 || chunk >= broadcast_chunk_count) {
          continue;
        }
        RingFlow flow;
        flow.source = ranks[static_cast<size_t>(hop)];
        flow.destination = ranks[static_cast<size_t>(hop + 1)];
        flow.bytes = bytes;
        flow.channel = channel;
        flow.chunk_id = round;
        flow.chunk_count = round_count;
        if (hop > 0) {
          flow.parent = previous_hop[static_cast<size_t>(chunk)];
        }
        previous_hop[static_cast<size_t>(chunk)] =
            static_cast<int64_t>(flows->size());
        flows->push_back(flow);
      }
    }
  }
  return true;
}

namespace {

// NCCL's `ncclGetBtree` (trees.cc): node `rank`'s parent and two children in
// the binary tree over `nranks` nodes rooted at 0, -1 for none.
void nccl_btree(int64_t nranks, int64_t rank, int64_t* up, int64_t* down0,
                int64_t* down1) {
  int64_t bit = 1;
  while (bit < nranks && (bit & rank) == 0) {
    bit <<= 1;
  }
  if (rank == 0) {
    *up = -1;
    *down0 = -1;
    *down1 = nranks > 1 ? bit >> 1 : -1;
    return;
  }
  *up = (rank ^ bit) | (bit << 1);
  if (*up >= nranks) {
    *up = rank ^ bit;
  }
  int64_t lowbit = bit >> 1;
  *down0 = lowbit == 0 ? -1 : rank - lowbit;
  int64_t second = lowbit == 0 ? -1 : rank + lowbit;
  while (second >= nranks) {
    second = lowbit == 0 ? -1 : rank + lowbit;
    lowbit >>= 1;
  }
  *down1 = second;
}

}  // namespace

// NCCL's `ncclGetDtree`: tree 0 is the binary tree; tree 1 mirrors it for an
// even node count and shifts it by one node for an odd one.
DtreeNode nccl_dtree(int64_t node_count, int64_t node) {
  DtreeNode out;
  nccl_btree(node_count, node, &out.parent[0], &out.children[0][0],
             &out.children[0][1]);
  const bool odd = node_count % 2 == 1;
  int64_t up = -1, down0 = -1, down1 = -1;
  nccl_btree(node_count,
             odd ? (node - 1 + node_count) % node_count : node_count - 1 - node,
             &up, &down0, &down1);
  auto moved = [&](int64_t index) {
    return index == -1 ? -1
           : odd       ? (index + 1) % node_count
                       : node_count - 1 - index;
  };
  out.parent[1] = moved(up);
  out.children[1][0] = moved(down0);
  out.children[1][1] = moved(down1);
  return out;
}

// The servers in the order of their first participant are NCCL's node
// indices. Channel c's graph channel g = c mod `graph_channels` heads each
// server's chain at its local rank g mod (its ranks), the chain running on in
// local order, so the channels' network steps leave from every rank's NIC in
// turn as the ring's do; channels from `graph_channels` on take tree 1. A
// head's up step goes to its parent server's head; its children are its chain
// successor and its child servers' heads.
std::vector<TreeChannel> plan_tree_channels(
    const std::vector<int64_t>& participants,
    const std::vector<int64_t>& rank_servers, int64_t graph_channels) {
  std::vector<int64_t> servers;
  std::map<int64_t, std::vector<int64_t>> ranks_on_server;
  for (const int64_t rank : participants) {
    const int64_t server = rank_servers[static_cast<size_t>(rank)];
    if (ranks_on_server.find(server) == ranks_on_server.end()) {
      servers.push_back(server);
    }
    ranks_on_server[server].push_back(rank);
  }
  const int64_t node_count = static_cast<int64_t>(servers.size());
  std::vector<DtreeNode> dtree;
  for (int64_t node = 0; node < node_count; ++node) {
    dtree.push_back(nccl_dtree(node_count, node));
  }
  std::vector<TreeChannel> channels(static_cast<size_t>(2 * graph_channels));
  std::vector<std::vector<int64_t>> chains(static_cast<size_t>(node_count));
  for (int64_t channel = 0; channel < 2 * graph_channels; ++channel) {
    const size_t graph_channel = static_cast<size_t>(channel % graph_channels);
    const int tree = channel < graph_channels ? 0 : 1;
    for (int64_t node = 0; node < node_count; ++node) {
      const std::vector<int64_t>& local =
          ranks_on_server[servers[static_cast<size_t>(node)]];
      std::vector<int64_t>& chain = chains[static_cast<size_t>(node)];
      chain.clear();
      for (size_t at = 0; at < local.size(); ++at) {
        chain.push_back(local[(graph_channel + at) % local.size()]);
      }
    }
    TreeChannel& plan = channels[static_cast<size_t>(channel)];
    for (int64_t node = 0; node < node_count; ++node) {
      const std::vector<int64_t>& chain = chains[static_cast<size_t>(node)];
      const DtreeNode& place = dtree[static_cast<size_t>(node)];
      for (size_t at = 0; at < chain.size(); ++at) {
        const int64_t rank = chain[at];
        std::vector<int64_t>& children = plan.children[rank];
        if (at + 1 < chain.size()) {
          children.push_back(chain[at + 1]);
        }
        if (at > 0) {
          plan.parent[rank] = chain[at - 1];
          continue;
        }
        const int64_t parent_node = place.parent[tree];
        plan.parent[rank] =
            parent_node < 0 ? -1 : chains[static_cast<size_t>(parent_node)][0];
        for (const int64_t child_node : place.children[tree]) {
          if (child_node >= 0) {
            children.push_back(chains[static_cast<size_t>(child_node)][0]);
          }
        }
      }
    }
  }
  return channels;
}
