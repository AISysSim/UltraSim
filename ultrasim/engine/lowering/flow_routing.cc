// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// Each flow's route: the NIC a cross-server flow leaves and enters by, and the
// traversal of the fabric's next-hop rows for every other flow.

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "lowering.h"

namespace lowering {

// `_ecmp_route` for every flow direction, traversed the way
// `SwitchNode::GetOutDev` traverses it: the hash is taken once per flow, seeded
// by the switch's own node id. A flow's routes rest on nothing another flow's
// do, so the routes are traversed in parallel -- once to size the table and
// once to fill it, which costs one more hash each and saves growing a
// six-gigabyte column a hop at a time. A flow in `nic_links` takes the route
// `assign_nic_routes` gave it. Returns 0, or `route + 1` for the first route
// the table cannot carry.
int64_t traverse_routes(
    Lowering& out, const Fabric& fabric, const Config& config,
    const std::map<int64_t, std::vector<int64_t>>& nic_links) {
  const int64_t flow_count = out.flow_count();
  const int64_t route_count = 2 * flow_count;
  out.route_offsets.assign(static_cast<size_t>(route_count) + 1, 0);
  out.route_links.clear();

  // One route's hops, written from `links` when it is given a table and counted
  // when it is not. Returns the hop count, or -1 for a route the next-hop table
  // cannot carry.
  auto traverse = [&out, &fabric, &config, &nic_links](int64_t route,
                                                       int64_t* links) {
    const int64_t flow = route / 2;
    const int64_t source_port =
        config.source_port_base +
        out.tf_pair_flow[static_cast<size_t>(flow)] % config.source_port_span;
    const int64_t destination_port = config.destination_port_base;
    const int64_t source_rank = out.tf_source[static_cast<size_t>(flow)];
    const int64_t destination_rank =
        out.tf_destination[static_cast<size_t>(flow)];
    const bool reverse = route % 2;
    const auto planned = nic_links.find(flow);
    if (planned != nic_links.end()) {
      const std::vector<int64_t>& forward = planned->second;
      const int64_t hops = static_cast<int64_t>(forward.size());
      for (int64_t hop = 0; links != nullptr && hop < hops; ++hop) {
        // The ACK retraces the data's wires, each the opposite end of its pair.
        links[hop] = reverse ? forward[static_cast<size_t>(hops - 1 - hop)] ^ 1
                             : forward[static_cast<size_t>(hop)];
      }
      return hops;
    }
    const int64_t from = reverse ? destination_rank : source_rank;
    const int64_t to = reverse ? source_rank : destination_rank;
    const uint32_t words[3] = {
        static_cast<uint32_t>(config.address_base +
                              from * config.address_stride),
        static_cast<uint32_t>(config.address_base + to * config.address_stride),
        static_cast<uint32_t>(reverse ? destination_port | (source_port << 16)
                                      : source_port | (destination_port << 16)),
    };
    int64_t node = from;
    int64_t hops = 0;
    while (node != to) {
      const int64_t slot = node * fabric.rank_count + to;
      const int64_t begin = fabric.nexthop_offsets[slot];
      const int64_t end = fabric.nexthop_offsets[slot + 1];
      if (end <= begin || hops > fabric.node_count) {
        return static_cast<int64_t>(-1);
      }
      const uint32_t candidates = static_cast<uint32_t>(end - begin);
      const int64_t chosen =
          fabric.nexthop_links[begin +
                               ecmp_hash(words, static_cast<uint32_t>(node)) %
                                   candidates];
      if (links != nullptr) {
        links[hops] = chosen;
      }
      node = fabric.link_destination[chosen];
      ++hops;
    }
    return hops;
  };

  const int64_t workers = worker_count(route_count, 1 << 14);
  std::vector<int64_t> offender_of_worker(static_cast<size_t>(workers), 0);
  std::vector<int64_t> hops_of_worker(static_cast<size_t>(workers), 0);
  parallel_ranges(
      route_count, workers, [&](int64_t worker, int64_t begin, int64_t end) {
        int64_t hops = 0;
        for (int64_t route = begin; route < end; ++route) {
          const int64_t length = traverse(route, nullptr);
          if (length < 0) {
            offender_of_worker[static_cast<size_t>(worker)] = route + 1;
            return;
          }
          out.route_offsets[static_cast<size_t>(route)] = length;
          hops += length;
        }
        hops_of_worker[static_cast<size_t>(worker)] = hops;
      });
  for (const int64_t offender : offender_of_worker) {
    if (offender) {
      return offender;
    }
  }

  // Each worker's stretch starts where every stretch before it ends, so the
  // counts it wrote above become offsets without another pass over the whole
  // column.
  std::vector<int64_t> base_of_worker(static_cast<size_t>(workers) + 1, 0);
  for (int64_t worker = 0; worker < workers; ++worker) {
    base_of_worker[static_cast<size_t>(worker) + 1] =
        base_of_worker[static_cast<size_t>(worker)] +
        hops_of_worker[static_cast<size_t>(worker)];
  }
  out.route_links.resize(
      static_cast<size_t>(base_of_worker[static_cast<size_t>(workers)]));
  parallel_ranges(
      route_count, workers, [&](int64_t worker, int64_t begin, int64_t end) {
        int64_t at = base_of_worker[static_cast<size_t>(worker)];
        for (int64_t route = begin; route < end; ++route) {
          const int64_t length = out.route_offsets[static_cast<size_t>(route)];
          out.route_offsets[static_cast<size_t>(route)] = at;
          traverse(route, out.route_links.data() + at);
          at += length;
        }
      });
  out.route_offsets[static_cast<size_t>(route_count)] =
      static_cast<int64_t>(out.route_links.size());
  return 0;
}

// NCCL's network device per communicator (`nic_pix`, `nic_home`), as the
// dpshape bench shows it on a server whose GPUs outnumber
// its enabled NICs. A cross-server flow of a ring or direct collective leaves
// and enters each server through the NIC of a proxy rank on that server, which
// the collective's members there decide:
//   - all of the server's GPUs: no proxy; the flow is hashed as before;
//   - one member: the member's home NIC (no PXN peer to proxy it);
//   - a PIX member: its own NIC;
//   - a member with no NIC of its own: PXN through a PIX member, its home's
//     when that one is a member, else the PIX members in turn;
//   - no PIX member: each member's home NIC.
// The route leaves by the leaving proxy's own NIC link, so that NIC's one port
// serves the flow beside the proxy's own, by queue pair as a NIC does; then
// the switches from that NIC to the entering proxy's NIC by the fewest hops,
// hashed among equal next hops as `traverse_routes` hashes; and it arrives by
// the entering proxy's own NIC link. The hop between a GPU and its proxy
// (NVLink, or PCIe through host memory) is not a fabric link.
bool assign_nic_routes(Lowering& out, const Fabric& fabric,
                       const Config& config,
                       std::map<int64_t, std::vector<int64_t>>* nic_links) {
  if (out.nic_pix.empty() || out.rank_servers.empty()) {
    return true;
  }
  const std::vector<int64_t>& servers = out.rank_servers;
  const int64_t world = out.world_size;
  const int64_t nodes = fabric.node_count;
  std::map<int64_t, int64_t> server_to_gpu_count;
  for (int64_t rank = 0; rank < world; ++rank) {
    ++server_to_gpu_count[servers[static_cast<size_t>(rank)]];
  }
  // Each rank's NIC node, its links off the scale-up tier by far end, and the
  // links that run switch to switch, by source node.
  std::vector<int64_t> nic(static_cast<size_t>(world), -1);
  std::vector<std::map<int64_t, int64_t>> out_link(static_cast<size_t>(world));
  std::vector<std::vector<int64_t>> switch_links(static_cast<size_t>(nodes));
  std::vector<std::vector<int64_t>> switch_links_into(
      static_cast<size_t>(nodes));
  for (int64_t link = 0; link < fabric.link_count; ++link) {
    const int64_t from = fabric.link_source[link];
    const int64_t to = fabric.link_destination[link];
    if (fabric.link_scale_up[link] == 1) {
      continue;
    }
    if (from < world) {
      out_link[static_cast<size_t>(from)].emplace(to, link);
      if (fabric.link_scale_up[link] == 0 &&
          nic[static_cast<size_t>(from)] < 0) {
        nic[static_cast<size_t>(from)] = to;
      }
    } else if (!is_nic_kind(fabric.node_kinds[from]) &&
               !is_nic_kind(fabric.node_kinds[to])) {
      switch_links[static_cast<size_t>(from)].push_back(link);
      switch_links_into[static_cast<size_t>(to)].push_back(link);
    }
  }
  // Hops to a NIC node over switches alone, by NIC node.
  std::map<int64_t, std::vector<int64_t>> hops_to;
  auto hops_to_nic = [&](int64_t target) -> const std::vector<int64_t>& {
    auto found = hops_to.find(target);
    if (found != hops_to.end()) {
      return found->second;
    }
    std::vector<int64_t> distance(static_cast<size_t>(nodes), -1);
    distance[static_cast<size_t>(target)] = 0;
    std::vector<int64_t> queue(1, target);
    for (size_t at = 0; at < queue.size(); ++at) {
      const int64_t here = queue[at];
      for (const int64_t link : switch_links_into[static_cast<size_t>(here)]) {
        const int64_t before = fabric.link_source[link];
        if (distance[static_cast<size_t>(before)] < 0) {
          distance[static_cast<size_t>(before)] =
              distance[static_cast<size_t>(here)] + 1;
          queue.push_back(before);
        }
      }
    }
    return hops_to.emplace(target, std::move(distance)).first->second;
  };
  std::map<int64_t, std::vector<int64_t>> members;
  // Each rank's index on its server, and the rank at an index on a server.
  std::vector<int64_t> rank_to_local(static_cast<size_t>(world), 0);
  std::map<std::pair<int64_t, int64_t>, int64_t> rank_at;
  {
    std::map<int64_t, int64_t> seen;
    for (int64_t rank = 0; rank < world; ++rank) {
      const int64_t server = servers[static_cast<size_t>(rank)];
      rank_to_local[static_cast<size_t>(rank)] = seen[server]++;
      rank_at[{server, rank_to_local[static_cast<size_t>(rank)]}] = rank;
    }
  }
  // NCCL's p2p NIC of a direct all-to-all's flow (`ncclTopoGetNetDev` with no
  // graph): with PXN, both ends use the NICs of the destination's local
  // index, on each server; without, each end its own NICs. A flow takes the
  // NIC at its peer's local index, so a rank's flows share its NICs evenly, as
  // NCCL's channels do.
  auto p2p_nic = [&](int64_t rank, int64_t arm, int64_t peer) -> int64_t {
    const size_t at = static_cast<size_t>(4 * rank + 2 * arm);
    const int64_t count = out.nic_p2p[at + 1] >= 0 ? 2 : 1;
    return out
        .nic_p2p[at + static_cast<size_t>(
                          rank_to_local[static_cast<size_t>(peer)] % count)];
  };
  const bool p2p_declared = !out.nic_p2p.empty();
  for (const std::array<int64_t, 5>& range : out.flow_group_ranges) {
    members.clear();
    for (const int64_t rank : out.flow_groups[static_cast<size_t>(range[2])]) {
      if (rank < world) {
        members[servers[static_cast<size_t>(rank)]].push_back(rank);
      }
    }
    auto proxy = [&](int64_t rank) -> int64_t {
      const int64_t server = servers[static_cast<size_t>(rank)];
      const std::vector<int64_t>& local = members[server];
      if (static_cast<int64_t>(local.size()) == server_to_gpu_count[server]) {
        return -1;
      }
      const int64_t home = out.nic_home[static_cast<size_t>(rank)];
      if (local.size() == 1) {
        return home;
      }
      if (out.nic_pix[static_cast<size_t>(rank)] != 0) {
        return rank;
      }
      std::vector<int64_t> pixed;
      int64_t position = 0;
      bool counted = false;
      for (const int64_t member : local) {
        if (out.nic_pix[static_cast<size_t>(member)] != 0) {
          pixed.push_back(member);
        } else if (member == rank) {
          counted = true;
        } else if (!counted) {
          ++position;
        }
      }
      if (pixed.empty() ||
          std::find(pixed.begin(), pixed.end(), home) != pixed.end()) {
        return home;
      }
      return pixed[static_cast<size_t>(position) % pixed.size()];
    };
    for (int64_t flow = range[0]; flow < range[1]; ++flow) {
      const int64_t source = out.tf_source[static_cast<size_t>(flow)];
      const int64_t destination = out.tf_destination[static_cast<size_t>(flow)];
      if (source >= world || destination >= world ||
          servers[static_cast<size_t>(source)] ==
              servers[static_cast<size_t>(destination)]) {
        continue;
      }
      int64_t leaving = proxy(source);
      int64_t entering = proxy(destination);
      if (p2p_declared && range[3] == COLLECTIVE_ALL_TO_ALL && range[4] == 1) {
        if (out.is_nic_pxn_disabled != 0) {
          leaving = p2p_nic(source, 1, destination);
          entering = p2p_nic(destination, 1, source);
        } else {
          const int64_t twin =
              rank_at.at({servers[static_cast<size_t>(source)],
                          rank_to_local[static_cast<size_t>(destination)]});
          leaving = p2p_nic(twin, 0, source);
          entering = p2p_nic(destination, 0, source);
        }
      }
      if (leaving < 0 && entering < 0) {
        continue;
      }
      const int64_t first =
          nic[static_cast<size_t>(leaving < 0 ? source : leaving)];
      const int64_t last =
          nic[static_cast<size_t>(entering < 0 ? destination : entering)];
      const size_t sender = static_cast<size_t>(leaving < 0 ? source : leaving);
      const size_t receiver =
          static_cast<size_t>(entering < 0 ? destination : entering);
      const auto off = out_link[sender].find(first);
      const auto on = out_link[receiver].find(last);
      const std::vector<int64_t>& distance = hops_to_nic(last);
      auto refuse = [&]() {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          "the declared topology has no NIC route " +
                              std::to_string(source) + "->" +
                              std::to_string(destination));
      };
      if (off == out_link[sender].end() || on == out_link[receiver].end() ||
          distance[static_cast<size_t>(first)] < 0) {
        return refuse();
      }
      const int64_t source_port =
          config.source_port_base +
          out.tf_pair_flow[static_cast<size_t>(flow)] % config.source_port_span;
      const uint32_t words[3] = {
          static_cast<uint32_t>(config.address_base +
                                source * config.address_stride),
          static_cast<uint32_t>(config.address_base +
                                destination * config.address_stride),
          static_cast<uint32_t>(source_port |
                                (config.destination_port_base << 16)),
      };
      std::vector<int64_t> links(1, off->second);
      std::vector<int64_t> candidates;
      for (int64_t node = first; node != last;) {
        candidates.clear();
        for (const int64_t link : switch_links[static_cast<size_t>(node)]) {
          if (distance[static_cast<size_t>(fabric.link_destination[link])] ==
              distance[static_cast<size_t>(node)] - 1) {
            candidates.push_back(link);
          }
        }
        if (candidates.empty()) {
          return refuse();
        }
        const int64_t chosen =
            candidates[ecmp_hash(words, static_cast<uint32_t>(node)) %
                       static_cast<uint32_t>(candidates.size())];
        links.push_back(chosen);
        node = fabric.link_destination[chosen];
      }
      links.push_back(on->second ^ 1);
      (*nic_links)[flow] = std::move(links);
      // No PXN peer and no PIX NIC: NCCL stages the GPU's side through host
      // memory, which fills the NIC's queue at the rate the machine measured
      // for the collective's kind; the NIC still serves it by queue pair.
      auto staged = [&](int64_t rank) {
        return members[servers[static_cast<size_t>(rank)]].size() == 1 &&
               out.nic_pix[static_cast<size_t>(rank)] == 0;
      };
      const int64_t kind = range[3];
      const int64_t cap =
          kind >= 0 && kind < static_cast<int64_t>(out.nic_staged_bps.size())
              ? out.nic_staged_bps[static_cast<size_t>(kind)]
              : 0;
      if (cap > 0 && (staged(source) || staged(destination))) {
        out.tf_fill.resize(static_cast<size_t>(out.flow_count()), 0);
        out.tf_fill[static_cast<size_t>(flow)] = cap;
      }
    }
  }
  return true;
}

}  // namespace lowering
