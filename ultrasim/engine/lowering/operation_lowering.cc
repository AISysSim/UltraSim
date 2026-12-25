// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The lowering's first stage: the decoded `OpGraph` read into the operation
// graph's columns, with the edges its lanes make.

#include "lowering.h"

namespace lowering {

namespace {

// Whether an operation holds its lane until it finishes: a compute, a
// collective and a send do; a receive and a wait hold none.
bool holds_lane(int64_t action) {
  return action == ACTION_COMPUTE || action == ACTION_COLLECTIVE ||
         action == ACTION_SEND;
}

// Each lane's latest operation that holds it, for one rank: an open-addressed
// table keyed by (kind, lane), sized once a rank, because a rank of a large
// workload has hundreds of thousands of lanes and a node a lane would be one
// allocation each.
struct LaneHolders {
  std::vector<uint64_t> keys;
  std::vector<int64_t> holders;
  uint64_t mask = 0;

  void reset(int64_t operation_count) {
    size_t capacity = 16;
    while (capacity < 2 * static_cast<size_t>(operation_count)) {
      capacity *= 2;
    }
    keys.assign(capacity, 0);
    holders.assign(capacity, -1);
    mask = capacity - 1;
  }

  // The slot of the lane, empty (holder -1) when no operation holds it yet.
  int64_t& holder(int64_t kind, int64_t lane) {
    // Kind is 1 or 2, so no key is 0, the empty slot's.
    const uint64_t key = (static_cast<uint64_t>(kind) << 32) |
                         static_cast<uint64_t>(lane & 0xFFFFFFFF);
    uint64_t slot = (key * 0x9E3779B97F4A7C15ull) >> 20 & mask;
    while (keys[slot] != 0 && keys[slot] != key) {
      slot = (slot + 1) & mask;
    }
    keys[slot] = key;
    return holders[slot];
  }
};

}  // namespace

// Every rank's operations in list order, then the waits the lane rule makes on
// that rank, so the columns stay rank major. An operation is labelled by its
// position in its rank's list, and a made wait by a position after every one
// of the list's. `operation_indices` takes each graph operation's index in the
// columns.
//
// The lane rule: a lane runs one operation at a time in list order, so an
// operation starts after the lane's latest earlier operation that holds it
// has finished. A compute finishes as its column's operation does. A launch
// (a collective, or a send, whose column operation releases its flow and
// whose output completes when the flow's last packet has left the source NIC,
// `lower_matched_flows`) finishes when its wait does, so the operation takes
// an earlier wait of the rank whose `launches` is exactly that launch, and the
// lowering makes one only when there is none. No edge is added that the
// operation's own `after` already gives. A lane edge is added even when
// another predecessor implies it: telling that needs a reachability search,
// and the edge changes no time.
void lower_operations(Lowering& out, const OpGraph& graph,
                      std::vector<int64_t>* operation_indices) {
  const int64_t rank_count = graph.rank_count;
  const int64_t graph_count = static_cast<int64_t>(graph.operations.size());
  operation_indices->assign(static_cast<size_t>(graph_count), -1);
  out.op_rank.clear();
  out.op_position.clear();
  out.op_duration_ns.clear();
  out.op_kind.clear();
  out.pred_offsets.assign(1, 0);
  out.wait_offsets.assign(1, 0);
  out.pred_indices.clear();
  out.wait_indices.clear();
  out.op_rank.reserve(static_cast<size_t>(graph_count));
  out.op_position.reserve(static_cast<size_t>(graph_count));
  out.op_duration_ns.reserve(static_cast<size_t>(graph_count));
  out.op_kind.reserve(static_cast<size_t>(graph_count));
  out.pred_offsets.reserve(static_cast<size_t>(graph_count) + 1);
  out.wait_offsets.reserve(static_cast<size_t>(graph_count) + 1);

  std::vector<int64_t> predecessors;
  LaneHolders lane_holders;
  // A launch's position to the first wait of the rank whose `launches` is
  // exactly that launch, or to the wait the lowering made for it; -1 for
  // neither yet.
  std::vector<int64_t> launch_to_wait;
  std::vector<int64_t> made_wait_launches;
  for (int64_t rank = 0; rank < rank_count; ++rank) {
    const int64_t first = graph.rank_offsets[static_cast<size_t>(rank)];
    const int64_t end = graph.rank_offsets[static_cast<size_t>(rank) + 1];
    const int64_t base = out.operation_count();
    const int64_t position_count = end - first;
    lane_holders.reset(position_count);
    launch_to_wait.assign(static_cast<size_t>(position_count), -1);
    made_wait_launches.clear();
    for (int64_t position = 0; position < position_count; ++position) {
      const OpGraphOperation& operation =
          graph.operations[static_cast<size_t>(first + position)];
      (*operation_indices)[static_cast<size_t>(first + position)] =
          base + position;
      out.op_rank.push_back(rank);
      out.op_position.push_back(position);
      int64_t kind = OP_COMPUTE;
      int64_t duration_ns = 0;
      switch (operation.action) {
        case ACTION_COMPUTE:
          kind = operation.hardware_kind == HARDWARE_CPU ? OP_HOST : OP_COMPUTE;
          duration_ns = operation.value;
          break;
        case ACTION_COLLECTIVE:
          kind = launch_kind(
              graph.collectives[static_cast<size_t>(operation.value)].kind);
          break;
        case ACTION_WAIT:
          kind = OP_COLLECTIVE_WAIT;
          break;
        default:
          // A send releases its message's flow and a receive is completed by
          // it, each a compute operation of no time; a send's wait reads the
          // flow's finish from the send's output.
          break;
      }
      out.op_kind.push_back(kind);
      out.op_duration_ns.push_back(duration_ns);

      predecessors.assign(graph.after.begin() + operation.after_begin,
                          graph.after.begin() + operation.after_end);
      int64_t& holder =
          lane_holders.holder(operation.hardware_kind, operation.lane);
      if (holder >= 0) {
        int64_t needed = holder;
        const int64_t holder_action =
            graph.operations[static_cast<size_t>(first + holder)].action;
        if (holder_action == ACTION_COLLECTIVE ||
            holder_action == ACTION_SEND) {
          int64_t& wait = launch_to_wait[static_cast<size_t>(holder)];
          if (wait < 0) {
            wait = position_count +
                   static_cast<int64_t>(made_wait_launches.size());
            made_wait_launches.push_back(holder);
          }
          needed = wait;
        }
        if (std::find(predecessors.begin(), predecessors.end(), needed) ==
            predecessors.end()) {
          predecessors.push_back(needed);
        }
      }
      if (holds_lane(operation.action)) {
        holder = position;
      }
      if (operation.action == ACTION_WAIT &&
          operation.waited_end - operation.waited_begin == 1) {
        int64_t& wait = launch_to_wait[static_cast<size_t>(
            graph.waited[static_cast<size_t>(operation.waited_begin)])];
        if (wait < 0) {
          wait = position;
        }
      }

      std::sort(predecessors.begin(), predecessors.end());
      predecessors.erase(std::unique(predecessors.begin(), predecessors.end()),
                         predecessors.end());
      for (const int64_t predecessor : predecessors) {
        out.pred_indices.push_back(base + predecessor);
      }
      const size_t waited_first = out.wait_indices.size();
      for (int64_t at = operation.waited_begin; at < operation.waited_end;
           ++at) {
        out.wait_indices.push_back(base +
                                   graph.waited[static_cast<size_t>(at)]);
      }
      std::sort(out.wait_indices.begin() + static_cast<int64_t>(waited_first),
                out.wait_indices.end());
      out.wait_indices.erase(std::unique(out.wait_indices.begin() +
                                             static_cast<int64_t>(waited_first),
                                         out.wait_indices.end()),
                             out.wait_indices.end());
      out.pred_offsets.push_back(static_cast<int64_t>(out.pred_indices.size()));
      out.wait_offsets.push_back(static_cast<int64_t>(out.wait_indices.size()));
    }
    for (size_t made = 0; made < made_wait_launches.size(); ++made) {
      const int64_t launch = base + made_wait_launches[made];
      out.op_rank.push_back(rank);
      out.op_position.push_back(position_count + static_cast<int64_t>(made));
      out.op_duration_ns.push_back(0);
      out.op_kind.push_back(OP_COLLECTIVE_WAIT);
      out.pred_indices.push_back(launch);
      out.wait_indices.push_back(launch);
      out.pred_offsets.push_back(static_cast<int64_t>(out.pred_indices.size()));
      out.wait_offsets.push_back(static_cast<int64_t>(out.wait_indices.size()));
    }
  }
}

}  // namespace lowering
