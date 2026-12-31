// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// What a program must satisfy before it is built: each check refuses one
// thing the executor or the built-in modules cannot run.

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "lowering.h"

namespace lowering {

// `_refuse_unreleased_flows`: a step neither released by an operation nor
// chained by an earlier step's arrival would never run, and a route with no
// hops would never carry it; either is a lowering bug this catches before the
// executor could hang on it.
bool refuse_unreleased_flows(Lowering& out) {
  const int64_t flow_count = out.flow_count();
  std::vector<bool> chained(static_cast<size_t>(flow_count), false);
  for (int64_t flow = 0; flow < flow_count; ++flow) {
    const int64_t successor = out.tf_successor[static_cast<size_t>(flow)];
    if (successor >= 0) {
      chained[static_cast<size_t>(successor)] = true;
    }
  }
  for (int64_t flow = 0; flow < flow_count; ++flow) {
    const bool released = out.tf_release[static_cast<size_t>(flow)] >= 0 ||
                          chained[static_cast<size_t>(flow)];
    const bool routed =
        out.route_offsets[static_cast<size_t>(2 * flow) + 1] >
            out.route_offsets[static_cast<size_t>(2 * flow)] &&
        out.route_offsets[static_cast<size_t>(2 * flow) + 2] >
            out.route_offsets[static_cast<size_t>(2 * flow) + 1];
    if (!released || !routed) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "every flow must be released and routed");
    }
  }
  return true;
}

// `_refuse_dependency_cycles`: an operation graph cycle leaves operations no
// release can reach, so it is refused at lowering rather than found at runtime.
bool refuse_dependency_cycles(Lowering& out) {
  const int64_t operation_count = out.operation_count();
  std::vector<int64_t> remaining(static_cast<size_t>(operation_count));
  std::vector<int64_t> ready;
  for (int64_t index = 0; index < operation_count; ++index) {
    remaining[static_cast<size_t>(index)] =
        out.pred_offsets[static_cast<size_t>(index) + 1] -
        out.pred_offsets[static_cast<size_t>(index)];
    if (remaining[static_cast<size_t>(index)] == 0) {
      ready.push_back(index);
    }
  }
  int64_t released = 0;
  while (!ready.empty()) {
    const int64_t operation = ready.back();
    ready.pop_back();
    ++released;
    for (int64_t cursor = out.successor_offsets[static_cast<size_t>(operation)];
         cursor < out.successor_offsets[static_cast<size_t>(operation) + 1];
         ++cursor) {
      const int64_t successor =
          out.successor_indices[static_cast<size_t>(cursor)];
      if (--remaining[static_cast<size_t>(successor)] == 0) {
        ready.push_back(successor);
      }
    }
  }
  if (released == operation_count) {
    return true;
  }
  for (int64_t index = 0; index < operation_count; ++index) {
    if (remaining[static_cast<size_t>(index)] > 0) {
      return out.refuse(
          RAISE_PROGRAM_ERROR,
          position_repr(out.op_rank[static_cast<size_t>(index)],
                        out.op_position[static_cast<size_t>(index)]) +
              " is in an operation graph dependency cycle");
    }
  }
  return true;
}

// What the library reads rather than derives: the ET's own durations and
// identities, the topology's wires, and the payload a message cut into chunks
// leaves a participant. Every other property the program used to restate is
// this traversal's own output.
bool refuse_malformed_declarations(Lowering& out, const Fabric& fabric,
                                   int64_t link_count) {
  const int64_t operation_count = out.operation_count();
  for (int64_t index = 0; index < operation_count; ++index) {
    const size_t at = static_cast<size_t>(index);
    const std::string named =
        position_repr(out.op_rank[at], out.op_position[at]);
    if (out.op_duration_ns[at] < 0) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "operation " + named + " has a negative duration");
    }
    // Operations are rank major and a rank's positions are distinct, so a
    // repeated identity next to itself is a lowering bug.
    if (index > 0 && out.op_rank[at] == out.op_rank[at - 1] &&
        out.op_position[at] == out.op_position[at - 1]) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "operation identities are not unique");
    }
    if (out.op_kind[at] == OP_COLLECTIVE_WAIT &&
        out.wait_offsets[at + 1] == out.wait_offsets[at]) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "wait " + named + " must name a launch");
    }
  }
  for (int64_t link = 0; link < link_count; ++link) {
    const int64_t source = fabric.link_source[link];
    const int64_t destination = fabric.link_destination[link];
    if (source < 0 || source >= fabric.node_count || destination < 0 ||
        destination >= fabric.node_count) {
      return out.refuse(RAISE_PROGRAM_ERROR, "directed link " +
                                                 std::to_string(link) +
                                                 " leaves the declared nodes");
    }
    if (source == destination) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "a directed link must cross two nodes");
    }
    if (fabric.link_bandwidth[link] < 1) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "a directed link needs a positive rate");
    }
    if (fabric.link_wire_delay_ns[link] < 0 || fabric.link_gap[link] < 0) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "link delays must be non-negative");
    }
  }
  for (int64_t flow = 0; flow < out.flow_count(); ++flow) {
    const size_t at = static_cast<size_t>(flow);
    if (out.tf_payload[at] < 1) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "a flow needs a positive payload and rate");
    }
    if (out.tf_source[at] == out.tf_destination[at]) {
      return out.refuse(RAISE_PROGRAM_ERROR, "a flow must cross two ranks");
    }
    if (out.tf_source[at] < 0 || out.tf_source[at] >= out.rank_space() ||
        out.tf_destination[at] < 0 ||
        out.tf_destination[at] >= out.rank_space()) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "flow " + std::to_string(flow) +
                            " names a rank outside the declared world");
    }
  }
  return true;
}

// A long-lived queue pair paces at one rate, and the route's first hop is what
// sets it, so two requests on one pair leaving on wires of different rates
// cannot both be paced.
bool refuse_disagreeing_flow_rates(Lowering& out, const Config& config) {
  std::unordered_map<int64_t, int64_t> flow_of_pair;
  std::vector<int64_t> rate_of_flow;
  for (int64_t flow = 0; flow < out.flow_count(); ++flow) {
    const size_t at = static_cast<size_t>(flow);
    const int64_t rate = out.tf_rate[at];
    if (config.minimum_rate_bps > rate) {
      return out.refuse(
          RAISE_PROGRAM_ERROR,
          "the congestion floor cannot exceed a flow's own rate: minimum=" +
              std::to_string(config.minimum_rate_bps) +
              ", rate=" + std::to_string(rate));
    }
    if (!config.long_lived_flows) {
      continue;
    }
    const int64_t pair =
        out.tf_source[at] * out.rank_space() + out.tf_destination[at];
    const auto placed =
        flow_of_pair.emplace(pair, static_cast<int64_t>(flow_of_pair.size()));
    const int64_t pair_flow = placed.first->second;
    if (placed.second) {
      rate_of_flow.push_back(rate);
    } else if (rate_of_flow[static_cast<size_t>(pair_flow)] != rate) {
      return out.refuse(
          RAISE_PROGRAM_ERROR,
          "rank pair " + std::to_string(pair_flow) +
              " carries flows at two declared rates; a long-lived QP paces "
              "at one rate");
    }
  }
  return true;
}

// DcqcnNic's and PfcEcnSwitch's preconditions, the ns-3 RDMA modules': the
// packet profile is 52 header bytes and DCQCN runs over a network PFC keeps
// lossless. A config of registry modules alone declares its own.
bool refuse_what_built_in_modules_do_not_run(Lowering& out,
                                             const Config& config) {
  bool has_dcqcn_nic = false;
  bool has_pfc_switch = false;
  for (const int64_t kind : out.fabric_store.node_kinds) {
    has_dcqcn_nic = has_dcqcn_nic || kind == host_nic_kind;
  }
  for (const int64_t does_send_pfc : out.fabric_store.does_node_send_pfc) {
    has_pfc_switch = has_pfc_switch || does_send_pfc != 0;
  }
  if (has_dcqcn_nic && config.data_header_bytes != 52) {
    return out.refuse(
        RAISE_VALUE_ERROR,
        "data_header_bytes=" + std::to_string(config.data_header_bytes) +
            " is refused: DcqcnNic's packet profile requires "
            "data_header_bytes=52");
  }
  if ((has_dcqcn_nic || has_pfc_switch) && !config.pfc_enabled) {
    return out.refuse(RAISE_VALUE_ERROR,
                      "pfc_enabled=False is refused: DcqcnNic / PfcEcnSwitch: "
                      "UltraSim runs only DCQCN "
                      "with PFC armed");
  }
  return true;
}

}  // namespace lowering
