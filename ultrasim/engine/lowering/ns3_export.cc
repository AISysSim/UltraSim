// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The ns-3 scenario export: the reference's own input format, written from the
// program's already-lowered columns: no flow, link, operation or next-hop row
// is ever a Python object on the way. The document is canonical the way
// `json.dumps(..., sort_keys=True, separators=(",", ":"))` always wrote it --
// keys sorted alphabetically inside every object, no incidental whitespace --
// because the reference binary and every recorded fidelity digest read that
// exact byte stream.
//
// Built into the `_pybind_bindings` extension, which `pybind_bindings.cc`
// registers `export_ns3` in.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include "engine.h"

namespace py = pybind11;

namespace {

void append_int(std::string& out, int64_t value) {
  char buffer[24];
  const auto written = std::to_chars(buffer, buffer + sizeof(buffer), value);
  out.append(buffer, written.ptr);
}

void append_int_list(std::string& out, const int64_t* values, int64_t count) {
  out += '[';
  for (int64_t index = 0; index < count; ++index) {
    if (index) {
      out += ',';
    }
    append_int(out, values[index]);
  }
  out += ']';
}

void append_range_list(std::string& out, int64_t begin, int64_t end) {
  out += '[';
  for (int64_t value = begin; value < end; ++value) {
    if (value > begin) {
      out += ',';
    }
    append_int(out, value);
  }
  out += ']';
}

// The scenario document `artifacts/benchmarks/baselines/ns3` reads, built from
// the program's own lowered columns. `flow_columns` and `link_columns` carry
// `FlowDeclaration`'s and `DirectedLinkDeclaration`'s own field order --
// eleven and five pointers, exactly the fields the document writes out of what
// each row declares.
//
// `sent_waits` lists, for each flow whose launch has waiters, the operations
// that also wait for the flow's last packet to leave the source NIC
// (`FlowDeclaration.sent_operation`). The reference does not read it: it
// releases an operation on a flow's arrival only, so in its run a wait on a
// send, and the operation behind a send on its lane, start at the send's
// launch, where the kernel holds them until the send has left. The entries
// are no part of an operation's `predecessor_count`, which the reference
// checks against the edges it reads. `ecn_pmax_text` is `repr()` of the curve's
// own float, formatted in Python once rather than reproduced here: the value is
// one scalar, not a row a program's size scales with. A node of `switch_kind`
// is the reference's `NVSwitchNode` when it marks no ECN and sends no PFC, and
// its `SwitchNode` when it does both. Returns false for a program with NVLS's
// virtual NICs (an op past `world_size`), which the reference has no device
// for, and for a node of `switch_kind` with another mix of the two properties,
// named in `node_without_device` (otherwise -1).
bool write_scenario(
    int64_t world_size, int64_t node_count, int64_t payload_mtu_bytes,
    int64_t data_header_bytes, int64_t ack_wire_bytes,
    int64_t interframe_gap_ns, int64_t ack_high_priority, int64_t pfc_enabled,
    int64_t switch_buffer_bytes, int64_t switch_reserve_bytes,
    int64_t switch_resume_offset_bytes, int64_t pfc_threshold_shift,
    int64_t ecn_kmin_bytes, int64_t ecn_kmax_bytes,
    const uint8_t* ecn_pmax_text, int64_t ecn_pmax_length,
    int64_t steps_ride_one_peer_connection, int64_t gpus_per_server,
    const int64_t* does_node_mark_ecn, const int64_t* does_node_send_pfc,
    const int64_t* op_rank, const int64_t* op_duration_ns,
    int64_t operation_count, const int64_t* successor_offsets,
    const int64_t* successor_indices, const int64_t* wait_target_offsets,
    const int64_t* wait_target_indices, const int64_t* waiter_offsets,
    const int64_t* waiter_indices, const int64_t* predecessor_counts,
    const int64_t* const* flow_columns, int64_t flow_count,
    const int64_t* const* link_columns, int64_t link_count,
    const int64_t* node_device_kinds, const int64_t* nexthop_offsets,
    int64_t nexthop_offset_count, const int64_t* nexthop_indices,
    const int64_t* route_offsets, const int64_t* route_indices,
    std::string& out, int64_t* node_without_device) {
  *node_without_device = -1;
  const int64_t* tf_source = flow_columns[0];
  const int64_t* tf_destination = flow_columns[1];
  const int64_t* tf_payload = flow_columns[2];
  const int64_t* tf_rate = flow_columns[3];
  const int64_t* tf_release = flow_columns[4];
  const int64_t* tf_completion = flow_columns[5];
  const int64_t* tf_successor = flow_columns[6];
  const int64_t* tf_output = flow_columns[7];
  const int64_t* tf_latency_ns = flow_columns[8];
  const int64_t* tf_connection = flow_columns[9];
  const int64_t* tf_sent = flow_columns[10];
  const int64_t* link_source = link_columns[0];
  const int64_t* link_destination = link_columns[1];
  const int64_t* link_bandwidth = link_columns[2];
  const int64_t* link_wire_delay_ns = link_columns[3];
  const int64_t* link_physical = link_columns[4];
  for (int64_t op = 0; op < operation_count; ++op) {
    if (op_rank[op] >= world_size) {
      return false;
    }
  }
  for (int64_t node = world_size; node < node_count; ++node) {
    if (node_device_kinds[node] == switch_kind &&
        (does_node_mark_ecn[node] != 0) != (does_node_send_pfc[node] != 0)) {
      *node_without_device = node;
      return false;
    }
  }

  // Every collective launch's rank-local output counts down its own arrivals; a
  // wait folds its targets' counts into its own, the way `_predecessor_counts`
  // did in Python.
  std::vector<int64_t> output_arrival_counts(
      static_cast<size_t>(operation_count), 0);
  for (int64_t index = 0; index < flow_count; ++index) {
    if (tf_output[index] >= 0) {
      ++output_arrival_counts[static_cast<size_t>(tf_output[index])];
    }
  }
  std::vector<int64_t> merged_predecessor_counts(
      predecessor_counts, predecessor_counts + operation_count);
  for (int64_t op = 0; op < operation_count; ++op) {
    for (int64_t cursor = wait_target_offsets[op];
         cursor < wait_target_offsets[op + 1]; ++cursor) {
      merged_predecessor_counts[static_cast<size_t>(op)] +=
          output_arrival_counts[static_cast<size_t>(
              wait_target_indices[cursor])];
    }
  }

  // One completion slot per receiving operation, ordered by rank then operation
  // index.
  std::vector<int64_t> completion_slots;
  completion_slots.reserve(static_cast<size_t>(flow_count));
  for (int64_t index = 0; index < flow_count; ++index) {
    if (tf_completion[index] >= 0) {
      completion_slots.push_back(tf_completion[index]);
    }
  }
  std::sort(completion_slots.begin(), completion_slots.end());
  completion_slots.erase(
      std::unique(completion_slots.begin(), completion_slots.end()),
      completion_slots.end());
  std::sort(completion_slots.begin(), completion_slots.end(),
            [&](int64_t left, int64_t right) {
              if (op_rank[left] != op_rank[right]) {
                return op_rank[left] < op_rank[right];
              }
              return left < right;
            });
  std::vector<int64_t> operation_to_slot(static_cast<size_t>(operation_count),
                                         -1);
  for (size_t slot = 0; slot < completion_slots.size(); ++slot) {
    operation_to_slot[static_cast<size_t>(completion_slots[slot])] =
        static_cast<int64_t>(slot);
  }

  // A ring step's predecessor is whichever flow named it as `successor_flow`;
  // later flows overwrite earlier ones, the way the dict comprehension did.
  std::vector<int64_t> predecessors(static_cast<size_t>(flow_count), -1);
  for (int64_t index = 0; index < flow_count; ++index) {
    if (tf_successor[index] >= 0) {
      predecessors[static_cast<size_t>(tf_successor[index])] = index;
    }
  }

  out.reserve(static_cast<size_t>(256 + 128 * flow_count + 64 * link_count));
  out += '{';

  out += "\"_completion_slots\":[";
  for (size_t slot = 0; slot < completion_slots.size(); ++slot) {
    if (slot) {
      out += ',';
    }
    out += "{\"completion_slot\":";
    append_int(out, static_cast<int64_t>(slot));
    out += ",\"lane\":0,\"rank\":";
    append_int(out, op_rank[completion_slots[slot]]);
    out += '}';
  }
  out += "],";

  out += "\"ack_high_priority\":";
  append_int(out, ack_high_priority);
  out += ",\"ack_wire_bytes\":";
  append_int(out, ack_wire_bytes);
  out += ",\"completion_slot_count\":";
  append_int(out, static_cast<int64_t>(completion_slots.size()));
  out += ",\"data_header_bytes\":";
  append_int(out, data_header_bytes);
  out += ",\"ecn_kmax_bytes\":";
  append_int(out, ecn_kmax_bytes);
  out += ",\"ecn_kmin_bytes\":";
  append_int(out, ecn_kmin_bytes);
  out += ",\"ecn_pmax\":";
  out.append(reinterpret_cast<const char*>(ecn_pmax_text),
             static_cast<size_t>(ecn_pmax_length));
  out += ",\"gpus_per_server\":";
  append_int(out, gpus_per_server);
  out += ",\"interframe_gap_ns\":";
  append_int(out, interframe_gap_ns);

  out += ",\"links\":[";
  for (int64_t index = 0; index < link_count; ++index) {
    if (index) {
      out += ',';
    }
    out += "{\"dst_node_id\":";
    append_int(out, link_destination[index]);
    out += ",\"link_id\":";
    append_int(out, index);
    out += ",\"physical_link_id\":";
    append_int(out, link_physical[index]);
    out += ",\"rate_bps\":";
    append_int(out, link_bandwidth[index]);
    out += ",\"src_node_id\":";
    append_int(out, link_source[index]);
    out += ",\"wire_delay_ns\":";
    append_int(out, link_wire_delay_ns[index]);
    out += '}';
  }
  out += "],";

  out += "\"nexthops\":[";
  if (nexthop_offset_count >= 2 && node_count > 0) {
    const int64_t slots = nexthop_offset_count - 1;
    const int64_t rank_count = slots / node_count;
    bool first = true;
    for (int64_t slot = 0; slot < slots; ++slot) {
      const int64_t begin = nexthop_offsets[slot];
      const int64_t end = nexthop_offsets[slot + 1];
      if (begin == end) {
        continue;
      }
      if (!first) {
        out += ',';
      }
      first = false;
      out += "{\"destination_rank\":";
      append_int(out, slot % rank_count);
      out += ",\"nexthop_link_ids\":";
      append_int_list(out, nexthop_indices + begin, end - begin);
      out += ",\"node_id\":";
      append_int(out, slot / rank_count);
      out += '}';
    }
  }
  out += "],";

  out += "\"nvswitch_node_ids\":[";
  {
    bool first = true;
    for (int64_t node = world_size; node < node_count; ++node) {
      if (node_device_kinds[node] != switch_kind ||
          does_node_mark_ecn[node] != 0 || does_node_send_pfc[node] != 0) {
        continue;
      }
      if (!first) {
        out += ',';
      }
      first = false;
      append_int(out, node);
    }
  }
  out += "],";

  out += "\"operations\":[";
  for (int64_t index = 0; index < operation_count; ++index) {
    if (index) {
      out += ',';
    }
    out += "{\"duration_ns\":";
    append_int(out, op_duration_ns[index]);
    out += ",\"operation_id\":";
    append_int(out, index);
    out += ",\"predecessor_count\":";
    append_int(out, merged_predecessor_counts[static_cast<size_t>(index)]);
    out += ",\"rank\":";
    append_int(out, op_rank[index]);
    out += ",\"successors\":";
    append_int_list(out, successor_indices + successor_offsets[index],
                    successor_offsets[index + 1] - successor_offsets[index]);
    out += '}';
  }
  out += "],";

  out += "\"payload_mtu_bytes\":";
  append_int(out, payload_mtu_bytes);
  out += ",\"pfc_enabled\":";
  append_int(out, pfc_enabled);
  out += ",\"pfc_threshold_shift\":";
  append_int(out, pfc_threshold_shift);
  out += ",\"steps_ride_one_peer_connection\":";
  append_int(out, steps_ride_one_peer_connection);
  out += ",\"switch_buffer_bytes\":";
  append_int(out, switch_buffer_bytes);
  out += ",\"switch_node_ids\":";
  append_range_list(out, world_size, node_count);
  out += ",\"switch_reserve_bytes\":";
  append_int(out, switch_reserve_bytes);
  out += ",\"switch_resume_offset_bytes\":";
  append_int(out, switch_resume_offset_bytes);

  out += ",\"flows\":[";
  for (int64_t index = 0; index < flow_count; ++index) {
    if (index) {
      out += ',';
    }
    const int64_t completion_op = tf_completion[index];
    const int64_t slot =
        completion_op >= 0
            ? operation_to_slot[static_cast<size_t>(completion_op)]
            : -1;
    out += "{\"ack_route_link_ids\":";
    {
      const int64_t route = 2 * index + 1;
      append_int_list(out, route_indices + route_offsets[route],
                      route_offsets[route + 1] - route_offsets[route]);
    }
    out += ",\"arrival_operations\":[";
    {
      bool wrote = false;
      if (completion_op >= 0) {
        append_int(out, completion_op);
        wrote = true;
      }
      const int64_t output_op = tf_output[index];
      if (output_op >= 0) {
        for (int64_t cursor = waiter_offsets[output_op];
             cursor < waiter_offsets[output_op + 1]; ++cursor) {
          if (wrote) {
            out += ',';
          }
          append_int(out, waiter_indices[cursor]);
          wrote = true;
        }
      }
    }
    out += "],\"completion_slot\":";
    append_int(out, slot);
    out += ",\"destination_rank\":";
    append_int(out, tf_destination[index]);
    out += ",\"launch_latency_ns\":";
    append_int(out, tf_latency_ns[index]);
    out += ",\"payload_bytes\":";
    append_int(out, tf_payload[index]);
    out += ",\"peer_connection\":";
    append_int(out, tf_connection[index]);
    out += ",\"predecessor\":";
    append_int(out, predecessors[static_cast<size_t>(index)]);
    out += ",\"rate_bps\":";
    append_int(out, tf_rate[index]);
    out += ",\"release_operation\":";
    append_int(out, tf_release[index]);
    out += ",\"route_link_ids\":";
    {
      const int64_t route = 2 * index;
      append_int_list(out, route_indices + route_offsets[route],
                      route_offsets[route + 1] - route_offsets[route]);
    }
    out += ",\"source_rank\":";
    append_int(out, tf_source[index]);
    out += ",\"successor\":";
    append_int(out, tf_successor[index]);
    out += ",\"flow_id\":";
    append_int(out, index);
    out += '}';
  }
  out += "],";

  out += "\"sent_waits\":[";
  {
    bool first = true;
    for (int64_t index = 0; index < flow_count; ++index) {
      const int64_t sent_op = tf_sent[index];
      if (sent_op < 0 ||
          waiter_offsets[sent_op] == waiter_offsets[sent_op + 1]) {
        continue;
      }
      if (!first) {
        out += ',';
      }
      first = false;
      out += "{\"sent_flow\":";
      append_int(out, index);
      out += ",\"waiting_operations\":";
      append_int_list(out, waiter_indices + waiter_offsets[sent_op],
                      waiter_offsets[sent_op + 1] - waiter_offsets[sent_op]);
      out += '}';
    }
  }
  out += "],";

  out += "\"world_size\":";
  append_int(out, world_size);
  out += '}';

  return true;
}

using Words = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using Table = std::pair<Words, Words>;

std::vector<const int64_t*> column_pointers(const std::vector<Words>& columns) {
  std::vector<const int64_t*> pointers;
  for (const Words& column : columns) {
    pointers.push_back(column.data());
  }
  return pointers;
}

// The scenario document's bytes. The arrays are the program's own columns, so
// the document is written with no Python object held.
py::bytes export_ns3(
    int64_t world_size, int64_t node_count, int64_t payload_mtu_bytes,
    int64_t data_header_bytes, int64_t ack_wire_bytes,
    int64_t interframe_gap_ns, bool ack_high_priority, bool pfc_enabled,
    int64_t switch_buffer_bytes, int64_t switch_reserve_bytes,
    int64_t switch_resume_offset_bytes, int64_t pfc_threshold_shift,
    int64_t ecn_kmin_bytes, int64_t ecn_kmax_bytes,
    const std::string& ecn_pmax_text, int64_t steps_ride_one_peer_connection,
    int64_t gpus_per_server, const Words& does_node_mark_ecn,
    const Words& does_node_send_pfc, const Words& op_rank,
    const Words& op_duration_ns, const Table& successors,
    const Table& wait_targets, const Table& waiters,
    const Words& predecessor_counts, const std::vector<Words>& flow_columns,
    const std::vector<Words>& link_columns, const Words& node_device_kinds,
    const Table& nexthops, const Table& routes) {
  if (flow_columns.size() != 11 || link_columns.size() != 5) {
    throw py::value_error(
        "an ns-3 export reads eleven flow columns and five link columns");
  }
  // A program with no flows declares no node, whatever its columns hold.
  if (does_node_mark_ecn.size() < node_count ||
      does_node_send_pfc.size() < node_count ||
      node_device_kinds.size() < node_count) {
    throw py::value_error(
        "an ns-3 export reads one device kind, does_node_mark_ecn and "
        "does_node_send_pfc value a node");
  }
  const std::vector<const int64_t*> flows = column_pointers(flow_columns);
  const std::vector<const int64_t*> links = column_pointers(link_columns);
  std::string text;
  bool written = false;
  int64_t node_without_device = -1;
  {
    py::gil_scoped_release release;
    written = write_scenario(
        world_size, node_count, payload_mtu_bytes, data_header_bytes,
        ack_wire_bytes, interframe_gap_ns, ack_high_priority, pfc_enabled,
        switch_buffer_bytes, switch_reserve_bytes, switch_resume_offset_bytes,
        pfc_threshold_shift, ecn_kmin_bytes, ecn_kmax_bytes,
        reinterpret_cast<const uint8_t*>(ecn_pmax_text.data()),
        static_cast<int64_t>(ecn_pmax_text.size()),
        steps_ride_one_peer_connection, gpus_per_server,
        does_node_mark_ecn.data(), does_node_send_pfc.data(), op_rank.data(),
        op_duration_ns.data(), op_rank.size(), successors.first.data(),
        successors.second.data(), wait_targets.first.data(),
        wait_targets.second.data(), waiters.first.data(), waiters.second.data(),
        predecessor_counts.data(), flows.data(), flow_columns[0].size(),
        links.data(), link_columns[0].size(), node_device_kinds.data(),
        nexthops.first.data(), nexthops.first.size(), nexthops.second.data(),
        routes.first.data(), routes.second.data(), text, &node_without_device);
  }
  if (node_without_device >= 0) {
    const bool does_send_pfc =
        does_node_send_pfc.data()[node_without_device] != 0;
    throw py::value_error("node " + std::to_string(node_without_device) +
                          " has no ns-3 device: it " +
                          (does_send_pfc ? "sends PFC and marks no ECN"
                                         : "marks ECN and sends no PFC"));
  }
  if (!written) {
    throw py::value_error("an NVLS program has no ns-3 export");
  }
  return py::bytes(text);
}

}  // namespace

void bind_ns3_export(py::module_& module) {
  module.def(
      "export_ns3", &export_ns3, py::kw_only(), py::arg("world_size"),
      py::arg("node_count"), py::arg("payload_mtu_bytes"),
      py::arg("data_header_bytes"), py::arg("ack_wire_bytes"),
      py::arg("interframe_gap_ns"), py::arg("ack_high_priority"),
      py::arg("pfc_enabled"), py::arg("switch_buffer_bytes"),
      py::arg("switch_reserve_bytes"), py::arg("switch_resume_offset_bytes"),
      py::arg("pfc_threshold_shift"), py::arg("ecn_kmin_bytes"),
      py::arg("ecn_kmax_bytes"), py::arg("ecn_pmax_text"),
      py::arg("steps_ride_one_peer_connection"), py::arg("gpus_per_server"),
      py::arg("does_node_mark_ecn"), py::arg("does_node_send_pfc"),
      py::arg("op_rank"), py::arg("op_duration_ns"), py::arg("successors"),
      py::arg("wait_targets"), py::arg("waiters"),
      py::arg("predecessor_counts"), py::arg("flow_columns"),
      py::arg("link_columns"), py::arg("node_device_kinds"),
      py::arg("nexthops"), py::arg("routes"));
}
