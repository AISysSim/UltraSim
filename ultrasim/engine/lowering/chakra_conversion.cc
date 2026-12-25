// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The Chakra converter: every rank's Chakra ET bytes in, the `OpGraph` record
// stream (`op_graph_schema/op_graph.proto`) out. Every rule that reads a
// Chakra trace is here. A trace is read as ASTRA-sim reads it
// (`astra-sim/workload/Workload.cc`, `HardwareResource.cc`): its node types,
// the attributes ASTRA-sim's feeder reads, its process groups, its
// dependencies and its hardware resources. Each port names the ASTRA-sim
// function it ports; each rule of UltraSim's own says why it exists. No
// attribute of UltraSim's own is read. The lowering reads only the `OpGraph`
// this writes.
//
// Built out of band by `python -m ultrasim.build` and reached through ctypes.

#include <charconv>
#include <queue>

#include "lowering.h"

using lowering::list_repr;
using lowering::tuple_repr;

namespace {

// ---------------------------------------------------------------------------
// Chakra ET on the wire.
//
// The workload crosses the seam as the bytes a `.et` file holds: a stream of
// length-delimited messages, a `GlobalMetadata` and then one `Node` each. Only
// the fields the conversion reads are decoded, and every other field is
// skipped by its wire type, so a richer trace still decodes. Field numbers are
// `et_def.proto`'s.

constexpr int64_t ATTRIBUTE_INT64 = 0;
constexpr int64_t ATTRIBUTE_STRING = 1;
constexpr int64_t ATTRIBUTE_INT64_LIST = 2;
constexpr int64_t ATTRIBUTE_UNSUPPORTED = 3;
constexpr int64_t ATTRIBUTE_BOOL = 4;

constexpr int64_t METADATA_NODE = 1;
constexpr int64_t COMP_NODE = 4;
constexpr int64_t COMM_SEND_NODE = 5;
constexpr int64_t COMM_RECV_NODE = 6;
constexpr int64_t COMM_COLL_NODE = 7;

constexpr int64_t ET_ALL_REDUCE = 0;
constexpr int64_t ET_ALL_GATHER = 2;
constexpr int64_t ET_BROADCAST = 5;
constexpr int64_t ET_ALL_TO_ALL = 6;
constexpr int64_t ET_REDUCE_SCATTER = 7;

// The Chakra comm type as a collective kind. An unlisted type is one UltraSim
// does not run.
bool decode_collective_kind(int64_t comm_type, int64_t* kind) {
  switch (comm_type) {
    case ET_ALL_REDUCE:
      *kind = COLLECTIVE_ALL_REDUCE;
      return true;
    case ET_ALL_GATHER:
      *kind = COLLECTIVE_ALL_GATHER;
      return true;
    case ET_REDUCE_SCATTER:
      *kind = COLLECTIVE_REDUCE_SCATTER;
      return true;
    case ET_ALL_TO_ALL:
      *kind = COLLECTIVE_ALL_TO_ALL;
      return true;
    case ET_BROADCAST:
      *kind = COLLECTIVE_BROADCAST;
      return true;
    default:
      return false;
  }
}

// Attribute names and string values repeat across every node, so the decoder
// keeps one table of them and an index per attribute instead of a copy per
// read.
struct StringTable {
  std::unordered_map<std::string, int64_t> ids;
  std::vector<std::string> values;

  int64_t intern(const uint8_t* data, int64_t size) {
    std::string text(reinterpret_cast<const char*>(data),
                     static_cast<size_t>(size));
    auto found = ids.find(text);
    if (found != ids.end()) {
      return found->second;
    }
    const int64_t id = static_cast<int64_t>(values.size());
    ids.emplace(text, id);
    values.push_back(std::move(text));
    return id;
  }
};

// One rank's trace as flat columns: five words a node (id, type,
// duration_micros, and its name's byte range in the trace), its dependencies
// and its attributes by node.
struct DecodedTrace {
  std::vector<int64_t> node_fields;
  std::vector<int64_t> ctrl_offsets;
  std::vector<int64_t> ctrl_values;
  std::vector<int64_t> data_offsets;
  std::vector<int64_t> data_values;
  std::vector<int64_t> attr_offsets;
  std::vector<int64_t> attr_fields;
  std::vector<int64_t> list_values;
  StringTable strings;
  // The `inputs.values` of each `METADATA_NODE`, in file order: the text that
  // names the trace's process groups.
  std::vector<std::string> process_group_texts;
  // The ids of the thread roots of a PyTorch trace, the nodes Chakra's
  // converter names `[pytorch|profiler|execution_trace|thread]`.
  std::vector<int64_t> thread_root_node_ids;
};

constexpr const char* THREAD_ROOT_NAME =
    "[pytorch|profiler|execution_trace|thread]";

// One process group of a trace: its `pg_name` and its GPUs, none for every GPU.
struct ProcessGroup {
  std::string name;
  std::vector<int64_t> ranks;
};

bool skip_field(WireCursor& cursor, uint32_t wire_type) {
  uint64_t scratch = 0;
  WireCursor block{nullptr, 0, 0};
  switch (wire_type) {
    case 0:
      return read_varint(cursor, &scratch);
    case 1:
      cursor.at += 8;
      return cursor.at <= cursor.size;
    case 2:
      return read_block(cursor, &block);
    case 5:
      cursor.at += 4;
      return cursor.at <= cursor.size;
    default:
      return false;
  }
}

bool decode_attribute(WireCursor block, DecodedTrace& trace) {
  int64_t name_id = -1;
  int64_t kind = ATTRIBUTE_UNSUPPORTED;
  int64_t first = 0;
  int64_t last = 0;
  while (block.at < block.size) {
    uint64_t key = 0;
    if (!read_varint(block, &key)) {
      return false;
    }
    const uint32_t field = static_cast<uint32_t>(key >> 3);
    const uint32_t wire_type = static_cast<uint32_t>(key & 7);
    WireCursor payload{nullptr, 0, 0};
    uint64_t value = 0;
    if (field == 1 && wire_type == 2) {
      if (!read_block(block, &payload)) {
        return false;
      }
      name_id = trace.strings.intern(payload.data + payload.at,
                                     payload.size - payload.at);
    } else if ((field == 7 || field == 9 || field == 11 || field == 13) &&
               wire_type == 0) {
      // Chakra's `int32_val`, `int64_val`, `uint32_val` and `uint64_val`: one
      // integer, whichever width the writer chose.
      if (!read_varint(block, &value)) {
        return false;
      }
      kind = ATTRIBUTE_INT64;
      first = static_cast<int64_t>(value);
    } else if (field == 27 && wire_type == 0) {
      // Chakra's `bool_val`.
      if (!read_varint(block, &value)) {
        return false;
      }
      kind = ATTRIBUTE_BOOL;
      first = value != 0 ? 1 : 0;
    } else if (field == 29 && wire_type == 2) {
      if (!read_block(block, &payload)) {
        return false;
      }
      kind = ATTRIBUTE_STRING;
      first = trace.strings.intern(payload.data + payload.at,
                                   payload.size - payload.at);
    } else if (field == 10 && wire_type == 2) {
      if (!read_block(block, &payload)) {
        return false;
      }
      kind = ATTRIBUTE_INT64_LIST;
      first = static_cast<int64_t>(trace.list_values.size());
      while (payload.at < payload.size) {
        uint64_t entry = 0;
        if (!read_varint(payload, &entry)) {
          return false;
        }
        const uint32_t entry_field = static_cast<uint32_t>(entry >> 3);
        const uint32_t entry_wire = static_cast<uint32_t>(entry & 7);
        if (entry_field == 1) {
          if (!read_repeated_varint(payload, entry_wire, trace.list_values)) {
            return false;
          }
        } else if (!skip_field(payload, entry_wire)) {
          return false;
        }
      }
      last = static_cast<int64_t>(trace.list_values.size());
    } else if (!skip_field(block, wire_type)) {
      return false;
    }
  }
  if (name_id < 0) {
    return false;
  }
  trace.attr_fields.push_back(name_id);
  trace.attr_fields.push_back(kind);
  trace.attr_fields.push_back(first);
  trace.attr_fields.push_back(last);
  return true;
}

bool decode_input_values(WireCursor block, std::string* values) {
  while (block.at < block.size) {
    uint64_t key = 0;
    if (!read_varint(block, &key)) {
      return false;
    }
    const uint32_t field = static_cast<uint32_t>(key >> 3);
    const uint32_t wire_type = static_cast<uint32_t>(key & 7);
    WireCursor payload{nullptr, 0, 0};
    if (field == 1 && wire_type == 2) {
      if (!read_block(block, &payload)) {
        return false;
      }
      values->assign(reinterpret_cast<const char*>(payload.data + payload.at),
                     static_cast<size_t>(payload.size - payload.at));
    } else if (!skip_field(block, wire_type)) {
      return false;
    }
  }
  return true;
}

bool decode_node(WireCursor block, DecodedTrace& trace) {
  int64_t id = 0;
  int64_t type = 0;
  int64_t duration_micros = 0;
  int64_t name_begin = 0;
  int64_t name_end = 0;
  bool is_thread_root = false;
  std::string input_values;
  while (block.at < block.size) {
    uint64_t key = 0;
    if (!read_varint(block, &key)) {
      return false;
    }
    const uint32_t field = static_cast<uint32_t>(key >> 3);
    const uint32_t wire_type = static_cast<uint32_t>(key & 7);
    WireCursor payload{nullptr, 0, 0};
    uint64_t value = 0;
    if (field == 1 && wire_type == 0) {
      if (!read_varint(block, &value)) {
        return false;
      }
      id = static_cast<int64_t>(value);
    } else if (field == 8 && wire_type == 2) {
      // `inputs`, an `IOInfo`: its `values` is field 1.
      if (!read_block(block, &payload) ||
          !decode_input_values(payload, &input_values)) {
        return false;
      }
    } else if (field == 2 && wire_type == 2) {
      if (!read_block(block, &payload)) {
        return false;
      }
      name_begin = payload.at;
      name_end = payload.size;
      is_thread_root =
          std::string(reinterpret_cast<const char*>(payload.data) + payload.at,
                      static_cast<size_t>(payload.size - payload.at)) ==
          THREAD_ROOT_NAME;
    } else if (field == 3 && wire_type == 0) {
      if (!read_varint(block, &value)) {
        return false;
      }
      type = static_cast<int64_t>(value);
    } else if (field == 4) {
      if (!read_repeated_varint(block, wire_type, trace.ctrl_values)) {
        return false;
      }
    } else if (field == 5) {
      if (!read_repeated_varint(block, wire_type, trace.data_values)) {
        return false;
      }
    } else if (field == 7 && wire_type == 0) {
      if (!read_varint(block, &value)) {
        return false;
      }
      duration_micros = static_cast<int64_t>(value);
    } else if (field == 10 && wire_type == 2) {
      if (!read_block(block, &payload)) {
        return false;
      }
      if (!decode_attribute(payload, trace)) {
        return false;
      }
    } else if (!skip_field(block, wire_type)) {
      return false;
    }
  }
  if (type == METADATA_NODE) {
    trace.process_group_texts.push_back(std::move(input_values));
  }
  if (is_thread_root) {
    trace.thread_root_node_ids.push_back(id);
  }
  trace.node_fields.push_back(id);
  trace.node_fields.push_back(type);
  trace.node_fields.push_back(duration_micros);
  trace.node_fields.push_back(name_begin);
  trace.node_fields.push_back(name_end);
  trace.ctrl_offsets.push_back(static_cast<int64_t>(trace.ctrl_values.size()));
  trace.data_offsets.push_back(static_cast<int64_t>(trace.data_values.size()));
  trace.attr_offsets.push_back(static_cast<int64_t>(trace.attr_fields.size()) /
                               4);
  return true;
}

// The `GlobalMetadata` names nothing the conversion reads: the GPU of a trace
// is its place among the traces. Only its framing is checked.
bool decode_metadata(WireCursor block) {
  while (block.at < block.size) {
    uint64_t key = 0;
    if (!read_varint(block, &key) ||
        !skip_field(block, static_cast<uint32_t>(key & 7))) {
      return false;
    }
  }
  return true;
}

bool decode_trace(const uint8_t* data, int64_t length, DecodedTrace& trace) {
  WireCursor cursor{data, length, 0};
  WireCursor block{nullptr, 0, 0};
  if (!read_block(cursor, &block) || !decode_metadata(block)) {
    return false;
  }
  trace.ctrl_offsets.push_back(0);
  trace.data_offsets.push_back(0);
  trace.attr_offsets.push_back(0);
  while (cursor.at < cursor.size) {
    if (!read_block(cursor, &block)) {
      return false;
    }
    if (!decode_node(block, trace)) {
      return false;
    }
  }
  return true;
}

// The deepest nesting a JSON value may have before the reader refuses it.
constexpr int MAX_JSON_DEPTH = 64;

// A JSON text read left to right. Only what a process-group list holds is
// read: strings, integers, lists and objects.
struct JsonCursor {
  const std::string& text;
  size_t at = 0;

  void skip_space() {
    while (at < text.size() && (text[at] == ' ' || text[at] == '\t' ||
                                text[at] == '\n' || text[at] == '\r')) {
      ++at;
    }
  }

  bool take(char wanted) {
    skip_space();
    if (at < text.size() && text[at] == wanted) {
      ++at;
      return true;
    }
    return false;
  }

  bool read_string(std::string* value) {
    if (!take('"')) {
      return false;
    }
    value->clear();
    while (at < text.size() && text[at] != '"') {
      if (text[at] == '\\' && at + 1 < text.size()) {
        ++at;
      }
      value->push_back(text[at++]);
    }
    return take('"');
  }

  bool read_integer(int64_t* value) {
    skip_space();
    const size_t begin = at;
    if (at < text.size() && text[at] == '-') {
      ++at;
    }
    while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
      ++at;
    }
    if (at == begin || text[at - 1] == '-') {
      return false;
    }
    const auto parsed =
        std::from_chars(text.data() + begin, text.data() + at, *value);
    return parsed.ec == std::errc();
  }

  // Any value, passed over: a string, a list or an object with what it nests,
  // or a number or literal up to the next separator.
  bool skip_value(int depth = 0) {
    skip_space();
    if (at >= text.size() || depth > MAX_JSON_DEPTH) {
      return false;
    }
    std::string scratch;
    if (text[at] == '"') {
      return read_string(&scratch);
    }
    if (text[at] == '[' || text[at] == '{') {
      const char close = text[at] == '[' ? ']' : '}';
      ++at;
      if (take(close)) {
        return true;
      }
      do {
        if (close == '}' && (!read_string(&scratch) || !take(':'))) {
          return false;
        }
        if (!skip_value(depth + 1)) {
          return false;
        }
      } while (take(','));
      return take(close);
    }
    const size_t begin = at;
    while (at < text.size() && text[at] != ',' && text[at] != ']' &&
           text[at] != '}') {
      ++at;
    }
    return at > begin;
  }
};

// Chakra's converter writes the node's `inputs.values` as Python's `str` of a
// list holding one JSON text, `['[{"pg_name": "1", "ranks": [0, 1]}]']`, and
// ASTRA-sim reads the JSON between the first two and the last two characters
// (`Workload::issue_pytorch_pg_metadata`). A node of no values, `[]`, names no
// group.
bool decode_process_groups(const std::string& text,
                           std::vector<ProcessGroup>& groups) {
  if (text.size() <= 4) {
    return true;
  }
  const std::string json = text.substr(2, text.size() - 4);
  JsonCursor cursor{json};
  if (!cursor.take('[')) {
    return false;
  }
  if (cursor.take(']')) {
    return true;
  }
  do {
    ProcessGroup group;
    bool named = false;
    bool ranked = false;
    std::string key;
    if (!cursor.take('{')) {
      return false;
    }
    do {
      if (!cursor.read_string(&key) || !cursor.take(':')) {
        return false;
      }
      if (key == "pg_name") {
        named = cursor.read_string(&group.name);
        if (!named) {
          return false;
        }
      } else if (key == "ranks") {
        ranked = cursor.take('[');
        if (!ranked) {
          return false;
        }
        if (!cursor.take(']')) {
          do {
            int64_t rank = 0;
            if (!cursor.read_integer(&rank)) {
              return false;
            }
            group.ranks.push_back(rank);
          } while (cursor.take(','));
          if (!cursor.take(']')) {
            return false;
          }
        }
      } else if (!cursor.skip_value()) {
        return false;
      }
    } while (cursor.take(','));
    if (!cursor.take('}') || !named || !ranked) {
      return false;
    }
    groups.push_back(std::move(group));
  } while (cursor.take(','));
  if (!cursor.take(']')) {
    return false;
  }
  cursor.skip_space();
  return cursor.at == json.size();
}

// ---------------------------------------------------------------------------
// The conversion's refusals and its attribute readers.

struct Conversion {
  Failure failure;
  int64_t world_size = 0;

  bool refuse(int64_t kind, std::string text) {
    failure.kind = kind;
    failure.text = std::move(text);
    return false;
  }
};

std::string node_text(int64_t rank, int64_t node_id) {
  return "rank " + std::to_string(rank) + " node " + std::to_string(node_id);
}

struct AttributeView {
  int64_t count = 0;
  int64_t kind = ATTRIBUTE_UNSUPPORTED;
  int64_t first = 0;
  int64_t last = 0;
};

int64_t trace_name_id(const DecodedTrace& trace, const std::string& name) {
  auto found = trace.strings.ids.find(name);
  return found == trace.strings.ids.end() ? -1 : found->second;
}

AttributeView attribute_view(const DecodedTrace& trace, int64_t node,
                             int64_t name_id) {
  AttributeView view;
  if (name_id < 0) {
    return view;
  }
  const int64_t begin = trace.attr_offsets[node];
  const int64_t end = trace.attr_offsets[node + 1];
  for (int64_t index = begin; index < end; ++index) {
    if (trace.attr_fields[4 * index] != name_id) {
      continue;
    }
    if (view.count == 0) {
      view.kind = trace.attr_fields[4 * index + 1];
      view.first = trace.attr_fields[4 * index + 2];
      view.last = trace.attr_fields[4 * index + 3];
    }
    ++view.count;
  }
  return view;
}

bool refuse_attribute(Conversion& out, int64_t rank, int64_t node_id,
                      const std::string& name, const AttributeView& view,
                      const char* wanted) {
  if (view.count != 1) {
    return out.refuse(RAISE_VALUE_ERROR, node_text(rank, node_id) +
                                             " must carry exactly one " +
                                             quoted(name) + " attribute");
  }
  return out.refuse(RAISE_VALUE_ERROR, node_text(rank, node_id) +
                                           " attribute " + quoted(name) +
                                           " must be " + wanted);
}

bool read_integer(Conversion& out, const DecodedTrace& trace, int64_t rank,
                  int64_t node, int64_t node_id, const std::string& name,
                  int64_t name_id, int64_t* value) {
  const AttributeView view = attribute_view(trace, node, name_id);
  if (view.count != 1 || view.kind != ATTRIBUTE_INT64) {
    return refuse_attribute(out, rank, node_id, name, view, "an int64");
  }
  *value = view.first;
  return true;
}

// Absent is not an error, anything else reads as an int64.
bool read_optional_integer(Conversion& out, const DecodedTrace& trace,
                           int64_t rank, int64_t node, int64_t node_id,
                           const std::string& name, int64_t name_id,
                           bool* present, int64_t* value) {
  const AttributeView view = attribute_view(trace, node, name_id);
  if (view.count == 0) {
    *present = false;
    return true;
  }
  *present = true;
  return read_integer(out, trace, rank, node, node_id, name, name_id, value);
}

bool rank_in_world(Conversion& out, int64_t rank) {
  if (rank < 0) {
    return out.refuse(
        RAISE_VALUE_ERROR,
        "rank must be a non-negative integer, got " + std::to_string(rank));
  }
  if (rank >= out.world_size) {
    return out.refuse(RAISE_VALUE_ERROR, "rank " + std::to_string(rank) +
                                             " is outside world_size " +
                                             std::to_string(out.world_size));
  }
  return true;
}

// A `pg_name` as the integer ASTRA-sim reads it with, or -1 when the text is
// not one.
int64_t process_group_number(const std::string& name) {
  int64_t number = -1;
  const char* end = name.data() + name.size();
  const auto parsed = std::from_chars(name.data(), end, number);
  return parsed.ec == std::errc() && parsed.ptr == end && number >= 0 ? number
                                                                      : -1;
}

// The process groups GPU `rank`'s trace declares, by number. A group of no
// GPU is every GPU, as ASTRA-sim reads it
// (`Workload::issue_pytorch_pg_metadata`). A trace that declares one group
// twice with different GPUs is refused.
bool read_process_groups(Conversion& out, const DecodedTrace& trace,
                         int64_t rank,
                         std::map<int64_t, std::vector<int64_t>>* groups) {
  const std::string owner = "GPU " + std::to_string(rank) + "'s trace";
  for (const std::string& text : trace.process_group_texts) {
    std::vector<ProcessGroup> declared;
    if (!decode_process_groups(text, declared)) {
      return out.refuse(RAISE_VALUE_ERROR,
                        owner +
                            " holds a metadata node whose inputs.values is not "
                            "a list of process groups: " +
                            quoted(text));
    }
    for (ProcessGroup& group : declared) {
      const int64_t number = process_group_number(group.name);
      if (number < 0) {
        return out.refuse(RAISE_VALUE_ERROR,
                          owner + " declares process group " +
                              quoted(group.name) +
                              ", and a pg_name is a non-negative integer");
      }
      if (group.ranks.empty()) {
        for (int64_t member = 0; member < out.world_size; ++member) {
          group.ranks.push_back(member);
        }
      }
      const auto placed = groups->emplace(number, group.ranks);
      if (!placed.second && placed.first->second != group.ranks) {
        return out.refuse(RAISE_VALUE_ERROR,
                          owner + " declares process group " +
                              std::to_string(number) + " as GPUs " +
                              tuple_repr(placed.first->second) + " and as " +
                              tuple_repr(group.ranks));
      }
    }
  }
  return true;
}

// UltraSim's own: attribute names that UltraSim's own tools set on a Chakra
// node and that ASTRA-sim does not read. A trace that sets one is refused by
// name, so that it never runs as if the attribute were unset.
constexpr std::array<const char*, 10> UNREAD_ATTRIBUTES = {
    "duration_ns",
    "sync_type",
    "host_ns",
    "collective_id",
    "launch_latency_ns",
    "realization",
    "route",
    "split_bytes",
    "steps_ride_one_peer_connection",
    "custom_input_copy_ns"};

bool check_unread_attributes(Conversion& out, const DecodedTrace& trace,
                             int64_t rank) {
  std::vector<std::pair<int64_t, const char*>> unread;
  for (const char* name : UNREAD_ATTRIBUTES) {
    const int64_t name_id = trace_name_id(trace, name);
    if (name_id >= 0) {
      unread.emplace_back(name_id, name);
    }
  }
  if (unread.empty()) {
    return true;
  }
  const int64_t node_count = static_cast<int64_t>(trace.node_fields.size()) / 5;
  for (int64_t node = 0; node < node_count; ++node) {
    for (int64_t index = trace.attr_offsets[node];
         index < trace.attr_offsets[node + 1]; ++index) {
      for (const auto& entry : unread) {
        if (trace.attr_fields[4 * index] == entry.first) {
          return out.refuse(
              RAISE_VALUE_ERROR,
              node_text(rank, trace.node_fields[5 * node]) + " sets " +
                  quoted(entry.second) +
                  ", which UltraSim does not read from a Chakra trace");
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// One rank's trace converted: its operations before they are ordered, the
// collective launches and message ends they hold, and the edges between them.

// Which operation of a node an item is: the node itself, or the wait of a
// collective node or a send node.
constexpr int64_t ITEM_NODE = 0;
constexpr int64_t ITEM_WAIT = 1;

// The lanes of a rank, as ASTRA-sim's `HardwareResource::occupy` holds them:
// one CPU operation, one GPU compute operation and one GPU communication
// operation (a collective or a send) in flight at a time. A receive holds no
// resource, and a wait the conversion makes is no node of the trace, so each
// of the two is on a lane of its own, from `FIRST_OWN_LANE` up: the lowering
// orders an operation after the latest earlier holder of its lane.
constexpr int64_t CPU_LANE = 0;
constexpr int64_t GPU_COMPUTE_LANE = 0;
constexpr int64_t GPU_COMMUNICATION_LANE = 1;
constexpr int64_t FIRST_OWN_LANE = 2;

// One operation the conversion writes.
struct Item {
  int64_t node = 0;  // the node's index in the decoded trace
  int64_t node_id = 0;
  int64_t role = ITEM_NODE;
  int64_t action = ACTION_COMPUTE;
  int64_t hardware_kind = HARDWARE_GPU;
  // A compute's duration_ns; a collective's call, a send's or a receive's
  // message, once the joining numbers them.
  int64_t value = 0;
  // Item indices, as ranges of `RankConversion::after` and `::waited`.
  int64_t after_begin = 0;
  int64_t after_end = 0;
  int64_t waited_begin = 0;
  int64_t waited_end = 0;
};

// One collective's identity across ranks: its GPUs, its process group, and
// its position among its rank's collectives of that group in list order.
struct CollectiveIdentity {
  std::vector<int64_t> participants;
  int64_t group = 0;
  int64_t position = 0;

  bool operator<(const CollectiveIdentity& other) const {
    if (participants != other.participants) {
      return participants < other.participants;
    }
    if (group != other.group) {
      return group < other.group;
    }
    return position < other.position;
  }

  std::string repr() const {
    return "of process group " + std::to_string(group) + " over GPUs " +
           tuple_repr(participants) + " at position " +
           std::to_string(position);
  }
};

struct CollectiveLaunch {
  int64_t item = 0;
  CollectiveIdentity identity;
  int64_t kind = 0;
  int64_t bytes = 0;
  std::optional<int64_t> root;
};

struct MessageEnd {
  int64_t item = 0;
  bool is_send = false;
  int64_t source = 0;
  int64_t destination = 0;
  int64_t bytes = 0;
  int64_t tag = 0;
  // A rank's sends to one peer under one `comm_tag`, in list order, join that
  // peer's receives from the rank under the tag, in list order.
  std::string key;
};

struct RankConversion {
  std::vector<Item> items;
  std::vector<int64_t> after;
  std::vector<int64_t> waited;
  std::vector<CollectiveLaunch> launches;
  std::vector<MessageEnd> message_ends;
};

// What the first pass finds of a rank: its operation nodes in id order, its
// metadata nodes in id order, and its process groups.
struct RankShape {
  std::vector<int64_t> order;
  std::vector<int64_t> metadata_node_ids;
  std::vector<int64_t> metadata_nodes;
  std::map<int64_t, std::vector<int64_t>> process_groups;
};

// The first pass over every rank: node ids checked and sorted, metadata nodes
// set apart, and every process group read, so that two traces that declare
// one group as different GPUs are refused.
bool shape_ranks(Conversion& out, const std::vector<DecodedTrace>& traces,
                 std::vector<RankShape>* shapes) {
  const int64_t world_size = out.world_size;
  // The GPUs of each process group and the first GPU whose trace declared it:
  // every trace that declares a group gives it the same GPUs.
  std::map<int64_t, std::pair<int64_t, std::vector<int64_t>>> group_to_first;
  shapes->resize(static_cast<size_t>(world_size));
  for (int64_t rank = 0; rank < world_size; ++rank) {
    const DecodedTrace& trace = traces[static_cast<size_t>(rank)];
    RankShape& shape = (*shapes)[static_cast<size_t>(rank)];
    const int64_t node_count =
        static_cast<int64_t>(trace.node_fields.size()) / 5;
    std::vector<int64_t>& order = shape.order;
    order.resize(static_cast<size_t>(node_count));
    for (int64_t index = 0; index < node_count; ++index) {
      order[static_cast<size_t>(index)] = index;
    }
    std::stable_sort(
        order.begin(), order.end(), [&trace](int64_t left, int64_t right) {
          return trace.node_fields[5 * left] < trace.node_fields[5 * right];
        });
    for (size_t position = 1; position < order.size(); ++position) {
      const int64_t node_id = trace.node_fields[5 * order[position]];
      if (trace.node_fields[5 * order[position - 1]] == node_id) {
        return out.refuse(RAISE_VALUE_ERROR, "rank " + std::to_string(rank) +
                                                 " has duplicate node ID " +
                                                 std::to_string(node_id));
      }
    }
    // A metadata node is no operation: it holds the trace's process groups.
    for (const int64_t node : order) {
      if (trace.node_fields[5 * node + 1] == METADATA_NODE) {
        shape.metadata_node_ids.push_back(trace.node_fields[5 * node]);
        shape.metadata_nodes.push_back(node);
      }
    }
    order.erase(std::remove_if(order.begin(), order.end(),
                               [&trace](int64_t node) {
                                 return trace.node_fields[5 * node + 1] ==
                                        METADATA_NODE;
                               }),
                order.end());
    if (!read_process_groups(out, trace, rank, &shape.process_groups)) {
      return false;
    }
    for (const auto& group : shape.process_groups) {
      const auto placed = group_to_first.emplace(
          group.first, std::make_pair(rank, group.second));
      if (!placed.second && placed.first->second.second != group.second) {
        return out.refuse(RAISE_VALUE_ERROR,
                          "GPU " + std::to_string(placed.first->second.first) +
                              "'s trace declares process group " +
                              std::to_string(group.first) + " as GPUs " +
                              tuple_repr(placed.first->second.second) +
                              ", and GPU " + std::to_string(rank) +
                              "'s trace as " + tuple_repr(group.second));
      }
    }
  }
  return true;
}

// A rank's dependencies resolved to items. A dependency on a collective or a
// send is a dependency on its wait.
class DependencyResolver {
 public:
  DependencyResolver(Conversion& out, const std::vector<DecodedTrace>& traces,
                     int64_t rank, const RankShape& shape,
                     const std::vector<int64_t>& sorted_ids)
      : out_(out),
        traces_(traces),
        trace_(traces[static_cast<size_t>(rank)]),
        rank_(rank),
        shape_(shape),
        sorted_ids_(sorted_ids),
        wait_items_(sorted_ids.size(), -1),
        metadata_states_(shape.metadata_node_ids.size(), 0),
        metadata_items_(shape.metadata_node_ids.size()) {}

  // The items node `node` (an index of the decoded trace) depends on, from
  // both of its lists, appended to `items`, sorted and each once. ASTRA-sim's
  // feeder holds a node until every node of its `ctrl_deps` and its
  // `data_deps` has finished, so both lists are one.
  bool resolve(int64_t node, std::vector<int64_t>* items) {
    items->clear();
    const int64_t node_id = trace_.node_fields[5 * node];
    // UltraSim's own: a thread root of a PyTorch trace has the process root as
    // its caller, and Chakra's converter writes no process root, so a
    // dependency of a thread root on a node absent from its trace is one
    // already met. Without the rule no PyTorch trace converted by Chakra
    // could be read.
    const bool is_thread_root =
        std::find(trace_.thread_root_node_ids.begin(),
                  trace_.thread_root_node_ids.end(),
                  node_id) != trace_.thread_root_node_ids.end();
    for (int pass = 0; pass < 2; ++pass) {
      const std::vector<int64_t>& offsets =
          pass == 0 ? trace_.ctrl_offsets : trace_.data_offsets;
      const std::vector<int64_t>& values =
          pass == 0 ? trace_.ctrl_values : trace_.data_values;
      for (int64_t at = offsets[node]; at < offsets[node + 1]; ++at) {
        if (!resolve_one(node_id, values[at], is_thread_root && pass == 0,
                         items)) {
          return false;
        }
      }
    }
    std::sort(items->begin(), items->end());
    items->erase(std::unique(items->begin(), items->end()), items->end());
    return true;
  }

  // The item of the wait of the collective or the send at position `at` of
  // `sorted_ids`, made on the first call: wait k is item `node count + k`.
  int64_t take_wait(size_t at) {
    if (wait_items_[at] < 0) {
      wait_items_[at] =
          static_cast<int64_t>(sorted_ids_.size() + waited_positions_.size());
      waited_positions_.push_back(static_cast<int64_t>(at));
    }
    return wait_items_[at];
  }

  // The positions, in `sorted_ids`, of the collectives and the sends that
  // took a wait, in the order the waits were made.
  const std::vector<int64_t>& waited_positions() const {
    return waited_positions_;
  }

 private:
  bool resolve_one(int64_t node_id, int64_t dependency,
                   bool is_dropped_if_absent, std::vector<int64_t>* items) {
    const auto metadata =
        std::lower_bound(shape_.metadata_node_ids.begin(),
                         shape_.metadata_node_ids.end(), dependency);
    if (metadata != shape_.metadata_node_ids.end() && *metadata == dependency) {
      return resolve_metadata(
          static_cast<size_t>(metadata - shape_.metadata_node_ids.begin()),
          items);
    }
    const auto found =
        std::lower_bound(sorted_ids_.begin(), sorted_ids_.end(), dependency);
    if (found != sorted_ids_.end() && *found == dependency) {
      const size_t at = static_cast<size_t>(found - sorted_ids_.begin());
      const int64_t type = trace_.node_fields[5 * shape_.order[at] + 1];
      // A node that depends on a send starts on `PacketSent`, which
      // `Workload::issue_send_comm` registers (`convert_rank`).
      items->push_back(type == COMM_COLL_NODE || type == COMM_SEND_NODE
                           ? take_wait(at)
                           : static_cast<int64_t>(at));
      return true;
    }
    if (is_dropped_if_absent) {
      return true;
    }
    // A node id this rank does not own may still be another's, and naming
    // that rank is what tells a cross-rank edge from a typo.
    std::vector<int64_t> owners;
    for (int64_t other = 0; other < out_.world_size; ++other) {
      const DecodedTrace& elsewhere = traces_[static_cast<size_t>(other)];
      const int64_t count =
          static_cast<int64_t>(elsewhere.node_fields.size()) / 5;
      for (int64_t index = 0; index < count; ++index) {
        if (elsewhere.node_fields[5 * index] == dependency) {
          owners.push_back(other);
          break;
        }
      }
    }
    if (!owners.empty()) {
      return out_.refuse(RAISE_PROGRAM_ERROR,
                         node_text(rank_, node_id) +
                             " has cross-rank dependency node " +
                             std::to_string(dependency) + " owned by ranks " +
                             list_repr(owners));
    }
    return out_.refuse(RAISE_PROGRAM_ERROR,
                       node_text(rank_, node_id) +
                           " references unknown local node " +
                           std::to_string(dependency));
  }

  // ASTRA-sim issues a metadata node once its dependencies have finished and
  // finishes it at once (`Workload::issue_metadata`, `Workload::skip_invalid`),
  // so a dependency on it is a dependency on what it depends on.
  bool resolve_metadata(size_t index, std::vector<int64_t>* items) {
    if (metadata_states_[index] == METADATA_RESOLVING) {
      return out_.refuse(RAISE_PROGRAM_ERROR,
                         node_text(rank_, shape_.metadata_node_ids[index]) +
                             " is a metadata node that depends on itself");
    }
    if (metadata_states_[index] == METADATA_UNRESOLVED) {
      metadata_states_[index] = METADATA_RESOLVING;
      std::vector<int64_t> resolved;
      const int64_t node = shape_.metadata_nodes[index];
      for (int pass = 0; pass < 2; ++pass) {
        const std::vector<int64_t>& offsets =
            pass == 0 ? trace_.ctrl_offsets : trace_.data_offsets;
        const std::vector<int64_t>& values =
            pass == 0 ? trace_.ctrl_values : trace_.data_values;
        for (int64_t at = offsets[node]; at < offsets[node + 1]; ++at) {
          if (!resolve_one(shape_.metadata_node_ids[index], values[at], false,
                           &resolved)) {
            return false;
          }
        }
      }
      metadata_items_[index] = std::move(resolved);
      metadata_states_[index] = METADATA_RESOLVED;
    }
    items->insert(items->end(), metadata_items_[index].begin(),
                  metadata_items_[index].end());
    return true;
  }

  static constexpr int METADATA_UNRESOLVED = 0;
  static constexpr int METADATA_RESOLVING = 1;
  static constexpr int METADATA_RESOLVED = 2;

  Conversion& out_;
  const std::vector<DecodedTrace>& traces_;
  const DecodedTrace& trace_;
  int64_t rank_;
  const RankShape& shape_;
  const std::vector<int64_t>& sorted_ids_;
  std::vector<int64_t> wait_items_;
  std::vector<int64_t> waited_positions_;
  std::vector<int> metadata_states_;
  std::vector<std::vector<int64_t>> metadata_items_;
};

// The second pass over one rank: every node's attributes read and checked and
// its dependencies resolved to items. Item p is the node at position p of
// `shape.order`; the waits follow.
bool convert_rank(Conversion& out, const std::vector<DecodedTrace>& traces,
                  int64_t rank, const RankShape& shape,
                  RankConversion* converted) {
  const int64_t world_size = out.world_size;
  const DecodedTrace& trace = traces[static_cast<size_t>(rank)];
  if (!check_unread_attributes(out, trace, rank)) {
    return false;
  }
  const std::vector<int64_t>& order = shape.order;
  const int64_t cpu_op_id = trace_name_id(trace, "is_cpu_op");
  const int64_t comm_type_id = trace_name_id(trace, "comm_type");
  const int64_t comm_size_id = trace_name_id(trace, "comm_size");
  const int64_t pg_id = trace_name_id(trace, "pg_name");
  const int64_t source_id = trace_name_id(trace, "comm_src");
  const int64_t destination_id = trace_name_id(trace, "comm_dst");
  const int64_t tag_id = trace_name_id(trace, "comm_tag");

  std::vector<int64_t> sorted_ids(order.size());
  for (size_t position = 0; position < order.size(); ++position) {
    sorted_ids[position] = trace.node_fields[5 * order[position]];
  }
  auto add_item = [&](const Item& item, const std::vector<int64_t>& after,
                      const std::vector<int64_t>& waited) {
    Item made = item;
    made.after_begin = static_cast<int64_t>(converted->after.size());
    converted->after.insert(converted->after.end(), after.begin(), after.end());
    made.after_end = static_cast<int64_t>(converted->after.size());
    made.waited_begin = static_cast<int64_t>(converted->waited.size());
    converted->waited.insert(converted->waited.end(), waited.begin(),
                             waited.end());
    made.waited_end = static_cast<int64_t>(converted->waited.size());
    converted->items.push_back(made);
  };

  DependencyResolver resolver(out, traces, rank, shape, sorted_ids);
  // Every collective and every send takes one wait. ASTRA-sim finishes a
  // collective's node when the collective finishes (`Workload::call` on
  // `CollectiveCommunicationFinished`) and a send's node when its last packet
  // has left (`Workload::call` on `PacketSent`), and a node that depends on
  // either starts then, where an `OpGraph` dependency on a collective or a
  // send operation is on its launch. A rank is done only when no GPU
  // communication is in flight (`Workload::call`'s end,
  // `num_in_flight_gpu_comm_ops == 0`, which counts sends and collectives,
  // `HardwareResource::occupy`), so a collective or a send that no node
  // depends on takes a wait too.
  for (size_t position = 0; position < order.size(); ++position) {
    const int64_t type = trace.node_fields[5 * order[position] + 1];
    if (type == COMM_COLL_NODE || type == COMM_SEND_NODE) {
      resolver.take_wait(position);
    }
  }
  std::vector<int64_t> after;
  const std::vector<int64_t> none;
  converted->items.reserve(order.size());
  for (size_t position = 0; position < order.size(); ++position) {
    const int64_t node = order[position];
    const int64_t node_id = sorted_ids[position];
    const int64_t type = trace.node_fields[5 * node + 1];
    if (trace.node_fields[5 * node + 3] == trace.node_fields[5 * node + 4]) {
      return out.refuse(RAISE_VALUE_ERROR,
                        node_text(rank, node_id) + " has an empty name");
    }
    // An absent `is_cpu_op` is false: ASTRA-sim reads it as
    // `node->is_cpu_op<bool>(false)` (`Workload::issue`).
    const AttributeView cpu_view = attribute_view(trace, node, cpu_op_id);
    if (cpu_view.count > 1 ||
        (cpu_view.count == 1 && cpu_view.kind != ATTRIBUTE_BOOL)) {
      return refuse_attribute(out, rank, node_id, "is_cpu_op", cpu_view,
                              "a bool");
    }
    const bool is_cpu_op = cpu_view.count == 1 && cpu_view.first != 0;
    // A communication node on the CPU is refused, as ASTRA-sim refuses it
    // (`Workload::issue_comm`: "Comm node should not be on CPU").
    if (is_cpu_op && type != COMP_NODE) {
      return out.refuse(RAISE_VALUE_ERROR,
                        node_text(rank, node_id) +
                            " is a communication node with is_cpu_op true, "
                            "and a communication node runs on the GPU");
    }
    Item item;
    item.node = node;
    item.node_id = node_id;

    if (type == COMP_NODE) {
      // A compute node runs for its `duration_micros`, as ASTRA-sim replays it
      // (`Workload::issue_replay`), on the CPU or the GPU by `is_cpu_op`.
      const int64_t duration_micros = trace.node_fields[5 * node + 2];
      if (duration_micros < 0) {
        return out.refuse(RAISE_VALUE_ERROR,
                          node_text(rank, node_id) +
                              " duration_micros must be non-negative, got " +
                              std::to_string(duration_micros));
      }
      item.hardware_kind = is_cpu_op ? HARDWARE_CPU : HARDWARE_GPU;
      item.value = 1000 * duration_micros;
    } else if (type == COMM_COLL_NODE) {
      // UltraSim's own: a communication node's `duration_micros` is the time
      // a real execution measured, and the simulation gives the node its own
      // time, so it is not read.
      CollectiveLaunch launch;
      launch.item = static_cast<int64_t>(position);
      int64_t comm_type = 0;
      if (!read_integer(out, trace, rank, node, node_id, "comm_type",
                        comm_type_id, &comm_type)) {
        return false;
      }
      if (!decode_collective_kind(comm_type, &launch.kind)) {
        return out.refuse(
            RAISE_PROGRAM_ERROR,
            "the parallel runtime does not support collective kind " +
                std::to_string(comm_type) + " on " + node_text(rank, node_id));
      }
      if (!read_integer(out, trace, rank, node, node_id, "comm_size",
                        comm_size_id, &launch.bytes)) {
        return false;
      }
      if (launch.bytes < 1) {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          "collective " + node_text(rank, node_id) +
                              " must carry a positive comm_size");
      }
      // A collective runs over its process group, as ASTRA-sim reads it
      // (`Workload::extract_comm_group`): no `pg_name`, an empty one and `0`
      // are every GPU, and any other is a group the trace's metadata node
      // declares.
      std::vector<int64_t>& participants = launch.identity.participants;
      const AttributeView group_view = attribute_view(trace, node, pg_id);
      if (group_view.count > 1 ||
          (group_view.count == 1 && group_view.kind != ATTRIBUTE_STRING)) {
        return refuse_attribute(out, rank, node_id, "pg_name", group_view,
                                "a string");
      }
      const std::string group_name =
          group_view.count == 0 ? "" : trace.strings.values[group_view.first];
      const int64_t group_number =
          group_name.empty() ? 0 : process_group_number(group_name);
      if (group_number < 0) {
        return out.refuse(RAISE_VALUE_ERROR, node_text(rank, node_id) +
                                                 " pg_name " +
                                                 quoted(group_name) +
                                                 " is not a non-negative "
                                                 "integer");
      }
      if (group_number == 0) {
        participants.resize(static_cast<size_t>(world_size));
        for (int64_t member = 0; member < world_size; ++member) {
          participants[static_cast<size_t>(member)] = member;
        }
      } else {
        const auto found = shape.process_groups.find(group_number);
        if (found == shape.process_groups.end()) {
          return out.refuse(RAISE_VALUE_ERROR,
                            node_text(rank, node_id) +
                                " runs on process group " +
                                std::to_string(group_number) +
                                ", which no metadata node of GPU " +
                                std::to_string(rank) + "'s trace declares");
        }
        participants = found->second;
      }
      launch.identity.group = group_number;
      if (participants.size() < 2) {
        return out.refuse(RAISE_VALUE_ERROR,
                          node_text(rank, node_id) + " runs on process group " +
                              std::to_string(group_number) +
                              ", which holds fewer than two GPUs");
      }
      std::vector<int64_t> sorted_members(participants);
      std::sort(sorted_members.begin(), sorted_members.end());
      if (std::adjacent_find(sorted_members.begin(), sorted_members.end()) !=
          sorted_members.end()) {
        return out.refuse(RAISE_VALUE_ERROR, node_text(rank, node_id) +
                                                 " runs on process group " +
                                                 std::to_string(group_number) +
                                                 ", which names a GPU twice");
      }
      for (const int64_t participant : participants) {
        if (!rank_in_world(out, participant)) {
          return false;
        }
      }
      if (std::find(participants.begin(), participants.end(), rank) ==
          participants.end()) {
        return out.refuse(RAISE_VALUE_ERROR,
                          "rank " + std::to_string(rank) + " is not in " +
                              node_text(rank, node_id) + " process group " +
                              tuple_repr(participants));
      }
      // UltraSim's own: a broadcast names its root as `comm_src`, the
      // attribute a send names its source. ASTRA-sim replays a broadcast for
      // its `duration_micros` (`Workload::issue_coll_comm`) and reads no root;
      // UltraSim simulates it, which needs the root.
      if (launch.kind == COLLECTIVE_BROADCAST) {
        int64_t root = 0;
        if (!read_integer(out, trace, rank, node, node_id, "comm_src",
                          source_id, &root)) {
          return false;
        }
        if (std::find(participants.begin(), participants.end(), root) ==
            participants.end()) {
          return out.refuse(RAISE_VALUE_ERROR,
                            "broadcast " + node_text(rank, node_id) + " root " +
                                std::to_string(root) +
                                " is not in process group " +
                                tuple_repr(participants));
        }
        launch.root = root;
      }
      item.action = ACTION_COLLECTIVE;
      converted->launches.push_back(std::move(launch));
    } else if (type == COMM_SEND_NODE || type == COMM_RECV_NODE) {
      // A send names its destination and a receive its source, as ASTRA-sim
      // reads them (`Workload::issue_send_comm`, `Workload::issue_recv_comm`):
      // the other end defaults to the GPU of the trace, and a node that names
      // it names that GPU. Its `duration_micros` is not read, as a
      // collective's is not.
      MessageEnd end;
      end.item = static_cast<int64_t>(position);
      end.is_send = type == COMM_SEND_NODE;
      bool source_declared = false;
      bool destination_declared = false;
      end.source = rank;
      end.destination = rank;
      if (!read_optional_integer(out, trace, rank, node, node_id, "comm_src",
                                 source_id, &source_declared, &end.source) ||
          !read_optional_integer(out, trace, rank, node, node_id, "comm_dst",
                                 destination_id, &destination_declared,
                                 &end.destination) ||
          !read_integer(out, trace, rank, node, node_id, "comm_size",
                        comm_size_id, &end.bytes) ||
          !read_integer(out, trace, rank, node, node_id, "comm_tag", tag_id,
                        &end.tag)) {
        return false;
      }
      if (!(end.is_send ? destination_declared : source_declared)) {
        return refuse_attribute(out, rank, node_id,
                                end.is_send ? "comm_dst" : "comm_src",
                                AttributeView{}, "an int64");
      }
      if (end.bytes < 1) {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          "point-to-point " + node_text(rank, node_id) +
                              " must carry a positive comm_size");
      }
      if (!rank_in_world(out, end.source) ||
          !rank_in_world(out, end.destination)) {
        return false;
      }
      if (end.source == end.destination) {
        return out.refuse(RAISE_VALUE_ERROR,
                          "point-to-point " + node_text(rank, node_id) +
                              " must use different endpoint ranks");
      }
      const int64_t owner = end.is_send ? end.source : end.destination;
      if (owner != rank) {
        return out.refuse(RAISE_VALUE_ERROR,
                          "rank " + std::to_string(rank) +
                              " does not own point-to-point " +
                              node_text(rank, node_id));
      }
      item.action = end.is_send ? ACTION_SEND : ACTION_RECEIVE;
      converted->message_ends.push_back(std::move(end));
    } else {
      return out.refuse(
          RAISE_PROGRAM_ERROR,
          "the parallel runtime does not support Chakra node type " +
              std::to_string(type) + " on " + node_text(rank, node_id));
    }
    if (!resolver.resolve(node, &after)) {
      return false;
    }
    add_item(item, after, none);
  }
  for (const int64_t at : resolver.waited_positions()) {
    Item wait;
    wait.node = order[static_cast<size_t>(at)];
    wait.node_id = sorted_ids[static_cast<size_t>(at)];
    wait.role = ITEM_WAIT;
    wait.action = ACTION_WAIT;
    const std::vector<int64_t> launch{at};
    add_item(wait, launch, launch);
  }
  return true;
}

// ---------------------------------------------------------------------------
// The `OpGraph` on the wire.

constexpr uint32_t WIRE_VARINT = 0;
constexpr uint32_t WIRE_BLOCK = 2;

void append_varint(std::string& out, uint64_t value) {
  while (value >= 0x80) {
    out.push_back(static_cast<char>((value & 0x7F) | 0x80));
    value >>= 7;
  }
  out.push_back(static_cast<char>(value));
}

void append_integer(std::string& out, uint32_t field, uint64_t value) {
  append_varint(out, (static_cast<uint64_t>(field) << 3) | WIRE_VARINT);
  append_varint(out, value);
}

// A field of implicit presence, which protobuf leaves out at zero.
void append_nonzero(std::string& out, uint32_t field, uint64_t value) {
  if (value != 0) {
    append_integer(out, field, value);
  }
}

void append_block(std::string& out, uint32_t field, const char* data,
                  size_t size) {
  append_varint(out, (static_cast<uint64_t>(field) << 3) | WIRE_BLOCK);
  append_varint(out, size);
  out.append(data, size);
}

void append_block(std::string& out, uint32_t field, const std::string& block) {
  append_block(out, field, block.data(), block.size());
}

void append_packed(std::string& out, uint32_t field,
                   const std::vector<int64_t>& values, std::string& scratch) {
  if (values.empty()) {
    return;
  }
  scratch.clear();
  for (const int64_t value : values) {
    append_varint(scratch, static_cast<uint64_t>(value));
  }
  append_block(out, field, scratch);
}

// One `Record` holding `body` as its `entry` field, varint-delimited.
void append_record(std::string& stream, uint32_t entry, const std::string& body,
                   std::string& record) {
  record.clear();
  append_block(record, entry, body);
  append_varint(stream, record.size());
  stream += record;
}

// UltraSim's own: a rank's items in topological order, ties to the trace's
// nodes in id order, and a wait the conversion makes right behind its
// collective or send, so that the lowering's lane rule reuses it and makes no
// wait of its own for the launch. This list order is
// each lane's order: ASTRA-sim issues whichever ready node a free resource can
// take (`Workload::issue_dep_free_nodes`), and a lane of the lowering runs its
// operations in list order, because the kernel does not change. A rank whose
// every edge already points to a lower index keeps its order. False, with the
// refusal, when the rank's dependencies form a cycle.
bool order_items(Conversion& out, int64_t rank, const RankConversion& converted,
                 std::vector<int64_t>* ordered) {
  const int64_t count = static_cast<int64_t>(converted.items.size());
  bool is_sorted = true;
  for (int64_t index = 0; index < count && is_sorted; ++index) {
    const Item& item = converted.items[static_cast<size_t>(index)];
    is_sorted = item.role == ITEM_NODE;
    for (int64_t at = item.after_begin; at < item.after_end; ++at) {
      is_sorted = is_sorted && converted.after[static_cast<size_t>(at)] < index;
    }
  }
  ordered->resize(static_cast<size_t>(count));
  if (is_sorted) {
    for (int64_t index = 0; index < count; ++index) {
      (*ordered)[static_cast<size_t>(index)] = index;
    }
    return true;
  }
  std::vector<int64_t> remaining(static_cast<size_t>(count), 0);
  std::vector<int64_t> successor_offsets(static_cast<size_t>(count) + 1, 0);
  std::vector<int64_t> successors;
  std::vector<int64_t> predecessors;
  // Each item's predecessors once, as edges into a CSR of successors.
  std::vector<std::pair<int64_t, int64_t>> edges;
  for (int64_t index = 0; index < count; ++index) {
    const Item& item = converted.items[static_cast<size_t>(index)];
    predecessors.assign(converted.after.begin() + item.after_begin,
                        converted.after.begin() + item.after_end);
    predecessors.insert(predecessors.end(),
                        converted.waited.begin() + item.waited_begin,
                        converted.waited.begin() + item.waited_end);
    std::sort(predecessors.begin(), predecessors.end());
    predecessors.erase(std::unique(predecessors.begin(), predecessors.end()),
                       predecessors.end());
    remaining[static_cast<size_t>(index)] =
        static_cast<int64_t>(predecessors.size());
    for (const int64_t predecessor : predecessors) {
      edges.emplace_back(predecessor, index);
      ++successor_offsets[static_cast<size_t>(predecessor) + 1];
    }
  }
  for (int64_t index = 0; index < count; ++index) {
    successor_offsets[static_cast<size_t>(index) + 1] +=
        successor_offsets[static_cast<size_t>(index)];
  }
  successors.resize(edges.size());
  std::vector<int64_t> cursor(successor_offsets.begin(),
                              successor_offsets.end() - 1);
  for (const auto& edge : edges) {
    successors[static_cast<size_t>(cursor[static_cast<size_t>(edge.first)]++)] =
        edge.second;
  }
  // A made wait sorts before every node of the trace that is ready with it;
  // it is ready once its launch is placed.
  auto priority = [&](int64_t index) {
    return converted.items[static_cast<size_t>(index)].role == ITEM_NODE
               ? index
               : index - count;
  };
  std::priority_queue<std::pair<int64_t, int64_t>,
                      std::vector<std::pair<int64_t, int64_t>>,
                      std::greater<std::pair<int64_t, int64_t>>>
      ready;
  for (int64_t index = 0; index < count; ++index) {
    if (remaining[static_cast<size_t>(index)] == 0) {
      ready.emplace(priority(index), index);
    }
  }
  int64_t placed = 0;
  while (!ready.empty()) {
    const int64_t index = ready.top().second;
    ready.pop();
    (*ordered)[static_cast<size_t>(placed++)] = index;
    for (int64_t at = successor_offsets[static_cast<size_t>(index)];
         at < successor_offsets[static_cast<size_t>(index) + 1]; ++at) {
      const int64_t successor = successors[static_cast<size_t>(at)];
      if (--remaining[static_cast<size_t>(successor)] == 0) {
        ready.emplace(priority(successor), successor);
      }
    }
  }
  if (placed == count) {
    return true;
  }
  for (int64_t index = 0; index < count; ++index) {
    if (remaining[static_cast<size_t>(index)] > 0) {
      return out.refuse(
          RAISE_PROGRAM_ERROR,
          node_text(rank, converted.items[static_cast<size_t>(index)].node_id) +
              " is in an operation graph dependency cycle");
    }
  }
  return true;
}

// The operation's name in the stream: its node's name, and `:wait` behind it
// for the wait of a collective or a send.
std::string item_name(const uint8_t* text, const DecodedTrace& trace,
                      const Item& item) {
  const int64_t name_begin = trace.node_fields[5 * item.node + 3];
  const int64_t name_end = trace.node_fields[5 * item.node + 4];
  std::string name(reinterpret_cast<const char*>(text + name_begin),
                   static_cast<size_t>(name_end - name_begin));
  return item.role == ITEM_WAIT ? name + ":wait" : name;
}

// The lane class of an operation: 0 the CPU's lane, 1 the GPU's compute lane,
// 2 the GPU's communication lane, and -1 a lane of its own.
int64_t lane_class(const Item& item) {
  if (item.action == ACTION_COMPUTE) {
    return item.hardware_kind == HARDWARE_CPU ? 0 : 1;
  }
  // A send holds the communication lane as ASTRA-sim's
  // `HardwareResource::occupy` holds it, until the send finishes: ASTRA-sim
  // releases it on `PacketSent` (`Workload::call`), and the lowering's send
  // holds its lane until its last packet has left the source NIC.
  return item.action == ACTION_COLLECTIVE || item.action == ACTION_SEND ? 2
                                                                        : -1;
}

// UltraSim's own: a program whose lane edges, dependencies, joined
// collectives and messages wait on one another across ranks never finishes,
// so it is refused before it is lowered, naming one operation of the cycle.
// ASTRA-sim has no such check: its ranks wait for each other without end. A
// node of the check is an operation done (a collective's launch, a send's
// release), and one more a collective call done, which is after every launch
// of the call. A send's finish waits for nothing but its release, so the
// send's node stands for its finish too. An operation is after its `after`
// entries, after the latest earlier holder of its lane (after a collective's
// call when it is one), after the calls and the sends it waits for, and a
// receive after its message's send.
struct CycleCheck {
  std::vector<int64_t> rank_bases;
  int64_t call_count = 0;
  std::vector<std::pair<int64_t, int64_t>> edges;
};

bool refuse_cross_rank_cycle(Conversion& out, const CycleCheck& check,
                             const std::vector<DecodedTrace>& traces,
                             const uint8_t* blob, const int64_t* rank_offsets,
                             const std::vector<RankConversion>& ranks,
                             const std::vector<std::vector<int64_t>>& ordered) {
  const int64_t operation_count = check.rank_bases.back();
  const int64_t node_count = operation_count + check.call_count;
  std::vector<int64_t> remaining(static_cast<size_t>(node_count), 0);
  std::vector<int64_t> successor_offsets(static_cast<size_t>(node_count) + 1,
                                         0);
  std::vector<int64_t> predecessor_offsets(static_cast<size_t>(node_count) + 1,
                                           0);
  for (const auto& edge : check.edges) {
    ++successor_offsets[static_cast<size_t>(edge.first) + 1];
    ++predecessor_offsets[static_cast<size_t>(edge.second) + 1];
    ++remaining[static_cast<size_t>(edge.second)];
  }
  for (int64_t node = 0; node < node_count; ++node) {
    successor_offsets[static_cast<size_t>(node) + 1] +=
        successor_offsets[static_cast<size_t>(node)];
    predecessor_offsets[static_cast<size_t>(node) + 1] +=
        predecessor_offsets[static_cast<size_t>(node)];
  }
  std::vector<int64_t> successors(check.edges.size());
  std::vector<int64_t> predecessors(check.edges.size());
  {
    std::vector<int64_t> successor_cursor(successor_offsets.begin(),
                                          successor_offsets.end() - 1);
    std::vector<int64_t> predecessor_cursor(predecessor_offsets.begin(),
                                            predecessor_offsets.end() - 1);
    for (const auto& edge : check.edges) {
      successors[static_cast<size_t>(
          successor_cursor[static_cast<size_t>(edge.first)]++)] = edge.second;
      predecessors[static_cast<size_t>(
          predecessor_cursor[static_cast<size_t>(edge.second)]++)] = edge.first;
    }
  }
  std::vector<int64_t> ready;
  for (int64_t node = 0; node < node_count; ++node) {
    if (remaining[static_cast<size_t>(node)] == 0) {
      ready.push_back(node);
    }
  }
  int64_t done = 0;
  while (!ready.empty()) {
    const int64_t node = ready.back();
    ready.pop_back();
    ++done;
    for (int64_t at = successor_offsets[static_cast<size_t>(node)];
         at < successor_offsets[static_cast<size_t>(node) + 1]; ++at) {
      const int64_t successor = successors[static_cast<size_t>(at)];
      if (--remaining[static_cast<size_t>(successor)] == 0) {
        ready.push_back(successor);
      }
    }
  }
  if (done == node_count) {
    return true;
  }
  // Every node left has a predecessor left, so a walk back along the first
  // one left comes round to a node it passed: that node is on a cycle, and so
  // is every node the walk passes from it.
  int64_t node = 0;
  while (remaining[static_cast<size_t>(node)] == 0) {
    ++node;
  }
  std::vector<bool> is_passed(static_cast<size_t>(node_count), false);
  auto step_back = [&](int64_t from) {
    for (int64_t at = predecessor_offsets[static_cast<size_t>(from)];; ++at) {
      const int64_t predecessor = predecessors[static_cast<size_t>(at)];
      if (remaining[static_cast<size_t>(predecessor)] > 0) {
        return predecessor;
      }
    }
  };
  while (!is_passed[static_cast<size_t>(node)]) {
    is_passed[static_cast<size_t>(node)] = true;
    node = step_back(node);
  }
  // A call's predecessors are launches, so one step from a call is an
  // operation.
  if (node >= operation_count) {
    node = step_back(node);
  }
  const int64_t rank = static_cast<int64_t>(
      std::upper_bound(check.rank_bases.begin(), check.rank_bases.end(), node) -
      check.rank_bases.begin() - 1);
  const int64_t position = node - check.rank_bases[static_cast<size_t>(rank)];
  const Item& item = ranks[static_cast<size_t>(rank)].items[static_cast<size_t>(
      ordered[static_cast<size_t>(rank)][static_cast<size_t>(position)])];
  return out.refuse(
      RAISE_PROGRAM_ERROR,
      "rank " + std::to_string(rank) + " position " + std::to_string(position) +
          " " +
          quoted(item_name(blob + rank_offsets[rank],
                           traces[static_cast<size_t>(rank)], item)) +
          " is on a cycle across ranks: its lanes, its dependencies, the "
          "collectives it joins and the messages it receives wait on one "
          "another, so it never runs");
}

// Every rank's trace into one `OpGraph` stream, or false with the refusal.
bool convert_chakra(Conversion& out, const uint8_t* blob,
                    const int64_t* rank_offsets, std::string* stream) {
  const int64_t world_size = out.world_size;
  // Trace g is GPU g's: a trace does not name its GPU.
  std::vector<DecodedTrace> traces(static_cast<size_t>(world_size));
  // A block decodes on its own, so the blocks decode together; the lowest
  // undecodable block is the one named, whichever worker reached it.
  const int64_t decoders = worker_count(world_size, 8);
  std::vector<int64_t> refused_block(static_cast<size_t>(decoders), -1);
  parallel_ranges(world_size, decoders,
                  [&](int64_t worker, int64_t begin, int64_t end) {
                    for (int64_t block = begin; block < end; ++block) {
                      const int64_t at = rank_offsets[block];
                      if (!decode_trace(blob + at, rank_offsets[block + 1] - at,
                                        traces[static_cast<size_t>(block)])) {
                        refused_block[static_cast<size_t>(worker)] = block;
                        return;
                      }
                    }
                  });
  for (const int64_t block : refused_block) {
    if (block >= 0) {
      return out.refuse(RAISE_VALUE_ERROR,
                        "trace block " + std::to_string(block) +
                            " does not decode as a Chakra execution trace");
    }
  }

  std::vector<RankShape> shapes;
  if (!shape_ranks(out, traces, &shapes)) {
    return false;
  }
  std::vector<RankConversion> ranks(static_cast<size_t>(world_size));
  std::vector<std::vector<int64_t>> ordered(static_cast<size_t>(world_size));
  std::vector<std::vector<int64_t>> item_to_position(
      static_cast<size_t>(world_size));
  for (int64_t rank = 0; rank < world_size; ++rank) {
    RankConversion& converted = ranks[static_cast<size_t>(rank)];
    if (!convert_rank(out, traces, rank, shapes[static_cast<size_t>(rank)],
                      &converted) ||
        !order_items(out, rank, converted,
                     &ordered[static_cast<size_t>(rank)])) {
      return false;
    }
    std::vector<int64_t>& positions =
        item_to_position[static_cast<size_t>(rank)];
    positions.assign(converted.items.size(), 0);
    for (size_t position = 0; position < converted.items.size(); ++position) {
      positions[static_cast<size_t>(
          ordered[static_cast<size_t>(rank)][position])] =
          static_cast<int64_t>(position);
    }
    // Collectives are joined across ranks by their position among their
    // rank's collectives of one process group, and sends and receives by
    // their position among one pair's messages under one tag, both in list
    // order: ASTRA-sim joins them in the order its ranks issue them, a
    // collective by its stream id, `communicator_group->num_streams++`
    // (`Sys::generate_collective`), and a message by its peer and its tag
    // (`Sys::front_end_sim_send`, `Sys::front_end_sim_recv`).
    std::stable_sort(converted.launches.begin(), converted.launches.end(),
                     [&positions](const CollectiveLaunch& left,
                                  const CollectiveLaunch& right) {
                       return positions[static_cast<size_t>(left.item)] <
                              positions[static_cast<size_t>(right.item)];
                     });
    std::map<int64_t, int64_t> group_to_count;
    for (CollectiveLaunch& launch : converted.launches) {
      launch.identity.position = group_to_count[launch.identity.group]++;
    }
    std::stable_sort(
        converted.message_ends.begin(), converted.message_ends.end(),
        [&positions](const MessageEnd& left, const MessageEnd& right) {
          return positions[static_cast<size_t>(left.item)] <
                 positions[static_cast<size_t>(right.item)];
        });
    std::unordered_map<std::string, int64_t> pair_to_message_count;
    for (MessageEnd& end : converted.message_ends) {
      const std::string pair = std::to_string(end.source) + ">" +
                               std::to_string(end.destination) + ":" +
                               std::to_string(end.tag);
      end.key = pair + "#" + std::to_string(pair_to_message_count[pair]++);
    }
  }

  // Each rank's launch joined into one call by its identity, the calls in
  // identity order; one call's launches agree on everything but their rank.
  std::map<CollectiveIdentity, std::map<int64_t, const CollectiveLaunch*>>
      grouped;
  for (int64_t rank = 0; rank < world_size; ++rank) {
    for (const CollectiveLaunch& launch :
         ranks[static_cast<size_t>(rank)].launches) {
      grouped[launch.identity][rank] = &launch;
    }
  }
  std::string header;
  std::string body;
  std::string record;
  std::string scratch;
  std::string collective_records;
  std::map<std::vector<int64_t>, int64_t> group_to_index;
  std::vector<const std::vector<int64_t>*> groups;
  int64_t call = 0;
  for (const auto& entry : grouped) {
    const CollectiveIdentity& identity = entry.first;
    const std::map<int64_t, const CollectiveLaunch*>& rank_to_launch =
        entry.second;
    std::vector<int64_t> declared;
    for (const auto& member : rank_to_launch) {
      declared.push_back(member.first);
    }
    std::vector<int64_t> wanted(identity.participants);
    std::sort(wanted.begin(), wanted.end());
    if (declared != wanted) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "the collective " + identity.repr() +
                            " is launched by ranks " + list_repr(declared) +
                            ", and each GPU of its process group launches "
                            "it once");
    }
    const CollectiveLaunch& first =
        *rank_to_launch.at(identity.participants.front());
    for (const int64_t rank : identity.participants) {
      const CollectiveLaunch& launch = *rank_to_launch.at(rank);
      const std::string named = "the collective " + identity.repr();
      if (launch.kind != first.kind) {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          named + " has inconsistent kinds");
      }
      if (launch.bytes != first.bytes) {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          named + " has inconsistent bytes");
      }
      if (launch.root != first.root) {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          named + " has inconsistent roots");
      }
    }
    const auto placed = group_to_index.emplace(
        identity.participants, static_cast<int64_t>(groups.size()));
    if (placed.second) {
      groups.push_back(&placed.first->first);
    }
    for (const int64_t rank : identity.participants) {
      const CollectiveLaunch& launch = *rank_to_launch.at(rank);
      ranks[static_cast<size_t>(rank)]
          .items[static_cast<size_t>(launch.item)]
          .value = call;
    }
    body.clear();
    append_integer(body, 1, static_cast<uint64_t>(first.kind));
    append_integer(body, 2, static_cast<uint64_t>(first.bytes));
    append_nonzero(body, 3, static_cast<uint64_t>(placed.first->second));
    if (first.root) {
      append_integer(body, 4, static_cast<uint64_t>(*first.root));
    }
    append_record(collective_records, 2, body, record);
    ++call;
  }

  // Each send joined with the one receive of the same message; the messages
  // are numbered in the order of the sends, rank by rank in list order.
  // UltraSim's own: a send or a receive with no peer is refused, where
  // ASTRA-sim's rank would wait for it without end.
  std::unordered_map<std::string, std::pair<int64_t, const MessageEnd*>>
      receives;
  for (int64_t rank = 0; rank < world_size; ++rank) {
    for (const MessageEnd& end :
         ranks[static_cast<size_t>(rank)].message_ends) {
      if (!end.is_send) {
        receives.emplace(end.key, std::make_pair(rank, &end));
      }
    }
  }
  std::string message_records;
  std::unordered_map<std::string, int64_t> sent;
  int64_t message = 0;
  for (int64_t rank = 0; rank < world_size; ++rank) {
    for (const MessageEnd& end :
         ranks[static_cast<size_t>(rank)].message_ends) {
      if (!end.is_send) {
        continue;
      }
      const auto found = receives.find(end.key);
      if (found == receives.end()) {
        return out.refuse(RAISE_PROGRAM_ERROR,
                          "point-to-point message " + quoted(end.key) +
                              " has no receiving operation");
      }
      const MessageEnd& receive = *found->second.second;
      if (receive.bytes != end.bytes) {
        return out.refuse(RAISE_VALUE_ERROR,
                          "point-to-point message " + quoted(end.key) +
                              " has byte mismatch: send " +
                              std::to_string(end.bytes) + ", receive " +
                              std::to_string(receive.bytes));
      }
      ranks[static_cast<size_t>(rank)]
          .items[static_cast<size_t>(end.item)]
          .value = message;
      ranks[static_cast<size_t>(found->second.first)]
          .items[static_cast<size_t>(receive.item)]
          .value = message;
      sent.emplace(end.key, message);
      body.clear();
      append_nonzero(body, 1, static_cast<uint64_t>(end.source));
      append_nonzero(body, 2, static_cast<uint64_t>(end.destination));
      append_integer(body, 3, static_cast<uint64_t>(end.bytes));
      append_record(message_records, 3, body, record);
      ++message;
    }
  }
  for (int64_t rank = 0; rank < world_size; ++rank) {
    for (const MessageEnd& end :
         ranks[static_cast<size_t>(rank)].message_ends) {
      if (!end.is_send && !sent.count(end.key)) {
        return out.refuse(RAISE_VALUE_ERROR, "point-to-point message " +
                                                 quoted(end.key) +
                                                 " has no sending operation");
      }
    }
  }

  header.clear();
  append_integer(header, 1, static_cast<uint64_t>(world_size));
  for (const std::vector<int64_t>* group : groups) {
    body.clear();
    append_packed(body, 1, *group, scratch);
    append_block(header, 2, body);
  }
  stream->clear();
  append_record(*stream, 1, header, record);
  *stream += collective_records;
  *stream += message_records;
  collective_records.clear();
  message_records.clear();

  CycleCheck check;
  check.call_count = call;
  check.rank_bases.assign(1, 0);
  for (int64_t rank = 0; rank < world_size; ++rank) {
    check.rank_bases.push_back(
        check.rank_bases.back() +
        static_cast<int64_t>(ranks[static_cast<size_t>(rank)].items.size()));
  }
  const int64_t operation_count = check.rank_bases.back();
  std::vector<int64_t> message_sends(static_cast<size_t>(message), -1);
  std::vector<std::pair<int64_t, int64_t>> message_receives;
  std::vector<int64_t> positions;
  std::string resource;
  std::string action;
  for (int64_t rank = 0; rank < world_size; ++rank) {
    const RankConversion& converted = ranks[static_cast<size_t>(rank)];
    const DecodedTrace& trace = traces[static_cast<size_t>(rank)];
    const std::vector<int64_t>& rank_order = ordered[static_cast<size_t>(rank)];
    const std::vector<int64_t>& rank_positions =
        item_to_position[static_cast<size_t>(rank)];
    const uint8_t* text = blob + rank_offsets[rank];
    const int64_t base = check.rank_bases[static_cast<size_t>(rank)];
    // The latest earlier holder of each of the three shared lanes, by
    // `lane_class`.
    int64_t lane_holders[3] = {-1, -1, -1};
    int64_t next_own_lane = FIRST_OWN_LANE;
    record.clear();
    append_integer(record, 4, static_cast<uint64_t>(rank));
    append_varint(*stream, record.size());
    *stream += record;
    for (size_t position = 0; position < rank_order.size(); ++position) {
      const Item& item =
          converted.items[static_cast<size_t>(rank_order[position])];
      const int64_t operation = base + static_cast<int64_t>(position);
      body.clear();
      append_block(body, 1, item_name(text, trace, item));
      const int64_t lane_slot = lane_class(item);
      const int64_t lane = lane_slot == 0   ? CPU_LANE
                           : lane_slot == 1 ? GPU_COMPUTE_LANE
                           : lane_slot == 2 ? GPU_COMMUNICATION_LANE
                                            : next_own_lane++;
      resource.clear();
      append_integer(
          resource, 1,
          static_cast<uint64_t>(lane_slot == 0 ? HARDWARE_CPU : HARDWARE_GPU));
      append_nonzero(resource, 2, static_cast<uint64_t>(lane));
      append_block(body, 2, resource);
      if (lane_slot >= 0) {
        const int64_t holder = lane_holders[lane_slot];
        if (holder >= 0) {
          const Item& held = converted.items[static_cast<size_t>(
              rank_order[static_cast<size_t>(holder)])];
          check.edges.emplace_back(held.action == ACTION_COLLECTIVE
                                       ? operation_count + held.value
                                       : base + holder,
                                   operation);
        }
        lane_holders[lane_slot] = static_cast<int64_t>(position);
      }
      positions.clear();
      for (int64_t at = item.after_begin; at < item.after_end; ++at) {
        positions.push_back(rank_positions[static_cast<size_t>(
            converted.after[static_cast<size_t>(at)])]);
      }
      std::sort(positions.begin(), positions.end());
      for (const int64_t before : positions) {
        check.edges.emplace_back(base + before, operation);
      }
      append_packed(body, 3, positions, scratch);
      action.clear();
      switch (item.action) {
        case ACTION_COMPUTE:
          append_nonzero(action, 1, static_cast<uint64_t>(item.value));
          append_block(body, ACTION_COMPUTE, action);
          break;
        case ACTION_WAIT:
          positions.clear();
          for (int64_t at = item.waited_begin; at < item.waited_end; ++at) {
            const int64_t launch = converted.waited[static_cast<size_t>(at)];
            const int64_t launch_position =
                rank_positions[static_cast<size_t>(launch)];
            const Item& launched = converted.items[static_cast<size_t>(launch)];
            positions.push_back(launch_position);
            check.edges.emplace_back(launched.action == ACTION_COLLECTIVE
                                         ? operation_count + launched.value
                                         : base + launch_position,
                                     operation);
          }
          std::sort(positions.begin(), positions.end());
          append_packed(action, 1, positions, scratch);
          append_block(body, ACTION_WAIT, action);
          break;
        case ACTION_SEND:
          message_sends[static_cast<size_t>(item.value)] = operation;
          append_nonzero(action, 1, static_cast<uint64_t>(item.value));
          append_block(body, ACTION_SEND, action);
          break;
        case ACTION_COLLECTIVE:
          check.edges.emplace_back(operation, operation_count + item.value);
          append_integer(body, ACTION_COLLECTIVE,
                         static_cast<uint64_t>(item.value));
          break;
        default:
          message_receives.emplace_back(operation, item.value);
          append_integer(body, ACTION_RECEIVE,
                         static_cast<uint64_t>(item.value));
          break;
      }
      append_record(*stream, 5, body, record);
    }
  }
  for (const auto& receive : message_receives) {
    check.edges.emplace_back(message_sends[static_cast<size_t>(receive.second)],
                             receive.first);
  }
  return refuse_cross_rank_cycle(out, check, traces, blob, rank_offsets, ranks,
                                 ordered);
}

}  // namespace

bool convert_chakra_traces(const uint8_t* blob, const int64_t* rank_offsets,
                           int64_t world_size, std::string* stream,
                           Failure* failure) {
  Conversion conversion;
  conversion.world_size = world_size;
  if (!convert_chakra(conversion, blob, rank_offsets, stream)) {
    *failure = conversion.failure;
    return false;
  }
  return true;
}
