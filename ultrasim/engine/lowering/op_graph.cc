// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The `OpGraph` decoder: the record stream `op_graph_schema/op_graph.proto`
// describes in, the decoded `OpGraph` the lowering reads out. Every check over
// the graph's operations is here, so the lowering reads only a graph that
// holds; a refusal names the rank, the position and the name of the
// operation it is about.
//
// Built out of band by `python -m ultrasim.build` and reached through ctypes.

#include <limits>

#include "engine.h"

namespace {

// The field numbers of `op_graph.proto`.
constexpr uint32_t RECORD_HEADER = 1;
constexpr uint32_t RECORD_COLLECTIVE = 2;
constexpr uint32_t RECORD_MESSAGE = 3;
constexpr uint32_t RECORD_RANK_MARKER = 4;
constexpr uint32_t RECORD_OPERATION = 5;

constexpr uint32_t WIRE_VARINT = 0;
constexpr uint32_t WIRE_BLOCK = 2;

const char* kind_name(int64_t kind) {
  switch (kind) {
    case COLLECTIVE_ALL_REDUCE:
      return "an all-reduce";
    case COLLECTIVE_ALL_GATHER:
      return "an all-gather";
    case COLLECTIVE_REDUCE_SCATTER:
      return "a reduce-scatter";
    case COLLECTIVE_ALL_TO_ALL:
      return "an all-to-all";
    default:
      return "a broadcast";
  }
}

struct Decoder {
  Decoder(OpGraph& decoded, Failure* refusal)
      : graph(decoded), failure(refusal) {}

  OpGraph& graph;
  Failure* failure;
  // The record being read, for a refusal to name: its number in the stream,
  // and the rank and position of an operation.
  int64_t record_number = 0;
  int64_t reading_rank = -1;
  int64_t reading_position = -1;
  // A wait's positions while its operation is read.
  std::vector<int64_t> scratch_waited;

  bool refuse(const std::string& text) {
    failure->kind = RAISE_VALUE_ERROR;
    failure->text = "OpGraph " + text;
    return false;
  }

  // The record being read and its field, built only for a refusal.
  std::string at(const char* field) const {
    std::string text = reading_rank >= 0
                           ? "rank " + std::to_string(reading_rank) +
                                 " position " + std::to_string(reading_position)
                           : "record " + std::to_string(record_number);
    if (*field) {
      text += " ";
      text += field;
    }
    return text;
  }

  bool refuse_malformed(const char* field) {
    return refuse(at(field) + " is not the protobuf wire format");
  }

  // Each field's key, the field's value read by `read_field`, until the block
  // ends; a field the schema does not name is refused.
  template <typename ReadField>
  bool read_fields(WireCursor block, const char* where,
                   const ReadField& read_field) {
    while (block.at < block.size) {
      uint64_t key = 0;
      if (!read_varint(block, &key)) {
        return refuse_malformed(where);
      }
      const uint32_t field = static_cast<uint32_t>(key >> 3);
      const uint32_t wire_type = static_cast<uint32_t>(key & 7);
      bool known = true;
      if (!read_field(block, field, wire_type, &known)) {
        return false;
      }
      if (!known) {
        return refuse(at(where) + " holds field " + std::to_string(field) +
                      " of wire type " + std::to_string(wire_type) +
                      ", which the schema does not name");
      }
    }
    return true;
  }

  // One integer field, which every field of the schema stays below 2^63 in.
  bool read_integer(WireCursor& block, uint32_t wire_type, const char* field,
                    int64_t* value, bool* known) {
    uint64_t raw = 0;
    if (wire_type != WIRE_VARINT) {
      *known = false;
      return true;
    }
    if (!read_varint(block, &raw)) {
      return refuse_malformed(field);
    }
    if (raw > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return refuse(at(field) + " holds " + std::to_string(raw) +
                    ", above the largest value it may hold");
    }
    *value = static_cast<int64_t>(raw);
    return true;
  }

  bool read_integers(WireCursor& block, uint32_t wire_type, const char* field,
                     std::vector<int64_t>& values, bool* known) {
    if (wire_type != WIRE_VARINT && wire_type != WIRE_BLOCK) {
      *known = false;
      return true;
    }
    const size_t first = values.size();
    if (!read_repeated_varint(block, wire_type, values)) {
      return refuse_malformed(field);
    }
    for (size_t index = first; index < values.size(); ++index) {
      if (values[index] < 0) {
        return refuse(at(field) +
                      " holds a value above the largest it may hold");
      }
    }
    return true;
  }

  // A submessage field's block, or `*known` false for any other wire type.
  bool read_submessage(WireCursor& cursor, uint32_t wire_type,
                       const char* field, WireCursor* block, bool* known) {
    if (wire_type != WIRE_BLOCK) {
      *known = false;
      return true;
    }
    return read_block(cursor, block) || refuse_malformed(field);
  }

  bool read_header(WireCursor block) {
    return read_fields(
        block, "header",
        [&](WireCursor& cursor, uint32_t field, uint32_t wire_type,
            bool* known) {
          if (field == 1) {
            return read_integer(cursor, wire_type, "header rank_count",
                                &graph.rank_count, known);
          }
          if (field != 2) {
            *known = false;
            return true;
          }
          WireCursor group{nullptr, 0, 0};
          if (!read_submessage(cursor, wire_type, "header groups", &group,
                               known)) {
            return false;
          }
          if (!*known) {
            return true;
          }
          graph.groups.emplace_back();
          return read_fields(group, "header groups",
                             [&](WireCursor& ranks, uint32_t rank_field,
                                 uint32_t rank_wire, bool* rank_known) {
                               if (rank_field != 1) {
                                 *rank_known = false;
                                 return true;
                               }
                               return read_integers(
                                   ranks, rank_wire, "header groups ranks",
                                   graph.groups.back(), rank_known);
                             });
        });
  }

  bool read_collective(WireCursor block) {
    OpGraphCollective call;
    if (!read_fields(
            block, "collective",
            [&](WireCursor& cursor, uint32_t field, uint32_t wire_type,
                bool* known) {
              int64_t value = 0;
              switch (field) {
                case 1:
                  return read_integer(cursor, wire_type, "collective kind",
                                      &call.kind, known);
                case 2:
                  return read_integer(cursor, wire_type, "collective bytes",
                                      &call.bytes, known);
                case 3:
                  return read_integer(cursor, wire_type, "collective group",
                                      &call.group, known);
                case 4:
                  if (!read_integer(cursor, wire_type, "collective root",
                                    &value, known)) {
                    return false;
                  }
                  call.root = value;
                  return true;
                case 5:
                  return read_integers(cursor, wire_type,
                                       "collective split_bytes",
                                       call.split_bytes, known);
                case 6:
                  if (!read_integer(cursor, wire_type,
                                    "collective uses_vllm_all_reduce", &value,
                                    known)) {
                    return false;
                  }
                  call.uses_vllm_all_reduce = value != 0;
                  return true;
                case 7:
                  if (!read_integer(cursor, wire_type,
                                    "collective custom_input_copy_ns", &value,
                                    known)) {
                    return false;
                  }
                  call.custom_input_copy_ns = value;
                  return true;
                default:
                  *known = false;
                  return true;
              }
            })) {
      return false;
    }
    graph.collectives.push_back(std::move(call));
    return true;
  }

  bool read_message(WireCursor block) {
    OpGraphMessage message;
    if (!read_fields(
            block, "message",
            [&](WireCursor& cursor, uint32_t field, uint32_t wire_type,
                bool* known) {
              switch (field) {
                case 1:
                  return read_integer(cursor, wire_type, "message source",
                                      &message.source, known);
                case 2:
                  return read_integer(cursor, wire_type, "message destination",
                                      &message.destination, known);
                case 3:
                  return read_integer(cursor, wire_type, "message bytes",
                                      &message.bytes, known);
                default:
                  *known = false;
                  return true;
              }
            })) {
      return false;
    }
    graph.messages.push_back(message);
    return true;
  }

  // One field of a submessage of an operation: `read_value` reads the field
  // numbered `wanted`, and every other field is unknown.
  template <typename ReadValue>
  bool read_one_field(WireCursor& cursor, uint32_t wire_type, const char* where,
                      bool* known, const ReadValue& read_value) {
    WireCursor inner{nullptr, 0, 0};
    if (!read_submessage(cursor, wire_type, where, &inner, known)) {
      return false;
    }
    if (!*known) {
      return true;
    }
    return read_fields(inner, where, read_value);
  }

  bool read_operation(WireCursor block, int64_t rank, int64_t position) {
    reading_rank = rank;
    reading_position = position;
    OpGraphOperation operation;
    operation.rank = rank;
    operation.after_begin = static_cast<int64_t>(graph.after.size());
    operation.hardware_kind = -1;
    // A later `action` field replaces an earlier one, as protobuf reads a
    // oneof, so a wait's positions are kept apart until the action is known.
    std::vector<int64_t>& waited = scratch_waited;
    waited.clear();
    if (!read_fields(
            block, "",
            [&](WireCursor& cursor, uint32_t field, uint32_t wire_type,
                bool* known) {
              WireCursor inner{nullptr, 0, 0};
              switch (field) {
                case 1:
                  if (!read_submessage(cursor, wire_type, "name", &inner,
                                       known)) {
                    return false;
                  }
                  operation.name_begin = inner.at;
                  operation.name_end = inner.size;
                  return true;
                case 2:
                  if (wire_type == WIRE_BLOCK && operation.hardware_kind < 0) {
                    operation.hardware_kind = 0;
                  }
                  return read_one_field(
                      cursor, wire_type, "hardware_resource", known,
                      [&](WireCursor& resource, uint32_t resource_field,
                          uint32_t resource_wire, bool* resource_known) {
                        if (resource_field == 1) {
                          return read_integer(
                              resource, resource_wire, "hardware_resource kind",
                              &operation.hardware_kind, resource_known);
                        }
                        if (resource_field == 2) {
                          return read_integer(resource, resource_wire,
                                              "hardware_resource lane",
                                              &operation.lane, resource_known);
                        }
                        *resource_known = false;
                        return true;
                      });
                case 3:
                  return read_integers(cursor, wire_type, "after", graph.after,
                                       known);
                case ACTION_COMPUTE:
                  operation.action = ACTION_COMPUTE;
                  operation.value = 0;
                  return read_one_field(
                      cursor, wire_type, "compute", known,
                      [&](WireCursor& compute, uint32_t compute_field,
                          uint32_t compute_wire, bool* compute_known) {
                        if (compute_field != 1) {
                          *compute_known = false;
                          return true;
                        }
                        return read_integer(compute, compute_wire,
                                            "compute duration_ns",
                                            &operation.value, compute_known);
                      });
                case ACTION_COLLECTIVE:
                  operation.action = ACTION_COLLECTIVE;
                  return read_integer(cursor, wire_type, "collective",
                                      &operation.value, known);
                case ACTION_RECEIVE:
                  operation.action = ACTION_RECEIVE;
                  return read_integer(cursor, wire_type, "receive",
                                      &operation.value, known);
                case ACTION_WAIT:
                  operation.action = ACTION_WAIT;
                  operation.value = 0;
                  waited.clear();
                  return read_one_field(
                      cursor, wire_type, "wait", known,
                      [&](WireCursor& wait, uint32_t wait_field,
                          uint32_t wait_wire, bool* wait_known) {
                        if (wait_field != 1) {
                          *wait_known = false;
                          return true;
                        }
                        return read_integers(wait, wait_wire, "wait launches",
                                             waited, wait_known);
                      });
                case ACTION_SEND:
                  operation.action = ACTION_SEND;
                  operation.value = 0;
                  operation.launch_latency_ns.reset();
                  return read_one_field(
                      cursor, wire_type, "send", known,
                      [&](WireCursor& send, uint32_t send_field,
                          uint32_t send_wire, bool* send_known) {
                        if (send_field == 1) {
                          return read_integer(send, send_wire, "send message",
                                              &operation.value, send_known);
                        }
                        if (send_field == 2) {
                          int64_t latency = 0;
                          if (!read_integer(send, send_wire,
                                            "send launch_latency_ns", &latency,
                                            send_known)) {
                            return false;
                          }
                          operation.launch_latency_ns = latency;
                          return true;
                        }
                        *send_known = false;
                        return true;
                      });
                default:
                  *known = false;
                  return true;
              }
            })) {
      return false;
    }
    operation.after_end = static_cast<int64_t>(graph.after.size());
    operation.waited_begin = static_cast<int64_t>(graph.waited.size());
    if (operation.action == ACTION_WAIT) {
      graph.waited.insert(graph.waited.end(), waited.begin(), waited.end());
    }
    operation.waited_end = static_cast<int64_t>(graph.waited.size());
    graph.operations.push_back(operation);
    reading_rank = -1;
    return true;
  }

  // The records in the order the schema states: the header, the collective
  // calls, the messages, then each rank's marker and its operations.
  bool read_stream(const uint8_t* data, int64_t length) {
    WireCursor stream{data, length, 0};
    uint32_t latest_entry = 0;
    int64_t rank = -1;
    for (record_number = 0; stream.at < stream.size; ++record_number) {
      WireCursor record{nullptr, 0, 0};
      if (!read_block(stream, &record)) {
        return refuse_malformed("");
      }
      uint32_t entry = 0;
      WireCursor body{nullptr, 0, 0};
      int64_t marker = 0;
      if (!read_fields(
              record, "",
              [&](WireCursor& cursor, uint32_t field, uint32_t wire_type,
                  bool* known) {
                if (field == RECORD_RANK_MARKER) {
                  entry = field;
                  return read_integer(cursor, wire_type, "rank_marker", &marker,
                                      known);
                }
                if (field < RECORD_HEADER || field > RECORD_OPERATION ||
                    wire_type != WIRE_BLOCK) {
                  *known = false;
                  return true;
                }
                entry = field;
                return read_block(cursor, &body) || refuse_malformed("");
              })) {
        return false;
      }
      if (entry == 0) {
        return refuse(at("") + " sets no entry");
      }
      if ((record_number == 0) != (entry == RECORD_HEADER)) {
        return refuse(at("") + (entry == RECORD_HEADER
                                    ? " is a second header"
                                    : " is not the header, which comes first"));
      }
      if (entry < latest_entry && entry != RECORD_RANK_MARKER) {
        return refuse(at("") + " is out of the schema's record order");
      }
      if (entry == RECORD_OPERATION && rank < 0) {
        return refuse(at("") + " is an operation before any rank_marker");
      }
      latest_entry = std::max(latest_entry, entry);
      bool read = true;
      switch (entry) {
        case RECORD_HEADER:
          read = read_header(body);
          break;
        case RECORD_COLLECTIVE:
          read = read_collective(body);
          break;
        case RECORD_MESSAGE:
          read = read_message(body);
          break;
        case RECORD_RANK_MARKER:
          if (marker != rank + 1) {
            return refuse(at("") + " marks rank " + std::to_string(marker) +
                          " after rank " + std::to_string(rank));
          }
          rank = marker;
          graph.rank_offsets.push_back(
              static_cast<int64_t>(graph.operations.size()));
          break;
        default:
          read = read_operation(body, rank,
                                static_cast<int64_t>(graph.operations.size()) -
                                    graph.rank_offsets.back());
          break;
      }
      if (!read) {
        return false;
      }
    }
    if (record_number == 0) {
      return refuse("stream holds no header");
    }
    if (rank + 1 != graph.rank_count) {
      return refuse("stream marks " + std::to_string(rank + 1) +
                    " ranks, and its header counts " +
                    std::to_string(graph.rank_count));
    }
    graph.rank_offsets.push_back(static_cast<int64_t>(graph.operations.size()));
    return true;
  }

  bool check_groups() {
    for (size_t index = 0; index < graph.groups.size(); ++index) {
      const std::vector<int64_t>& ranks = graph.groups[index];
      const std::string where = "group " + std::to_string(index);
      if (ranks.size() < 2) {
        return refuse(where + " holds fewer than two ranks");
      }
      std::vector<int64_t> sorted(ranks);
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        return refuse(where + " names a rank twice");
      }
      if (sorted.back() >= graph.rank_count) {
        return refuse(where + " names rank " + std::to_string(sorted.back()) +
                      ", outside the " + std::to_string(graph.rank_count) +
                      " ranks of the header");
      }
    }
    return true;
  }

  bool check_collectives() {
    for (size_t index = 0; index < graph.collectives.size(); ++index) {
      const OpGraphCollective& call = graph.collectives[index];
      const std::string where = "collective " + std::to_string(index);
      if (call.kind == 0) {
        return refuse(where + " has kind UNSPECIFIED");
      }
      if (call.kind > COLLECTIVE_BROADCAST) {
        return refuse(where + " has kind " + std::to_string(call.kind) +
                      ", which is not one of the schema's stated kinds");
      }
      if (call.bytes < 1) {
        return refuse(where + " moves no bytes");
      }
      if (call.group >= static_cast<int64_t>(graph.groups.size())) {
        return refuse(where + " names group " + std::to_string(call.group) +
                      " of " + std::to_string(graph.groups.size()));
      }
      const std::vector<int64_t>& members =
          graph.groups[static_cast<size_t>(call.group)];
      if ((call.kind == COLLECTIVE_BROADCAST) != call.root.has_value()) {
        return refuse(where + " is " + kind_name(call.kind) +
                      (call.root ? " and sets a root, which only a broadcast "
                                   "sets"
                                 : " and sets no root"));
      }
      if (call.root && std::find(members.begin(), members.end(), *call.root) ==
                           members.end()) {
        return refuse(where + " has root " + std::to_string(*call.root) +
                      ", which is not a rank of its group");
      }
      if (!call.split_bytes.empty()) {
        const size_t count = members.size();
        if (call.kind != COLLECTIVE_ALL_TO_ALL) {
          return refuse(where + " is " + kind_name(call.kind) +
                        " and sets split_bytes, which only an all-to-all "
                        "sets");
        }
        if (call.split_bytes.size() != count * count) {
          return refuse(where + " holds " +
                        std::to_string(call.split_bytes.size()) +
                        " split_bytes for " + std::to_string(count) + " x " +
                        std::to_string(count) + " ranks of its group");
        }
        for (const int64_t bytes : call.split_bytes) {
          if (bytes < 1) {
            return refuse(where + " holds split_bytes of " +
                          std::to_string(bytes) + ", below 1");
          }
        }
      }
      if (call.custom_input_copy_ns && !call.uses_vllm_all_reduce) {
        return refuse(where +
                      " sets custom_input_copy_ns, and it does not use "
                      "vLLM's all-reduce");
      }
    }
    return true;
  }

  bool check_messages() {
    for (size_t index = 0; index < graph.messages.size(); ++index) {
      const OpGraphMessage& message = graph.messages[index];
      const std::string where = "message " + std::to_string(index);
      if (message.source >= graph.rank_count ||
          message.destination >= graph.rank_count) {
        return refuse(where + " names a rank outside the " +
                      std::to_string(graph.rank_count) +
                      " ranks of the header");
      }
      if (message.source == message.destination) {
        return refuse(where + " sends rank " + std::to_string(message.source) +
                      " to itself");
      }
      if (message.bytes < 1) {
        return refuse(where + " moves no bytes");
      }
    }
    return true;
  }

  bool check_operations() {
    const int64_t collective_count =
        static_cast<int64_t>(graph.collectives.size());
    const int64_t message_count = static_cast<int64_t>(graph.messages.size());
    graph.collective_launches.resize(graph.collectives.size());
    for (size_t index = 0; index < graph.collectives.size(); ++index) {
      graph.collective_launches[index].assign(
          graph.groups[static_cast<size_t>(graph.collectives[index].group)]
              .size(),
          -1);
    }
    graph.message_sends.assign(graph.messages.size(), -1);
    graph.message_receives.assign(graph.messages.size(), -1);
    // Each group's (rank, member index) pairs by rank, so a launch finds its
    // member in a group of thousands of ranks by a search.
    std::vector<std::vector<std::pair<int64_t, int64_t>>> group_members(
        graph.groups.size());
    for (size_t group = 0; group < graph.groups.size(); ++group) {
      for (size_t member = 0; member < graph.groups[group].size(); ++member) {
        group_members[group].emplace_back(graph.groups[group][member],
                                          static_cast<int64_t>(member));
      }
      std::sort(group_members[group].begin(), group_members[group].end());
    }
    for (int64_t rank = 0; rank < graph.rank_count; ++rank) {
      const int64_t first = graph.rank_offsets[static_cast<size_t>(rank)];
      const int64_t end = graph.rank_offsets[static_cast<size_t>(rank) + 1];
      for (int64_t index = first; index < end; ++index) {
        const OpGraphOperation& operation =
            graph.operations[static_cast<size_t>(index)];
        const int64_t position = index - first;
        const auto where = [&]() {
          return "rank " + std::to_string(rank) + " position " +
                 std::to_string(position) + " " + quoted(graph.name(operation));
        };
        if (operation.name_begin == operation.name_end) {
          return refuse("rank " + std::to_string(rank) + " position " +
                        std::to_string(position) + " has an empty name");
        }
        if (operation.hardware_kind < 0) {
          return refuse(where() + " has no hardware_resource");
        }
        if (operation.hardware_kind == 0) {
          return refuse(where() + " has hardware_resource kind UNSPECIFIED");
        }
        if (operation.hardware_kind != HARDWARE_CPU &&
            operation.hardware_kind != HARDWARE_GPU) {
          return refuse(where() + " has hardware_resource kind " +
                        std::to_string(operation.hardware_kind) +
                        ", which is neither CPU nor GPU");
        }
        if (operation.action == 0) {
          return refuse(where() + " sets no action");
        }
        for (int64_t at = operation.after_begin; at < operation.after_end;
             ++at) {
          if (graph.after[static_cast<size_t>(at)] >= position) {
            return refuse(where() + " is after position " +
                          std::to_string(graph.after[static_cast<size_t>(at)]) +
                          ", which is not earlier");
          }
        }
        if (operation.action == ACTION_WAIT) {
          if (operation.waited_begin == operation.waited_end) {
            return refuse(where() + " waits for no launch");
          }
          for (int64_t at = operation.waited_begin; at < operation.waited_end;
               ++at) {
            const int64_t target = graph.waited[static_cast<size_t>(at)];
            if (target >= position) {
              return refuse(where() + " waits for position " +
                            std::to_string(target) + ", which is not earlier");
            }
            const int64_t target_action =
                graph.operations[static_cast<size_t>(first + target)].action;
            if (target_action != ACTION_COLLECTIVE &&
                target_action != ACTION_SEND) {
              return refuse(where() + " waits for position " +
                            std::to_string(target) +
                            ", which is neither a collective nor a send "
                            "operation");
            }
          }
        } else if (operation.action == ACTION_COLLECTIVE) {
          if (operation.value >= collective_count) {
            return refuse(where() + " launches collective " +
                          std::to_string(operation.value) + " of " +
                          std::to_string(collective_count));
          }
          const std::vector<std::pair<int64_t, int64_t>>& members =
              group_members[static_cast<size_t>(
                  graph.collectives[static_cast<size_t>(operation.value)]
                      .group)];
          const auto found = std::lower_bound(members.begin(), members.end(),
                                              std::make_pair(rank, int64_t{0}));
          if (found == members.end() || found->first != rank) {
            return refuse(where() + " launches collective " +
                          std::to_string(operation.value) +
                          ", whose group does not hold the rank");
          }
          int64_t& launch =
              graph.collective_launches[static_cast<size_t>(operation.value)]
                                       [static_cast<size_t>(found->second)];
          if (launch >= 0) {
            return refuse(where() + " launches collective " +
                          std::to_string(operation.value) +
                          " a second time on its rank");
          }
          launch = index;
        } else if (operation.action == ACTION_SEND ||
                   operation.action == ACTION_RECEIVE) {
          const bool is_send = operation.action == ACTION_SEND;
          if (operation.value >= message_count) {
            return refuse(where() + (is_send ? " sends" : " receives") +
                          " message " + std::to_string(operation.value) +
                          " of " + std::to_string(message_count));
          }
          const OpGraphMessage& message =
              graph.messages[static_cast<size_t>(operation.value)];
          if ((is_send ? message.source : message.destination) != rank) {
            return refuse(
                where() + (is_send ? " sends" : " receives") + " message " +
                std::to_string(operation.value) + ", whose " +
                (is_send ? "source" : "destination") + " is rank " +
                std::to_string(is_send ? message.source : message.destination));
          }
          int64_t& end_operation =
              (is_send ? graph.message_sends
                       : graph.message_receives)[static_cast<size_t>(
                  operation.value)];
          if (end_operation >= 0) {
            return refuse(where() + (is_send ? " sends" : " receives") +
                          " message " + std::to_string(operation.value) +
                          " a second time");
          }
          end_operation = index;
        }
      }
    }
    for (size_t index = 0; index < graph.collectives.size(); ++index) {
      const std::vector<int64_t>& members =
          graph.groups[static_cast<size_t>(graph.collectives[index].group)];
      for (size_t member = 0; member < members.size(); ++member) {
        if (graph.collective_launches[index][member] < 0) {
          return refuse("collective " + std::to_string(index) +
                        " is not launched by rank " +
                        std::to_string(members[member]) + " of its group");
        }
      }
    }
    for (size_t index = 0; index < graph.messages.size(); ++index) {
      if (graph.message_sends[index] < 0 || graph.message_receives[index] < 0) {
        return refuse("message " + std::to_string(index) + " has no " +
                      (graph.message_sends[index] < 0 ? "send on its source"
                                                      : "receive on its "
                                                        "destination"));
      }
    }
    return true;
  }
};

}  // namespace

bool decode_op_graph(const uint8_t* data, int64_t length, OpGraph& graph,
                     Failure* failure) {
  graph.stream = data;
  Decoder decoder(graph, failure);
  return decoder.read_stream(data, length) && decoder.check_groups() &&
         decoder.check_collectives() && decoder.check_messages() &&
         decoder.check_operations();
}
