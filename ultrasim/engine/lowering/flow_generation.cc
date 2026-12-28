// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The lowering's flows: each declared collective and each matched send lowered
// to the flows its realization (ring, direct, NVLS or tree) puts on the wire.

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "lowering.h"

namespace lowering {

namespace {

const char* collective_kind_name(int64_t kind) {
  switch (kind) {
    case COLLECTIVE_ALL_REDUCE:
      return "ALL_REDUCE";
    case COLLECTIVE_ALL_GATHER:
      return "ALL_GATHER";
    case COLLECTIVE_REDUCE_SCATTER:
      return "REDUCE_SCATTER";
    case COLLECTIVE_BROADCAST:
      return "BROADCAST";
    default:
      return "ALL_TO_ALL";
  }
}

// `_chunk_sizes`: the message cut into one part per participant, tail included.
bool chunk_sizes(Lowering& out, int64_t message_bytes,
                 int64_t participant_count, std::vector<int64_t>* chunks) {
  if (message_bytes < 1) {
    return out.refuse(RAISE_VALUE_ERROR,
                      "message_bytes must be a positive integer");
  }
  if (participant_count < 2) {
    return out.refuse(RAISE_VALUE_ERROR,
                      "participant_count must be at least two");
  }
  const int64_t ceiling =
      (message_bytes + participant_count - 1) / participant_count;
  chunks->resize(static_cast<size_t>(participant_count));
  for (int64_t index = 0; index < participant_count; ++index) {
    const int64_t left = message_bytes - index * ceiling;
    (*chunks)[index] = std::max<int64_t>(0, std::min(ceiling, left));
  }
  return true;
}

// `launch_latency_ns`: NCCL's software launch latency for the pair, read off
// the Ring row of SimAI's NVLINK or NET table at the protocol SimAI's mock
// picks for a RING-class collective of this size
// (`MockNcclGroup.cc:2455-2460`), or at the tuner's `declared_protocol`.
int64_t launch_latency(const std::vector<int64_t>& rank_servers, int64_t source,
                       int64_t destination, int64_t message_bytes,
                       int64_t declared_protocol, const int64_t* same_server_ns,
                       const int64_t* across_servers_ns,
                       const int64_t* protocol_max_bytes) {
  int64_t protocol = 2;
  if (declared_protocol >= 0) {
    protocol = declared_protocol;
  } else if (message_bytes <= protocol_max_bytes[0]) {
    protocol = 0;
  } else if (message_bytes <= protocol_max_bytes[1]) {
    protocol = 1;
  }
  if (!rank_servers.empty() &&
      rank_servers[source] == rank_servers[destination]) {
    return same_server_ns[protocol];
  }
  return across_servers_ns[protocol];
}

// NCCL's `baseLat`: what a rank pays once a collective before its first step,
// by the protocol SimAI's mock picks for the size and by locality
// (`tuning.cc`'s `ncclTopoGetAlgoTime`: baseLat + nsteps × hwLat). SimAI's
// model folds it into the step, so a config that declares none pays 0 here.
int64_t base_latency(const std::vector<int64_t>& rank_servers, int64_t source,
                     int64_t destination, int64_t message_bytes,
                     int64_t declared_protocol,
                     const int64_t* base_same_server_ns,
                     const int64_t* base_across_servers_ns,
                     const int64_t* protocol_max_bytes) {
  return launch_latency(rank_servers, source, destination, message_bytes,
                        declared_protocol, base_same_server_ns,
                        base_across_servers_ns, protocol_max_bytes);
}

}  // namespace

// Each collective call of the graph, in its index order, as the declaration
// the tuner and the flow builders read. A call names no realization: vLLM's
// all-reduce is a request `vllm_tune` resolves, an all-to-all is direct, as
// SimCCL hands an all-to-all every peer's flow at once, and every other kind
// is a ring until the tuner chooses.
void lower_collectives(const OpGraph& graph,
                       const std::vector<int64_t>& operation_indices,
                       std::vector<CollectiveDeclaration>* collectives) {
  collectives->reserve(graph.collectives.size());
  for (size_t index = 0; index < graph.collectives.size(); ++index) {
    const OpGraphCollective& call = graph.collectives[index];
    CollectiveDeclaration declaration;
    declaration.participants = graph.groups[static_cast<size_t>(call.group)];
    declaration.name = std::to_string(index);
    for (const int64_t launch : graph.collective_launches[index]) {
      declaration.op_indices.push_back(
          operation_indices[static_cast<size_t>(launch)]);
    }
    declaration.kind = call.kind;
    declaration.message_bytes = call.bytes;
    declaration.realization = call.uses_vllm_all_reduce ? REALIZATION_VLLM
                              : call.kind == COLLECTIVE_ALL_TO_ALL
                                  ? REALIZATION_DIRECT
                                  : REALIZATION_RING;
    declaration.root = call.root.value_or(-1);
    declaration.split_bytes = call.split_bytes;
    declaration.custom_input_copy_ns = call.custom_input_copy_ns.value_or(0);
    collectives->push_back(std::move(declaration));
  }
}

// Each send's message as one flow, in the order of the sends. A send that
// names no launch latency takes the direct row of its pair
// (`SimConfig.direct_latency_*`), as one flow of a direct collective does.
// The send's output completes when the flow's last packet has left the source
// NIC, so a wait of the send, and the next operation of its lane, follow the
// send's finish.
void lower_matched_flows(Lowering& out, const OpGraph& graph,
                         const std::vector<int64_t>& operation_indices,
                         const std::vector<int64_t>& rank_servers,
                         const int64_t* same_server_ns,
                         const int64_t* across_servers_ns,
                         const int64_t* protocol_max_bytes) {
  for (size_t index = 0; index < graph.operations.size(); ++index) {
    const OpGraphOperation& send = graph.operations[index];
    if (send.action != ACTION_SEND) {
      continue;
    }
    const OpGraphMessage& message =
        graph.messages[static_cast<size_t>(send.value)];
    const int64_t receive =
        graph.message_receives[static_cast<size_t>(send.value)];
    out.tf_source.push_back(message.source);
    out.tf_destination.push_back(message.destination);
    out.tf_payload.push_back(message.bytes);
    out.tf_rate.push_back(0);
    out.tf_release.push_back(operation_indices[index]);
    out.tf_completion.push_back(
        operation_indices[static_cast<size_t>(receive)]);
    out.tf_successor.push_back(-1);
    out.tf_output.push_back(-1);
    out.tf_latency_ns.push_back(
        send.launch_latency_ns
            ? *send.launch_latency_ns
            : launch_latency(rank_servers, message.source, message.destination,
                             message.bytes, -1, same_server_ns,
                             across_servers_ns, protocol_max_bytes));
    out.tf_connection.push_back(-1);
    out.tf_queued_on_connection.push_back(0);
    out.tf_sent.push_back(operation_indices[index]);
  }
}

namespace {

void reserve_flow_columns(Lowering& out, int64_t count) {
  const size_t room = static_cast<size_t>(count);
  out.tf_source.reserve(room);
  out.tf_destination.reserve(room);
  out.tf_payload.reserve(room);
  out.tf_rate.reserve(room);
  out.tf_release.reserve(room);
  out.tf_completion.reserve(room);
  out.tf_successor.reserve(room);
  out.tf_output.reserve(room);
  out.tf_latency_ns.reserve(room);
  out.tf_connection.reserve(room);
  out.tf_queued_on_connection.reserve(room);
  out.tf_sent.reserve(room);
}

}  // namespace

// `_ring_flows`: SimCCL's ring flow model (`flow_model.cc`) written into the
// flow columns. A flow's parent edge becomes the predecessor's successor
// column, a flow with no parent is released by its source rank's launch, and a
// flow with no child completes its destination rank's launch.
bool lower_ring_flows(
    Lowering& out, const std::vector<CollectiveDeclaration>& collectives,
    const std::vector<int64_t>& rank_servers, const int64_t* same_server_ns,
    const int64_t* across_servers_ns, const int64_t* base_same_server_ns,
    const int64_t* base_across_servers_ns, const int64_t* protocol_max_bytes,
    int64_t membus_tick_ns, std::vector<int64_t>* starts) {
  // NCCL holds one connection per peer per channel, so a rank's steps of two
  // channels to one peer are on the wire at once and only a channel's own steps
  // wait for each other.
  std::map<std::array<int64_t, 3>, int64_t> connection_of_peer;
  std::map<int64_t, int64_t> launch_of_rank;
  std::vector<RingFlow> flows;
  std::vector<bool> has_child;
  const int64_t first_flow = out.flow_count();
  // Each ring step appends one flow to eleven columns and a 2,048-rank step
  // plans nearly two hundred million of them, so the plan is counted first and
  // the columns are reserved once instead of being grown a flow at a time.
  int64_t planned = 0;
  for (const CollectiveDeclaration& declaration : collectives) {
    const int64_t participant_count =
        static_cast<int64_t>(declaration.participants.size());
    planned += count_ring_channels(declaration.participants, rank_servers) *
               participant_count *
               count_ring_chunks(declaration.kind, participant_count);
  }
  reserve_flow_columns(out, out.flow_count() + planned);
  for (const CollectiveDeclaration& declaration : collectives) {
    starts->push_back(out.flow_count() - first_flow);
    const std::vector<int64_t>& participants = declaration.participants;
    const int64_t participant_count = static_cast<int64_t>(participants.size());
    const int64_t group_first = out.flow_count();
    const bool generated =
        declaration.kind == COLLECTIVE_BROADCAST
            ? generate_broadcast_flows(participants, rank_servers,
                                       declaration.root,
                                       declaration.message_bytes, &flows)
            : generate_ring_flows(participants, rank_servers, declaration.kind,
                                  declaration.message_bytes, &flows);
    if (!generated) {
      return out.refuse(RAISE_VALUE_ERROR, "collective " +
                                               quoted(declaration.name) +
                                               " has no ring flow of its kind");
    }
    launch_of_rank.clear();
    for (size_t index = 0; index < participants.size(); ++index) {
      launch_of_rank[participants[index]] = declaration.op_indices[index];
    }
    has_child.assign(flows.size(), false);
    for (const RingFlow& flow : flows) {
      if (flow.parent >= 0) {
        has_child[static_cast<size_t>(flow.parent)] = true;
      }
    }
    const int64_t rate = declaration.flow_rate_bps;
    const int64_t base = out.flow_count();
    for (size_t index = 0; index < flows.size(); ++index) {
      const RingFlow& flow = flows[index];
      const bool same_server =
          !rank_servers.empty() &&
          rank_servers[flow.source] == rank_servers[flow.destination];
      const bool tuned_rows = declaration.step_base_ns >= 0;
      const int64_t latency =
          (tuned_rows
               ? (same_server ? declaration.step_same_server_ns
                              : declaration.step_across_servers_ns)
               : launch_latency(rank_servers, flow.source, flow.destination,
                                declaration.message_bytes, declaration.protocol,
                                same_server_ns, across_servers_ns,
                                protocol_max_bytes)) +
          membus_tick_ns;
      const auto placed = connection_of_peer.emplace(
          std::array<int64_t, 3>{flow.source, flow.destination, flow.channel},
          out.peer_connection_count);
      if (placed.second) {
        ++out.peer_connection_count;
      }
      out.tf_source.push_back(flow.source);
      out.tf_destination.push_back(flow.destination);
      out.tf_payload.push_back(flow.bytes);
      out.tf_rate.push_back(rate);
      out.tf_release.push_back(flow.parent < 0 ? launch_of_rank.at(flow.source)
                                               : -1);
      out.tf_completion.push_back(-1);
      out.tf_successor.push_back(-1);
      out.tf_output.push_back(
          has_child[index] ? -1 : launch_of_rank.at(flow.destination));
      // A reducing step crosses the bus and then pays `mem_write` and two
      // `mem_read`, all four charges the same tick. A rank's first step of the
      // collective pays NCCL's base latency once.
      const int64_t first_step_ns =
          flow.parent >= 0 ? 0
          : tuned_rows
              ? declaration.step_base_ns
              : base_latency(rank_servers, flow.source, flow.destination,
                             declaration.message_bytes, declaration.protocol,
                             base_same_server_ns, base_across_servers_ns,
                             protocol_max_bytes);
      out.tf_latency_ns.push_back(
          first_step_ns +
          (step_reduces(declaration.kind, flow.chunk_id, participant_count)
               ? latency + 3 * membus_tick_ns
               : latency));
      out.tf_connection.push_back(placed.first->second);
      out.tf_queued_on_connection.push_back(
          declaration.kind == COLLECTIVE_BROADCAST ? 1 : 0);
      out.tf_sent.push_back(launch_of_rank.at(flow.source));
      if (flow.parent >= 0) {
        out.tf_successor[static_cast<size_t>(base + flow.parent)] =
            base + static_cast<int64_t>(index);
      }
    }
    out.flow_group_ranges.push_back(
        {group_first, out.flow_count(),
         static_cast<int64_t>(out.flow_groups.size()), declaration.kind, 0});
    out.flow_groups.push_back(participants);
  }
  return true;
}

// `_direct_flows`: every participant's payload to every peer at once.
// `same_server_ns` / `across_servers_ns` here are the direct realization's own
// rows
// (`SimConfig.direct_latency_*`), not the ring's.
bool lower_direct_flows(Lowering& out,
                        const std::vector<CollectiveDeclaration>& collectives,
                        const std::vector<int64_t>& rank_servers,
                        const int64_t* same_server_ns,
                        const int64_t* across_servers_ns,
                        const int64_t* protocol_max_bytes,
                        int64_t membus_tick_ns, std::vector<int64_t>* starts) {
  std::vector<int64_t> chunks;
  const int64_t first_flow = out.flow_count();
  for (const CollectiveDeclaration& declaration : collectives) {
    starts->push_back(out.flow_count() - first_flow);
    const std::vector<int64_t>& participants = declaration.participants;
    const int64_t participant_count = static_cast<int64_t>(participants.size());
    if (!chunk_sizes(out, declaration.message_bytes, participant_count,
                     &chunks)) {
      return false;
    }
    const int64_t group_first = out.flow_count();
    for (int64_t source = 0; source < participant_count; ++source) {
      for (int64_t peer = 0; peer < participant_count; ++peer) {
        if (source == peer) {
          continue;
        }
        out.tf_source.push_back(participants[static_cast<size_t>(source)]);
        out.tf_destination.push_back(participants[static_cast<size_t>(peer)]);
        int64_t payload = declaration.message_bytes;
        if (!declaration.split_bytes.empty()) {
          payload = declaration.split_bytes[static_cast<size_t>(
              source * participant_count + peer)];
        } else if (declaration.kind == COLLECTIVE_ALL_TO_ALL) {
          payload = chunks[static_cast<size_t>(peer)];
        }
        out.tf_payload.push_back(payload);
        // A declared direct collective is not one of NCCL's algorithms: it runs
        // at the link's rate.
        out.tf_rate.push_back(0);
        out.tf_release.push_back(
            declaration.op_indices[static_cast<size_t>(source)]);
        out.tf_completion.push_back(-1);
        out.tf_successor.push_back(-1);
        out.tf_output.push_back(
            declaration.op_indices[static_cast<size_t>(peer)]);
        const int64_t latency =
            declaration.flow_latency_ns >= 0
                ? declaration.flow_latency_ns
                : launch_latency(
                      rank_servers, participants[static_cast<size_t>(source)],
                      participants[static_cast<size_t>(peer)],
                      declaration.message_bytes, declaration.protocol,
                      same_server_ns, across_servers_ns, protocol_max_bytes);
        out.tf_latency_ns.push_back(latency + declaration.custom_input_copy_ns +
                                    membus_tick_ns);
        out.tf_connection.push_back(-1);
        out.tf_queued_on_connection.push_back(0);
        out.tf_sent.push_back(
            declaration.op_indices[static_cast<size_t>(source)]);
      }
    }
    out.flow_group_ranges.push_back(
        {group_first, out.flow_count(),
         static_cast<int64_t>(out.flow_groups.size()), declaration.kind, 1});
    out.flow_groups.push_back(participants);
  }
  return true;
}

// Each collective's tuner, the only place a realization request is resolved and
// a call is priced from a table; every choice is recorded in `tuner_choices`.
// The tuner reads the compute capabilities of the collective's own ranks.
bool apply_tuner(Lowering& out, const NcclTuner& machine_tuner,
                 const CollectiveTable& vllm_table,
                 const std::vector<int64_t>& rank_servers,
                 std::vector<CollectiveDeclaration>& collectives) {
  NcclTuner tuner = machine_tuner;
  for (CollectiveDeclaration& declaration : collectives) {
    if (tuner.declared) {
      const auto [min_rank, max_rank] = std::minmax_element(
          declaration.participants.begin(), declaration.participants.end(),
          [&](int64_t left, int64_t right) {
            return tuner.rank_compute_capabilities[static_cast<size_t>(left)] <
                   tuner.rank_compute_capabilities[static_cast<size_t>(right)];
          });
      tuner.min_compute_capability =
          tuner.rank_compute_capabilities[static_cast<size_t>(*min_rank)];
      tuner.max_compute_capability =
          tuner.rank_compute_capabilities[static_cast<size_t>(*max_rank)];
      if (tuner.min_compute_capability == 0) {
        return out.refuse(
            RAISE_PROGRAM_ERROR,
            "collective '" + declaration.name +
                "': the NCCL tuner reads compute_capability of each rank's GPU "
                "model in the machine document's accelerators; rank " +
                std::to_string(*min_rank) + "'s declares none");
      }
    }
    const std::string refused =
        declaration.realization == REALIZATION_VLLM
            ? vllm_tune(tuner, vllm_table, rank_servers, declaration,
                        &out.tuner_choices)
            : nccl_tune(tuner, rank_servers, declaration, &out.tuner_choices);
    if (!refused.empty()) {
      return out.refuse(RAISE_PROGRAM_ERROR, refused);
    }
  }
  return true;
}

// `_nvls_flows`: one collective at a time, `channels` chunks of its message,
// each a virtual NIC's: chunk j's n inbound flows k -> v, the virtual rank of
// participant j mod n, complete the join op J_j (a compute op of duration 0 at
// v), which releases chunk j's n outbound flows v -> k into k's launch. A
// flow's arrival and an op's release belong to one rank, so the join sits where
// its chunk lands. Participant k's inbound chunks ride one peer connection,
// which its NIC serves first opened first, so they leave one after another and
// the joins follow them. Rate the tuner's price (`flow_rate_bps`); NCCL's one
// NVLS latency is split across the legs because no flow may start inside the
// quantum it leaves in. Each participant's link carries M once a direction; the
// switch forwards 2nM.
bool lower_nvls_flows(Lowering& out,
                      const std::vector<CollectiveDeclaration>& collectives,
                      const NcclTuner& tuner, int64_t membus_tick_ns,
                      std::vector<int64_t>* starts) {
  const int64_t first_flow = out.flow_count();
  const int64_t channels = tuner.channels;
  const int64_t nvls_ns = nvls_latency_ns();
  const int64_t outbound_latency_ns = nvls_ns / 2 + membus_tick_ns;
  const int64_t inbound_latency_ns = nvls_ns - nvls_ns / 2 + membus_tick_ns;
  // One virtual NIC a participant across collectives, so join j of NVLS
  // collective c takes position c x channels + j.
  std::unordered_map<int64_t, int64_t> participant_to_virtual_rank;
  std::vector<std::vector<int64_t>> holder_of_chunk(collectives.size());
  for (size_t collective = 0; collective < collectives.size(); ++collective) {
    const std::vector<int64_t>& participants =
        collectives[collective].participants;
    const int64_t participant_count = static_cast<int64_t>(participants.size());
    for (const int64_t participant : participants) {
      const auto found =
          participant_to_virtual_rank.emplace(participant, out.rank_space());
      if (found.second) {
        out.nvls_virtual_participants.push_back(participant);
        out.nvls_virtual_participant_counts.push_back(participant_count);
      }
      int64_t& count = out.nvls_virtual_participant_counts[static_cast<size_t>(
          found.first->second - out.world_size)];
      count = std::max(count, participant_count);
    }
    for (int64_t chunk = 0; chunk < channels; ++chunk) {
      const int64_t holder =
          participants[static_cast<size_t>(chunk % participant_count)];
      holder_of_chunk[collective].push_back(
          participant_to_virtual_rank[holder]);
    }
  }
  // Rank by rank, positions ascending, so the op table stays rank major.
  std::vector<std::vector<int64_t>> join_of_chunk(
      collectives.size(), std::vector<int64_t>(static_cast<size_t>(channels)));
  for (int64_t rank = out.world_size; rank < out.rank_space(); ++rank) {
    for (size_t collective = 0; collective < collectives.size(); ++collective) {
      for (int64_t chunk = 0; chunk < channels; ++chunk) {
        if (holder_of_chunk[collective][static_cast<size_t>(chunk)] != rank) {
          continue;
        }
        join_of_chunk[collective][static_cast<size_t>(chunk)] =
            out.operation_count();
        out.op_rank.push_back(rank);
        out.op_position.push_back(static_cast<int64_t>(collective) * channels +
                                  chunk);
        out.op_duration_ns.push_back(0);
        out.op_kind.push_back(OP_COMPUTE);
        out.pred_offsets.push_back(
            static_cast<int64_t>(out.pred_indices.size()));
        out.wait_offsets.push_back(
            static_cast<int64_t>(out.wait_indices.size()));
      }
    }
  }
  std::vector<int64_t> chunk_bytes(static_cast<size_t>(channels));
  for (size_t collective = 0; collective < collectives.size(); ++collective) {
    const CollectiveDeclaration& declaration = collectives[collective];
    const std::vector<int64_t>& holders = holder_of_chunk[collective];
    const std::vector<int64_t>& joins = join_of_chunk[collective];
    starts->push_back(out.flow_count() - first_flow);
    const std::vector<int64_t>& participants = declaration.participants;
    const int64_t participant_count = static_cast<int64_t>(participants.size());
    const int64_t rate_bps = declaration.flow_rate_bps;
    for (int64_t chunk = 0; chunk < channels; ++chunk) {
      const bool takes_remainder = chunk < declaration.message_bytes % channels;
      chunk_bytes[static_cast<size_t>(chunk)] =
          declaration.message_bytes / channels + (takes_remainder ? 1 : 0);
    }
    const int64_t first_connection = out.peer_connection_count;
    out.peer_connection_count += participant_count;
    for (int64_t index = 0; index < participant_count; ++index) {
      const int64_t launch = declaration.op_indices[static_cast<size_t>(index)];
      for (int64_t chunk = 0; chunk < channels; ++chunk) {
        out.tf_source.push_back(participants[static_cast<size_t>(index)]);
        out.tf_destination.push_back(holders[static_cast<size_t>(chunk)]);
        out.tf_payload.push_back(chunk_bytes[static_cast<size_t>(chunk)]);
        out.tf_rate.push_back(rate_bps);
        out.tf_release.push_back(launch);
        out.tf_completion.push_back(joins[static_cast<size_t>(chunk)]);
        out.tf_successor.push_back(-1);
        out.tf_output.push_back(-1);
        out.tf_latency_ns.push_back(inbound_latency_ns);
        out.tf_connection.push_back(first_connection + index);
        out.tf_queued_on_connection.push_back(1);
        out.tf_sent.push_back(launch);
      }
    }
    for (int64_t chunk = 0; chunk < channels; ++chunk) {
      for (int64_t index = 0; index < participant_count; ++index) {
        out.tf_source.push_back(holders[static_cast<size_t>(chunk)]);
        out.tf_destination.push_back(participants[static_cast<size_t>(index)]);
        out.tf_payload.push_back(chunk_bytes[static_cast<size_t>(chunk)]);
        out.tf_rate.push_back(rate_bps);
        out.tf_release.push_back(joins[static_cast<size_t>(chunk)]);
        out.tf_completion.push_back(-1);
        out.tf_successor.push_back(-1);
        out.tf_output.push_back(
            declaration.op_indices[static_cast<size_t>(index)]);
        out.tf_latency_ns.push_back(outbound_latency_ns);
        out.tf_connection.push_back(-1);
        out.tf_queued_on_connection.push_back(0);
        out.tf_sent.push_back(-1);
      }
    }
  }
  return true;
}

// NCCL's Tree across servers (`plan_tree_channels`): the message split into
// NCCL's channel parts (`nccl_tree_parts`), each part's forwarding units
// reduced up its channel's tree and broadcast back down, so a hop forwards a
// unit once it has it and not a whole chunk. A rank with children holds a join
// op an up unit, a zero-duration compute op on that rank after its launch,
// which its children's up steps complete and which releases its own up step, or
// the down steps at the root; a rank with a parent and children holds one more
// a unit its parent sends down, which that down step completes and which
// releases the down steps to its children. A leaf's up step leaves at its
// launch and its down step completes its launch's output; every other rank's
// output waits for its down steps to leave. A rank's steps to one peer on one
// channel queue on that peer connection one unit after another. The joins are
// appended under positions above every operation's, and
// `restore_rank_major_order` files them under their ranks.
bool lower_tree_flows(Lowering& out,
                      const std::vector<CollectiveDeclaration>& collectives,
                      const std::vector<int64_t>& rank_servers,
                      int64_t membus_tick_ns, std::vector<int64_t>* starts) {
  if (collectives.empty()) {
    return true;
  }
  int64_t next_join_id =
      1 + *std::max_element(out.op_position.begin(), out.op_position.end());
  auto add_join = [&](int64_t rank, int64_t launch) {
    const int64_t join = out.operation_count();
    out.op_rank.push_back(rank);
    out.op_position.push_back(next_join_id++);
    out.op_duration_ns.push_back(0);
    out.op_kind.push_back(OP_COMPUTE);
    if (launch >= 0) {
      out.pred_indices.push_back(launch);
    }
    out.pred_offsets.push_back(static_cast<int64_t>(out.pred_indices.size()));
    out.wait_offsets.push_back(static_cast<int64_t>(out.wait_indices.size()));
    return join;
  };
  std::map<std::array<int64_t, 3>, int64_t> connection_of_peer;
  auto push_flow = [&](int64_t source, int64_t destination, int64_t channel,
                       int64_t bytes, int64_t rate, int64_t release,
                       int64_t completion, int64_t output, int64_t sent,
                       int64_t latency) {
    const auto placed = connection_of_peer.emplace(
        std::array<int64_t, 3>{source, destination, channel},
        out.peer_connection_count);
    if (placed.second) {
      ++out.peer_connection_count;
    }
    out.tf_source.push_back(source);
    out.tf_destination.push_back(destination);
    out.tf_payload.push_back(bytes);
    out.tf_rate.push_back(rate);
    out.tf_release.push_back(release);
    out.tf_completion.push_back(completion);
    out.tf_successor.push_back(-1);
    out.tf_output.push_back(output);
    out.tf_latency_ns.push_back(latency);
    out.tf_connection.push_back(placed.first->second);
    out.tf_queued_on_connection.push_back(1);
    out.tf_sent.push_back(sent);
  };
  const int64_t first_flow = out.flow_count();
  std::map<int64_t, int64_t> launch_of_rank;
  std::map<int64_t, std::vector<int64_t>> up_joins, down_joins;
  for (const CollectiveDeclaration& declaration : collectives) {
    starts->push_back(out.flow_count() - first_flow);
    const std::vector<int64_t>& participants = declaration.participants;
    const std::vector<TreeChannel> plan = plan_tree_channels(
        participants, rank_servers, declaration.tree_graph_channels);
    const int64_t channels = static_cast<int64_t>(plan.size());
    launch_of_rank.clear();
    for (size_t index = 0; index < participants.size(); ++index) {
      launch_of_rank[participants[index]] = declaration.op_indices[index];
    }
    auto same_server = [&](int64_t source, int64_t destination) {
      return rank_servers[static_cast<size_t>(source)] ==
             rank_servers[static_cast<size_t>(destination)];
    };
    auto step_ns = [&](int64_t source, int64_t destination) {
      return (same_server(source, destination)
                  ? declaration.step_same_server_ns
                  : declaration.step_across_servers_ns) +
             membus_tick_ns;
    };
    // A group of `merge` channels of one tree lowers as one channel at their
    // summed bytes and rate (`SimConfig.nccl_tree_merged_channels`); the two
    // trees' merged heads sit `merge / 2` local ranks apart, so each head's
    // NIC carries one tree.
    const int64_t merge = declaration.tree_merged_channels;
    const int64_t graph_channels = declaration.tree_graph_channels;
    if (merge < 1 || graph_channels % merge != 0) {
      return out.refuse(RAISE_VALUE_ERROR,
                        "nccl_tree_merged_channels " + std::to_string(merge) +
                            " does not divide the tree graph's " +
                            std::to_string(graph_channels) + " channels");
    }
    auto rate_bps = [&](int64_t source, int64_t destination) {
      return merge * (same_server(source, destination)
                          ? declaration.same_server_flow_rate_bps
                          : declaration.flow_rate_bps);
    };
    const std::vector<TreeChannelPart> nccl_parts =
        nccl_tree_parts(declaration.protocol, declaration.message_bytes,
                        channels, static_cast<int64_t>(participants.size()),
                        count_nodes(participants, rank_servers));
    std::vector<size_t> lowered_plans;
    std::vector<TreeChannelPart> parts;
    for (int64_t first = 0; first < channels; first += merge) {
      TreeChannelPart merged;
      for (int64_t channel = first; channel < first + merge; ++channel) {
        if (channel < static_cast<int64_t>(nccl_parts.size())) {
          merged.part_bytes +=
              nccl_parts[static_cast<size_t>(channel)].part_bytes;
        }
      }
      if (merged.part_bytes == 0) {
        continue;
      }
      const TreeChannelPart& lead = nccl_parts[static_cast<size_t>(first)];
      merged.chunk_bytes = merge * lead.chunk_bytes;
      merged.up_unit_bytes = merge * lead.up_unit_bytes;
      merged.down_unit_bytes = merge * lead.down_unit_bytes;
      merged.root_unit_bytes = merge * lead.root_unit_bytes;
      parts.push_back(merged);
      const int64_t tree_offset = first < graph_channels ? 0 : merge / 2;
      const int64_t base = first < graph_channels ? 0 : graph_channels;
      lowered_plans.push_back(static_cast<size_t>(
          base + (first - base + tree_offset) % graph_channels));
    }
    for (size_t channel = 0; channel < parts.size(); ++channel) {
      const TreeChannel& tree = plan[lowered_plans[channel]];
      const TreeChannelPart& part = parts[channel];
      // A channel loops its part chunk by chunk, and each hop forwards a chunk
      // unit by unit: up in the reduce group's unit, down in the broadcast
      // group's, from the root in its own.
      auto sent_unit_bytes = [&](int64_t rank) {
        return tree.parent.at(rank) < 0 ? part.root_unit_bytes
                                        : part.down_unit_bytes;
      };
      for (int64_t chunk = 0; chunk < part.part_bytes;
           chunk += part.chunk_bytes) {
        const int64_t chunk_bytes =
            std::min(part.chunk_bytes, part.part_bytes - chunk);
        auto unit_count = [&](int64_t unit) {
          return (chunk_bytes + unit - 1) / unit;
        };
        up_joins.clear();
        down_joins.clear();
        for (const int64_t rank : participants) {
          if (tree.children.at(rank).empty()) {
            continue;
          }
          for (int64_t unit = 0; unit < unit_count(part.up_unit_bytes);
               ++unit) {
            up_joins[rank].push_back(add_join(rank, launch_of_rank.at(rank)));
          }
          const int64_t parent = tree.parent.at(rank);
          if (parent >= 0) {
            for (int64_t unit = 0; unit < unit_count(sent_unit_bytes(parent));
                 ++unit) {
              down_joins[rank].push_back(add_join(rank, -1));
            }
          }
        }
        for (const int64_t rank : participants) {
          const int64_t parent = tree.parent.at(rank);
          if (parent < 0) {
            continue;
          }
          const bool leaf = tree.children.at(rank).empty();
          // An up step reduces on arrival: the bus and then `mem_write` and
          // two `mem_read`, as a ring's reducing step pays them. A leaf's
          // steps all leave its launch NCCL's base latency late, so its first
          // pays it and the rest queue behind that one.
          const int64_t first_ns = leaf ? declaration.step_base_ns : 0;
          const int64_t up_unit = part.up_unit_bytes;
          for (int64_t unit = 0; unit < unit_count(up_unit); ++unit) {
            const auto index = static_cast<size_t>(unit);
            push_flow(rank, parent, static_cast<int64_t>(channel),
                      std::min(up_unit, chunk_bytes - unit * up_unit),
                      rate_bps(rank, parent),
                      leaf ? launch_of_rank.at(rank) : up_joins[rank][index],
                      up_joins[parent][index], -1, -1,
                      first_ns + step_ns(rank, parent) + 3 * membus_tick_ns);
          }
          // A down step leaves once the parent holds its last byte: from the
          // root, the up unit holding it; below, the down unit the parent's
          // own parent sent holding it.
          const bool parent_is_root = tree.parent.at(parent) < 0;
          const int64_t down_unit = sent_unit_bytes(parent);
          const int64_t inbound_unit =
              parent_is_root ? up_unit
                             : sent_unit_bytes(tree.parent.at(parent));
          for (int64_t unit = 0; unit < unit_count(down_unit); ++unit) {
            const int64_t bytes =
                std::min(down_unit, chunk_bytes - unit * down_unit);
            const auto holder = static_cast<size_t>(
                (unit * down_unit + bytes - 1) / inbound_unit);
            push_flow(parent, rank, static_cast<int64_t>(channel), bytes,
                      rate_bps(parent, rank),
                      parent_is_root ? up_joins[parent][holder]
                                     : down_joins[parent][holder],
                      leaf ? -1 : down_joins[rank][static_cast<size_t>(unit)],
                      leaf ? launch_of_rank.at(rank) : -1,
                      launch_of_rank.at(parent), step_ns(parent, rank));
          }
        }
      }
    }
  }
  return true;
}

// The ops rank by rank again after a builder appended ops under real ranks,
// each rank's in their order: every column that names an op is renumbered. A
// program whose ops are already rank major is left as it is.
void restore_rank_major_order(Lowering& out) {
  const int64_t count = out.operation_count();
  if (std::is_sorted(out.op_rank.begin(), out.op_rank.end())) {
    return;
  }
  std::vector<int64_t> order(static_cast<size_t>(count));
  for (int64_t index = 0; index < count; ++index) {
    order[static_cast<size_t>(index)] = index;
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](int64_t left, int64_t right) {
                     return out.op_rank[static_cast<size_t>(left)] <
                            out.op_rank[static_cast<size_t>(right)];
                   });
  std::vector<int64_t> renumbered(static_cast<size_t>(count));
  for (int64_t at = 0; at < count; ++at) {
    renumbered[static_cast<size_t>(order[static_cast<size_t>(at)])] = at;
  }
  auto permuted = [&](const std::vector<int64_t>& column) {
    std::vector<int64_t> moved(column.size());
    for (int64_t at = 0; at < count; ++at) {
      moved[static_cast<size_t>(at)] =
          column[static_cast<size_t>(order[static_cast<size_t>(at)])];
    }
    return moved;
  };
  out.op_rank = permuted(out.op_rank);
  out.op_position = permuted(out.op_position);
  out.op_duration_ns = permuted(out.op_duration_ns);
  out.op_kind = permuted(out.op_kind);
  auto permuted_rows = [&](std::vector<int64_t>& offsets,
                           std::vector<int64_t>& indices) {
    std::vector<int64_t> moved_offsets(1, 0), moved_indices;
    moved_indices.reserve(indices.size());
    for (int64_t at = 0; at < count; ++at) {
      const size_t from = static_cast<size_t>(order[static_cast<size_t>(at)]);
      for (int64_t cursor = offsets[from]; cursor < offsets[from + 1];
           ++cursor) {
        moved_indices.push_back(renumbered[static_cast<size_t>(
            indices[static_cast<size_t>(cursor)])]);
      }
      moved_offsets.push_back(static_cast<int64_t>(moved_indices.size()));
    }
    offsets = std::move(moved_offsets);
    indices = std::move(moved_indices);
  };
  permuted_rows(out.pred_offsets, out.pred_indices);
  permuted_rows(out.wait_offsets, out.wait_indices);
  for (std::vector<int64_t>* column :
       {&out.tf_release, &out.tf_completion, &out.tf_output, &out.tf_sent}) {
    for (int64_t& operation : *column) {
      if (operation >= 0) {
        operation = renumbered[static_cast<size_t>(operation)];
      }
    }
  }
}

// `_split_by_realization`: the builder each collective's declared realization
// names. An NVLS collective needs a byte a chunk a participant (`nvls_channels`
// chunks).
bool split_by_realization(Lowering& out,
                          const std::vector<CollectiveDeclaration>& collectives,
                          const std::vector<int64_t>& rank_servers,
                          int64_t nvls_channels,
                          std::vector<CollectiveDeclaration>* ring,
                          std::vector<CollectiveDeclaration>* direct,
                          std::vector<CollectiveDeclaration>* nvls,
                          std::vector<CollectiveDeclaration>* tree) {
  for (CollectiveDeclaration declaration : collectives) {
    const int64_t participant_count =
        static_cast<int64_t>(declaration.participants.size());
    // SimCCL's ring cuts the message by participant and again by channel, both
    // floors, so a ring needs a byte for every one of those parts and not just
    // for every rank.
    const bool chunked = declaration.realization == REALIZATION_RING ||
                         declaration.realization == REALIZATION_NVLS ||
                         declaration.realization == REALIZATION_TREE;
    int64_t least_bytes = participant_count;
    if (declaration.realization == REALIZATION_RING) {
      least_bytes *=
          count_ring_channels(declaration.participants, rank_servers);
    } else if (declaration.realization == REALIZATION_NVLS) {
      least_bytes *= nvls_channels;
    }
    if (declaration.message_bytes < least_bytes) {
      const bool splits = chunked || declaration.kind == COLLECTIVE_ALL_TO_ALL;
      if (chunked && declaration.kind == COLLECTIVE_ALL_REDUCE) {
        declaration.realization = REALIZATION_DIRECT;
      } else if (splits) {
        return out.refuse(
            RAISE_PROGRAM_ERROR,
            "collective " + quoted(declaration.name) + " of kind " +
                collective_kind_name(declaration.kind) +
                " moves one part per participant, so it has no realization "
                "below one byte per part; got " +
                std::to_string(declaration.message_bytes) + " over " +
                std::to_string(least_bytes));
      }
    }
    if (declaration.realization == REALIZATION_DIRECT &&
        declaration.kind == COLLECTIVE_BROADCAST) {
      return out.refuse(RAISE_PROGRAM_ERROR,
                        "collective " + quoted(declaration.name) +
                            " of kind BROADCAST has no direct realization");
    }
    if (declaration.realization == REALIZATION_NVLS) {
      nvls->push_back(std::move(declaration));
    } else if (declaration.realization == REALIZATION_TREE) {
      tree->push_back(std::move(declaration));
    } else if (declaration.realization == REALIZATION_DIRECT) {
      direct->push_back(std::move(declaration));
    } else {
      ring->push_back(std::move(declaration));
    }
  }
  return true;
}

}  // namespace lowering
