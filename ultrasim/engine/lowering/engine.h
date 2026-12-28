// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// Declarations the decoders, the ring flow model and the lowering read from
// each other: the parallel-range helpers, the ECMP hash, the protobuf wire
// readers, the decoded `OpGraph` the lowering traverses, and the ring flow the
// lowering turns into flow columns.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

inline int64_t worker_count(int64_t items, int64_t items_per_worker) {
  const unsigned cores = std::thread::hardware_concurrency();
  const int64_t available = cores ? static_cast<int64_t>(cores) : 1;
  return std::max<int64_t>(1, std::min(available, items / items_per_worker));
}

// `body(worker, begin, end)` over `count` items in `workers` contiguous
// stretches.
template <typename Body>
void parallel_ranges(int64_t count, int64_t workers, const Body& body) {
  if (workers <= 1) {
    body(0, 0, count);
    return;
  }
  const int64_t span = (count + workers - 1) / workers;
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(workers));
  for (int64_t worker = 0; worker < workers; ++worker) {
    const int64_t begin = worker * span;
    if (begin >= count) {
      break;
    }
    pool.emplace_back(body, worker, begin, std::min(count, begin + span));
  }
  for (std::thread& thread : pool) {
    thread.join();
  }
}

// MurmurHash3_x86_32 (public domain) over three words, the same port as
// `ultrasim.topology.ecmp_hash`, which is the reference this one is read
// against. The hash and the seed choose the same port as ns-3's
// `SwitchNode::EcmpHash`.
inline uint32_t ecmp_hash(const uint32_t words[3], uint32_t seed) {
  uint32_t value = seed;
  for (int index = 0; index < 3; ++index) {
    uint32_t block = words[index] * 0xCC9E2D51u;
    block = (block << 15) | (block >> 17);
    block *= 0x1B873593u;
    value ^= block;
    value = (value << 13) | (value >> 19);
    value = value + (value << 2) + 0xE6546B64u;
  }
  value ^= 4u * 3u;
  value ^= value >> 16;
  value *= 0x85EBCA6Bu;
  value ^= value >> 13;
  value *= 0xC2B2AE35u;
  value ^= value >> 16;
  return value;
}

// A collective's kind, numbered as `op_graph.proto`'s `CollectiveKind`.
constexpr int64_t COLLECTIVE_ALL_REDUCE = 1;
constexpr int64_t COLLECTIVE_ALL_GATHER = 2;
constexpr int64_t COLLECTIVE_REDUCE_SCATTER = 3;
constexpr int64_t COLLECTIVE_ALL_TO_ALL = 4;
constexpr int64_t COLLECTIVE_BROADCAST = 5;

constexpr int64_t REALIZATION_RING = 1;
constexpr int64_t REALIZATION_DIRECT = 2;
// NVLS: a rank sends its message once into the switch's reduce and receives the
// result once; the reduce is one virtual host NIC a participant on its switch
// and one join op a chunk.
constexpr int64_t REALIZATION_NVLS = 3;
// Only a request: vLLM's dispatch resolves it to DIRECT, NVLS or RING before
// the flows are lowered.
constexpr int64_t REALIZATION_VLLM = 4;
// Tree: NCCL's in-server chains joined by its double binary tree across
// servers, reduced up and broadcast down in NCCL's chunks, one join op a fan-in
// and a fan-out on the real rank where the steps land.
constexpr int64_t REALIZATION_TREE = 5;

struct CollectiveDeclaration {
  // The ranks of the call's group, in the group's order.
  std::vector<int64_t> participants;
  // The call's index in the `OpGraph`, as a refusal names it.
  std::string name;
  std::vector<int64_t> op_indices;  // one per participant, in participant order
  int64_t message_bytes = 0;
  int64_t kind = COLLECTIVE_ALL_REDUCE;
  int64_t realization = REALIZATION_RING;
  int64_t protocol = -1;  // the tuner's LL / LL128 / Simple (0 / 1 / 2); -1 is
                          // SimAI's size rule
  int64_t root = -1;      // a broadcast's source rank, -1 for every other kind
  std::vector<int64_t> split_bytes;  // an all-to-all's row-major n x n flow
                                     // bytes, empty for chunks
  int64_t flow_rate_bps = 0;  // a ring or NVLS flow's rate, a tree's across
                              // servers; 0 = the link's
  int64_t same_server_flow_rate_bps = 0;  // a tree flow's within a server
  int64_t flow_latency_ns = -1;  // a direct flow's latency priced from a table;
                                 // -1 = the declared direct rows
  // An eager vLLM step's input copy (`custom_input_copy_ns`): vLLM's custom
  // all-reduce outside a CUDA graph copies its input into its IPC buffer
  // before it sends, which its graph-taken table row does not hold. Added to
  // each direct flow's latency; `vllm_tune` keeps it only where it takes the
  // custom path, and every other realization holds no such copy.
  int64_t custom_input_copy_ns = 0;
  // A ring or tree step's latency within a server and across servers, and a
  // rank's base latency, as NCCL's multi-node tuner rows price them at the
  // chosen protocol; -1 = the config's ring rows.
  int64_t step_same_server_ns = -1;
  int64_t step_across_servers_ns = -1;
  int64_t step_base_ns = -1;
  // A tree's graph channels (it runs twice that many, half on each of NCCL's
  // two trees); 0 off a tree.
  int64_t tree_graph_channels = 0;
  // How many of a tree's channels the lowering merges into one.
  int64_t tree_merged_channels = 1;
};

enum TunerAlgorithm {
  TUNER_RING = 0,
  TUNER_TREE = 1,
  TUNER_NVLS = 2,
  TUNER_VLLM_ONE_STAGE = 3,
  TUNER_VLLM_TWO_STAGE = 4,
  TUNER_VLLM_SYMMETRIC_MEMORY = 5,
  // No tuner choice: the declared direct realization an all-to-all across
  // servers keeps.
  TUNER_DIRECT = 6
};

// Who settled a tuner choice: the tuner alone, or the launch environment's
// NCCL_ALGO / NCCL_PROTO, which removed the option it would otherwise pick.
// CHOSEN_BY_PARTIAL_SERVER: a ring-tuned collective (all-reduce, all-gather,
// reduce-scatter, broadcast) across servers whose communicator takes part of a
// server, or unequal rank counts of its servers (8 + 4), which the declared
// graphs do not describe; it keeps the untuned ring.
// CHOSEN_BY_UNTUNED_ALL_TO_ALL: an all-to-all across servers, which NCCL does
// not tune; it keeps the direct realization.
// CHOSEN_BY_UNDECLARED_LIBRARY_RING: a ring-tuned collective across servers of
// a machine that declares neither nccl_net_channels nor nccl_net_graphs, so no
// graph its library logged; it keeps the untuned ring. A machine that declares
// one of them without the other is refused.
enum TunerChoice {
  CHOSEN_BY_TUNER = 0,
  CHOSEN_BY_NCCL_ENV = 1,
  CHOSEN_BY_PARTIAL_SERVER = 2,
  CHOSEN_BY_UNTUNED_ALL_TO_ALL = 3,
  CHOSEN_BY_UNDECLARED_LIBRARY_RING = 4
};

// One tuner choice's words in `tuner_choices`: kind, bytes, participants,
// algorithm, protocol, realization, servers, channels (-1 for none),
// chosen by.
constexpr int64_t TUNER_CHOICE_WORDS = 9;

// One library's published rows on one system: (kind, GPUs) -> (bytes, ns),
// bytes ascending.
struct CollectiveTable {
  std::map<std::pair<int64_t, int64_t>, std::vector<std::pair<int64_t, double>>>
      curves;
};

// One of NCCL's topology graphs as its search logs it (`Pattern <p>, nChannels
// <n>, bw <intra>/<inter>, ... sameChannels <s>`), and its `latencyInter`,
// which it does not log (its network transport's latency); pattern 0 is
// undeclared.
struct NcclGraph {
  int64_t pattern = 0;
  int64_t channels = 0;
  double bw_intra_gbps = 0;
  double bw_inter_gbps = 0;
  bool same_channels = false;
  double latency_inter_us = 0;
};

// NCCL's x86 `cpuVendor`; the multi-node tuner reads it.
enum NcclCpuVendor {
  CPU_VENDOR_UNDECLARED = 0,
  CPU_VENDOR_INTEL = 1,
  CPU_VENDOR_AMD = 2
};

// NCCL's tuned functions in its own order (`ncclFuncStr`), which index the
// enable masks.
constexpr int64_t NCCL_FUNCTION_COUNT = 5;

// The machine facts the tuner reads: the block's two and the machine document's
// two; and, set for each collective in turn (`apply_tuner`), the range of its
// communicator's compute capabilities.
struct NcclTuner {
  bool declared = false;
  int64_t channels = 0;
  double bw_intra_gbps = 0;
  // Each rank's, of its GPU model in the machine document, 9.0 -> 90; 0 where
  // the GPU model declares none.
  std::vector<int64_t> rank_compute_capabilities;
  // NCCL's `minCompCap` and `maxCompCap`, the lowest and the highest value over
  // the communicator's ranks (`src/init.cc`); 0 without a declared tuner.
  int64_t min_compute_capability = 0;
  int64_t max_compute_capability = 0;
  // One ring step's wire latency through the fabric (two hops of the GPU-switch
  // link's wire delay), which the engine charges itself: the ring rows it takes
  // from the tables are hwLat[NVLINK][Ring] less this.
  int64_t step_link_latency_ns = 0;
  bool nvls_enabled = true;
  int64_t payload_mtu_bytes = 0;
  int64_t data_header_bytes = 0;
  int64_t membus_tick_ns = 0;
  CollectiveTable table;
  // The multi-node facts: NCCL's coll channel count, its ring and tree graphs
  // and the host's CPU vendor; 0 / undeclared where the config declares none.
  int64_t net_channels = 0;
  NcclGraph ring_graph;
  NcclGraph tree_graph;
  int64_t cpu_vendor = CPU_VENDOR_UNDECLARED;
  // One ring step's wire latency across servers (two hops of the GPU's first
  // scale-out link), which the engine charges itself: a step across servers
  // pays hwLat[NET] less this.
  int64_t net_step_link_latency_ns = 0;
  // The config declares its own ring rows (measured ones): they price every
  // ring step, and NCCL's tables price only Tree's.
  bool ring_rows_declared = false;
  // `SimConfig.nccl_tree_merged_channels`: a tree's channels lowered as one.
  int64_t tree_merged_channels = 1;
  // NCCL's `algoEnable` and `protoEnable` under the launch environment, a
  // function's bit k its algorithm or protocol k in NCCL's order.
  int64_t algorithm_enable[NCCL_FUNCTION_COUNT] = {};
  int64_t protocol_enable[NCCL_FUNCTION_COUNT] = {};
  // Whether NCCL_PROTO sets a function's protocols; where it does not, NCCL's
  // own default decides LL128.
  bool is_protocol_set[NCCL_FUNCTION_COUNT] = {};
};

// Whether SimAI reduces on this ring step, which is `processed` in
// `NcclFlowModel::insert_packets`. Its two counters refill together every
// `participant_count` steps, and the first step of each refilled group is the
// zero-latency one that never reduces. A reduce-scatter reduces on all the
// rest; an all-reduce reduces only while `toggle` is set, which the refill
// flips, so its reducing steps are the group the counter opens with.
inline bool step_reduces(int64_t kind, int64_t step,
                         int64_t participant_count) {
  if (step % participant_count == 0) {
    return false;
  }
  if (kind == COLLECTIVE_REDUCE_SCATTER) {
    return true;
  }
  return kind == COLLECTIVE_ALL_REDUCE && (step / participant_count) % 2 == 0;
}

NcclTuner decode_tuner(const int64_t* words, int64_t word_count,
                       const double* table_rows, int64_t table_row_count,
                       int64_t membus_tick_ns);
void ring_rows_from_tables(const NcclTuner& tuner, int64_t* same_server_ns,
                           int64_t* base_same_server_ns);
int64_t nvls_latency_ns();
CollectiveTable read_collective_table(const double* rows, int64_t row_count);
std::optional<double> lookup_ns(const CollectiveTable& table, int64_t kind,
                                int64_t gpus, int64_t bytes);
int64_t engine_add_ns(const NcclTuner& tuner, int64_t bytes_through_port);
void price_nvls(const NcclTuner& tuner, std::optional<double> row_ns,
                CollectiveDeclaration& declaration, int64_t participant_count);
// How many servers the participants sit on; one without a declared placement.
int64_t count_nodes(const std::vector<int64_t>& participants,
                    const std::vector<int64_t>& rank_servers);

std::string nccl_tune(const NcclTuner& tuner,
                      const std::vector<int64_t>& rank_servers,
                      CollectiveDeclaration& declaration,
                      std::vector<int64_t>* choices);
std::string vllm_tune(const NcclTuner& tuner, const CollectiveTable& vllm_table,
                      const std::vector<int64_t>& rank_servers,
                      CollectiveDeclaration& declaration,
                      std::vector<int64_t>* choices);

// One flow of SimCCL's ring flow model, its `SingleFlow` in this tree's names.
// `parent` indexes the same vector and is SimCCL's `parent_flow_id`; a flow
// with none opens its rank's chain.
struct RingFlow {
  int64_t source = -1;
  int64_t destination = -1;
  int64_t bytes = 0;
  int64_t channel = 0;
  int64_t chunk_id = 0;
  int64_t chunk_count = 0;
  int64_t parent = -1;
};

int64_t count_ring_channels(const std::vector<int64_t>& participants,
                            const std::vector<int64_t>& rank_servers);

int64_t count_ring_chunks(int64_t kind, int64_t participant_count);

bool generate_ring_flows(const std::vector<int64_t>& participants,
                         const std::vector<int64_t>& rank_servers, int64_t kind,
                         int64_t message_bytes, std::vector<RingFlow>* flows);

bool generate_broadcast_flows(const std::vector<int64_t>& participants,
                              const std::vector<int64_t>& rank_servers,
                              int64_t root, int64_t message_bytes,
                              std::vector<RingFlow>* flows);

// One node of NCCL's double binary tree (`ncclGetDtree`): its parent and its
// two children in tree 0 and in tree 1, node indices, -1 for none.
struct DtreeNode {
  int64_t parent[2] = {-1, -1};
  int64_t children[2][2] = {{-1, -1}, {-1, -1}};
};

DtreeNode nccl_dtree(int64_t node_count, int64_t node);

// One channel of a Tree collective, rank by rank: the rank its up steps go to
// (-1 at the root) and the ranks its up steps come from, which are also where
// its down steps go. NCCL's tree graph runs a chain through each server from
// the head the channel's NIC sits on, and joins the heads by the double binary
// tree; the second half of the channels takes tree 1.
struct TreeChannel {
  std::map<int64_t, int64_t> parent;
  std::map<int64_t, std::vector<int64_t>> children;
};

std::vector<TreeChannel> plan_tree_channels(
    const std::vector<int64_t>& participants,
    const std::vector<int64_t>& rank_servers, int64_t graph_channels);

// One channel's share of a Tree all-reduce as NCCL cuts it: its part of the
// message, the chunks it loops the part in, and the unit a hop forwards of a
// chunk: up, down from a rank below the root, and down from the root.
struct TreeChannelPart {
  int64_t part_bytes = 0;
  int64_t chunk_bytes = 0;
  int64_t up_unit_bytes = 0;
  int64_t down_unit_bytes = 0;
  int64_t root_unit_bytes = 0;
};

// NCCL's parts of a Tree all-reduce at `protocol`, one per channel it uses.
std::vector<TreeChannelPart> nccl_tree_parts(int64_t protocol,
                                             int64_t message_bytes,
                                             int64_t channels,
                                             int64_t participant_count,
                                             int64_t node_count);

// `device_protocol`'s node kinds.
constexpr int64_t host_nic_kind = 0;
// Every built-in switch. What tells one type from another is the node's three
// properties (`does_node_mark_ecn`, `does_node_send_pfc`, `can_node_be_spine`).
constexpr int64_t switch_kind = 1;
// A custom module's NIC and switch (`topology.device_directory`), the module
// named by the node's type.
constexpr int64_t custom_nic_kind = 3;
constexpr int64_t custom_switch_kind = 4;

// A node whose net device is a host NIC port, whichever module runs it: the
// node kinds that are a NIC port and a rank.
inline bool is_nic_kind(int64_t kind) {
  return kind == host_nic_kind || kind == custom_nic_kind;
}

// The exception Python raises for a refusal.
constexpr int64_t RAISE_VALUE_ERROR = 1;
constexpr int64_t RAISE_PROGRAM_ERROR = 2;

// A refusal an entry reports: the exception Python raises and its message.
struct Failure {
  int64_t kind = 0;
  std::string text;
};

inline std::string quoted(const std::string& text) { return "'" + text + "'"; }

// A section is gigabytes wide at 2,048 ranks and the caller's buffer is
// untouched pages, so the copy is spread over the cores that fault them.
inline void copy_words(int64_t* out, const int64_t* values, int64_t count) {
  parallel_ranges(count, worker_count(count, 1 << 22),
                  [&](int64_t, int64_t begin, int64_t end) {
                    std::memcpy(out + begin, values + begin,
                                static_cast<size_t>(end - begin) * 8);
                  });
}

inline void report(const Failure& failure, int64_t* status, uint8_t* text,
                   int64_t capacity) {
  status[0] = failure.kind;
  if (capacity <= 0) {
    return;
  }
  const int64_t length = std::min<int64_t>(
      capacity - 1, static_cast<int64_t>(failure.text.size()));
  std::memcpy(text, failure.text.data(), static_cast<size_t>(length));
  text[length] = 0;
}

// ---------------------------------------------------------------------------
// The protobuf wire, as both decoders read it: a varint, a length-delimited
// block as a cursor of its own, and a repeated varint field, packed or not.

struct WireCursor {
  const uint8_t* data;
  int64_t size;
  int64_t at;
};

inline bool read_varint(WireCursor& cursor, uint64_t* out) {
  uint64_t value = 0;
  int shift = 0;
  while (cursor.at < cursor.size && shift < 64) {
    const uint8_t byte = cursor.data[cursor.at++];
    value |= static_cast<uint64_t>(byte & 0x7F) << shift;
    if (!(byte & 0x80)) {
      *out = value;
      return true;
    }
    shift += 7;
  }
  return false;
}

inline bool read_block(WireCursor& cursor, WireCursor* block) {
  uint64_t length = 0;
  if (!read_varint(cursor, &length)) {
    return false;
  }
  const int64_t span = static_cast<int64_t>(length);
  if (span < 0 || span > cursor.size - cursor.at) {
    return false;
  }
  *block = WireCursor{cursor.data, cursor.at + span, cursor.at};
  cursor.at += span;
  return true;
}

// Protobuf writes a repeated varint field packed or one entry a key, and a
// reader takes either.
inline bool read_repeated_varint(WireCursor& cursor, uint32_t wire_type,
                                 std::vector<int64_t>& values) {
  uint64_t value = 0;
  if (wire_type == 0) {
    if (!read_varint(cursor, &value)) {
      return false;
    }
    values.push_back(static_cast<int64_t>(value));
    return true;
  }
  WireCursor block{nullptr, 0, 0};
  if (wire_type != 2 || !read_block(cursor, &block)) {
    return false;
  }
  while (block.at < block.size) {
    if (!read_varint(block, &value)) {
      return false;
    }
    values.push_back(static_cast<int64_t>(value));
  }
  return true;
}

// ---------------------------------------------------------------------------
// The decoded `OpGraph` (`op_graph_schema/op_graph.proto`), which is all the
// lowering reads of a workload.

// What an operation does: the field number of its `Operation.action`.
constexpr int64_t ACTION_COMPUTE = 4;
constexpr int64_t ACTION_COLLECTIVE = 5;
constexpr int64_t ACTION_WAIT = 6;
constexpr int64_t ACTION_SEND = 7;
constexpr int64_t ACTION_RECEIVE = 8;

// A hardware resource's kind, numbered as `HardwareKind`.
constexpr int64_t HARDWARE_CPU = 1;
constexpr int64_t HARDWARE_GPU = 2;

struct OpGraphCollective {
  int64_t kind = 0;
  int64_t bytes = 0;
  int64_t group = 0;
  std::optional<int64_t> root;
  std::vector<int64_t> split_bytes;
  bool uses_vllm_all_reduce = false;
  std::optional<int64_t> custom_input_copy_ns;
};

struct OpGraphMessage {
  int64_t source = 0;
  int64_t destination = 0;
  int64_t bytes = 0;
};

struct OpGraphOperation {
  int64_t rank = 0;
  // The name's bytes in the decoded stream, which outlives the decoded graph.
  int64_t name_begin = 0;
  int64_t name_end = 0;
  int64_t hardware_kind = 0;
  int64_t lane = 0;
  int64_t action = 0;
  // A compute's duration_ns, a collective's call index, a send's or a
  // receive's message index; 0 for a wait.
  int64_t value = 0;
  std::optional<int64_t> launch_latency_ns;
  // `after` and a wait's `launches`, as ranges of `OpGraph::after` and
  // `OpGraph::waited`.
  int64_t after_begin = 0;
  int64_t after_end = 0;
  int64_t waited_begin = 0;
  int64_t waited_end = 0;
};

struct OpGraph {
  const uint8_t* stream = nullptr;
  int64_t rank_count = 0;
  std::vector<std::vector<int64_t>> groups;
  std::vector<OpGraphCollective> collectives;
  std::vector<OpGraphMessage> messages;
  // Every rank's operations in rank order, each rank's in list order; rank
  // r's are [rank_offsets[r], rank_offsets[r + 1]), so an operation's position
  // is its index less its rank's offset.
  std::vector<OpGraphOperation> operations;
  std::vector<int64_t> rank_offsets;
  std::vector<int64_t> after;
  std::vector<int64_t> waited;
  // What the decoder's checks find: each call's launch operations, one a
  // member in its group's order, and each message's send and receive.
  std::vector<std::vector<int64_t>> collective_launches;
  std::vector<int64_t> message_sends;
  std::vector<int64_t> message_receives;

  std::string name(const OpGraphOperation& operation) const {
    return std::string(
        reinterpret_cast<const char*>(stream + operation.name_begin),
        static_cast<size_t>(operation.name_end - operation.name_begin));
  }
};

// The stream decoded into `graph`, or false with the refusal in `failure`.
// Every rank's Chakra ET bytes (`blob`, rank r's from `rank_offsets[r]`) into
// the bytes of one `OpGraph` stream, or false with the refusal
// (chakra_conversion.cc).
bool convert_chakra_traces(const uint8_t* blob, const int64_t* rank_offsets,
                           int64_t world_size, std::string* stream,
                           Failure* failure);

bool decode_op_graph(const uint8_t* data, int64_t length, OpGraph& graph,
                     Failure* failure);

// The lowering handle's columns, which the sim image build reads by the same
// entries Python does.
extern "C" int64_t ultrasim_lower_size(int64_t handle, int64_t section);
extern "C" int64_t ultrasim_lower_read(int64_t handle, int64_t section,
                                       int64_t* out, int64_t capacity);
