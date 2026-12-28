// SPDX-FileCopyrightText: Copyright (c) 2016-2022, NVIDIA CORPORATION.
// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: BSD-3-Clause

// NCCL's tuner: NCCL 2.27.3's algorithm and protocol model, moved from
// lowering.cc, and the price of every NCCL call read from a published table
// (AIConfigurator's NCCL 2.27.3 rows for the machine's GPU) in place of the
// bandwidth port. A kind or GPU count the table lacks keeps the formula. Its
// decisions reproduce NCCL 2.27.3's and TCCL 2.28.7's (`NCCL_TUNER_LIBRARIES`
// in sim_config.py), and a machine declaring another library is refused.

#include <algorithm>
#include <cmath>

#include "engine.h"

// NCCL's tuning model (`src/graph/tuning.cc`, `ncclTopoTuneModel` +
// `ncclTopoGetAlgoTime`) over the node's declared channel count
// (`SimConfig.nccl_channels`) and the machine document's facts: the least
// `latency + bytes / bw` over the enabled (algorithm, protocol) pairs of one
// node. NCCL 2.27.3's `ncclTunerConstantsDefaults` (src/graph/tuning.cc),
// copied whole as PyTorch's torch/_inductor/comm_analysis.py carries them:
// every hw x algorithm x protocol row and every compute-capability row, in
// NCCL's own index order. The machine file declares no tuning constant, only
// its facts (channels, the NVLink bandwidth, the compute capability).
namespace nccl_tuning {
constexpr int hw_nvlink = 0, hw_pci = 1, hw_net = 2;
constexpr int algo_tree = 0, algo_ring = 1, algo_collnet_direct = 2,
              algo_collnet_chain = 3, algo_nvls = 4, algo_nvls_tree = 5;
constexpr int proto_ll = 0, proto_ll128 = 1, proto_simple = 2;
// baseLat[algo][proto], us — tuning.cc:134-137.
constexpr double base_latency_us[6][3] = {
    {6.8, 14.0, 8.4}, {6.6, 14.0, 8.4},  // Tree, Ring
    {0, 0, 0},        {0, 0, 0},         // Collnet Direct, Chain
    {0, 0, 0},        {0, 0, 0}};        // NVLS, NVLS Tree
// hwLat[hw][algo][proto], us — tuning.cc:143-156.
constexpr double hw_latency_us[3][6][3] =
    {/* NVLINK */
     {/* Tree (LL/LL128/Simple)*/ {.6, 1.25, 4.0},
      /* Ring (LL/LL128/Simple)*/ {.6, 1.9, 3.4},
      /* CollNetDirect (Simple)*/ {0, 0, 3.7},
      /* CollNetChain (Simple)*/ {0, 0, 2.8},
      /* NVLS */ {0, 0, 25}, /* NVLSTree */ {0, 0, 25}},
     /* PCI */
     {/* Tree (LL/LL128/Simple)*/ {1.0, 1.9, 4.0},
      /* Ring (LL/LL128/Simple)*/ {1.0, 2.5, 5.7},
      /* CollNetDirect (Simple)*/ {0, 0, 3.7},
      /* CollNetChain (Simple)*/ {0, 0, 2.8},
      /* NVLS */ {0, 0, 0}, /* NVLSTree */ {0, 0, 0}},
     /* NET */
     {/* Tree (LL/LL128/Simple)*/ {5.0, 8.5, 14},
      /* Ring (LL/LL128/Simple)*/ {2.7, 4.0, 14.0},
      /* CollNetDirect (Simple)*/ {0, 0, 31},
      /* CollNetChain (Simple)*/ {0, 0, 30},
      /* NVLS */ {0, 0, 18}, /* NVLSTree */ {0, 0, 14}}};
// [compCapIndex][N1 / N2 / N4+], GB/s. llMaxBws — tuning.cc:165-170.
constexpr double ll_max_bws[4][3] = {
    /* Volta-N1/Intel-N2/Intel-N4) */ {39.0, 39.0, 20.4},
    /* Ampere-N1/AMD-N2/AMD-N4) */ {87.7, 22.5 /*avg of ring & tree*/, 19.0},
    /* Hopper-N1/AMD-N2/AMD-N4) */ {141.0, 45.0 /*avg of ring & tree*/, 35.0},
    /* Blackwell-N1/AMD-N2/AMD-N4) */
    {2 * 141.0, 2 * 45.0 /*avg of ring & tree*/, 2 * 35.0},
};
// perChMaxRingLL128Bws — tuning.cc:172-177.
constexpr double per_channel_ring_ll128_bws[4][3] = {
    /* Volta (N1/N2/N4) */ {20.0, 20.0, 20.0},
    /* Ampere (N1/N2/N4) */ {20.0, 20.0, 20.0},
    /* Hopper (N1/N2/N4) */ {36.7, 36.7, 36.7},
    /* Blackwell (N1/N2/N4) */ {2 * 36.7, 2 * 36.7, 2 * 36.7},
};
// perChMaxTreeLL128Bws — tuning.cc:178-183.
constexpr double per_channel_tree_ll128_bws[4][3] = {
    /* Volta (N1/N2/N4) */ {20.0, 20.0, 20.0},
    /* Ampere (N1/N2/N4) */ {20.0, 20.0, 20.0},
    /* Hopper (N1/N2/N4) */ {36.7, 36.7, 29.0},
    /* Blackwell (N1/N2/N4) */ {2 * 36.7, 2 * 36.7, 2 * 29.0},
};
// perChMaxTreeBws — tuning.cc:184-189.
constexpr double per_channel_tree_bws[4][3] = {
    /* Volta (N1/N2/N4) */ {26.5, 18.5, 10.0},
    /* Ampere (N1/N2/N4) */ {24.0, 23.6, 17.8},
    /* Hopper (N1/N2/N4) */ {38.7, 41.4, 36.0},
    /* Blackwell (N1/N2/N4) */ {2 * 38.7, 2 * 41.4, 2 * 36.0},
};
constexpr double nvls_bandwidth_ratio =
    5.0 / 6.0;  // tuning.cc:324: NVLS busBw *= 5/6

// tuning.cc:232: >= 100 Blackwell, >= 90 Hopper, >= 80 Ampere, else Volta.
int compute_capability_index(int64_t compute_capability) {
  if (compute_capability >= 100) {
    return 3;
  }
  if (compute_capability >= 90) {
    return 2;
  }
  return compute_capability >= 80 ? 1 : 0;
}

// A table latency in whole ns.
int64_t table_ns(double latency_us) { return std::llround(latency_us * 1000); }
// What a step pays beyond the wire the engine charges itself: NCCL's row less
// that wire, and nothing where the machine's wire alone is longer than the row
// (a measured NIC link latency above NCCL's hwLat[NET]).
int64_t beyond_wire_ns(double latency_us, int64_t wire_ns) {
  return std::max<int64_t>(0, table_ns(latency_us) - wire_ns);
}
}  // namespace nccl_tuning

// The ring rows an undeclared config declares by hand, derived from the tables
// when the tuner is declared: step = hwLat[NVLINK][Ring][p] -
// step_link_latency_ns, base = baseLat[Ring][p]; written over `same_server_ns`
// / `base_same_server_ns` before any flow is lowered.
void ring_rows_from_tables(const NcclTuner& tuner, int64_t* same_server_ns,
                           int64_t* base_same_server_ns) {
  using namespace nccl_tuning;
  for (int protocol = 0; protocol < 3; ++protocol) {
    same_server_ns[protocol] =
        beyond_wire_ns(hw_latency_us[hw_nvlink][algo_ring][protocol],
                       tuner.step_link_latency_ns);
    base_same_server_ns[protocol] =
        table_ns(base_latency_us[algo_ring][protocol]);
  }
}

namespace {

// One graph's five words: pattern, channels, bwIntra and bwInter in GB/s x
// 1e6, sameChannels.
NcclGraph decode_graph(const int64_t* words) {
  NcclGraph graph;
  graph.pattern = words[0];
  graph.channels = words[1];
  graph.bw_intra_gbps = words[2] / 1e6;
  graph.bw_inter_gbps = words[3] / 1e6;
  graph.same_channels = words[4] != 0;
  return graph;
}

}  // namespace

// The declared words decoded (`_nccl_tuner_words`' order); `word_count` 0 is no
// tuner.
NcclTuner decode_tuner(const int64_t* words, int64_t word_count,
                       const double* table_rows, int64_t table_row_count,
                       int64_t membus_tick_ns) {
  NcclTuner tuner;
  if (word_count == 0) {
    return tuner;
  }
  tuner.declared = true;
  tuner.channels = words[0];
  tuner.bw_intra_gbps = words[1] / 1e6;
  tuner.step_link_latency_ns = words[2];
  tuner.nvls_enabled = words[3] != 0;
  tuner.payload_mtu_bytes = words[4];
  tuner.data_header_bytes = words[5];
  tuner.net_channels = words[6];
  tuner.cpu_vendor = words[7];
  tuner.ring_graph = decode_graph(words + 8);
  tuner.tree_graph = decode_graph(words + 13);
  for (int64_t function = 0; function < NCCL_FUNCTION_COUNT; ++function) {
    tuner.algorithm_enable[function] = words[18 + 3 * function];
    tuner.protocol_enable[function] = words[19 + 3 * function];
    tuner.is_protocol_set[function] = words[20 + 3 * function] != 0;
  }
  tuner.net_step_link_latency_ns = words[33];
  tuner.ring_rows_declared = words[34] != 0;
  tuner.ring_graph.latency_inter_us = words[35] / 1e6;
  tuner.tree_graph.latency_inter_us = words[36] / 1e6;
  tuner.tree_merged_channels = words[37];
  // One word a rank to the end.
  tuner.rank_compute_capabilities.assign(words + 38, words + word_count);
  tuner.membus_tick_ns = membus_tick_ns;
  tuner.table = read_collective_table(table_rows, table_row_count);
  return tuner;
}

// `treeCorrectionFactor`, tuning.cc: by protocol, over log2(bytes / 64) from 0
// to 22.
constexpr double tree_correction_factor[3][23] = {
    {1.0, 1.0, 1.0, 1.0, .9, .8, .7, .7,  .7,  .7,  .6, .5,
     .4,  .4,  .5,  .6,  .7, .8, .9, 1.0, 1.0, 1.0, 1.0},
    {1.0, 1.0, 1.0, 1.0, 1.0, .9, .8, .8, .8, .7,  .6, .6,
     .6,  .6,  .6,  .6,  .8,  .9, .9, .9, .9, 1.0, 1.0},
    {.9, .9, .9, .9, .9, .9, .9, .8, .7, .6, .6, .5,
     .5, .5, .5, .6, .7, .8, .7, .7, .8, .9, .9},
};

// NCCL's bus bandwidth of one (algorithm, protocol) on one node, GB/s
// (`ncclTopoTuneModel`'s busBw with its LL / LL128 / Tree caps and the NVLS
// 5/6, before a ring's n / steps). The rate a tuned collective's flows run at,
// and the bandwidth term of the tuner's time model.
double bus_bandwidth_gbps(const NcclTuner& tuner, int64_t kind,
                          int64_t algorithm, int64_t protocol,
                          int64_t participant_count) {
  using namespace nccl_tuning;
  const double n = static_cast<double>(participant_count);
  const bool gathers =
      kind == COLLECTIVE_ALL_GATHER || kind == COLLECTIVE_REDUCE_SCATTER;
  const double channels = static_cast<double>(tuner.channels);
  // One node: NCCL's N1 column, and the LL cap by GPU generation
  // (tuning.cc:233-240).
  const int generation = compute_capability_index(tuner.min_compute_capability);
  const double ll_max_bw_gbps = ll_max_bws[generation][0];
  double bus_gbps = tuner.bw_intra_gbps;
  if (algorithm == TUNER_RING) {
    if (protocol == 0) {
      bus_gbps = std::min(ll_max_bw_gbps, bus_gbps * 0.5);
    } else if (protocol == 1) {
      bus_gbps = std::min(bus_gbps * 0.92,
                          channels * per_channel_ring_ll128_bws[generation][0]);
    }
  } else if (algorithm == TUNER_TREE) {
    bus_gbps = std::min(bus_gbps * 0.92,
                        channels * per_channel_tree_bws[generation][0]);
    if (protocol == 0) {
      bus_gbps = std::min(bus_gbps / 3.8, ll_max_bw_gbps);
    } else if (protocol == 1) {
      bus_gbps = std::min(bus_gbps * 7.0 / 9.0,
                          channels * per_channel_tree_ll128_bws[generation][0]);
    }
    bus_gbps *= 0.5;
  } else if (gathers) {
    bus_gbps =
        std::min(tuner.bw_intra_gbps * (n - 1) / n, tuner.bw_intra_gbps * 0.9);
  } else if (kind == COLLECTIVE_ALL_REDUCE) {
    bus_gbps *= nvls_bandwidth_ratio;
  }
  return bus_gbps;
}

namespace {

// NCCL's function index (`ncclFuncStr`) of a collective kind; -1 for one NCCL
// does not tune (all-to-all).
int64_t nccl_function_index(int64_t kind) {
  switch (kind) {
    case COLLECTIVE_BROADCAST:
      return 0;
    case COLLECTIVE_ALL_GATHER:
      return 2;
    case COLLECTIVE_REDUCE_SCATTER:
      return 3;
    case COLLECTIVE_ALL_REDUCE:
      return 4;
    default:
      return -1;
  }
}

// Whether NCCL enables this (algorithm, protocol) for the collective's function
// under the launch environment, or with `masked` false under none. Where
// NCCL_PROTO does not set the function's protocols, NCCL's default leaves LL128
// off for a communicator whose ranks' compute capabilities differ
// (`ncclTopoTuneModel`, `minCompCap == maxCompCap`).
bool is_enabled(const NcclTuner& tuner, int64_t kind, int64_t algorithm,
                int64_t protocol, bool masked) {
  using namespace nccl_tuning;
  const int64_t function = nccl_function_index(kind);
  if (function < 0) {
    return true;
  }
  const bool is_default = !masked || !tuner.is_protocol_set[function];
  if (is_default && protocol == proto_ll128 &&
      tuner.min_compute_capability != tuner.max_compute_capability) {
    return false;
  }
  if (!masked) {
    return true;
  }
  const int64_t nccl_algorithm = algorithm == TUNER_TREE   ? algo_tree
                                 : algorithm == TUNER_RING ? algo_ring
                                                           : algo_nvls;
  return ((tuner.algorithm_enable[function] >> nccl_algorithm) & 1) != 0 &&
         ((tuner.protocol_enable[function] >> protocol) & 1) != 0;
}

// `log2i(nBytes >> 6)`, -1 below 64 bytes: the column of
// `treeCorrectionFactor`.
int64_t correction_log_size(int64_t message_bytes) {
  int64_t log_size = -1;
  for (int64_t units = message_bytes >> 6; units > 0; units >>= 1) {
    ++log_size;
  }
  return log_size;
}

// `log2i` of a node count of at least one: the floor of log2.
int64_t floor_log2(int64_t value) {
  int64_t log = 0;
  while (value >>= 1) {
    ++log;
  }
  return log;
}

// NCCL's latency of a step across servers on `graph` (`ncclTopoTuneModel`'s
// interLat): `network_us`, the hwLat[NET] row, plus the graph's latencyInter,
// and that again for Simple's flush.
double inter_latency_us(const NcclGraph& graph, int protocol,
                        double network_us) {
  return network_us + graph.latency_inter_us *
                          (protocol == nccl_tuning::proto_simple ? 2 : 1);
}

// NCCL's `latencies` entry, us, of one (algorithm, protocol) over `node_count`
// > 1 nodes (`ncclTopoTuneModel`): baseLat, then a ring's intra-node steps at
// the larger of hwLat[NVLINK] and the host's network overhead and its
// inter-node steps at hwLat[NET], or a Tree's in-node chain and log2(nNodes)
// network hops each way, each network step with its graph's latencyInter.
double multi_node_latency_us(const NcclTuner& tuner, int64_t kind,
                             int64_t algorithm, int64_t protocol,
                             int64_t participant_count, int64_t node_count) {
  using namespace nccl_tuning;
  const int64_t n = participant_count;
  const int64_t steps =
      kind == COLLECTIVE_ALL_REDUCE ? 2 * (n - 1)
      : kind == COLLECTIVE_ALL_GATHER || kind == COLLECTIVE_REDUCE_SCATTER
          ? n - 1
          : n;
  const int nccl_algorithm = algorithm == TUNER_TREE ? algo_tree : algo_ring;
  const int p = static_cast<int>(protocol);
  double intra_us = hw_latency_us[hw_nvlink][nccl_algorithm][p];
  const double inter_us = inter_latency_us(
      algorithm == TUNER_TREE ? tuner.tree_graph : tuner.ring_graph, p,
      n == node_count ? hw_latency_us[hw_net][algo_tree][p]
                      : hw_latency_us[hw_net][nccl_algorithm][p]);
  const double latency_us = base_latency_us[nccl_algorithm][p];
  if (algorithm == TUNER_TREE) {
    return latency_us + 2 * ((n / node_count - 1) * intra_us +
                             floor_log2(node_count) * inter_us);
  }
  if (kind == COLLECTIVE_BROADCAST) {
    if (tuner.ring_graph.same_channels) {
      return latency_us + hw_latency_us[hw_net][algo_ring][p];
    }
    const double step_us = p == proto_simple
                               ? hw_latency_us[hw_net][algo_tree][p]
                               : hw_latency_us[hw_net][algo_ring][p];
    return latency_us + steps * step_us;
  }
  // `getNetOverhead`: 1 us on Intel, 2 us on AMD, three times that for Simple.
  double overhead_us = tuner.cpu_vendor == CPU_VENDOR_AMD ? 2.0 : 1.0;
  if (p == proto_simple) {
    overhead_us *= 3;
  }
  intra_us = std::max(intra_us, overhead_us);
  const int64_t inter_steps =
      kind == COLLECTIVE_ALL_REDUCE ? 2 * (node_count - 1) : node_count - 1;
  return latency_us + (steps - inter_steps) * intra_us + inter_steps * inter_us;
}

// NCCL's bus bandwidth, GB/s, of one (algorithm, protocol) over `node_count` >
// 1 nodes (`ncclTopoTuneModel` before its bus-to-algorithm ratio) with each of
// the graph's channels at `channel_gbps`: the LL cap by the host's CPU vendor,
// the per-channel caps by GPU generation, and NCCL's 0.85 on a Tree whose
// graph is NCCL's TREE pattern.
double graph_bus_gbps(const NcclTuner& tuner, int64_t kind, int64_t algorithm,
                      int64_t protocol, int64_t node_count,
                      double channel_gbps) {
  using namespace nccl_tuning;
  const NcclGraph& graph =
      algorithm == TUNER_TREE ? tuner.tree_graph : tuner.ring_graph;
  const int nodes_column =
      node_count <= 2 ? static_cast<int>(node_count) - 1 : 2;
  const int generation = compute_capability_index(tuner.min_compute_capability);
  const double ll_max_bw_gbps =
      ll_max_bws[tuner.cpu_vendor == CPU_VENDOR_AMD ? 1 : 0][nodes_column];
  const double channels = static_cast<double>(graph.channels);
  double bus_gbps = channels * channel_gbps;
  if (algorithm == TUNER_RING) {
    if (protocol == proto_ll) {
      bus_gbps = std::min(ll_max_bw_gbps, bus_gbps * 0.5);
    } else if (protocol == proto_ll128) {
      bus_gbps = std::min(
          bus_gbps * 0.92,
          channels * per_channel_ring_ll128_bws[generation][nodes_column]);
    }
    return bus_gbps;
  }
  if (kind == COLLECTIVE_ALL_REDUCE) {
    bus_gbps =
        std::min(bus_gbps * 0.92,
                 channels * per_channel_tree_bws[generation][nodes_column]);
  }
  if (protocol == proto_ll) {
    bus_gbps = std::min(bus_gbps / 3.8, ll_max_bw_gbps);
  } else if (protocol == proto_ll128) {
    bus_gbps = std::min(
        bus_gbps * 120.0 / 128.0,
        channels * per_channel_tree_ll128_bws[generation][nodes_column]);
  }
  // NCCL_TOPO_PATTERN_TREE.
  if (graph.pattern == 3) {
    bus_gbps *= 0.85;
  }
  return bus_gbps;
}

}  // namespace

// NCCL's bus bandwidth, GB/s, of one (algorithm, protocol) over `node_count` >
// 1 nodes: the graph's channels at its bwIntra up to two nodes and its bwInter
// beyond.
double multi_node_bus_gbps(const NcclTuner& tuner, int64_t kind,
                           int64_t algorithm, int64_t protocol,
                           int64_t node_count) {
  const NcclGraph& graph =
      algorithm == TUNER_TREE ? tuner.tree_graph : tuner.ring_graph;
  return graph_bus_gbps(
      tuner, kind, algorithm, protocol, node_count,
      node_count <= 2 ? graph.bw_intra_gbps : graph.bw_inter_gbps);
}

namespace {

// The (algorithm, protocol) NCCL's model picks for one collective over
// `node_count` > 1 nodes (`ncclTopoTuneModel`, `ncclTopoGetAlgoTime` at one
// op): Tree and Ring for an all-reduce and the ring for every other kind (NVLS
// and CollNet are off across nodes without CollNet), at the least latency plus
// bytes over bandwidth.
std::optional<std::pair<int64_t, int64_t>> choose_multi_node(
    const NcclTuner& tuner, int64_t kind, int64_t message_bytes,
    int64_t participant_count, int64_t node_count, bool masked) {
  using namespace nccl_tuning;
  const int64_t n = participant_count;
  const bool all_reduce = kind == COLLECTIVE_ALL_REDUCE;
  const int64_t steps =
      all_reduce ? 2 * (n - 1)
      : kind == COLLECTIVE_ALL_GATHER || kind == COLLECTIVE_REDUCE_SCATTER
          ? n - 1
          : n;
  const int64_t log_size = correction_log_size(message_bytes);
  std::optional<std::pair<int64_t, int64_t>> best;
  double best_us = 0;
  for (int64_t algorithm : {TUNER_TREE, TUNER_RING}) {
    if (algorithm == TUNER_TREE && !all_reduce) {
      continue;
    }
    for (int64_t protocol = 0; protocol < 3; ++protocol) {
      if (!is_enabled(tuner, kind, algorithm, protocol, masked)) {
        continue;
      }
      double bandwidth_gbps =
          multi_node_bus_gbps(tuner, kind, algorithm, protocol, node_count);
      double latency_us = multi_node_latency_us(tuner, kind, algorithm,
                                                protocol, n, node_count);
      if (algorithm == TUNER_RING) {
        bandwidth_gbps *= static_cast<double>(n) / steps;
        // The ring's plateau (`ncclTopoGetAlgoTime`).
        if (protocol == proto_simple && all_reduce &&
            message_bytes / (tuner.net_channels * n) >= 64) {
          latency_us *= tuner.min_compute_capability < 80 ? 1.9 : 1.4;
        }
      } else {
        bandwidth_gbps *= 0.5;
        if (log_size >= 0 && log_size < 23) {
          bandwidth_gbps *= tree_correction_factor[protocol][log_size];
        }
      }
      const double time_us =
          latency_us + message_bytes / (1000 * bandwidth_gbps);
      if (!best || time_us < best_us) {
        best_us = time_us;
        best = std::make_pair(algorithm, protocol);
      }
    }
  }
  return best;
}

// The (algorithm, protocol) NCCL's model picks for one collective of one node,
// its rows NCCL's tables (`ncclTopoTuneModel` at nNodes 1,
// `ncclTopoGetAlgoTime` at one op). NCCL tunes no all-to-all or broadcast here;
// those take the ring at 2(n - 1) steps, as the falsifier did.
std::optional<std::pair<int64_t, int64_t>> choose_one_node(
    const NcclTuner& tuner, int64_t kind, int64_t message_bytes,
    int64_t participant_count, bool masked) {
  const int64_t n = participant_count;
  const bool all_reduce = kind == COLLECTIVE_ALL_REDUCE;
  const bool gathers =
      kind == COLLECTIVE_ALL_GATHER || kind == COLLECTIVE_REDUCE_SCATTER;
  const int64_t steps = gathers ? n - 1 : 2 * (n - 1);
  const bool tree_enabled = all_reduce;
  const bool nvls_enabled = tuner.nvls_enabled && (all_reduce || gathers);
  using namespace nccl_tuning;
  const int64_t log_size = correction_log_size(message_bytes);
  std::optional<std::pair<int64_t, int64_t>> best;
  double best_ns = -1;
  for (int64_t algorithm : {TUNER_TREE, TUNER_RING, TUNER_NVLS}) {
    if ((algorithm == TUNER_TREE && !tree_enabled) ||
        (algorithm == TUNER_NVLS && !nvls_enabled)) {
      continue;
    }
    for (int64_t protocol = 0; protocol < 3; ++protocol) {
      if ((algorithm == TUNER_NVLS && protocol != 2) ||
          !is_enabled(tuner, kind, algorithm, protocol, masked)) {
        continue;
      }
      double bus_gbps = bus_bandwidth_gbps(tuner, kind, algorithm, protocol, n);
      double latency_ns = 0;
      if (algorithm == TUNER_RING) {
        bus_gbps *= static_cast<double>(n) / steps;
        latency_ns =
            table_ns(base_latency_us[algo_ring][protocol]) +
            static_cast<double>(steps) *
                table_ns(hw_latency_us[hw_nvlink][algo_ring][protocol]);
      } else if (algorithm == TUNER_TREE) {
        if (log_size >= 0 && log_size < 23) {
          bus_gbps *= tree_correction_factor[protocol][log_size];
        }
        latency_ns =
            table_ns(base_latency_us[algo_tree][protocol]) +
            2.0 * (n - 1) *
                table_ns(hw_latency_us[hw_nvlink][algo_tree][protocol]);
      } else {
        latency_ns = static_cast<double>(
            table_ns(hw_latency_us[hw_nvlink][algo_nvls][proto_simple]));
      }
      const double time_ns = latency_ns + message_bytes / bus_gbps;
      if (best_ns < 0 || time_ns < best_ns) {
        best_ns = time_ns;
        best = std::make_pair(algorithm, protocol);
      }
    }
  }
  return best;
}

}  // namespace

// The (algorithm, protocol) NCCL's model picks for one collective over
// `node_count` nodes, among what the launch environment enables when `masked`
// and among every one otherwise; none when it enables nothing the kind can
// take.
std::optional<std::pair<int64_t, int64_t>> choose_algorithm_protocol(
    const NcclTuner& tuner, int64_t kind, int64_t message_bytes,
    int64_t participant_count, int64_t node_count, bool masked) {
  if (node_count > 1) {
    return choose_multi_node(tuner, kind, message_bytes, participant_count,
                             node_count, masked);
  }
  return choose_one_node(tuner, kind, message_bytes, participant_count, masked);
}

int64_t nvls_latency_ns() {
  using namespace nccl_tuning;
  return table_ns(hw_latency_us[hw_nvlink][algo_nvls][proto_simple]);
}

// Rows of [kind, gpus, elements, ms]; AIConfigurator's message size counts 2 B
// an element.
CollectiveTable read_collective_table(const double* rows, int64_t row_count) {
  CollectiveTable table;
  for (int64_t row = 0; row < row_count; ++row) {
    const double* fields = rows + 4 * row;
    const std::pair<int64_t, int64_t> key{std::llround(fields[0]),
                                          std::llround(fields[1])};
    const int64_t bytes = 2 * std::llround(fields[2]);
    table.curves[key].push_back({bytes, fields[3] * 1e6});
  }
  for (auto& entry : table.curves) {
    std::stable_sort(entry.second.begin(), entry.second.end(),
                     [](const std::pair<int64_t, double>& left,
                        const std::pair<int64_t, double>& right) {
                       return left.first < right.first;
                     });
  }
  return table;
}

// A row verbatim on an exact match and linear in bytes inside the grid. Below
// the grid the first row: a collective there is latency-bound. Above it the
// last two rows' line, so that the fixed latency does not scale.
std::optional<double> lookup_ns(const CollectiveTable& table, int64_t kind,
                                int64_t gpus, int64_t bytes) {
  const auto found = table.curves.find({kind, gpus});
  if (found == table.curves.end() || found->second.empty()) {
    return std::nullopt;
  }
  const std::vector<std::pair<int64_t, double>>& points = found->second;
  const auto upper =
      std::lower_bound(points.begin(), points.end(), bytes,
                       [](const std::pair<int64_t, double>& point,
                          int64_t value) { return point.first < value; });
  if (upper != points.end() && upper->first == bytes) {
    return upper->second;
  }
  if (upper == points.begin()) {
    return points.front().second;
  }
  if (upper == points.end()) {
    const std::pair<int64_t, double>& last = points.back();
    if (points.size() < 2) {
      return last.second;
    }
    const std::pair<int64_t, double>& previous = points[points.size() - 2];
    const double slope_ns_per_byte =
        (last.second - previous.second) /
        static_cast<double>(last.first - previous.first);
    return last.second +
           slope_ns_per_byte * static_cast<double>(bytes - last.first);
  }
  const std::pair<int64_t, double>& lower = *(upper - 1);
  const double weight = static_cast<double>(bytes - lower.first) /
                        static_cast<double>(upper->first - lower.first);
  return lower.second + (upper->second - lower.second) * weight;
}

// What the engine charges on top of a flow's latency: the two wire hops, the
// port's packets less one gaps and the last frame on both hops, each at the
// NIC's frame time in whole ns (truncated, as `dcqcn_nic.cuh` paces at the line
// rate), and the bus tick.
int64_t engine_add_ns(const NcclTuner& tuner, int64_t bytes_through_port) {
  const double frame_bytes =
      static_cast<double>(tuner.payload_mtu_bytes + tuner.data_header_bytes);
  const int64_t frame_ns =
      static_cast<int64_t>(std::floor(frame_bytes / tuner.bw_intra_gbps));
  const int64_t packets = (bytes_through_port + tuner.payload_mtu_bytes - 1) /
                          tuner.payload_mtu_bytes;
  return tuner.step_link_latency_ns + (packets + 1) * frame_ns +
         tuner.membus_tick_ns;
}

namespace {

// The rate at which `moved_bytes` through one port take what the row leaves
// after `fixed_ns`; 0 (the link's) where the row leaves less than the link
// needs, so NCCL's latency model is the floor.
int64_t solved_rate_bps(const NcclTuner& tuner, double row_ns, double fixed_ns,
                        double moved_bytes) {
  const double transfer_ns = row_ns - fixed_ns;
  if (transfer_ns <= moved_bytes / tuner.bw_intra_gbps) {
    return 0;
  }
  return static_cast<int64_t>(moved_bytes / transfer_ns * 8e9);
}

// The rate whose pacing gap, the NIC's frame time at the flow's rate in whole
// ns (truncated), spreads `transfer_ns` over the gaps between a flow's
// `packets`, the gap rounded up so that the call never reads below its row; 0
// (the link's) for one packet or a gap under the frame time of the port that
// `port_flows` such flows share.
int64_t paced_rate_bps(const NcclTuner& tuner, double transfer_ns,
                       int64_t packets, int64_t port_flows) {
  const double frame_bytes =
      static_cast<double>(tuner.payload_mtu_bytes + tuner.data_header_bytes);
  if (packets < 2) {
    return 0;
  }
  const double gap_ns = std::ceil(transfer_ns / (packets - 1));
  if (gap_ns <= port_flows * frame_bytes / tuner.bw_intra_gbps) {
    return 0;
  }
  return static_cast<int64_t>(frame_bytes * 8e9 / gap_ns);
}

// The most bytes one participant of a direct all-to-all sends: a row of
// `split_bytes`, or every chunk but its own.
int64_t largest_outbound_bytes(const CollectiveDeclaration& declaration,
                               int64_t participant_count) {
  int64_t largest = 0;
  if (!declaration.split_bytes.empty()) {
    for (int64_t source = 0; source < participant_count; ++source) {
      int64_t total = 0;
      for (int64_t peer = 0; peer < participant_count; ++peer) {
        if (peer != source) {
          total += declaration.split_bytes[static_cast<size_t>(
              source * participant_count + peer)];
        }
      }
      largest = std::max(largest, total);
    }
    return largest;
  }
  const int64_t ceiling =
      (declaration.message_bytes + participant_count - 1) / participant_count;
  const int64_t smallest_chunk = std::max<int64_t>(
      0, declaration.message_bytes - (participant_count - 1) * ceiling);
  return declaration.message_bytes - smallest_chunk;
}

}  // namespace

// An NVLS flow's rate: the one `row_ns` leaves after NCCL's NVLS latency and
// the engine's two adds, or with no row NCCL's NVLS bus bandwidth.
void price_nvls(const NcclTuner& tuner, std::optional<double> row_ns,
                CollectiveDeclaration& declaration, int64_t participant_count) {
  if (!row_ns) {
    declaration.flow_rate_bps = static_cast<int64_t>(
        bus_bandwidth_gbps(tuner, declaration.kind, TUNER_NVLS, 2,
                           participant_count) *
        8e9);
    return;
  }
  const double framing =
      static_cast<double>(tuner.payload_mtu_bytes + tuner.data_header_bytes) /
      tuner.payload_mtu_bytes;
  const double fixed_ns =
      static_cast<double>(nvls_latency_ns() + 2 * engine_add_ns(tuner, 0));
  const double moved_bytes =
      static_cast<double>(declaration.message_bytes) * framing;
  declaration.flow_rate_bps =
      solved_rate_bps(tuner, *row_ns, fixed_ns, moved_bytes);
}

namespace {

const char* protocol_name(int64_t protocol) {
  static const char* const names[3] = {"LL", "LL128", "Simple"};
  return names[protocol];
}

// Whether a collective across servers takes every rank of each server it
// spans, and the same rank count on each: the communicator the declared graphs
// describe (NCCL logs that communicator's graphs, a search over servers of
// equal GPU counts). An engine cut across servers as 8 + 4 takes whole servers
// of unequal counts, which the graphs do not describe.
bool takes_whole_servers(const std::vector<int64_t>& rank_servers,
                         const std::vector<int64_t>& participants) {
  std::map<int64_t, int64_t> taking, holding;
  for (const int64_t rank : participants) {
    ++taking[rank_servers[static_cast<size_t>(rank)]];
  }
  for (const int64_t server : rank_servers) {
    ++holding[server];
  }
  for (const auto& entry : taking) {
    if (entry.second != holding[entry.first] ||
        entry.second != taking.begin()->second) {
      return false;
    }
  }
  return true;
}

// The refusal of a collective across servers whose multi-node facts are not
// declared. "" for a collective of one server.
std::string refuse_multi_node_inputs(const NcclTuner& tuner,
                                     const std::vector<int64_t>& rank_servers,
                                     int64_t kind,
                                     const std::vector<int64_t>& participants,
                                     const std::string& instance) {
  const int64_t node_count = count_nodes(participants, rank_servers);
  if (node_count == 1) {
    return "";
  }
  const std::string spans = "collective " + instance + " spans " +
                            std::to_string(node_count) + " servers, and ";
  if (tuner.net_channels == 0) {
    return spans +
           "NCCL's multi-node tuner reads the communicator's coll channel "
           "count, which nccl_net_channels declares; none is declared";
  }
  if (tuner.ring_graph.pattern == 0 || tuner.tree_graph.pattern == 0) {
    return spans +
           "NCCL's multi-node tuner reads its ring and tree graphs, which "
           "nccl_net_graphs declares; none is declared";
  }
  if (tuner.cpu_vendor == CPU_VENDOR_UNDECLARED) {
    return spans +
           "NCCL's multi-node tuner reads the host's CPU vendor, which the "
           "machine's host.cpu_vendor declares; none is declared";
  }
  const bool gathers =
      kind == COLLECTIVE_ALL_GATHER || kind == COLLECTIVE_REDUCE_SCATTER;
  if (gathers && static_cast<int64_t>(participants.size()) == node_count) {
    return spans +
           "NCCL weighs PAT for a gather at one rank a server, which is not "
           "modelled";
  }
  return "";
}

// The table's row as the declaration's flow rate or direct latency, so that the
// engine's call reads the row; with no row a ring or NVLS flow keeps NCCL's bus
// bandwidth and a direct one its rows. The table is one node's, so a collective
// across nodes reads no row, and its ring runs at NCCL's multi-node bus
// bandwidth.
// A ring across `node_count` > 1 servers, priced from the rows NCCL's
// multi-node model reads at the chosen protocol (`ncclTopoTuneModel`): a step
// within a server at the larger of hwLat[NVLINK][Ring] and the host's network
// overhead, a step across servers at hwLat[NET][Ring] (its Tree row where every
// server holds one rank), each less the wire latency the engine charges itself
// and never below 0 (`beyond_wire_ns`);
// a rank's first step at baseLat[Ring]; and each channel's flows at that
// channel's share of NCCL's bus bandwidth.
void price_multi_node_ring(const NcclTuner& tuner,
                           const std::vector<int64_t>& rank_servers,
                           CollectiveDeclaration& declaration,
                           int64_t participant_count, int64_t node_count) {
  using namespace nccl_tuning;
  const int p = static_cast<int>(declaration.protocol);
  double overhead_us = tuner.cpu_vendor == CPU_VENDOR_AMD ? 2.0 : 1.0;
  if (p == proto_simple) {
    overhead_us *= 3;
  }
  double intra_us =
      std::max(hw_latency_us[hw_nvlink][algo_ring][p], overhead_us);
  double inter_us = inter_latency_us(tuner.ring_graph, p,
                                     participant_count == node_count
                                         ? hw_latency_us[hw_net][algo_tree][p]
                                         : hw_latency_us[hw_net][algo_ring][p]);
  if (declaration.kind == COLLECTIVE_BROADCAST) {
    // NCCL prices every broadcast step at the network row, Simple's at Tree's.
    inter_us = p == proto_simple ? hw_latency_us[hw_net][algo_tree][p]
                                 : hw_latency_us[hw_net][algo_ring][p];
    intra_us = inter_us;
  }
  // Declared ring rows price the steps instead (`ring_rows_declared`): the
  // step rows stay unset, so the lowering reads the declared rows at the
  // chosen protocol.
  if (!tuner.ring_rows_declared) {
    declaration.step_same_server_ns =
        beyond_wire_ns(intra_us, tuner.step_link_latency_ns);
    declaration.step_across_servers_ns =
        beyond_wire_ns(inter_us, tuner.net_step_link_latency_ns);
    declaration.step_base_ns = table_ns(base_latency_us[algo_ring][p]);
  }
  const int64_t channels =
      count_ring_channels(declaration.participants, rank_servers);
  declaration.flow_rate_bps = static_cast<int64_t>(
      multi_node_bus_gbps(tuner, declaration.kind, TUNER_RING,
                          declaration.protocol, node_count) /
      static_cast<double>(channels) * 8e9);
}

}  // namespace

// NCCL 2.27.3's split of a Tree all-reduce. `scheduleCollTasksToPlan`
// (enqueue.cc:609-643) cuts the message into cells of `MinTrafficPerChannel`'s
// 16 KiB of traffic (an all-reduce moves 2 bytes a byte, LL 4 times that) and
// gives each channel in turn the whole cells its even share of the traffic
// needs, the last channel the rest. `calcCollChunking` (enqueue.cc:1986-2058)
// chunks each part alone (one channel): its protocol's buffer over NCCL_STEPS,
// LL's half a line and LL128's data share of a line, LL128's halved while the
// part leaves too few chunks for the tree's depth, cut to the protocol's grain.
// `runTreeSplit` (all_reduce.h:149-225) loops a part chunk by chunk, and a
// chunk reaches the next hop in passes of the threads that send it, out of
// Tree's 640 (enqueue.cc:1872): up, the reduce group's 70 % in whole warps
// (all_reduce.h:162-165, 176-204); down, the broadcast group's rest
// (all_reduce.h:205-224); from the root, all of them (all_reduce.h:167-175).
// A pass moves one 8-byte data word a line an LL thread (prims_ll.h:130,
// 239-284) and a 1,920-byte slice an LL128 warp (prims_ll128.h:288-289,
// 306-316). Simple's one slice a chunk (ProtoSimple<1, 1>,
// all_reduce.h:244-246; prims_simple.h:193-194) waits for the whole chunk
// (prims_simple.h:228-299).
std::vector<TreeChannelPart> nccl_tree_parts(int64_t protocol,
                                             int64_t message_bytes,
                                             int64_t channels,
                                             int64_t participant_count,
                                             int64_t node_count) {
  using namespace nccl_tuning;
  constexpr int64_t min_traffic_bytes = 16 << 10;
  const int64_t traffic_per_byte = protocol == proto_ll ? 8 : 2;
  const int64_t cell_bytes =
      (min_traffic_bytes / traffic_per_byte + 15) / 16 * 16;
  const int64_t traffic_per_cell = cell_bytes * traffic_per_byte;
  const int64_t traffic_per_channel =
      std::max(min_traffic_bytes, message_bytes * traffic_per_byte / channels);
  const int64_t cells = (message_bytes + cell_bytes - 1) / cell_bytes;
  int64_t cells_per_channel = std::min(
      cells, (traffic_per_channel + traffic_per_cell - 1) / traffic_per_cell);
  const int64_t cells_low = cells_per_channel;
  int64_t middle_channels = (cells - cells_low) / cells_per_channel;
  int64_t cells_high = (cells - cells_low) % cells_per_channel;
  if (1 + middle_channels + (cells_high != 0 ? 1 : 0) > channels) {
    middle_channels = channels - 2;
    cells_per_channel = (cells - cells_low) / (middle_channels + 1);
    cells_high =
        cells_per_channel + (cells - cells_low) % (middle_channels + 1);
  }
  std::vector<int64_t> part_bytes(1, cells_low * cell_bytes);
  part_bytes.insert(part_bytes.end(), static_cast<size_t>(middle_channels),
                    cells_per_channel * cell_bytes);
  if (cells_high != 0) {
    part_bytes.push_back(cells_high * cell_bytes);
  }
  // The last part is short by what the cells overrun the message.
  part_bytes.back() -= cells * cell_bytes - message_bytes;
  // DEFAULT_LL_BUFFSIZE, DEFAULT_LL128_BUFFSIZE and DEFAULT_BUFFSIZE.
  constexpr int64_t buffer_bytes[3] = {524288, 4915200, 4194304};
  // `ncclProtoGrainSize`.
  constexpr int64_t grain_bytes[3] = {16, 1920, 512};
  constexpr int64_t steps = 8;
  constexpr int64_t warp_threads = 32;
  constexpr int64_t tree_threads = 640;
  constexpr int64_t reduce_threads =
      tree_threads * 7 / (10 * warp_threads) * warp_threads;
  std::vector<TreeChannelPart> parts;
  for (const int64_t bytes : part_bytes) {
    TreeChannelPart part;
    part.part_bytes = bytes;
    int64_t chunk = buffer_bytes[protocol] / steps;
    if (protocol == proto_ll) {
      chunk /= 2;
    } else if (protocol == proto_ll128) {
      chunk = chunk / 16 * 15;
      const float ppn = static_cast<float>(participant_count) /
                        static_cast<float>(node_count);
      const float ll128_steps =
          1 + static_cast<float>(floor_log2(node_count)) + 0.1f * ppn;
      while (part.part_bytes / chunk < ll128_steps * 64 / ppn &&
             chunk > 131072) {
        chunk /= 2;
      }
      while (part.part_bytes / chunk < ll128_steps * 16 / ppn &&
             chunk > 32768) {
        chunk /= 2;
      }
    }
    part.chunk_bytes = chunk / grain_bytes[protocol] * grain_bytes[protocol];
    auto pass_bytes = [&](int64_t threads) {
      return protocol == proto_ll      ? threads * 8
             : protocol == proto_ll128 ? threads / warp_threads * 1920
                                       : part.chunk_bytes;
    };
    part.up_unit_bytes = pass_bytes(reduce_threads);
    part.down_unit_bytes = pass_bytes(tree_threads - reduce_threads);
    part.root_unit_bytes = pass_bytes(tree_threads);
    parts.push_back(part);
  }
  return parts;
}

namespace {

// A Tree across `node_count` > 1 servers, priced from the rows NCCL's
// multi-node model reads at the chosen protocol: a step within a server at
// hwLat[NVLINK][Tree], a step across servers at hwLat[NET][Tree], each less the
// wire latency the engine charges itself; a leaf's first step at
// baseLat[Tree]; and each of its twice-the-graph's channels at its share of
// NCCL's Tree algorithm bandwidth, half the bus bandwidth: a hop within a
// server at the bus bandwidth of the tree graph's bwIntra, which its NVLink
// carries, and a hop across servers at NCCL's own bus bandwidth.
// Simple's bus bandwidth is the graph's own (channels x bw x 0.92).
void price_multi_node_tree(const NcclTuner& tuner,
                           CollectiveDeclaration& declaration,
                           int64_t node_count) {
  using namespace nccl_tuning;
  const int p = static_cast<int>(declaration.protocol);
  declaration.step_same_server_ns = beyond_wire_ns(
      hw_latency_us[hw_nvlink][algo_tree][p], tuner.step_link_latency_ns);
  declaration.step_across_servers_ns =
      beyond_wire_ns(inter_latency_us(tuner.tree_graph, p,
                                      hw_latency_us[hw_net][algo_tree][p]),
                     tuner.net_step_link_latency_ns);
  declaration.step_base_ns = table_ns(base_latency_us[algo_tree][p]);
  declaration.tree_graph_channels = tuner.tree_graph.channels;
  declaration.tree_merged_channels = tuner.tree_merged_channels;
  const double channel_share =
      0.5 / static_cast<double>(2 * tuner.tree_graph.channels) * 8e9;
  // Simple runs at the graph's own bandwidth, channels x bw x 0.92: NCCL's
  // per-channel Tree cap and the TREE pattern's 0.85 rank the algorithms,
  // and the measured 2-server 1 GiB Tree Simple runs past them. LL and LL128
  // keep NCCL's model, whose LL128 per-channel cap the measured 64 and 256 MiB
  // cells follow.
  const bool simple = declaration.protocol == nccl_tuning::proto_simple;
  const double graph_channels = static_cast<double>(tuner.tree_graph.channels);
  auto graph_gbps = [&](double channel_gbps) {
    return graph_channels * channel_gbps * 0.92;
  };
  declaration.flow_rate_bps = static_cast<int64_t>(
      (simple ? graph_gbps(node_count <= 2 ? tuner.tree_graph.bw_intra_gbps
                                           : tuner.tree_graph.bw_inter_gbps)
              : multi_node_bus_gbps(tuner, declaration.kind, TUNER_TREE,
                                    declaration.protocol, node_count)) *
      channel_share);
  declaration.same_server_flow_rate_bps = static_cast<int64_t>(
      (simple ? graph_gbps(tuner.tree_graph.bw_intra_gbps)
              : graph_bus_gbps(tuner, declaration.kind, TUNER_TREE,
                               declaration.protocol, node_count,
                               tuner.tree_graph.bw_intra_gbps)) *
      channel_share);
}

void price_from_table(const NcclTuner& tuner,
                      const std::vector<int64_t>& rank_servers,
                      CollectiveDeclaration& declaration,
                      int64_t participant_count, int64_t node_count) {
  using namespace nccl_tuning;
  if (node_count > 1) {
    if (declaration.realization == REALIZATION_RING) {
      price_multi_node_ring(tuner, rank_servers, declaration, participant_count,
                            node_count);
    } else if (declaration.realization == REALIZATION_TREE) {
      price_multi_node_tree(tuner, declaration, node_count);
    }
    return;
  }
  const std::optional<double> row_ns =
      lookup_ns(tuner.table, declaration.kind, participant_count,
                declaration.message_bytes);
  const double frame_bytes =
      static_cast<double>(tuner.payload_mtu_bytes + tuner.data_header_bytes);
  const double frame_ns = frame_bytes / tuner.bw_intra_gbps;
  const double tick_ns = static_cast<double>(tuner.membus_tick_ns);
  if (declaration.realization == REALIZATION_RING) {
    if (!row_ns) {
      declaration.flow_rate_bps = static_cast<int64_t>(
          bus_bandwidth_gbps(tuner, declaration.kind, TUNER_RING,
                             declaration.protocol, participant_count) *
          8e9);
      return;
    }
    const int64_t steps =
        count_ring_chunks(declaration.kind, participant_count);
    int64_t reducing_steps = 0;
    for (int64_t step = 0; step < steps; ++step) {
      if (step_reduces(declaration.kind, step, participant_count)) {
        ++reducing_steps;
      }
    }
    const int protocol = static_cast<int>(declaration.protocol);
    // A step's last packet crosses two hops after the flow's last gap, each
    // charging its frame.
    const double step_ns =
        table_ns(hw_latency_us[hw_nvlink][algo_ring][protocol]) + tick_ns +
        2.0 * frame_ns;
    const double fixed_ns = table_ns(base_latency_us[algo_ring][protocol]) +
                            steps * step_ns + 3.0 * tick_ns * reducing_steps;
    const int64_t channels =
        count_ring_channels(declaration.participants, rank_servers);
    const int64_t flow_bytes =
        declaration.message_bytes / participant_count / channels;
    const int64_t flow_packets =
        (flow_bytes + tuner.payload_mtu_bytes - 1) / tuner.payload_mtu_bytes;
    declaration.flow_rate_bps = paced_rate_bps(
        tuner, (*row_ns - fixed_ns) / steps, flow_packets, channels);
  } else if (declaration.realization == REALIZATION_NVLS) {
    price_nvls(tuner, row_ns, declaration, participant_count);
  } else if (declaration.kind == COLLECTIVE_ALL_TO_ALL && row_ns) {
    const int64_t add_ns = engine_add_ns(
        tuner, largest_outbound_bytes(declaration, participant_count));
    // The row rounded up, so that the call never reads below it.
    declaration.flow_latency_ns =
        std::max<int64_t>(0, static_cast<int64_t>(std::ceil(*row_ns)) - add_ns);
  }
}

}  // namespace

// How many servers the participants sit on; one without a declared placement.
int64_t count_nodes(const std::vector<int64_t>& participants,
                    const std::vector<int64_t>& rank_servers) {
  if (rank_servers.empty()) {
    return 1;
  }
  std::vector<int64_t> servers;
  for (const int64_t rank : participants) {
    servers.push_back(rank_servers[static_cast<size_t>(rank)]);
  }
  std::sort(servers.begin(), servers.end());
  return static_cast<int64_t>(std::unique(servers.begin(), servers.end()) -
                              servers.begin());
}

// NCCL's tuner over one collective, when the config declares it: a ring takes
// the chosen protocol, NVLS takes its own realization, a direct declaration
// keeps SimAI's size rule, and the table prices the call; the choice is
// recorded in `choices`. Returns the refusal, or "".
std::string nccl_tune(const NcclTuner& tuner,
                      const std::vector<int64_t>& rank_servers,
                      CollectiveDeclaration& declaration,
                      std::vector<int64_t>* choices) {
  if (!tuner.declared) {
    return "";
  }
  const std::vector<int64_t>& participants = declaration.participants;
  const int64_t participant_count = static_cast<int64_t>(participants.size());
  const std::string instance = "'" + declaration.name + "'";
  const int64_t node_count = count_nodes(participants, rank_servers);
  // NCCL tunes no all-to-all: across servers one keeps the direct realization
  // and its rows, recorded as such.
  if (node_count > 1 && declaration.kind == COLLECTIVE_ALL_TO_ALL) {
    choices->insert(
        choices->end(),
        {declaration.kind, declaration.message_bytes, participant_count,
         TUNER_DIRECT, declaration.protocol, declaration.realization,
         node_count, -1, CHOSEN_BY_UNTUNED_ALL_TO_ALL});
    return "";
  }
  // A machine that declares none of NCCL's multi-node graphs (neither
  // nccl_net_channels nor nccl_net_graphs) records no graph the library
  // logged on it: a ring-tuned collective across its servers keeps the untuned
  // ring, recorded as that fallback. A machine that declares part of them is
  // refused below.
  const bool declares_no_net_graphs = tuner.net_channels == 0 &&
                                      tuner.ring_graph.pattern == 0 &&
                                      tuner.tree_graph.pattern == 0;
  if (node_count > 1 && nccl_function_index(declaration.kind) >= 0 &&
      declares_no_net_graphs) {
    choices->insert(choices->end(),
                    {declaration.kind, declaration.message_bytes,
                     participant_count, TUNER_RING, -1, declaration.realization,
                     node_count, -1, CHOSEN_BY_UNDECLARED_LIBRARY_RING});
    return "";
  }
  // A ring-tuned communicator across servers that takes part of a server (a
  // dense DP group beside EP) or unequal rank counts of its servers (an engine
  // cut as 8 + 4) is not the one the declared graphs describe: it keeps the
  // untuned ring, recorded as that fallback.
  if (node_count > 1 && nccl_function_index(declaration.kind) >= 0 &&
      !takes_whole_servers(rank_servers, participants)) {
    choices->insert(choices->end(),
                    {declaration.kind, declaration.message_bytes,
                     participant_count, TUNER_RING, -1, declaration.realization,
                     node_count, -1, CHOSEN_BY_PARTIAL_SERVER});
    return "";
  }
  const std::string refused = refuse_multi_node_inputs(
      tuner, rank_servers, declaration.kind, participants, instance);
  if (!refused.empty()) {
    return refused;
  }
  const std::optional<std::pair<int64_t, int64_t>> choice =
      choose_algorithm_protocol(tuner, declaration.kind,
                                declaration.message_bytes, participant_count,
                                node_count, true);
  if (!choice) {
    return "collective " + instance +
           ": nccl_env enables no algorithm and protocol NCCL's tuner can "
           "choose for its kind";
  }
  if (declaration.realization == REALIZATION_RING) {
    if (choice->first == TUNER_NVLS) {
      declaration.realization = REALIZATION_NVLS;
    }
    if (choice->first == TUNER_TREE && node_count == 1) {
      return "collective " + instance + ": NCCL's tuner chose Tree " +
             protocol_name(choice->second) +
             " on one server, and Tree is realized only across servers";
    }
    if (choice->first == TUNER_TREE) {
      declaration.realization = REALIZATION_TREE;
    }
    declaration.protocol = choice->second;
  }
  // One server's tuned ring takes its rate from the collective table's row
  // less NCCL's own ring step and base latency (`price_from_table`); declared
  // ring rows would charge other steps under that rate.
  if (tuner.ring_rows_declared && node_count == 1 &&
      declaration.realization == REALIZATION_RING &&
      lookup_ns(tuner.table, declaration.kind, participant_count,
                declaration.message_bytes)) {
    return "collective " + instance +
           ": declared ring rows (ring_step_*, collective_base_latency_*) "
           "price a tuned ring's steps only across servers; on one server the "
           "collective table's row prices the ring under NCCL's own step "
           "latency";
  }
  price_from_table(tuner, rank_servers, declaration, participant_count,
                   node_count);
  // The channels of the graph the choice runs on: across nodes the declared
  // graph of its algorithm, the per-call spread not ported; on one node the
  // block's channel count.
  const int64_t channels = node_count == 1 ? tuner.channels
                           : choice->first == TUNER_TREE
                               ? tuner.tree_graph.channels
                               : tuner.ring_graph.channels;
  const bool masks_chose =
      choose_algorithm_protocol(tuner, declaration.kind,
                                declaration.message_bytes, participant_count,
                                node_count, false) != choice;
  choices->insert(
      choices->end(),
      {declaration.kind, declaration.message_bytes, participant_count,
       choice->first, choice->second, declaration.realization, node_count,
       channels, masks_chose ? CHOSEN_BY_NCCL_ENV : CHOSEN_BY_TUNER});
  return "";
}
