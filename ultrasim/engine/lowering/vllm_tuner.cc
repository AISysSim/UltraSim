// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// vLLM 0.18.1's all-reduce dispatch on one NVSwitch node, for a collective a
// vLLM serving step marks `vllm`: its custom all-reduce (one-stage or
// two-stage) as direct flows and torch's symmetric-memory all-reduce as NVLS
// flows (multimem through the switch), both priced from a published table
// (AIConfigurator's H100 vLLM 0.19.0 rows, taken through that dispatch with
// symmetric memory on), and what vLLM hands to pynccl through NCCL's tuner.
// Those rows are taken in CUDA graphs on registered buffers; an eager step's
// custom all-reduce first copies its input into its IPC buffer, the copy its
// trace declares (`custom_input_copy_ns`). Source lines:
// cuda_communicator.py:183-230, custom_all_reduce.py:52, 121-135,233-246,
// 267-283, all_reduce_utils.py:34-68, symm_mem.py:116-124,
// custom_all_reduce.cuh:582-601, custom_all_reduce.cu:72-76. The FlashInfer
// path is not carried.

#include <cmath>

#include "engine.h"

namespace {

constexpr int64_t mebibyte = 1 << 20;
constexpr int64_t kibibyte = 1 << 10;

// `CUSTOM_ALL_REDUCE_MAX_SIZES` (all_reduce_utils.py:34-47) by GPU count, taken
// under the 8 MiB default (custom_all_reduce.py:121-135); a compute capability
// without a row keeps the default.
int64_t custom_all_reduce_max_bytes(int64_t compute_capability,
                                    int64_t participant_count) {
  const int64_t default_max_bytes = 8 * mebibyte;
  if (compute_capability != 90) {
    return default_max_bytes;
  }
  const std::map<int64_t, int64_t> sm90_max_bytes = {{2, 64 * mebibyte},
                                                     {4, 32 * mebibyte},
                                                     {6, 512 * kibibyte},
                                                     {8, 256 * kibibyte}};
  return std::min(default_max_bytes, sm90_max_bytes.at(participant_count));
}

// `SYMM_MEM_ALL_REDUCE_MAX_SIZES` (all_reduce_utils.py:49-68) by GPU count,
// sm90 only like the custom cap; 0 where vLLM disables it or the capability is
// not modelled.
int64_t symmetric_memory_max_bytes(int64_t compute_capability,
                                   int64_t participant_count) {
  if (compute_capability != 90) {
    return 0;
  }
  const std::map<int64_t, int64_t> sm90_max_bytes = {{2, 64 * mebibyte},
                                                     {4, 32 * mebibyte},
                                                     {6, 64 * mebibyte},
                                                     {8, 64 * mebibyte}};
  return sm90_max_bytes.at(participant_count);
}

}  // namespace

// Resolves a `vllm` request to DIRECT (custom all-reduce), NVLS (symmetric
// memory) or RING (pynccl through `nccl_tune`), and records the choice in
// `choices`. Returns the refusal, or "".
std::string vllm_tune(const NcclTuner& tuner, const CollectiveTable& vllm_table,
                      const std::vector<int64_t>& rank_servers,
                      CollectiveDeclaration& declaration,
                      std::vector<int64_t>* choices) {
  if (declaration.kind != COLLECTIVE_ALL_REDUCE) {
    return "collective '" + declaration.name +
           "' requests the vllm realization, which vLLM carries for an "
           "all-reduce only";
  }
  const int64_t participant_count =
      static_cast<int64_t>(declaration.participants.size());
  const int64_t bytes = declaration.message_bytes;
  const bool supported_world = participant_count == 2 ||
                               participant_count == 4 ||
                               participant_count == 6 || participant_count == 8;
  const bool custom =
      supported_world && bytes % 16 == 0 &&
      bytes < custom_all_reduce_max_bytes(tuner.min_compute_capability,
                                          participant_count);
  const bool symmetric_memory =
      !custom && supported_world && tuner.declared && bytes % 4 == 0 &&
      bytes < symmetric_memory_max_bytes(tuner.min_compute_capability,
                                         participant_count);
  if (!custom) {
    // Symmetric memory's row holds its own copies in and out of its buffer;
    // pynccl copies nothing.
    declaration.custom_input_copy_ns = 0;
  }
  if (symmetric_memory) {
    declaration.realization = REALIZATION_NVLS;
    price_nvls(
        tuner,
        lookup_ns(vllm_table, COLLECTIVE_ALL_REDUCE, participant_count, bytes),
        declaration, participant_count);
    choices->insert(choices->end(),
                    {declaration.kind, bytes, participant_count,
                     TUNER_VLLM_SYMMETRIC_MEMORY, -1, declaration.realization,
                     count_nodes(declaration.participants, rank_servers), -1,
                     CHOSEN_BY_TUNER});
    return "";
  }
  if (!custom) {
    declaration.realization = REALIZATION_RING;
    return nccl_tune(tuner, rank_servers, declaration, choices);
  }
  const bool one_stage = participant_count == 2 ||
                         (participant_count <= 4 && bytes < 512 * kibibyte) ||
                         bytes < 256 * kibibyte;
  // Two-stage: a reduce-scatter round and an all-gather round, each part bytes
  // / n, as one flow of both a peer.
  const int64_t payload =
      one_stage ? bytes
                : (2 * bytes + participant_count - 1) / participant_count;
  if (!one_stage) {
    declaration.split_bytes.assign(
        static_cast<size_t>(participant_count * participant_count), payload);
    for (int64_t rank = 0; rank < participant_count; ++rank) {
      declaration
          .split_bytes[static_cast<size_t>(rank * participant_count + rank)] =
          0;
    }
  }
  declaration.realization = REALIZATION_DIRECT;
  const std::optional<double> row_ns =
      lookup_ns(vllm_table, COLLECTIVE_ALL_REDUCE, participant_count, bytes);
  if (row_ns && tuner.declared) {
    const int64_t add_ns =
        engine_add_ns(tuner, (participant_count - 1) * payload);
    // The row rounded up, so that the call never reads below it.
    declaration.flow_latency_ns =
        std::max<int64_t>(0, static_cast<int64_t>(std::ceil(*row_ns)) - add_ns);
  }
  choices->insert(choices->end(),
                  {declaration.kind, bytes, participant_count,
                   one_stage ? TUNER_VLLM_ONE_STAGE : TUNER_VLLM_TWO_STAGE, -1,
                   declaration.realization,
                   count_nodes(declaration.participants, rank_servers), -1,
                   CHOSEN_BY_TUNER});
  return "";
}
