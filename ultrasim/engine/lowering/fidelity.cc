// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The two fidelity metrics: RTT and FCT relative error, over the two runs each
// arm answers with.
//
// Both arms fold their own. UltraSim's come off the device, folded by the
// kernel that already held both instants; a reference arm folds them on the way
// past and writes them beside its projection, so this reads two arrays and no
// row. The rows it used to read were too many for the 32-GPU step to hold.
//
// Built out of band by `python -m ultrasim.build` and reached through ctypes.

#include <cmath>
#include <cstdio>

#include "engine.h"

namespace {

constexpr int64_t UNSET = -1;

// What the arm names its folds after its projection (`kFoldsSuffix`,
// `ultrasim_mtp_transport.cc`).
constexpr const char* FOLDS_SUFFIX = ".folds";

bool read_words(std::FILE* handle, int64_t* words, int64_t count) {
  const size_t wanted = static_cast<size_t>(count);
  return std::fread(words, sizeof(int64_t), wanted, handle) == wanted;
}

// The projection around its observables block, which the arm now leaves empty.
bool observables_bounds(const char* path, int64_t* bounds) {
  std::FILE* handle = std::fopen(path, "rb");
  if (handle == nullptr) {
    return false;
  }
  std::string text;
  char block[1 << 16];
  size_t filled = 0;
  while ((filled = std::fread(block, 1, sizeof(block), handle)) != 0) {
    text.append(block, filled);
  }
  std::fclose(handle);
  const size_t begins = text.find("  \"observables\"");
  if (begins == std::string::npos) {
    return false;
  }
  const size_t closes = text.find("\n  ]", begins);
  if (closes == std::string::npos) {
    return false;
  }
  const size_t ends = text.find('\n', closes + 1);
  if (ends == std::string::npos) {
    return false;
  }
  bounds[0] = static_cast<int64_t>(begins);
  bounds[1] = static_cast<int64_t>(ends + 1);
  return true;
}

}  // namespace

// One reference arm's own two runs, read out of the folds it wrote beside its
// projection:
// `<projection>.folds` carries the data-packet count, the flow count and the
// arm's own retirement instant, then one word a data packet and one a flow, -1
// where the arm closed no span. `bounds` takes the byte offsets the
// projection's observables block begins and ends at, so the caller reads the
// document around it, and that retirement instant.
extern "C" int64_t ultrasim_reference_folds(
    const char* path, int64_t flow_count, int64_t packet_count,
    int64_t* packet_rtt_ns, int64_t* flow_fct_ns, int64_t* bounds) {
  const std::string folds_path = std::string(path) + FOLDS_SUFFIX;
  std::FILE* handle = std::fopen(folds_path.c_str(), "rb");
  if (handle == nullptr) {
    return -1;
  }
  int64_t header[3] = {0, 0, 0};
  if (!read_words(handle, header, 3)) {
    std::fclose(handle);
    return -2;
  }
  // The two runs are indexed by the program's own numbering, so an arm that
  // answers a different one is refused rather than compared subject by subject
  // against ours.
  if (header[0] != packet_count || header[1] != flow_count) {
    std::fclose(handle);
    return -3;
  }
  const bool read = read_words(handle, packet_rtt_ns, packet_count) &&
                    read_words(handle, flow_fct_ns, flow_count);
  std::fclose(handle);
  if (!read) {
    return -2;
  }
  if (!observables_bounds(path, bounds)) {
    return -4;
  }
  bounds[2] = header[2];
  return 0;
}

namespace {

// `numpy.percentile`'s default: the sorted population read at a fractional
// index, interpolated between the two values around it.
double percentile(const std::vector<int64_t>& sorted, double quantile) {
  const double place = quantile * static_cast<double>(sorted.size() - 1);
  const double floor_place = std::floor(place);
  const size_t below = static_cast<size_t>(floor_place);
  const double low = static_cast<double>(sorted[below]);
  if (below + 1 == sorted.size()) {
    return low;
  }
  const double high = static_cast<double>(sorted[below + 1]);
  return low + (high - low) * (place - floor_place);
}

double relative_error(double candidate, double reference) {
  if (reference != 0.0) {
    return std::fabs(candidate - reference) / reference;
  }
  return candidate == reference ? 0.0 : INFINITY;
}

void statistics(std::vector<int64_t>& durations, double* out) {
  std::sort(durations.begin(), durations.end());
  // The spans are whole nanoseconds, so the total is exact and only the
  // division rounds.
  long double total = 0;
  for (const int64_t duration : durations) {
    total += static_cast<long double>(duration);
  }
  out[0] =
      static_cast<double>(total / static_cast<long double>(durations.size()));
  out[1] = percentile(durations, 0.5);
  out[2] = percentile(durations, 0.99);
}

}  // namespace

// One metric of two arms' runs, over the subjects both of them closed. `out`
// takes the compared count, each arm's mean, p50 and p99, the three relative
// errors, and how many subjects only one arm holds -- the twelve numbers
// `relative_error` reported when it was a numpy pass.
extern "C" int64_t ultrasim_relative_error(const int64_t* ours,
                                           const int64_t* theirs, int64_t count,
                                           double* out) {
  std::vector<int64_t> candidate;
  std::vector<int64_t> reference;
  int64_t candidate_only = 0;
  int64_t reference_only = 0;
  for (int64_t at = 0; at < count; ++at) {
    const bool held_by_us = ours[at] != UNSET;
    const bool held_by_them = theirs[at] != UNSET;
    if (held_by_us && held_by_them) {
      candidate.push_back(ours[at]);
      reference.push_back(theirs[at]);
    } else if (held_by_us) {
      ++candidate_only;
    } else if (held_by_them) {
      ++reference_only;
    }
  }
  if (candidate.empty()) {
    return -1;
  }
  statistics(candidate, out);
  statistics(reference, out + 3);
  for (int at = 0; at < 3; ++at) {
    out[6 + at] = relative_error(out[at], out[3 + at]);
  }
  out[9] = static_cast<double>(candidate_only);
  out[10] = static_cast<double>(reference_only);
  return static_cast<int64_t>(candidate.size());
}
