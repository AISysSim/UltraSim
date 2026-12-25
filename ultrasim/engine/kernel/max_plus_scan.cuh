// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The max-plus scan of one wire's jobs across a group of warp lanes.
#pragma once

#include <cstdint>

namespace mega::epoch {

// The start of this lane's job when a group of `width` lanes (`mask`; width a power of two, at most
// 32) puts one job a lane on one wire in lane order, from `carry_ns`, the instant the wire is free:
// start_k = max(start_{k-1} + charge_{k-1}, release_k), with start_{-1} + charge_{-1} = carry_ns.
// The step x -> max(x, release) + charge equals max(x + charge, release + charge), and such steps
// compose, so an inclusive scan of (charge, release + charge) gives every lane's start in
// log2(width) shuffles. Each release is fixed before the scan: a release that depends on an earlier
// lane's start is the caller's to place. A lane with release -never and charge 0 holds no job; it
// passes the carry on. Every lane of `mask` calls it.
__device__ __forceinline__ int64_t max_plus_start(int64_t carry_ns, int64_t release_ns, int64_t charge_ns,
                                                  int width, unsigned mask) {
  const int lane = (threadIdx.x & 31) & (width - 1);
  int64_t sum = charge_ns;
  int64_t top = release_ns + charge_ns;
  for (int distance = 1; distance < width; distance <<= 1) {
    const int64_t sum_below = __shfl_up_sync(mask, static_cast<long long>(sum), distance, width);
    const int64_t top_below = __shfl_up_sync(mask, static_cast<long long>(top), distance, width);
    if (lane >= distance) {
      top = max(top_below + sum, top);
      sum = sum_below + sum;
    }
  }
  return max(carry_ns + sum, top) - charge_ns;
}

}  // namespace mega::epoch
