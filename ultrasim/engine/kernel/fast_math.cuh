// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The kernel's integer-division helpers.
#pragma once

#include <cstdint>

namespace mega::epoch {

// n / d and n % d for 0 <= n < 2^32, 0 < d < 2^32: the inline 32-bit division, never a call to the
// 64-bit subroutine. The sim image keeps every caller's n there: an int32 object position, a ring end
// <= flow_count, a chunk index q >> 8, or an epoch's nanoseconds.
__device__ __forceinline__ int64_t quotient_u32(int64_t n, int64_t d) {
  return static_cast<uint32_t>(n) / static_cast<uint32_t>(d);
}

__device__ __forceinline__ int64_t remainder_u32(int64_t n, int64_t d) {
  return static_cast<uint32_t>(n) % static_cast<uint32_t>(d);
}

// floor(n / d) for 0 <= n < 2^63, by d's magic from the lowering (`Divisor`).
__device__ __forceinline__ int64_t divided(int64_t n, int64_t magic, int64_t shift) {
  return static_cast<int64_t>(__umul64hi(static_cast<uint64_t>(n), static_cast<uint64_t>(magic)) >> shift);
}

}  // namespace mega::epoch
