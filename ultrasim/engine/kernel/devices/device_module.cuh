// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// A device module: one net device's code, composed into the UltraSim kernel by the instance TU
// (`simulation_kernel_impl<Devices...>`). Each hook runs in one interval between the epoch's grid
// barriers, folded over the modules in declared order; a module inherits `NoHooks` and defines
// the hooks it has.
#pragma once

#include <concepts>
#include <cstdint>

namespace mega::phases {
struct Round;
}

namespace mega {

using phases::Round;

template <class D>
concept DeviceModule = requires(Round& round, const Round& fixed, typename D::SharedStorage& shared) {
  typename D::Params;
  typename D::State;
  typename D::SharedStorage;
  { D::begin_epoch() } -> std::same_as<void>;         // block 0, thread 0, at the round's start
  { D::count(round) } -> std::same_as<void>;          // interval 1, after demux count
  { D::before_put(fixed) } -> std::same_as<void>;     // interval 2, ahead of demux put
  { D::after_put(round) } -> std::same_as<void>;      // interval 2, after demux put
  { D::serve(fixed, shared) } -> std::same_as<void>;  // interval 3
};

// A module's class, which its descriptor `<type>.py` declares and its `static constexpr DeviceClass
// device_class` says again; the instance holds the two equal.
enum class DeviceClass { nic, switch_ };

// A module's State, a record an instance, as launch places it: the record's words, which the
// host reads off the symbol's initial value before the sim image build, then the section's first word
// and its instances. A module with a State defines `ultrasim_state_<Name>` of this type.
struct ModuleStateView {
  int64_t words_each;
  int64_t* words;
  int64_t instances;
};

// A custom module's State opens on its own objects, each times the workloads: their count, then
// their ids in id order, which `run_phase` takes as a list of every object; its records follow. A
// switch module's objects are its nodes' first demux runs, a NIC module's its NIC ports.
__device__ __forceinline__ int64_t module_object_count(const ModuleStateView& view) { return view.words[0]; }

__device__ __forceinline__ const int64_t* module_objects(const ModuleStateView& view) { return view.words + 1; }

template <class Record>
__device__ __forceinline__ Record* module_records(const ModuleStateView& view) {
  return reinterpret_cast<Record*>(view.words + 1 + view.words[0]);
}

struct NoHooks {
  struct Params {};
  struct State {};
  struct SharedStorage {};
  static __device__ __forceinline__ void begin_epoch() {}
  static __device__ __forceinline__ void count(Round&) {}
  static __device__ __forceinline__ void before_put(const Round&) {}
  static __device__ __forceinline__ void after_put(Round&) {}
  static __device__ __forceinline__ void serve(const Round&, SharedStorage&) {}
};

}  // namespace mega
