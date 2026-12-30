// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The sim image build: each workload's program columns, read off its
// lowering handle, laid out as the one buffer the kernel reads, in the layout
// `layout.h` declares. It is the only build, since every law and loop over
// elements lives in C++: the sim image of the phase engine -- links as delay
// lines, NIC ports, switch nodes and ports, routes, queue and delay-line
// sizing, flows by NIC, operations -- one sim image a workload, interleaved
// into one batch.
//
// Every section is sized and settled first; the words themselves are written
// once, straight into the caller's buffer, by `ultrasim_sim_image_read`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../kernel/layout.h"
#include "engine.h"

namespace {

using namespace mega;
using Column = std::vector<int64_t>;
using Flags = std::vector<uint8_t>;

constexpr int64_t billion = 1'000'000'000;

// A refusal: the exception Python raises (1 ValueError, 2 SimImageError) and
// its text.
struct Refusal {
  int64_t kind;
  std::string text;
};

[[noreturn]] void refuse(const std::string& text, int64_t kind = 2) {
  throw Refusal{kind, text};
}

// The device modules a fabric's node kinds declare, each as the kind it runs
// (the built-in switch module's `fabric_switch_kind`), in the order the kernel
// folds them: the switch modules', then the NIC modules', a class's built-in
// before its custom one (`kernelgen` names the modules).
Column module_kind_column(const int64_t* node_kinds, int64_t nodes) {
  bool declared[5] = {};
  for (int64_t node = 0; node < nodes; ++node) {
    declared[node_kinds[node] == nv_switch_kind ? fabric_switch_kind
                                                : node_kinds[node]] = true;
  }
  Column kinds;
  for (int64_t kind : {fabric_switch_kind, custom_switch_kind, host_nic_kind,
                       custom_nic_kind}) {
    if (declared[kind]) {
      kinds.push_back(kind);
    }
  }
  return kinds;
}

int64_t floordiv(int64_t a, int64_t b) {
  int64_t quotient = a / b;
  if (a % b != 0 && ((a < 0) != (b < 0))) {
    --quotient;
  }
  return quotient;
}

int64_t pymod(int64_t a, int64_t b) {
  int64_t remainder = a % b;
  if (remainder != 0 && ((remainder < 0) != (b < 0))) {
    remainder += b;
  }
  return remainder;
}

// `layout.h`'s `Divisor` for d, tested where it is made against plain division
// at the n where a wrong magic would first show: around every multiple of d
// next to a power of two, and the top.
Divisor make_divisor(int64_t d, const char* what) {
  if (d < 2) {
    refuse(std::string(what) + " divides by " + std::to_string(d) +
           "; its magic needs a divisor of 2 or more");
  }
  const uint64_t divisor = static_cast<uint64_t>(d);
  int64_t ceil_log = 0;
  while ((uint64_t{1} << ceil_log) < divisor) {
    ++ceil_log;
  }
  const unsigned __int128 power = static_cast<unsigned __int128>(1)
                                  << (63 + ceil_log);
  const unsigned __int128 magic = (power + divisor - 1) / divisor;
  if ((magic >> 64) != 0) {
    refuse(std::string(what) + "'s magic for " + std::to_string(d) +
           " does not fit 64 bits");
  }
  const Divisor out{static_cast<int64_t>(static_cast<uint64_t>(magic)),
                    ceil_log - 1};
  const uint64_t most = (uint64_t{1} << 63) - 1;
  Column probes;
  for (int64_t bit = 0; bit < 63; ++bit) {
    const uint64_t at = uint64_t{1} << bit;
    const uint64_t below = at / divisor * divisor;
    for (const uint64_t n : {at - 1, at, below, below - (below > 0),
                             below + divisor - 1, below + divisor}) {
      probes.push_back(static_cast<int64_t>(n & most));
    }
  }
  const uint64_t top = most / divisor * divisor;
  for (const uint64_t n :
       {most, most - 1, top, top - 1, top - divisor, divisor * 3 - 1}) {
    probes.push_back(static_cast<int64_t>(n & most));
  }
  for (const int64_t n : probes) {
    const uint64_t high = static_cast<uint64_t>(
        (static_cast<unsigned __int128>(n) * magic) >> 64);
    if ((high >> out.shift) != static_cast<uint64_t>(n) / divisor) {
      refuse(std::string(what) + "'s magic for " + std::to_string(d) +
             " is wrong at " + std::to_string(n));
    }
  }
  return out;
}

std::string list_text(const Column& values, size_t limit) {
  std::string text = "[";
  for (size_t index = 0; index < values.size() && index < limit; ++index) {
    text += index ? ", " : "";
    text += std::to_string(values[index]);
  }
  return text + "]";
}

Column prefix(const Column& counts) {
  Column offsets(counts.size() + 1, 0);
  for (size_t index = 0; index < counts.size(); ++index) {
    offsets[index + 1] = offsets[index] + counts[index];
  }
  return offsets;
}

Column bincount(const Column& values, int64_t minlength) {
  int64_t length = minlength;
  for (int64_t value : values) {
    length = std::max(length, value + 1);
  }
  Column counts(static_cast<size_t>(length), 0);
  for (int64_t value : values) {
    ++counts[value];
  }
  return counts;
}

// `np.argsort(key, kind="stable")`.
Column stable_argsort(const Column& key) {
  Column order(key.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int64_t a, int64_t b) { return key[a] < key[b]; });
  return order;
}

// ---------------------------------------------------------------------------
// The layout, as `layout.h` describes it.

struct SectionName {
  std::string name;
  int layer;
  const char* element;
};

const std::vector<SectionName>& all_sections() {
  static const std::vector<SectionName> sections = [] {
    std::vector<SectionName> out;
    int layer = 0;
    for (const described::Layer& memory : described::layers) {
      for (size_t index = 0; index < memory.count; ++index) {
        const described::Section& section = memory.sections[index];
        out.push_back({std::string(memory.path) + "." + section.name, layer,
                       section.element});
      }
      ++layer;
    }
    return out;
  }();
  return sections;
}

int64_t section_index(const std::string& name) {
  static const std::unordered_map<std::string, int64_t> index = [] {
    std::unordered_map<std::string, int64_t> out;
    const auto& sections = all_sections();
    for (size_t at = 0; at < sections.size(); ++at) {
      out[sections[at].name] = static_cast<int64_t>(at);
    }
    return out;
  }();
  return index.at(name);
}

const described::Record& described_record(const std::string& name) {
  for (const described::Record& record : described::records) {
    if (name == record.name) {
      return record;
    }
  }
  refuse("no record " + name);
}

// Where a field of a record stands, as its first word and its words; nested by
// a dotted path.
std::pair<int64_t, int64_t> field_place(const std::string& record,
                                        const std::string& path) {
  const size_t dot = path.find('.');
  const std::string head = path.substr(0, dot);
  const described::Record& described = described_record(record);
  for (size_t index = 0; index < described.count; ++index) {
    const described::Field& field = described.fields[index];
    if (head == field.name) {
      if (dot != std::string::npos) {
        const auto inner = field_place(field.record, path.substr(dot + 1));
        return {field.first_word + inner.first, inner.second};
      }
      return {field.first_word, field.words};
    }
  }
  refuse(record + " has no field '" + path + "'");
}

constexpr int64_t header_scalar_count =
    static_cast<int64_t>(std::size(described::header_fields));

int64_t header_words() {
  return header_scalar_count + 2 * static_cast<int64_t>(all_sections().size());
}

#define header_index(member) \
  static_cast<int64_t>(offsetof(SimImageHeader, member) / 8)
#define word_offset(record, member) \
  static_cast<int64_t>(offsetof(record, member) / 8)
#define record_word_count(record) static_cast<int64_t>(sizeof(record) / 8)

// ---------------------------------------------------------------------------
// A section's words: held, or `count` copies of one word that is never
// materialised.

struct Words {
  Column held;
  int64_t count = 0;
  int64_t fill = 0;
  bool uniform = true;

  int64_t at(int64_t index) const { return uniform ? fill : held[index]; }
};

Words filled(int64_t count, int64_t value) {
  Words words;
  words.count = count;
  words.fill = value;
  return words;
}

Words held(Column values) {
  Words words;
  words.count = static_cast<int64_t>(values.size());
  words.held = std::move(values);
  words.uniform = false;
  return words;
}

constexpr uint64_t byte_lanes = 0x0101010101010101ULL;

bool words_equal(const Words& words, int64_t value) {
  if (words.uniform) {
    return words.count == 0 || words.fill == value;
  }
  for (int64_t word : words.held) {
    if (word != value) {
      return false;
    }
  }
  return true;
}

bool words_any(const Words& words) { return !words_equal(words, 0); }

// `work(begin, end)` over [0, count) cut into contiguous ranges, one a thread:
// every range is written by its own thread alone, so what it writes cannot
// depend on the schedule.
int64_t thread_count(int64_t items) {
  const int64_t cores =
      std::max<int64_t>(1, std::thread::hardware_concurrency());
  return std::min<int64_t>(cores, items / 65536 + 1);
}

template <typename Work>
void in_parallel(int64_t count, const Work& work) {
  const int64_t threads = thread_count(count);
  const int64_t per = (count + threads - 1) / std::max<int64_t>(threads, 1);
  std::vector<std::thread> pool;
  for (int64_t begin = per; begin < count; begin += per) {
    pool.emplace_back([&work, begin, per, count] {
      work(begin, std::min(count, begin + per));
    });
  }
  work(0, std::min(count, per));
  for (std::thread& thread : pool) {
    thread.join();
  }
}

// A field of a record array: where it stands in the record and its words.
struct GatheredField {
  int64_t at;
  int64_t width;
  const Words* words;
};

// What a section is written from: its own words, or the fields of its records.
struct Source {
  const Words* words = nullptr;
  int64_t count = 0;
  int64_t records = 0;
  int64_t stride = 0;
  std::vector<GatheredField> fields;

  int64_t first_word() const {
    if (words) {
      return words->at(0);
    }
    for (const GatheredField& field : fields) {
      if (field.at == 0) {
        return field.words->count ? field.words->at(0) : 0;
      }
    }
    return 0;
  }

  bool all_equal(int64_t value) const {
    if (words) {
      return words_equal(*words, value);
    }
    for (const GatheredField& field : fields) {
      if (field.words->count == 0 ? value != 0
                                  : !words_equal(*field.words, value)) {
        return false;
      }
    }
    return true;
  }

  // Into a buffer that starts at zero: a word that stays zero is never touched.
  void write(int64_t* out) const {
    if (words) {
      if (words->uniform) {
        if (words->fill != 0) {
          in_parallel(count, [&](int64_t begin, int64_t end) {
            std::fill(out + begin, out + end, words->fill);
          });
        }
      } else {
        in_parallel(count, [&](int64_t begin, int64_t end) {
          std::copy(words->held.begin() + begin, words->held.begin() + end,
                    out + begin);
        });
      }
      return;
    }
    for (const GatheredField& field : fields) {
      const Words& values = *field.words;
      if (values.count == 0 || (values.uniform && values.fill == 0)) {
        continue;
      }
      in_parallel(records, [&](int64_t begin, int64_t end) {
        for (int64_t record = begin; record < end; ++record) {
          int64_t* at = out + record * stride + field.at;
          for (int64_t word = 0; word < field.width; ++word) {
            at[word] = field.words->at(record * field.width + word);
          }
        }
      });
    }
  }
};

// One write into the buffer: `count` words of one value, or a source.
struct Piece {
  int layer;
  int64_t offset;
  int64_t count;
  int64_t value;
  const Source* source;
};

struct Placed {
  std::string name;
  int64_t offset;
  int64_t count;
};

constexpr int host_layer = 3;

struct HostSimImage {
  // Each module State's head words, its objects' count and ids, beside
  // `module_state`.
  Column module_state_heads;
  std::deque<Words> words;
  std::deque<Source> sources;
  std::vector<Piece> pieces;
  Column header;
  int64_t layer_length[4] = {0, 0, 0, 0};
  int64_t layer_base[4] = {0, 0, 0, 0};
  std::vector<Placed> sections;
  std::vector<Placed> images;
  std::vector<std::pair<std::string, int64_t>> fills;
  int64_t cta_count = 0;
  int64_t pin_bytes = 0;
  int64_t memories_budget_bytes = 0;
  // The control chunks the budget left out of the control pool: 0 where the
  // pool holds every chunk its NICs' slots can hold at once.
  int64_t control_chunks_cut = 0;
  std::string note;
  // Each module State's section in the GlobalState, named by the module's place
  // in fold order.
  std::vector<Placed> module_state;
  std::unordered_map<std::string, const Words*> values;
};

// `_Layout`: sections one after another inside their own memory, each padded to
// sixteen words and closed by its guard; a GlobalState or SimResult section
// that does not start at zero is a fill byte or an image past the three
// memories, which the reset copies from the host.
class Layout {
 public:
  Layout(HostSimImage& sim_image, bool normal)
      : sim_image_(sim_image), normal_(normal) {
    sim_image_.header.assign(static_cast<size_t>(header_words()), 0);
    sim_image_.layer_length[0] = header_words();
  }

  const Words& place(const std::string& name, Words values) {
    const size_t first = name.find('.');
    const size_t second = name.find('.', first + 1);
    const std::string array = name.substr(0, second);
    if (normal_ && is_debug_only(array)) {
      values = filled(0, 0);
    }
    sim_image_.words.push_back(std::move(values));
    const Words& kept = sim_image_.words.back();
    sim_image_.values[name] = &kept;
    if (second == std::string::npos) {
      settle(array, source_view(kept));
      return kept;
    }
    auto found =
        std::find_if(fields_.begin(), fields_.end(),
                     [&](const auto& entry) { return entry.first == array; });
    if (found == fields_.end()) {
      fields_.push_back({array, {}});
      found = fields_.end() - 1;
    }
    found->second.push_back({name.substr(second + 1), &kept});
    return kept;
  }

  // A module's State: a GlobalState section `layout.h` does not name, so the
  // header keeps no word of it and launch places it as the module's own view;
  // its head, then its records zeroed.
  void place_module(const std::string& name, Words head, int64_t records) {
    sim_image_.words.push_back(std::move(head));
    const Words& kept = sim_image_.words.back();
    const int64_t offset = append(1, kept.count, source_view(kept));
    pieces_.push_back({1, sim_image_.layer_length[1], records, 0, nullptr});
    sim_image_.layer_length[1] += records;
    module_sections_.push_back({name, offset, kept.count + records});
    sim_image_.module_state_heads.push_back(kept.count);
  }

  int64_t words() const {
    return sim_image_.layer_length[0] + sim_image_.layer_length[1] +
           sim_image_.layer_length[2];
  }

  void finish() {
    for (const auto& [array, fields] : fields_) {
      gather(array, fields);
    }
    int64_t base = 0;
    for (int layer = 0; layer < host_layer + 1; ++layer) {
      sim_image_.layer_base[layer] = base;
      base += sim_image_.layer_length[layer];
    }
    for (Placed& image : sim_image_.images) {
      image.offset += sim_image_.layer_base[host_layer];
    }
    std::vector<Placed> linear;
    for (int layer = 0; layer < 3; ++layer) {
      for (size_t index = 0; index < settled_.size(); ++index) {
        if (settled_layer_[index] == layer) {
          Placed placed = settled_[index];
          placed.offset += sim_image_.layer_base[layer];
          linear.push_back(placed);
        }
      }
    }
    sim_image_.sections = linear;
    for (Placed placed : module_sections_) {
      placed.offset += sim_image_.layer_base[1];
      sim_image_.module_state.push_back(placed);
    }
    const int64_t scalars = header_scalar_count;
    const int64_t count = static_cast<int64_t>(all_sections().size());
    for (const Placed& placed : sim_image_.sections) {
      const int64_t index = section_index(placed.name);
      sim_image_.header[scalars + index] = placed.offset;
      sim_image_.header[scalars + count + index] = placed.count;
    }
    for (Piece& piece : pieces_) {
      piece.offset += sim_image_.layer_base[piece.layer];
    }
    sim_image_.pieces = std::move(pieces_);
  }

 private:
  static bool is_debug_only(const std::string& array) {
    for (const char* path : described::debug_only_sections) {
      if (array == path) {
        return true;
      }
    }
    return false;
  }

  const Source* source_view(const Words& words) {
    Source source;
    source.words = &words;
    source.count = words.count;
    sim_image_.sources.push_back(std::move(source));
    return &sim_image_.sources.back();
  }

  int64_t append(int layer, int64_t count, const Source* source,
                 int64_t value = 0) {
    const int64_t padding = pymod(-sim_image_.layer_length[layer], 16);
    if (padding) {
      pieces_.push_back(
          {layer, sim_image_.layer_length[layer], padding, 0, nullptr});
      sim_image_.layer_length[layer] += padding;
    }
    const int64_t offset = sim_image_.layer_length[layer];
    pieces_.push_back({layer, offset, count, value, source});
    sim_image_.layer_length[layer] += count;
    return offset;
  }

  void gather(const std::string& array,
              const std::vector<std::pair<std::string, const Words*>>& fields) {
    const int64_t index = section_index(array);
    const std::string element = all_sections()[index].element;
    const described::Record& record = described_record(element);
    const int64_t stride = record.words;
    Source source;
    source.stride = stride;
    int64_t count = 0;
    for (const auto& [path, words] : fields) {
      const auto place = field_place(element, path);
      count = std::max(count, words->count / place.second);
      source.fields.push_back({place.first, place.second, words});
    }
    std::vector<uint8_t> covered(static_cast<size_t>(stride), 0);
    for (size_t at = 0; at < fields.size(); ++at) {
      const GatheredField& field = source.fields[at];
      if (field.words->count != 0 &&
          field.words->count != count * field.width) {
        refuse(array + "." + fields[at].first + " holds " +
               std::to_string(field.words->count) + " words for " +
               std::to_string(count) + " records");
      }
      std::fill(covered.begin() + field.at,
                covered.begin() + field.at + field.width, 1);
    }
    Column unplaced;
    for (int64_t word = 0; word < stride; ++word) {
      if (!covered[word]) {
        unplaced.push_back(word);
      }
    }
    if (!unplaced.empty()) {
      refuse(array + " leaves words " + list_text(unplaced, unplaced.size()) +
             " of its " + element + " unplaced");
    }
    source.records = count;
    source.count = count * stride;
    sim_image_.sources.push_back(std::move(source));
    settle(array, &sim_image_.sources.back());
  }

  void settle(const std::string& name, const Source* source) {
    const int64_t index = section_index(name);
    const int layer = all_sections()[index].layer;
    const int64_t offset = append(layer, source->count, source);
    append_guard(layer, section_guard_base + index);
    settled_.push_back({name, offset, source->count});
    settled_layer_.push_back(layer);
    if (layer == 0 || source->count == 0 || source->all_equal(0)) {
      return;
    }
    const int64_t byte = source->first_word() & 0xFF;
    const int64_t pattern =
        static_cast<int64_t>(static_cast<uint64_t>(byte) * byte_lanes);
    if (source->all_equal(pattern)) {
      sim_image_.fills.push_back({name, byte});
    } else {
      sim_image_.images.push_back(
          {name, append(host_layer, source->count, source), source->count});
    }
  }

  void append_guard(int layer, int64_t value) {
    pieces_.push_back(
        {layer, sim_image_.layer_length[layer], 1, value, nullptr});
    sim_image_.layer_length[layer] += 1;
  }

  HostSimImage& sim_image_;
  bool normal_;
  std::vector<Piece> pieces_;
  std::vector<Placed> settled_;
  std::vector<Placed> module_sections_;
  std::vector<int> settled_layer_;
  std::vector<
      std::pair<std::string, std::vector<std::pair<std::string, const Words*>>>>
      fields_;
};

// ---------------------------------------------------------------------------
// The program, off the lowering handle and the wrapper's options.

constexpr int64_t congestion_names_count = 13;
const char* const congestion_names[congestion_names_count] = {
    "ecn_kmin_bytes",
    "ecn_kmax_bytes",
    "ecn_pmax_ppm",
    "minimum_rate_bps",
    "ewma_gain_bits",
    "rate_ai_bps",
    "rate_hai_bps",
    "rp_timer_ns",
    "rate_decrease_interval_ns",
    "alpha_resume_interval_ns",
    "fast_recovery_times",
    "clamp_target_rate",
    "sender_window"};

// The modules a fabric may declare, and so the State words a workload's options
// carry.
constexpr int64_t modules_most = 4;

struct Options {
  int64_t epoch_limit;
  bool profile, normal;
  // Each declared module's State words an instance, in the order the kernel
  // folds them, as launch read them off the cubin; 0 for a module without one.
  int64_t state_words[modules_most] = {};
  // What a part may take of its gpu: the free bytes the caller names, read with
  // the context and the module already up.
  int64_t budget_bytes = 0;
  int64_t pin_bytes_per_gib = 0;
};

// A `cuMemAlloc` takes its bytes rounded up to this granule.
constexpr int64_t granule_bytes = int64_t{2} << 20;

// The device bytes the pin of `host_bytes` takes, rounded up to the granule;
// the driver takes them at the pin, after the budget is read.
int64_t pin_bytes(int64_t host_bytes, int64_t pin_bytes_per_gib) {
  const int64_t bytes =
      -floordiv(-host_bytes * pin_bytes_per_gib, int64_t{1} << 30);
  return -floordiv(-bytes, granule_bytes) * granule_bytes;
}

// The words one workload's options take: the simulation's three, nine of the
// program's, a (declared, value) pair a congestion word, the config's launch
// latency floor (0: none), whether a flow below the quantum takes the quantum
// as its launch latency, and each module State's words.
constexpr int64_t option_words = 14 + 2 * congestion_names_count + modules_most;

int64_t launch_quantum_ns(const int64_t* link_wire, int64_t links,
                          int64_t launch_floor_ns);

struct Program {
  int64_t operations = 0, flows = 0, links = 0, node_count = 0, world_size = 0;
  Column op_rank, op_duration_ns, op_kind, successor_offsets, successor_indices,
      wait_offsets, predecessors, waiter_offsets, waiter_indices;
  Column flow_source, flow_destination, flow_payload, flow_rate, flow_release,
      flow_completion, flow_successor, flow_output, flow_latency_ns,
      flow_connection, flow_sent, flow_queued_on_connection, flow_fill;
  Column route_offsets, route_links;
  Column link_source, link_destination, link_bandwidth, link_wire, link_gap;
  Column node_kinds, does_node_mark_congestion;
  int64_t mtu = 0, header = 0, ack_wire = 0;
  bool ack_high_priority = true;
  bool has_congestion = false;
  std::unordered_map<std::string, int64_t> congestion;
  bool has_memory = false;
  int64_t reserve_bytes = 0, resume_offset_bytes = 0, pause_wire_bytes = 0;
  int64_t launch_floor_ns = 0;
  Column link_headroom_bytes, link_shift, node_budget_bytes;
  int64_t largest_pair_bdp_bytes = 0;
  Column packet_offsets;
  int64_t data_packets = 0;

  int64_t congestion_or(const char* name, int64_t fallback) const {
    auto found = congestion.find(name);
    return found == congestion.end() ? fallback : found->second;
  }
};

Column lowered_column(int64_t handle, int64_t section) {
  Column values(static_cast<size_t>(ultrasim_lower_size(handle, section)));
  ultrasim_lower_read(handle, section, values.data(),
                      static_cast<int64_t>(values.size()));
  return values;
}

Column slice(const Column& values, int64_t column, int64_t count) {
  return Column(values.begin() + column * count,
                values.begin() + (column + 1) * count);
}

Program read_program(int64_t handle, const int64_t* options) {
  Program p;
  p.op_rank = lowered_column(handle, 0);
  p.op_duration_ns = lowered_column(handle, 2);
  p.op_kind = lowered_column(handle, 3);
  p.successor_offsets = lowered_column(handle, 4);
  p.successor_indices = lowered_column(handle, 5);
  p.wait_offsets = lowered_column(handle, 6);
  p.predecessors = lowered_column(handle, 8);
  p.route_offsets = lowered_column(handle, 10);
  p.route_links = lowered_column(handle, 11);
  p.node_kinds = lowered_column(handle, 16);
  p.does_node_mark_congestion = lowered_column(handle, 24);
  p.waiter_offsets = lowered_column(handle, 20);
  p.waiter_indices = lowered_column(handle, 21);
  const Column scalars = lowered_column(handle, 14);
  p.node_count = scalars[1];
  p.largest_pair_bdp_bytes = scalars[6];
  p.operations = static_cast<int64_t>(p.op_rank.size());

  const Column flows = lowered_column(handle, 9);
  p.flows = static_cast<int64_t>(flows.size()) / 11;
  Column* flow_columns[9] = {
      &p.flow_source,    &p.flow_destination, &p.flow_payload,
      &p.flow_rate,      &p.flow_release,     &p.flow_completion,
      &p.flow_successor, &p.flow_output,      &p.flow_latency_ns};
  for (int64_t column = 0; column < 9; ++column) {
    *flow_columns[column] = slice(flows, column, p.flows);
  }
  p.flow_connection = slice(flows, 9, p.flows);
  p.flow_sent = slice(flows, 10, p.flows);
  p.flow_queued_on_connection = lowered_column(handle, 22);
  p.flow_fill = lowered_column(handle, 23);
  const Column links = lowered_column(handle, 15);
  p.links = static_cast<int64_t>(links.size()) / 6;
  Column* link_columns[5] = {&p.link_source, &p.link_destination,
                             &p.link_bandwidth, &p.link_wire, &p.link_gap};
  for (int64_t column = 0; column < 5; ++column) {
    *link_columns[column] = slice(links, column, p.links);
  }

  p.mtu = options[3];
  p.header = options[4];
  p.ack_wire = options[5];
  p.ack_high_priority = options[6] != 0;
  p.world_size = options[7];
  p.has_congestion = options[8] != 0;
  p.reserve_bytes = options[9];
  p.resume_offset_bytes = options[10];
  p.pause_wire_bytes = options[11];
  for (int64_t index = 0; index < congestion_names_count; ++index) {
    if (options[12 + 2 * index]) {
      p.congestion[congestion_names[index]] = options[13 + 2 * index];
    }
  }
  p.launch_floor_ns = options[12 + 2 * congestion_names_count];
  // `SimConfig.launch_latency_lift_to_quantum`: a flow that launches faster
  // than the quantum launches at the quantum, which stays the topology's.
  if (options[13 + 2 * congestion_names_count] != 0) {
    const int64_t quantum_ns =
        launch_quantum_ns(p.link_wire.data(), p.links, p.launch_floor_ns);
    for (int64_t& latency : p.flow_latency_ns) {
      latency = std::max(latency, quantum_ns);
    }
  }

  const Column books = lowered_column(handle, 17);
  p.has_memory = !books.empty();
  if (p.has_memory) {
    const int64_t count = (static_cast<int64_t>(books.size()) -
                           static_cast<int64_t>(p.node_kinds.size())) /
                          2;
    p.link_headroom_bytes.assign(books.begin(), books.begin() + count);
    p.link_shift.assign(books.begin() + count, books.begin() + 2 * count);
    p.node_budget_bytes.assign(books.begin() + 2 * count, books.end());
  }

  p.packet_offsets.assign(static_cast<size_t>(p.flows + 1), 0);
  for (int64_t flow = 0; flow < p.flows; ++flow) {
    p.packet_offsets[flow + 1] =
        p.packet_offsets[flow] - floordiv(-p.flow_payload[flow], p.mtu);
  }
  p.data_packets = p.packet_offsets[p.flows];
  return p;
}

// ---------------------------------------------------------------------------
// `_graph_execution` and `_refuse_a_graph_no_node_can_execute`.

void refuse_crossing(const std::string& name, const Column& one,
                     const Column& other) {
  Column crossing;
  for (size_t index = 0; index < one.size(); ++index) {
    if (one[index] >= 0 && one[index] != other[index]) {
      crossing.push_back(static_cast<int64_t>(index));
    }
  }
  if (!crossing.empty()) {
    refuse(name + " crosses ranks at " + list_text(crossing, 8) +
           ", which no node's CTA owns");
  }
}

void refuse_graph_no_node_can_execute(const Program& p, const Column& egress) {
  const Column& ranks = p.op_rank;
  auto edges = [&](const Column& offsets, const Column& indices) {
    Column one(indices.size()), other(indices.size());
    for (int64_t op = 0; op < p.operations; ++op) {
      for (int64_t at = offsets[op]; at < offsets[op + 1]; ++at) {
        one[at] = ranks[indices[at]];
        other[at] = ranks[op];
      }
    }
    return std::make_pair(one, other);
  };
  auto operation_ranks = [&](const Column& operations) {
    Column out(operations.size());
    for (size_t at = 0; at < operations.size(); ++at) {
      out[at] = operations[at] >= 0 ? ranks[operations[at]] : -1;
    }
    return out;
  };
  const auto successor = edges(p.successor_offsets, p.successor_indices);
  refuse_crossing("a successor edge", successor.first, successor.second);
  const auto wait = edges(p.waiter_offsets, p.waiter_indices);
  refuse_crossing("a wait join", wait.first, wait.second);
  refuse_crossing("a release", operation_ranks(p.flow_release), p.flow_source);
  refuse_crossing("a completion", operation_ranks(p.flow_completion),
                  p.flow_destination);
  refuse_crossing("an output", operation_ranks(p.flow_output),
                  p.flow_destination);
  refuse_crossing("a send", operation_ranks(p.flow_sent), p.flow_source);
  Column step(p.flows);
  for (int64_t flow = 0; flow < p.flows; ++flow) {
    const int64_t next = p.flow_successor[flow];
    step[flow] = next >= 0 ? p.flow_source[next] : -1;
  }
  refuse_crossing("a step", step, p.flow_destination);
  for (int64_t port : egress) {
    if (port < 0) {
      refuse("a flow the executor releases names no egress port");
    }
  }
}

Column wait_join_counts(const Program& p) {
  Column joins(p.operations, 0);
  for (int64_t op = 0; op < p.operations; ++op) {
    if (p.op_kind[op] == collective_wait_kind) {
      joins[op] = 1 + p.wait_offsets[op + 1] - p.wait_offsets[op];
    }
  }
  return joins;
}

Column output_arrival_counts(const Program& p) {
  Column counts(p.operations, 0);
  for (const Column* column : {&p.flow_output, &p.flow_sent}) {
    for (int64_t output : *column) {
      if (output >= 0) {
        ++counts[output];
      }
    }
  }
  return counts;
}

// ---------------------------------------------------------------------------
// The sim image.

// A record's words, for a section placed whole.
template <typename Record>
Column record_words(const std::vector<Record>& records) {
  Column words(records.size() * sizeof(Record) / 8);
  if (!records.empty()) {
    std::memcpy(words.data(), records.data(), words.size() * 8);
  }
  return words;
}

int64_t link_charge_ns(const Program& p, int64_t link, int64_t wire_bytes) {
  return floordiv(8 * wire_bytes * billion, p.link_bandwidth[link]) +
         p.link_gap[link];
}

// Each flow's key on its NIC's ring, as `ring_place` ordered it before the
// phase engine: the VOQ its first hop opens on the port, by `_slot_voqs`'s key
// (ingress, delay, release, lead, chain), then its place in that VOQ, which is
// flow order. A chain step's VOQ is one place on the ring, which its members
// share (`ring_place` gave them all place 0), keyed by the step's rank too; a
// release VOQ's members are a place each. A flow the lowering queues on its
// peer connection (a broadcast's chunk chains, NVLS's inbound chunks) shares
// that connection's one entry instead, which its pipelined sends need.
std::vector<std::array<int64_t, 6>> ring_keys(const Program& p) {
  const int64_t flows = p.flows;
  auto carries = [&](int64_t flow) {
    return p.packet_offsets[flow + 1] > p.packet_offsets[flow];
  };
  auto data_hops = [&](int64_t flow) {
    return p.route_offsets[2 * flow + 1] - p.route_offsets[2 * flow];
  };
  auto ack_hops = [&](int64_t flow) {
    return p.route_offsets[2 * flow + 2] - p.route_offsets[2 * flow + 1];
  };
  Column predecessor(flows, -1);
  for (int64_t flow = 0; flow < flows; ++flow) {
    if (p.flow_successor[flow] >= 0) {
      predecessor[p.flow_successor[flow]] = flow;
    }
  }
  // A chain's channel: its place, in flow order, among the chains one release
  // opens at one rank.
  Column channel(flows, -1);
  std::map<std::pair<int64_t, int64_t>, int64_t> opened;
  for (int64_t flow = 0; flow < flows; ++flow) {
    if (predecessor[flow] < 0) {
      const int64_t chain =
          opened[{p.flow_release[flow], p.flow_source[flow]}]++;
      for (int64_t at = flow; at >= 0; at = p.flow_successor[at]) {
        channel[at] = chain;
      }
    }
  }
  std::vector<std::array<int64_t, 6>> keys(flows);
  for (int64_t flow = 0; flow < flows; ++flow) {
    if (p.flow_queued_on_connection[flow] != 0 && carries(flow)) {
      keys[flow] = {p.flow_connection[flow], 0, -1, 0, -1, flow};
      continue;
    }
    const int64_t ahead = predecessor[flow];
    const bool step = carries(flow) && ahead >= 0 && carries(ahead) &&
                      data_hops(ahead) > 0 && ack_hops(ahead) > 0;
    if (step) {
      const int64_t final_link =
          p.route_links[p.route_offsets[2 * ahead + 1] - 1];
      // The step's own rank as well: a proxy NIC carries other GPUs' steps
      // that arrive by the same link, each its own queue pair. Without a
      // proxy every step there is the NIC's own GPU's, so the key orders as
      // before.
      keys[flow] = {final_link,
                    p.link_wire[final_link] + p.flow_latency_ns[flow],
                    -1,
                    p.flow_source[flow],
                    channel[flow],
                    flow};
    } else {
      keys[flow] = {-1, 0,   p.flow_release[flow], p.flow_latency_ns[flow],
                    -1, flow};
    }
  }
  return keys;
}

// One workload's sim image in its own ids, before the batch interleaves its
// workloads.
struct Built {
  // Each device module's kind in fold order, and a custom module's objects in
  // this workload's ids: its nodes' first demux runs, which its switch steps,
  // or its NIC ports.
  Column module_kinds;
  std::vector<Column> module_objects;
  int64_t quantum_ns = 0;
  int64_t epoch_quanta = 1;
  int64_t launch_least_ns = never;
  int64_t hold_capacity = 1;
  int64_t data_packets = 0;
  int64_t mtu = 0, header = 0, ack_wire = 0, reserve = 0, resume_offset = 0;
  epoch::Workload scalars{};
  std::vector<epoch::Link> links;
  std::vector<epoch::Nic> nics;
  Column nic_flows, nic_entry_ends;
  int64_t ring_words = 0;
  int64_t live_words = 0;
  std::vector<Range> demux_runs;
  Column node_ingress, port_links, metered_links;
  std::vector<FlowLine> flows;
  Column flow_sent;
  std::vector<Divisor> flow_rate_divisors;
  // Each flow's source fill rate (`tf_fill`), empty where no flow has one.
  Column flow_fill;
  Column routes;
  std::vector<Operation> operations;
  Column successors, released, waiters, roots;
  std::vector<epoch::FlowState> flow_states;
  Column predecessors, wait_joins, outputs;
};

// The closed quantum, from the topology and the config alone: T is at most the
// least link latency, so nothing a port sends -- a frame, a pause or a resume
// -- reaches another port inside the quantum it leaves in; at most what a
// packet's 16-bit arrival offset holds; and at most the config's launch latency
// floor where it names one. No flow lowers it: a flow that launches faster is
// refused.
int64_t launch_quantum_ns(const int64_t* link_wire, int64_t links,
                          int64_t launch_floor_ns) {
  if (links == 0) {
    refuse("a program with no links has no ports to serve");
  }
  int64_t quantum_ns = std::numeric_limits<int16_t>::max();
  for (int64_t link = 0; link < links; ++link) {
    quantum_ns = std::min(quantum_ns, link_wire[link]);
  }
  if (quantum_ns < 1) {
    refuse("a link of latency " + std::to_string(quantum_ns) +
           " ns leaves the quantum no width");
  }
  if (launch_floor_ns > 0) {
    quantum_ns = std::min(quantum_ns, launch_floor_ns);
  }
  return quantum_ns;
}

// An epoch is at most `epoch_quanta` quanta, its arrival offsets within a
// packet's 16 bits.
int64_t epoch_quanta_count(int64_t quantum_ns) {
  return std::min(epoch_quanta_most,
                  std::numeric_limits<int16_t>::max() / quantum_ns);
}

Built build_workload(const Program& p) {
  Built built;
  const int64_t links = p.links;
  const int64_t flows = p.flows;
  const int64_t operations = p.operations;
  const int64_t nodes = static_cast<int64_t>(p.node_kinds.size());
  built.module_kinds = module_kind_column(p.node_kinds.data(), nodes);
  built.module_objects.resize(built.module_kinds.size());
  auto object_column = [&](int64_t kind) -> Column* {
    const auto found =
        std::find(built.module_kinds.begin(), built.module_kinds.end(), kind);
    return found == built.module_kinds.end()
               ? nullptr
               : &built.module_objects[found - built.module_kinds.begin()];
  };
  Column* custom_nics = object_column(custom_nic_kind);
  Column* custom_switches = object_column(custom_switch_kind);
  // No release reaches a flow inside the quantum it leaves in.
  const int64_t quantum_ns =
      launch_quantum_ns(p.link_wire.data(), links, p.launch_floor_ns);
  for (int64_t flow = 0; flow < flows; ++flow) {
    if (p.flow_latency_ns[flow] < quantum_ns) {
      refuse("flow " + std::to_string(flow) + "'s launch latency " +
             std::to_string(p.flow_latency_ns[flow]) +
             " ns is below the quantum's " + std::to_string(quantum_ns) +
             " ns; set SimConfig.launch_latency_floor_ns to at most " +
             std::to_string(p.flow_latency_ns[flow]) + " to run it");
    }
    built.launch_least_ns =
        std::min(built.launch_least_ns, p.flow_latency_ns[flow]);
  }
  auto serves_as_switch = [&](int64_t node) {
    return p.node_kinds[node] == fabric_switch_kind ||
           p.node_kinds[node] == nv_switch_kind ||
           p.node_kinds[node] == custom_switch_kind;
  };
  // The lowering writes physical row r as directed links 2r and 2r + 1, so a
  // link's reverse is `link ^ 1`; a custom switch's egress and PFC's pause wire
  // both rest on it.
  for (int64_t link = 0; link < links; ++link) {
    const int64_t reverse = link ^ 1;
    if (reverse >= links ||
        p.link_source[reverse] != p.link_destination[link] ||
        p.link_destination[reverse] != p.link_source[link]) {
      refuse("link " + std::to_string(link) +
             " is not paired with its reverse link " + std::to_string(reverse));
    }
  }
  Column ingress_count(nodes, 0);
  for (int64_t link = 0; link < links; ++link) {
    ++ingress_count[p.link_destination[link]];
  }

  // NIC ports and switch nodes, each a phase's item.
  std::vector<epoch::Link>& link_rows = built.links;
  link_rows.assign(links, epoch::Link{});
  Column into_node_first(nodes + 1, 0);
  Column into_node;
  {
    into_node_first = prefix(ingress_count);
    into_node.assign(links, 0);
    Column fill(into_node_first.begin(), into_node_first.end() - 1);
    for (int64_t link = 0; link < links; ++link) {
      into_node[fill[p.link_destination[link]]++] = link;
    }
  }
  // A host's egress links are NIC ports, each with its own ring over the flows
  // that leave by it and the link back from the same peer as its ingress: a
  // pair's data and ACKs ride one tier both ways, so a frame arrives on the
  // port whose wire answers it.
  Column flow_egress(flows, -1);
  for (int64_t flow = 0; flow < flows; ++flow) {
    const int64_t data = 2 * flow;
    if (p.route_offsets[data + 1] > p.route_offsets[data]) {
      flow_egress[flow] = p.route_links[p.route_offsets[data]];
    }
  }
  refuse_graph_no_node_can_execute(p, flow_egress);
  Column nic_of_egress(links, -1), nic_of_ingress(links, -1);
  Column& nic_flows = built.nic_flows;
  Column& nic_entry_ends = built.nic_entry_ends;
  Column ring_entry(flows, -1);
  Column ring_member(flows, -1);
  Column paired_ingress(links, -1);
  Column paired_egress(links, -1);
  {
    Column nic_ports;
    for (int64_t link = 0; link < links; ++link) {
      if (is_nic_kind(p.node_kinds[p.link_source[link]])) {
        nic_ports.push_back(link);
      }
    }
    std::stable_sort(nic_ports.begin(), nic_ports.end(),
                     [&](int64_t a, int64_t b) {
                       return p.link_source[a] < p.link_source[b];
                     });
    for (int64_t egress : nic_ports) {
      const int64_t node = p.link_source[egress];
      for (int64_t at = into_node_first[node]; at < into_node_first[node + 1];
           ++at) {
        const int64_t ingress = into_node[at];
        if (p.link_source[ingress] != p.link_destination[egress]) {
          continue;
        }
        if (paired_ingress[egress] >= 0) {
          refuse("NIC " + std::to_string(node) +
                 " has two links in from node " +
                 std::to_string(p.link_source[ingress]));
        }
        paired_ingress[egress] = ingress;
      }
    }
    for (int64_t egress : nic_ports) {
      const int64_t ingress = paired_ingress[egress];
      if (ingress < 0) {
        continue;
      }
      if (paired_egress[ingress] >= 0) {
        refuse("link " + std::to_string(ingress) + " into NIC " +
               std::to_string(p.link_destination[ingress]) +
               " pairs with egress links " +
               std::to_string(paired_egress[ingress]) + " and " +
               std::to_string(egress));
      }
      paired_egress[ingress] = egress;
    }
    for (int64_t link = 0; link < links; ++link) {
      if (is_nic_kind(p.node_kinds[p.link_destination[link]]) &&
          paired_egress[link] < 0) {
        refuse("link " + std::to_string(link) + " into NIC " +
               std::to_string(p.link_destination[link]) +
               " pairs with no egress port to the node it comes from");
      }
    }
    std::map<int64_t, Column> link_to_flows;
    for (int64_t flow = 0; flow < flows; ++flow) {
      link_to_flows[flow_egress[flow]].push_back(flow);
    }
    const auto keys = ring_keys(p);
    for (auto& [link, own] : link_to_flows) {
      std::sort(own.begin(), own.end(),
                [&](int64_t a, int64_t b) { return keys[a] < keys[b]; });
    }
    for (int64_t egress : nic_ports) {
      epoch::Nic nic{};
      nic.egress = egress;
      nic.ingress = paired_ingress[egress];
      nic.flow_first = static_cast<int64_t>(nic_flows.size());
      const Column& own = link_to_flows[egress];
      nic.flow_count = static_cast<int64_t>(own.size());
      nic.word_first = built.ring_words;
      built.ring_words += (nic.flow_count + 31) / 32;
      nic.live_first = built.live_words;
      built.live_words += ((nic.flow_count + 31) / 32 + 63) / 64;
      // Each member's ring entry end, from the port's first flow: a step VOQ's
      // or a queued peer connection's members share one, every other flow is an
      // entry alone.
      for (size_t begin = 0; begin < own.size();) {
        const auto& key = keys[own[begin]];
        size_t end = begin + 1;
        while (key[0] >= 0 && end < own.size() &&
               std::equal(key.begin(), key.end() - 1, keys[own[end]].begin())) {
          ++end;
        }
        nic_entry_ends.insert(nic_entry_ends.end(), end - begin,
                              static_cast<int64_t>(end));
        for (size_t member = begin; member < end; ++member) {
          ring_entry[own[member]] = static_cast<int64_t>(begin);
          ring_member[own[member]] = static_cast<int64_t>(member);
        }
        begin = end;
      }
      nic_flows.insert(nic_flows.end(), own.begin(), own.end());
      const int64_t index = static_cast<int64_t>(built.nics.size());
      nic_of_egress[egress] = index;
      if (p.node_kinds[p.link_source[egress]] == custom_nic_kind) {
        custom_nics->push_back(index);
      }
      if (nic.ingress >= 0) {
        nic_of_ingress[nic.ingress] = index;
      }
      built.nics.push_back(nic);
    }
  }
  // A switch node demuxes its ingress in runs of at most `demux_run_links`;
  // each of its egress links is a port, with a demux word a run.
  Column demux_run(links, -1), node_runs(nodes, 0);
  for (int64_t node = 0; node < nodes; ++node) {
    if (!serves_as_switch(node)) {
      continue;
    }
    const int64_t first = static_cast<int64_t>(built.node_ingress.size());
    built.node_ingress.insert(built.node_ingress.end(),
                              into_node.begin() + into_node_first[node],
                              into_node.begin() + into_node_first[node + 1]);
    const int64_t end = static_cast<int64_t>(built.node_ingress.size());
    if (p.node_kinds[node] == custom_switch_kind && end > first) {
      custom_switches->push_back(static_cast<int64_t>(built.demux_runs.size()));
    }
    for (int64_t at = first; at < end; at += demux_run_links) {
      built.demux_runs.push_back({at, std::min(end, at + demux_run_links)});
    }
    for (int64_t at = first; at < end; ++at) {
      demux_run[built.node_ingress[at]] = (at - first) / demux_run_links;
    }
    node_runs[node] = (end - first + demux_run_links - 1) / demux_run_links;
  }
  // The ports PfcEcnSwitch lists and serves; a custom switch serves its own
  // nodes' ports.
  for (int64_t link = 0; link < links; ++link) {
    if (serves_as_switch(p.link_source[link]) &&
        p.node_kinds[p.link_source[link]] != custom_switch_kind) {
      built.port_links.push_back(link);
    }
  }

  // Links: delay lines and queues. A slot holds every record that can arrive on
  // a link in one quantum, and the ring is long enough that the latest arrival
  // a quantum's departures can reach never meets the slot being read.
  const int64_t wire_full = p.mtu + p.header;
  // The shortest data frame any flow sends, and on each link the flows whose
  // last frame charges 0 ns there: only a last frame is shorter than a full
  // one, so such a frame crosses a link at most once a flow.
  int64_t least_data_wire = wire_full;
  Column zero_last(links, 0);
  for (int64_t flow = 0; flow < flows; ++flow) {
    const int64_t packets = p.packet_offsets[flow + 1] - p.packet_offsets[flow];
    if (packets == 0) {
      continue;
    }
    const int64_t last_wire =
        p.flow_payload[flow] - (packets - 1) * p.mtu + p.header;
    least_data_wire = std::min(least_data_wire, last_wire);
    for (int64_t at = p.route_offsets[2 * flow];
         at < p.route_offsets[2 * flow + 1]; ++at) {
      const int64_t link = p.route_links[at];
      if (link_charge_ns(p, link, last_wire) < least_charge_ns) {
        ++zero_last[link];
      }
    }
  }
  // The frames a link's upstream port can emit in a quantum: data that charges
  // time by its least charge, every 0 ns last frame, and control frames that
  // charge 0 ns by the data that answers them -- a NIC's ACKs by the data
  // arriving on its ingress, a switch's by the ACKs its NIC-fed ingress
  // carries.
  Column least_data(links), ack_charge(links), most_charge(links);
  for (int64_t link = 0; link < links; ++link) {
    least_data[link] =
        std::max(least_charge_ns, link_charge_ns(p, link, least_data_wire));
    ack_charge[link] = link_charge_ns(p, link, p.ack_wire);
    most_charge[link] =
        std::max(link_charge_ns(p, link, wire_full), ack_charge[link]);
  }
  // The (ingress, egress) pairs the routes take through a node.
  std::set<std::pair<int64_t, int64_t>> routed;
  for (int64_t route = 0; route < 2 * flows; ++route) {
    for (int64_t at = p.route_offsets[route];
         at + 1 < p.route_offsets[route + 1]; ++at) {
      routed.insert({p.route_links[at], p.route_links[at + 1]});
    }
  }
  auto link_frames_per_quantum = [&](int64_t quantum_ns) {
    auto data_bound = [&](int64_t link, int64_t window_ns) {
      return window_ns / least_data[link] + 2 + zero_last[link];
    };
    // A NIC's 0 ns ACKs wait behind the frame on its wire and leave as it
    // finishes, so those leaving in a window answer the data that arrived over
    // the window and that frame.
    auto nic_frames = [&](int64_t link, int64_t window_ns) {
      const int64_t ingress = paired_ingress[link];
      if (ingress < 0) {
        return data_bound(link, window_ns);
      }
      const int64_t answered =
          (window_ns + most_charge[link]) / least_data[ingress] + 2 +
          zero_last[ingress];
      return data_bound(link, window_ns) + answered;
    };
    // A link whose ACKs charge time emits its frames by the least charge.
    auto timed_frames = [&](int64_t link, int64_t window_ns) {
      return window_ns / std::min(ack_charge[link], least_data[link]) + 2 +
             zero_last[link];
    };
    // The links whose frames are being bounded, to find a ring of switch links
    // that all charge their ACKs 0 ns.
    std::set<int64_t> bounding;
    // A switch link's bound in a window, kept: a fabric of 0 ns switch links
    // asks for one from each link it feeds.
    std::map<std::pair<int64_t, int64_t>, int64_t> switch_frames;
    std::function<int64_t(int64_t, int64_t)> frames_in_window =
        [&](int64_t link, int64_t window_ns) -> int64_t {
      const int64_t source = p.link_source[link];
      if (ack_charge[link] >= least_charge_ns) {
        return timed_frames(link, window_ns);
      }
      if (is_nic_kind(p.node_kinds[source])) {
        return nic_frames(link, window_ns);
      }
      // A switch's 0 ns ACKs: those a NIC answers its data with, and every
      // frame a link from another switch arrives. Where that link charges its
      // ACKs 0 ns too, its frames are those the routes bring from it to this
      // link, over the window and the frame they wait behind on this wire.
      const auto kept = switch_frames.find({link, window_ns});
      if (kept != switch_frames.end()) {
        return kept->second;
      }
      int64_t frames = data_bound(link, window_ns);
      for (int64_t at = into_node_first[source];
           at < into_node_first[source + 1]; ++at) {
        const int64_t ingress = into_node[at];
        if (is_nic_kind(p.node_kinds[p.link_source[ingress]])) {
          frames +=
              nic_frames(ingress, window_ns) - data_bound(ingress, window_ns);
        } else if (ack_charge[ingress] >= least_charge_ns) {
          frames += timed_frames(ingress, window_ns);
        } else if (routed.count({ingress, link}) != 0) {
          if (!bounding.insert(link).second) {
            refuse("switch " + std::to_string(source) +
                   " forwards 0 ns ACKs round a ring of switch links that all "
                   "charge them 0 ns (link " +
                   std::to_string(ingress) +
                   " among them), which does not bound them per quantum");
          }
          frames += frames_in_window(ingress, window_ns + most_charge[link]);
          bounding.erase(link);
        }
      }
      switch_frames[{link, window_ns}] = frames;
      return frames;
    };
    Column link_frames(links);
    for (int64_t link = 0; link < links; ++link) {
      link_frames[link] = frames_in_window(link, quantum_ns);
    }
    return link_frames;
  };
  // A link into a switch whose books `SwitchMmu` resolved is metered at that
  // ingress: its reverse link, the other direction of its physical row (the
  // lowering pairs them 2p, 2p + 1), or -1.
  auto metered_reverse = [&](int64_t link) -> int64_t {
    if (!p.has_memory ||
        p.node_kinds[p.link_destination[link]] != fabric_switch_kind ||
        p.link_shift[link] < 0) {
      return -1;
    }
    return link ^ 1;
  };
  // The pause and resume frames a metered ingress sends its upstream port in a
  // window, when that port starts `frames` frames in it. They alternate; only
  // an arrival raises a pause, and from a resume to the next pause the arrivals
  // raise the ingress by min(t0, resume offset) at least
  // (`pfc_book`, `pfc_took`). A frame's charge is at least 8w/bw - 1 ns, so the
  // window's frames bring at most (window + frames) * bw / 8 bytes and one
  // frame more.
  auto pauses_per_window = [&](int64_t window_ns, const Column& frames) {
    Column pauses(links, 0);
    for (int64_t link = 0; link < links; ++link) {
      if (metered_reverse(link) < 0) {
        continue;
      }
      pauses[link] = 2 * frames[link] + 2;
      const int64_t rise = std::min(
          p.node_budget_bytes[p.link_destination[link]] >> p.link_shift[link],
          p.resume_offset_bytes);
      if (rise > 0) {
        const int64_t bytes = (window_ns + frames[link]) *
                                  p.link_bandwidth[link] / (8 * billion) +
                              std::max(wire_full, p.ack_wire);
        pauses[link] = std::min(pauses[link], 2 * (bytes / rise) + 3);
      }
    }
    return pauses;
  };
  // A node's ports together take at most the records arriving on its routed
  // ingresses, each record one port's, and the pause frames its metered links
  // bring to the ports they hold.
  auto node_arrivals_per_epoch = [&](const Column& link_frames,
                                     const Column& link_pauses) {
    Column node_arrivals(nodes, 0);
    std::set<int64_t> counted;
    for (const auto& [ingress, egress] : routed) {
      if (counted.insert(ingress).second) {
        node_arrivals[p.link_destination[ingress]] += link_frames[ingress];
      }
    }
    for (int64_t link = 0; link < links; ++link) {
      if (metered_reverse(link) >= 0 && serves_as_switch(p.link_source[link])) {
        node_arrivals[p.link_source[link]] += link_pauses[link];
      }
    }
    return node_arrivals;
  };
  // A node's inbox pool holds every record that can arrive on it in an epoch.
  const int64_t epoch_quanta = epoch_quanta_count(quantum_ns);
  built.epoch_quanta = epoch_quanta;
  const Column link_frames = link_frames_per_quantum(quantum_ns);
  // A slot holds its link's frames and, on the reverse wire of a metered link,
  // that link's pause and resume frames.
  Column slot_capacity = link_frames;
  const Column quantum_pauses = pauses_per_window(quantum_ns, link_frames);
  for (int64_t link = 0; link < links; ++link) {
    const int64_t reverse = metered_reverse(link);
    if (reverse >= 0) {
      slot_capacity[reverse] += quantum_pauses[link];
    }
  }
  // A pause holds a NIC's 0 ns ACKs for as long as it lasts, which no quantum
  // bounds; such a NIC's wire, which has no spill pool, keeps the kernel
  // image's largest slot.
  const int64_t largest_slot =
      *std::max_element(slot_capacity.begin(), slot_capacity.end());
  for (int64_t link = 0; link < links; ++link) {
    if (is_nic_kind(p.node_kinds[p.link_source[link]]) &&
        ack_charge[link] < least_charge_ns && metered_reverse(link) >= 0) {
      slot_capacity[link] = largest_slot;
    }
  }
  // A slot's tag counts its records in 31 bits beside the bit that marks a
  // pause.
  if (largest_slot >= (int64_t{1} << 31)) {
    refuse("a delay-line slot holds up to " + std::to_string(largest_slot) +
           " records, past the 2,147,483,647 its tag counts");
  }
  const Column epoch_frames =
      link_frames_per_quantum(epoch_quanta * quantum_ns);
  Column node_epoch_frames(nodes, 0);
  for (int64_t link = 0; link < links; ++link) {
    node_epoch_frames[p.link_source[link]] += epoch_frames[link];
  }
  const Column epoch_pauses =
      pauses_per_window(epoch_quanta * quantum_ns, epoch_frames);
  for (int64_t link = 0; link < links; ++link) {
    built.hold_capacity = std::max(built.hold_capacity, epoch_pauses[link]);
  }
  const Column node_arrivals =
      node_arrivals_per_epoch(epoch_frames, epoch_pauses);
  Column onward(links, never);
  for (const auto& [ingress, egress] : routed) {
    onward[ingress] = std::min(onward[ingress], p.link_wire[egress]);
  }
  for (int64_t link = 0; link < links; ++link) {
    // A last data frame's arrival at a NIC releases flows at their launch
    // latency.
    if (paired_egress[link] >= 0) {
      onward[link] = std::min({onward[link], p.link_wire[paired_egress[link]],
                               built.launch_least_ns});
    }
    const int64_t reverse = metered_reverse(link);
    if (reverse >= 0) {
      onward[link] = std::min(onward[link], p.link_wire[reverse]);
      onward[reverse] = std::min(onward[reverse], p.link_wire[link]);
    }
  }
  // A switch's queues together hold at most its buffer -- `SwitchMmu`'s budget
  // and every ingress's headroom and reserve, the same on every switch -- a row
  // its least frame; its ports take that pool in chunks, 64 a bitmap word. Past
  // it is `queue_full`, never a drop.
  int64_t buffer_bytes = 0;
  for (int64_t node = 0; node < nodes && p.has_memory && buffer_bytes == 0;
       ++node) {
    if (p.node_kinds[node] != fabric_switch_kind) {
      continue;
    }
    buffer_bytes = p.node_budget_bytes[node];
    for (int64_t at = into_node_first[node]; at < into_node_first[node + 1];
         ++at) {
      buffer_bytes += p.link_headroom_bytes[into_node[at]] + p.reserve_bytes;
    }
  }
  if (!built.port_links.empty() && buffer_bytes <= 0) {
    refuse(
        "a switch port's queue is its share of the switch buffer, and no "
        "fabric switch "
        "declares one");
  }
  const int64_t least_frame = std::min(p.ack_wire, least_data_wire);
  const int64_t pool_chunks =
      -floordiv(-buffer_bytes, least_frame * queue_chunk_rows);
  const int64_t pool_words = -floordiv(-pool_chunks, 64);
  // A queue row keeps the port's bytes through it modulo 2^32: a depth is exact
  // only while no port can hold that many.
  if (pool_words * 64 * queue_chunk_rows * std::max(wire_full, p.ack_wire) >=
      (int64_t{1} << 32)) {
    refuse("a switch port's queue can hold " +
           std::to_string(pool_words * 64 * queue_chunk_rows) +
           " rows, 2^32 bytes or more, past what a queue row's 32-bit byte "
           "count tells apart");
  }
  for (int64_t link = 0; link < links; ++link) {
    epoch::Link& row = link_rows[link];
    row.source_node = p.link_source[link];
    row.destination_node = p.link_destination[link];
    row.latency_ns = p.link_wire[link];
    row.bandwidth_bps = p.link_bandwidth[link];
    row.gap_ns = p.link_gap[link];
    row.charge_full_ns = link_charge_ns(p, link, wire_full);
    row.charge_ack_ns = ack_charge[link];
    row.charge_least_ns =
        std::max(least_charge_ns, std::min(ack_charge[link], least_data[link]));
    row.slot_count = -floordiv(-(epoch_quanta * quantum_ns + most_charge[link] +
                                 row.latency_ns),
                               quantum_ns) +
                     1;
    const Divisor slot =
        make_divisor(row.slot_count, "a delay line's slot count");
    row.slot_magic = slot.magic;
    row.slot_shift = slot.shift;
    row.slot_capacity = slot_capacity[link];
    const bool switch_port = serves_as_switch(row.source_node);
    row.pool_words = switch_port ? pool_words : 0;
    // A fabric switch marks ECN unless its node type declares that it marks
    // no congestion (a PCIe switch).
    row.marks_ecn = p.node_kinds[row.source_node] == fabric_switch_kind &&
                            p.does_node_mark_congestion[row.source_node] != 0 &&
                            p.congestion.count("ecn_kmin_bytes")
                        ? 1
                        : 0;
    row.reverse_link = -1;
    // A custom switch port's ingress names its egress, the other direction of
    // its physical row.
    if (p.node_kinds[row.destination_node] == custom_switch_kind) {
      row.reverse_link = link ^ 1;
    }
    row.event_first = 0;
    row.demux_run = demux_run[link];
    row.nic = nic_of_egress[link];
    row.reader_nic = nic_of_ingress[link];
    row.onward_ns = onward[link];
    row.count_runs = switch_port ? node_runs[row.source_node] : 0;
  }
  // PFC: a link into a switch whose books `SwitchMmu` resolved is metered at
  // that ingress; its pause frames ride the reverse wire, which charges each as
  // it charges any frame, and each lands that charge and a wire after it is
  // raised. A pause frame no longer than the wire's longest frame lands inside
  // the slots its delay line keeps (`slot_count`), which cover that frame's
  // charge. Its byte events in an epoch are at most every frame arriving on it
  // plus the frames it releases, and a node's ingress links together release at
  // most every frame its egress ports start: each link holds its arrivals'
  // count, and what passes that comes from its node's pool, in chunks, one
  // chunk a link more for the last it leaves part-filled.
  for (int64_t link = 0; link < links; ++link) {
    epoch::Link& row = link_rows[link];
    const int64_t reverse = metered_reverse(link);
    if (reverse < 0) {
      continue;
    }
    const int64_t longest_frame = std::max(wire_full, p.ack_wire);
    if (p.pause_wire_bytes > longest_frame) {
      refuse("a " + std::to_string(p.pause_wire_bytes) +
             "-byte pause frame is longer than the " +
             std::to_string(longest_frame) +
             "-byte longest frame, whose charge bounds the slots a pause "
             "lands in");
    }
    row.pfc_metered = 1;
    row.t0_bytes =
        p.node_budget_bytes[row.destination_node] >> p.link_shift[link];
    row.headroom_bytes = p.link_headroom_bytes[link];
    row.reverse_link = reverse;
    row.pause_charge_ns = link_charge_ns(p, reverse, p.pause_wire_bytes);
    row.event_capacity = epoch_frames[link];
    built.metered_links.push_back(link);
  }
  Column node_metered(nodes, 0);
  for (int64_t link : built.metered_links) {
    node_metered[link_rows[link].destination_node] += 1;
  }
  for (int64_t link : built.metered_links) {
    const int64_t node = link_rows[link].destination_node;
    link_rows[link].event_pool_chunks =
        -floordiv(-node_epoch_frames[node], pfc_chunk_events) +
        node_metered[node];
  }
  for (int64_t link = 0; link < links; ++link) {
    if (serves_as_switch(p.link_source[link])) {
      link_rows[link].inbox_capacity = node_arrivals[p.link_source[link]];
    }
  }

  // Flows: routes and frames.
  std::vector<FlowLine>& flow_lines = built.flows;
  flow_lines.assign(flows, FlowLine{});
  built.flow_sent = p.flow_sent;
  built.flow_fill = p.flow_fill;
  built.flow_rate_divisors.assign(flows, Divisor{});
  std::map<int64_t, Divisor> rate_divisors;
  for (int64_t flow = 0; flow < flows; ++flow) {
    FlowLine& line = flow_lines[flow];
    line.egress_link = flow_egress[flow];
    line.data_route = p.route_offsets[2 * flow];
    line.data_hops = p.route_offsets[2 * flow + 1] - line.data_route;
    line.ack_route = p.route_offsets[2 * flow + 1];
    line.ack_hops = p.route_offsets[2 * flow + 2] - line.ack_route;
    line.packets = p.packet_offsets[flow + 1] - p.packet_offsets[flow];
    line.payload_bytes = p.flow_payload[flow];
    line.first_packet = p.packet_offsets[flow];
    line.rate_bps = p.flow_rate[flow];
    line.gap_ns = line.egress_link >= 0 ? p.link_gap[line.egress_link] : 0;
    line.launch_latency_ns = p.flow_latency_ns[flow];
    line.successor_flow = p.flow_successor[flow];
    line.completion_operation = p.flow_completion[flow];
    line.output_operation = p.flow_output[flow];
    line.ring_entry = ring_entry[flow];
    line.ring_member = ring_member[flow];
    if (line.packets > 0) {
      auto known = rate_divisors.find(line.rate_bps);
      if (known == rate_divisors.end()) {
        known = rate_divisors
                    .emplace(line.rate_bps,
                             make_divisor(line.rate_bps, "a flow's line rate"))
                    .first;
      }
      built.flow_rate_divisors[flow] = known->second;
      if (line.data_hops < 1 || line.ack_hops < 1 || line.data_hops > 255 ||
          line.ack_hops > 255) {
        refuse("flow " + std::to_string(flow) + " rides " +
               std::to_string(line.data_hops) + " data and " +
               std::to_string(line.ack_hops) +
               " ACK hops; a record's hop is a byte");
      }
      const int64_t source = p.link_source[line.egress_link];
      const int64_t ack_last =
          p.route_links[line.ack_route + line.ack_hops - 1];
      const int64_t ack_first = p.route_links[line.ack_route];
      const int64_t data_last =
          p.route_links[line.data_route + line.data_hops - 1];
      if (p.link_destination[ack_last] != source ||
          p.link_source[ack_first] != p.link_destination[data_last] ||
          !is_nic_kind(p.node_kinds[p.link_destination[data_last]])) {
        refuse("flow " + std::to_string(flow) +
               "'s routes do not run NIC to NIC and back");
      }
      // `arrive` queues the ACK on the egress paired with the data's arrival
      // port, and the sender takes it on the ingress paired with the data's
      // egress.
      if (ack_first != paired_egress[data_last] ||
          ack_last != paired_ingress[line.egress_link]) {
        refuse("flow " + std::to_string(flow) + "'s ACK route leaves by link " +
               std::to_string(ack_first) + " and arrives by link " +
               std::to_string(ack_last) +
               ", not the ports paired with its data's");
      }
    }
  }

  // What every queue pair starts at: its line rate, alpha at one, no timer
  // armed, the window at the line rate (never under a byte).
  const int64_t window_bytes =
      p.congestion_or("sender_window", 0) ? p.largest_pair_bdp_bytes : 0;
  double one = 1.0;
  int64_t alpha_bits = 0;
  std::memcpy(&alpha_bits, &one, 8);
  std::vector<epoch::FlowState>& flow_states = built.flow_states;
  flow_states.assign(flows, epoch::FlowState{});
  for (int64_t flow = 0; flow < flows; ++flow) {
    epoch::FlowState& state = flow_states[flow];
    state.open_ns = -1;
    state.next_send_ns = -1;
    state.rate_bps = p.flow_rate[flow];
    state.target_rate_bps = p.flow_rate[flow];
    state.alpha_bits = alpha_bits;
    state.alpha_cnp_ns = -1;
    state.decrease_cnp_ns = -1;
    state.alpha_next_ns = -1;
    state.decrease_next_ns = -1;
    state.rp_next_ns = -1;
    state.window_packets =
        (std::max<int64_t>(window_bytes, 1) + p.mtu - 1) / p.mtu;
  }
  // A NIC's control queue holds the ACKs its incoming flows' senders still wait
  // on: at most a window each at the initial rate, which DCQCN only lowers, and
  // every packet with no window.
  for (int64_t flow = 0; flow < flows; ++flow) {
    const FlowLine& line = flow_lines[flow];
    if (line.packets == 0) {
      continue;
    }
    int64_t unacked = line.packets;
    if (window_bytes > 0) {
      unacked = std::min(flow_states[flow].window_packets, line.packets);
    }
    const int64_t receiver = nic_of_egress[p.route_links[line.ack_route]];
    built.nics[receiver].control_capacity += unacked;
  }

  // Operations, as the old sim image read them.
  Column releasing_flows;
  for (int64_t flow = 0; flow < flows; ++flow) {
    if (p.flow_release[flow] >= 0) {
      releasing_flows.push_back(flow);
    }
  }
  Column release_ops(releasing_flows.size());
  for (size_t index = 0; index < releasing_flows.size(); ++index) {
    release_ops[index] = p.flow_release[releasing_flows[index]];
  }
  const Column release_offsets = prefix(bincount(release_ops, operations));
  Column& release_indices = built.released;
  release_indices.assign(releasing_flows.size(), 0);
  {
    const Column order = stable_argsort(release_ops);
    for (size_t index = 0; index < order.size(); ++index) {
      release_indices[index] = releasing_flows[order[index]];
    }
  }
  std::vector<Operation>& operation_rows = built.operations;
  operation_rows.assign(operations, Operation{});
  for (int64_t op = 0; op < operations; ++op) {
    Operation& row = operation_rows[op];
    row.rank = p.op_rank[op];
    row.kind = p.op_kind[op];
    row.duration_ns = p.op_duration_ns[op];
    row.successors = {p.successor_offsets[op], p.successor_offsets[op + 1]};
    row.released_flows = {release_offsets[op], release_offsets[op + 1]};
    row.waiters = {p.waiter_offsets[op], p.waiter_offsets[op + 1]};
  }
  for (int64_t op = 0; op < operations; ++op) {
    if (p.predecessors[op] == 0) {
      built.roots.push_back(op);
    }
  }
  built.routes = p.route_links;
  built.successors = p.successor_indices;
  built.waiters = p.waiter_indices;
  built.predecessors = p.predecessors;
  built.wait_joins = wait_join_counts(p);
  built.outputs = output_arrival_counts(p);

  built.quantum_ns = quantum_ns;
  built.data_packets = p.data_packets;
  built.mtu = p.mtu;
  built.header = p.header;
  built.ack_wire = p.ack_wire;
  built.reserve = p.reserve_bytes;
  built.resume_offset = p.resume_offset_bytes;
  epoch::Workload& sc = built.scalars;
  sc.ecn_kmin_bytes = p.congestion_or("ecn_kmin_bytes", never);
  sc.ecn_kmax_bytes = p.congestion_or("ecn_kmax_bytes", never);
  sc.ecn_pmax_ppm = p.congestion_or("ecn_pmax_ppm", 0);
  sc.congestion_paces_flows = p.congestion.count("rp_timer_ns");
  sc.minimum_rate_bps = p.congestion_or("minimum_rate_bps", 0);
  sc.ewma_gain_bits = p.congestion_or("ewma_gain_bits", 0);
  sc.rate_ai_bps = p.congestion_or("rate_ai_bps", 0);
  sc.rate_hai_bps = p.congestion_or("rate_hai_bps", 0);
  sc.rp_timer_ns = p.congestion_or("rp_timer_ns", 0);
  sc.rate_decrease_interval_ns =
      p.congestion_or("rate_decrease_interval_ns", 0);
  sc.alpha_resume_interval_ns = p.congestion_or("alpha_resume_interval_ns", 0);
  sc.fast_recovery_times = p.congestion_or("fast_recovery_times", 0);
  sc.clamp_target_rate = p.congestion_or("clamp_target_rate", 0);
  sc.window_bytes = window_bytes;
  return built;
}

// The batch's rows of one section: workload s's row `own` at own * N + s,
// object-major and workload-minor, each passed through `remap(row, s)`. A
// workload shorter than the batch's longest is padded with `inert`, a row no
// law reaches: no id in its workload names it.
template <typename Row, typename Remap>
std::vector<Row> interleaved(
    const std::vector<const std::vector<Row>*>& sections, Remap remap,
    const Row& inert = Row{}) {
  const int64_t n = static_cast<int64_t>(sections.size());
  int64_t count = 0;
  for (const std::vector<Row>* section : sections) {
    count = std::max(count, static_cast<int64_t>(section->size()));
  }
  std::vector<Row> out(count * n, inert);
  for (int64_t s = 0; s < n; ++s) {
    const std::vector<Row>& rows = *sections[s];
    for (int64_t own = 0; own < static_cast<int64_t>(rows.size()); ++own) {
      out[own * n + s] = remap(rows[own], s);
    }
  }
  return out;
}

// The batch's run of one section: the workloads' runs one after another,
// workload s's starting at `section_bases(sections)[s]`, each row passed
// through `remap(row, s)`.
template <typename Row, typename Remap>
std::vector<Row> concatenated(
    const std::vector<const std::vector<Row>*>& sections, Remap remap) {
  std::vector<Row> out;
  for (size_t s = 0; s < sections.size(); ++s) {
    for (const Row& row : *sections[s]) {
      out.push_back(remap(row, static_cast<int64_t>(s)));
    }
  }
  return out;
}

template <typename Row>
Column section_bases(const std::vector<const std::vector<Row>*>& sections) {
  Column counts;
  for (const std::vector<Row>* section : sections) {
    counts.push_back(static_cast<int64_t>(section->size()));
  }
  return prefix(counts);
}

template <typename Row>
std::vector<const std::vector<Row>*> each(const std::vector<Built>& workloads,
                                          std::vector<Row> Built::* member) {
  std::vector<const std::vector<Row>*> out;
  for (const Built& built : workloads) {
    out.push_back(&(built.*member));
  }
  return out;
}

bool same_wires(const std::vector<epoch::Link>& one,
                const std::vector<epoch::Link>& other) {
  if (one.size() != other.size()) {
    return false;
  }
  for (size_t link = 0; link < one.size(); ++link) {
    const epoch::Link& a = one[link];
    const epoch::Link& b = other[link];
    if (a.source_node != b.source_node ||
        a.destination_node != b.destination_node ||
        a.latency_ns != b.latency_ns || a.bandwidth_bps != b.bandwidth_bps ||
        a.gap_ns != b.gap_ns) {
      return false;
    }
  }
  return true;
}

bool same_ports(const std::vector<epoch::Nic>& one,
                const std::vector<epoch::Nic>& other) {
  if (one.size() != other.size()) {
    return false;
  }
  for (size_t nic = 0; nic < one.size(); ++nic) {
    if (one[nic].egress != other[nic].egress ||
        one[nic].ingress != other[nic].ingress) {
      return false;
    }
  }
  return true;
}

bool same_runs(const std::vector<Range>& one, const std::vector<Range>& other) {
  if (one.size() != other.size()) {
    return false;
  }
  for (size_t run = 0; run < one.size(); ++run) {
    if (one[run].first != other[run].first || one[run].end != other[run].end) {
      return false;
    }
  }
  return true;
}

// A batch is N sim images on one topology: every workload's links, ports and
// switch runs are the same, and its flows, routes, operations, rings and
// packets its own.
void refuse_batch_off_one_topology(const std::vector<Built>& workloads) {
  const Built& first = workloads.front();
  for (size_t s = 1; s < workloads.size(); ++s) {
    const Built& other = workloads[s];
    const std::pair<const char*, bool> same[] = {
        {"links", same_wires(other.links, first.links)},
        {"NIC ports", same_ports(other.nics, first.nics)},
        {"demux runs", same_runs(other.demux_runs, first.demux_runs)},
        {"switch ingress", other.node_ingress == first.node_ingress},
        {"switch ports", other.port_links == first.port_links},
        {"metered links", other.metered_links == first.metered_links},
        {"quantum", other.quantum_ns == first.quantum_ns},
        {"frame bytes", other.mtu == first.mtu &&
                            other.header == first.header &&
                            other.ack_wire == first.ack_wire},
        {"switch memory", other.reserve == first.reserve &&
                              other.resume_offset == first.resume_offset},
    };
    for (const auto& [what, equal] : same) {
      if (!equal) {
        refuse("a batch is sim images on one topology, and workload " +
               std::to_string(s) + "'s " + what + " differ from workload 0's");
      }
    }
  }
}

// One gpu's share of a sim image cut into parts: a part a node, and the work
// lists of this part's switches alone. A link's delay line and PFC events are
// its reader's; its port's queue, inbox and demux counts the switch's that
// serves it. Every id stays the whole sim image's.
struct Share {
  const Column& node_part;
  int64_t num_gpus;
  int64_t part;
  std::vector<Built> lists;
};

int64_t total_words(const HostSimImage& sim_image) {
  return sim_image.layer_base[host_layer] + sim_image.layer_length[host_layer];
}

void place_batch(HostSimImage& sim_image, const std::vector<Built>& workloads,
                 const Options& o, const Share* share = nullptr) {
  const int64_t n = static_cast<int64_t>(workloads.size());
  if (n < 1 || n > workload_most) {
    refuse("a batch takes 1 to " + std::to_string(workload_most) +
           " workloads, not " + std::to_string(n));
  }
  refuse_batch_off_one_topology(workloads);
  const Built& first = workloads.front();
  auto id = [n](int64_t own, int64_t s) { return own < 0 ? own : own * n + s; };
  auto keep = [](int64_t value, int64_t) { return value; };
  auto as_id = [&](int64_t own, int64_t s) { return id(own, s); };
  const int64_t links = static_cast<int64_t>(first.links.size());
  if (links * n > std::numeric_limits<int32_t>::max()) {
    refuse("a batch of " + std::to_string(links * n) +
           " links is past the 2^31 a queue row's "
           "32-bit ingress names");
  }
  const int64_t nics = static_cast<int64_t>(first.nics.size());
  // The workload's per-object sections are padded to the batch's longest
  // workload.
  int64_t flows = 0, operations = 0, data_packets = 0, hold_capacity = 1;
  Column word_counts, live_counts;
  for (const Built& built : workloads) {
    flows = std::max(flows, static_cast<int64_t>(built.flows.size()));
    operations =
        std::max(operations, static_cast<int64_t>(built.operations.size()));
    data_packets = std::max(data_packets, built.data_packets);
    hold_capacity = std::max(hold_capacity, built.hold_capacity);
    word_counts.push_back(built.ring_words);
    live_counts.push_back(built.live_words);
  }

  // Links: each one's delay line, queue, PFC events, inbox and demux words, in
  // id order within the part that holds it.
  const int64_t num_gpus = share ? share->num_gpus : 1;
  auto part_index = [&](int64_t node) {
    return share ? share->node_part[node] : int64_t{0};
  };
  Column slot_totals(num_gpus, 0), record_totals(num_gpus, 0),
      spill_totals(num_gpus, 0), chunk_totals(num_gpus, 0),
      pool_totals(num_gpus, 0), event_totals(num_gpus, 0),
      inbox_totals(num_gpus, 0), count_totals(num_gpus, 0),
      event_chunk_totals(num_gpus, 0), event_pool_totals(num_gpus, 0);
  // A switch node's pool, a workload's own: its first bitmap word in its part.
  std::map<int64_t, int64_t> key_to_pool;
  std::map<std::pair<int64_t, int64_t>, int64_t> key_to_spill;
  Column spill_first(links * n, 0);
  std::map<int64_t, int64_t> inbox_pools;
  // A node's pool, by (node, workload): its first event and its counter's word,
  // in its part.
  std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>> pools;
  std::vector<epoch::Link> link_rows = interleaved(
      each(workloads, &Built::links), [&](epoch::Link row, int64_t s) {
        row.reverse_link = id(row.reverse_link, s);
        row.nic = id(row.nic, s);
        row.reader_nic = id(row.reader_nic, s);
        return row;
      });
  std::map<std::pair<int64_t, int64_t>, int64_t> spill_pool_words;
  for (int64_t at = 0; at < links * n; ++at) {
    const epoch::Link& row = link_rows[at];
    if (row.pool_words > 0) {
      int64_t& words =
          spill_pool_words[{at % n, part_index(row.destination_node)}];
      words = std::max(words, row.pool_words);
    }
  }
  for (const auto& [key, words] : spill_pool_words) {
    const int64_t reader = key.second;
    key_to_spill[key] = spill_totals[reader];
    spill_totals[reader] += words;
  }
  for (int64_t at = 0; at < links * n; ++at) {
    epoch::Link& row = link_rows[at];
    const int64_t reader = part_index(row.destination_node);
    const int64_t server = part_index(row.source_node);
    row.slot_first = slot_totals[reader];
    slot_totals[reader] += row.slot_count;
    row.packet_first = record_totals[reader];
    record_totals[reader] += row.slot_count * row.slot_capacity;
    row.queue_first = chunk_totals[server];
    chunk_totals[server] += 64 * row.pool_words;
    if (row.pool_words > 0) {
      const auto [pool, fresh] = key_to_pool.try_emplace(
          row.source_node * n + at % n, pool_totals[server]);
      if (fresh) {
        pool_totals[server] += row.pool_words;
      }
      row.pool_first = pool->second;
      spill_first[at] = key_to_spill.at({at % n, reader});
    }
    row.event_first = event_totals[reader];
    event_totals[reader] += row.event_capacity;
    row.event_chunk_first = event_chunk_totals[reader];
    event_chunk_totals[reader] += row.event_pool_chunks;
    // A switch's ports share one inbox pool, placed with its first port.
    if (row.inbox_capacity > 0) {
      const auto [pool, placed] = inbox_pools.try_emplace(
          row.source_node * n + at % n, inbox_totals[server]);
      if (placed) {
        inbox_totals[server] += row.inbox_capacity;
      }
      row.inbox_first = pool->second;
    }
    row.count_first = count_totals[server];
    count_totals[server] += 2 * row.count_runs;
  }
  for (int64_t at = 0; at < links * n; ++at) {
    epoch::Link& row = link_rows[at];
    if (!row.pfc_metered) {
      continue;
    }
    const int64_t reader = part_index(row.destination_node);
    const auto [pool, fresh] =
        pools.try_emplace({row.destination_node, at % n}, event_totals[reader],
                          event_pool_totals[reader]);
    if (fresh) {
      event_totals[reader] += row.event_pool_chunks * pfc_chunk_events;
      event_pool_totals[reader] += 1;
    }
    row.event_pool_first = pool->second.first;
    row.event_pool = pool->second.second;
  }
  const int64_t part = share ? share->part : 0;
  const int64_t slot_total = slot_totals[part],
                record_total = record_totals[part],
                spill_total = spill_totals[part],
                chunk_total = chunk_totals[part],
                pool_total = pool_totals[part],
                event_total = event_totals[part],
                inbox_total = inbox_totals[part],
                count_total = count_totals[part],
                event_chunk_total = event_chunk_totals[part],
                event_pool_total = event_pool_totals[part];
  // A switch port's first chunk is pinned: taken from its node's pool here, in
  // its chunk ring's slot 0, and never returned, so a port always holds a
  // chunk.
  Column queue_chunks(chunk_total, 0), queue_pool(pool_total, -1),
      port_states(links * n * record_word_count(epoch::PortState), 0);
  std::map<int64_t, int64_t> pinned;
  for (int64_t at = 0; at < links * n; ++at) {
    const epoch::Link& row = link_rows[at];
    if (row.pool_words == 0 || part_index(row.source_node) != part) {
      continue;
    }
    const int64_t taken = pinned[row.pool_first]++;
    if (taken == 64 * row.pool_words) {
      refuse("a switch has more ports than its buffer has queue chunks");
    }
    int64_t& word = queue_pool[row.pool_first + taken / 64];
    word = static_cast<int64_t>(static_cast<uint64_t>(word) &
                                ~(uint64_t{1} << (taken % 64)));
    queue_chunks[row.queue_first] = row.pool_first * 64 + taken;
    port_states[at * record_word_count(epoch::PortState) +
                word_offset(epoch::PortState, queue_end)] = queue_chunk_rows;
  }
  const std::vector<Built>& listed = share ? share->lists : workloads;
  const Column ring_bases = section_bases(each(workloads, &Built::nic_flows));
  const Column word_bases = prefix(word_counts);
  const Column live_bases = prefix(live_counts);
  const int64_t ring = ring_bases.back();
  std::vector<epoch::Nic> nic_rows = interleaved(
      each(workloads, &Built::nics), [&](epoch::Nic row, int64_t s) {
        row.egress = id(row.egress, s);
        row.ingress = id(row.ingress, s);
        row.flow_first += ring_bases[s];
        row.word_first += word_bases[s];
        row.live_first += live_bases[s];
        return row;
      });
  // A NIC's control queue is its own part's, beside its wire: chunk slots for
  // its capacity and one more, so its head and tail never share a chunk a lap
  // apart.
  Column control_totals(num_gpus, 0);
  for (epoch::Nic& row : nic_rows) {
    const int64_t owner = part_index(first.links[row.egress / n].source_node);
    row.control_first = control_totals[owner];
    if (row.control_capacity > 0) {
      control_totals[owner] +=
          -floordiv(-row.control_capacity, queue_chunk_rows) + 1;
    }
  }
  const int64_t control_total = control_totals[part];
  // A flow's rows are its source NIC's part's alone, in id order, and
  // `sim_image.flow_places` names each flow's part and row there. One gpu
  // holds every row and needs no places.
  Column flow_places, own_flows;
  if (share) {
    Column held_rows(num_gpus, 0);
    for (int64_t flow = 0; flow < static_cast<int64_t>(first.flows.size());
         ++flow) {
      const int64_t home =
          part_index(first.links[first.flows[flow].egress_link].source_node);
      flow_places.push_back((home << flow_row_bits) | held_rows[home]++);
      if (home == part) {
        own_flows.push_back(flow);
      }
    }
  }
  auto own_rows = [&](auto rows) {
    if (!share) {
      return rows;
    }
    decltype(rows) kept;
    kept.reserve(own_flows.size());
    for (int64_t flow : own_flows) {
      kept.push_back(rows[flow]);
    }
    return kept;
  };
  const int64_t flow_rows =
      share ? static_cast<int64_t>(own_flows.size()) : flows * n;
  const Column ingress_bases =
      section_bases(each(listed, &Built::node_ingress));
  const std::vector<Range> demux_runs =
      interleaved(each(listed, &Built::demux_runs), [&](Range run, int64_t s) {
        return Range{run.first + ingress_bases[s], run.end + ingress_bases[s]};
      });
  // An inert flow: no operation releases it, no ring lists it, its route is
  // empty and it carries no packet.
  FlowLine inert_flow{};
  inert_flow.egress_link = -1;
  inert_flow.successor_flow = -1;
  inert_flow.completion_operation = -1;
  inert_flow.output_operation = -1;
  inert_flow.ring_entry = -1;
  inert_flow.ring_member = -1;
  const Column route_bases = section_bases(each(workloads, &Built::routes));
  std::vector<FlowLine> flow_lines = interleaved(
      each(workloads, &Built::flows),
      [&](FlowLine line, int64_t s) {
        line.egress_link = id(line.egress_link, s);
        line.data_route += route_bases[s];
        line.ack_route += route_bases[s];
        line.successor_flow = id(line.successor_flow, s);
        line.completion_operation = id(line.completion_operation, s);
        line.output_operation = id(line.output_operation, s);
        return line;
      },
      inert_flow);
  // An inert operation is a zero row: no root, empty runs, named by no edge.
  const Column successor_bases =
      section_bases(each(workloads, &Built::successors));
  const Column released_bases =
      section_bases(each(workloads, &Built::released));
  const Column waiter_bases = section_bases(each(workloads, &Built::waiters));
  const std::vector<Operation> operation_rows = interleaved(
      each(workloads, &Built::operations), [&](Operation row, int64_t s) {
        row.successors = {row.successors.first + successor_bases[s],
                          row.successors.end + successor_bases[s]};
        row.released_flows = {row.released_flows.first + released_bases[s],
                              row.released_flows.end + released_bases[s]};
        row.waiters = {row.waiters.first + waiter_bases[s],
                       row.waiters.end + waiter_bases[s]};
        return row;
      });
  std::vector<epoch::Workload> scalars;
  for (const Built& built : workloads) {
    scalars.push_back(built.scalars);
  }

  std::vector<FlowResult> flow_results(flow_rows, FlowResult{-1, -1, -1, 0});
  std::vector<EpochGlobals> globals(1, EpochGlobals{});
  std::vector<epoch::WorkloadState> workload_states(
      n, epoch::WorkloadState{{never, never, never}, {never, never, never}});
  std::vector<epoch::NicState> nic_states(
      nics * n, epoch::NicState{0, -1, 0, 0, never, never, 0, never, never});
  std::vector<epoch::RingEntry> ring_entries(
      ring, epoch::RingEntry{-1, never, never, 0});
  std::vector<epoch::RingWord> ring_words(
      word_bases.back(),
      epoch::RingWord{0, 0, 0, 0, 0, 0, never, never, never, never});

  Layout layout(sim_image, o.normal);
  layout.place("sim_image.links", held(record_words(link_rows)));
  layout.place("sim_image.workloads", held(record_words(scalars)));
  layout.place("sim_image.nics", held(record_words(nic_rows)));
  layout.place("sim_image.demux_runs", held(record_words(demux_runs)));
  layout.place("sim_image.node_ingress",
               held(concatenated(each(listed, &Built::node_ingress), as_id)));
  layout.place("sim_image.port_links",
               held(interleaved(each(listed, &Built::port_links), as_id)));
  layout.place("sim_image.nic_flows",
               held(concatenated(each(workloads, &Built::nic_flows), as_id)));
  layout.place(
      "sim_image.nic_entry_ends",
      held(concatenated(each(workloads, &Built::nic_entry_ends), keep)));
  layout.place("sim_image.flows",
               held(record_words(own_rows(std::move(flow_lines)))));
  layout.place("sim_image.flow_sent",
               held(own_rows(interleaved(each(workloads, &Built::flow_sent),
                                         as_id, int64_t{-1}))));
  // A flow's source fill rate, by flow, where any workload's flow has one;
  // empty where none does, which `DcqcnNic`'s fill reads as no limit.
  Column flow_fill;
  for (const Built& built : workloads) {
    if (!built.flow_fill.empty()) {
      flow_fill.assign(static_cast<size_t>(flows * n), 0);
    }
  }
  for (int64_t s = 0; s < n && !flow_fill.empty(); ++s) {
    const Column& fills = workloads[static_cast<size_t>(s)].flow_fill;
    for (int64_t own = 0; own < static_cast<int64_t>(fills.size()); ++own) {
      flow_fill[static_cast<size_t>(own * n + s)] =
          fills[static_cast<size_t>(own)];
    }
  }
  layout.place(
      "sim_image.flow_fill",
      held(flow_fill.empty() ? Column{} : own_rows(std::move(flow_fill))));
  layout.place("sim_image.flow_rate_divisors",
               held(record_words(own_rows(
                   interleaved(each(workloads, &Built::flow_rate_divisors),
                               [](Divisor row, int64_t) { return row; })))));
  layout.place("sim_image.routes",
               held(concatenated(each(workloads, &Built::routes), as_id)));
  layout.place("sim_image.operations", held(record_words(operation_rows)));
  layout.place("sim_image.operation_successors",
               held(concatenated(each(workloads, &Built::successors), as_id)));
  layout.place("sim_image.released_flows",
               held(concatenated(each(workloads, &Built::released), as_id)));
  layout.place("sim_image.operation_waiters",
               held(concatenated(each(workloads, &Built::waiters), as_id)));
  layout.place("sim_image.root_operations",
               held(concatenated(each(workloads, &Built::roots), as_id)));
  layout.place("sim_image.metered_links",
               held(interleaved(each(listed, &Built::metered_links), as_id)));
  // A part's NIC ports are its GPUs', in id order.
  int64_t nodes = 0;
  for (const epoch::Link& row : first.links) {
    nodes = std::max({nodes, row.source_node + 1, row.destination_node + 1});
  }
  Column part_nics;
  for (int64_t nic = 0; nic < nics * n; ++nic) {
    if (part_index(first.links[first.nics[nic / n].egress].source_node) ==
        part) {
      part_nics.push_back(nic);
    }
  }
  layout.place("sim_image.node_parts",
               share ? held(share->node_part) : filled(nodes, 0));
  layout.place("sim_image.part_nics", held(part_nics));
  layout.place("sim_image.flow_places", held(flow_places));

  layout.place("global_state.epoch", held(record_words(globals)));
  layout.place("global_state.workloads", held(record_words(workload_states)));
  layout.place("global_state.ports", held(port_states));
  layout.place("global_state.nics", held(record_words(nic_states)));
  layout.place("global_state.flows",
               held(record_words(own_rows(interleaved(
                   each(workloads, &Built::flow_states),
                   [](epoch::FlowState row, int64_t) { return row; })))));
  layout.place("global_state.ring_entries", held(record_words(ring_entries)));
  layout.place("global_state.ring_words", held(record_words(ring_words)));
  layout.place("global_state.member_bits", filled(ring, 0));
  layout.place("global_state.live_words", filled(live_bases.back(), 0));
  layout.place("global_state.slot_tags", filled(slot_total, -1));
  layout.place("global_state.slot_packets",
               filled(record_total * packet_words, 0));
  layout.place("global_state.hold_frames",
               filled(links * n * hold_capacity, 0));
  layout.place("global_state.queue_rows",
               filled(pool_total * 64 * queue_chunk_rows * queue_row_words, 0));
  layout.place("global_state.queue_chunks", held(queue_chunks));
  layout.place("global_state.queue_pool", held(queue_pool));
  layout.place("global_state.inbox_rows",
               filled(inbox_total * inbox_row_words, 0));
  layout.place("global_state.inbox_cursors", filled(nodes * n, 0));
  layout.place("global_state.demux_counts", filled(count_total, 0));
  layout.place("global_state.nic_list", filled(nics * n, 0));
  layout.place("global_state.nic_block_counts", filled(blocks_most, 0));
  layout.place(
      "global_state.wide_ports",
      filled(static_cast<int64_t>(listed.front().port_links.size()) * n, 0));
  layout.place("global_state.wide_counts", filled(1, 0));
  layout.place("global_state.wide_quanta", filled(links * n, 0));
  layout.place("global_state.pfc_books",
               filled(links * n * record_word_count(PfcBooks), 0));
  layout.place("global_state.pfc_events",
               filled(event_total * record_word_count(PfcEvent), 0));
  layout.place("global_state.pfc_chunks", filled(event_chunk_total, -1));
  layout.place("global_state.pfc_pools", filled(event_pool_total, 0));
  layout.place("global_state.operation_predecessors_left",
               held(interleaved(each(workloads, &Built::predecessors), keep)));
  layout.place("global_state.operation_release_ns", filled(operations * n, 0));
  layout.place("global_state.operation_wait_joins_left",
               held(interleaved(each(workloads, &Built::wait_joins), keep)));
  layout.place("global_state.operation_wait_join_ns",
               filled(operations * n, 0));
  layout.place("global_state.operation_outputs_left",
               held(interleaved(each(workloads, &Built::outputs), keep)));
  layout.place("global_state.operation_output_ns", filled(operations * n, 0));
  layout.place("global_state.peer_flags", filled(num_gpus, 0));
  for (size_t at = 0; at < first.module_kinds.size(); ++at) {
    const int64_t words = at < modules_most ? o.state_words[at] : 0;
    if (words == 0) {
      continue;
    }
    // A module's objects, each times the workloads: their count, then their ids
    // in the batch's.
    const Column& objects = first.module_objects[at];
    Column head{static_cast<int64_t>(objects.size()) * n};
    for (const int64_t object : objects) {
      for (int64_t workload = 0; workload < n; ++workload) {
        head.push_back(object * n + workload);
      }
    }
    // A NIC module's State is a record a NIC port, by the port's id; a switch
    // module's a record a node.
    const bool nic = is_nic_kind(first.module_kinds[at]);
    layout.place_module(std::to_string(at), held(head),
                        (nic ? nics : nodes) * n * words);
  }

  layout.place("result.run", filled(n * record_word_count(RunResult), 0));
  layout.place("result.flows", held(record_words(flow_results)));
  layout.place("result.operations", filled(operations * n, -1));
  layout.place("result.packet_rtt_ns", filled(data_packets * n, -1));
  layout.place("result.phase_ns", filled(phase_count, 0));
  layout.place("result.pass_histogram", filled(pass_histogram_width * n, 0));

  // The part's control pool: every chunk its NICs' slots can hold at once, or
  // what the gpu leaves after every other section, whichever is less. A NIC's
  // slot 0 is pinned.
  Column control_chunks(control_total, -1);
  int64_t pinned_control = 0;
  for (const epoch::Nic& row : nic_rows) {
    const bool own =
        part_index(first.links[row.egress / n].source_node) == part;
    if (own && row.control_capacity > 0) {
      control_chunks[row.control_first] = pinned_control++;
    }
  }
  layout.place("global_state.control_chunks", held(control_chunks));
  const int64_t chunk_bytes = queue_chunk_rows * queue_row_words * 8;
  // The spill sections are placed after the control pool, so that no section
  // before them moves; their words, each padded and guarded, are set aside
  // here.
  const int64_t spill_words =
      slot_total +
      spill_total * (1 + 64 + 64 * queue_chunk_rows * packet_words) +
      links * n + 5 * 16;
  const int64_t host_bytes_most =
      o.budget_bytes + (sim_image.layer_length[host_layer] +
                        floordiv(control_total + 63, 64) + 32) *
                           8;
  const int64_t past_words_bytes =
      3 * granule_bytes + pin_bytes(host_bytes_most, o.pin_bytes_per_gib);
  const int64_t room = (o.budget_bytes - past_words_bytes -
                        (layout.words() + spill_words) * 8 - 1024) /
                       (chunk_bytes + 1);
  const int64_t pool_chunks =
      std::max(pinned_control, std::min(control_total, room));
  sim_image.control_chunks_cut = control_total - pool_chunks;
  Column control_pool(-floordiv(-pool_chunks, 64), 0);
  for (int64_t chunk = pinned_control; chunk < pool_chunks; ++chunk) {
    control_pool[chunk / 64] |=
        static_cast<int64_t>(uint64_t{1} << (chunk % 64));
  }
  layout.place("global_state.control_pool", held(control_pool));
  layout.place("global_state.control_rows",
               filled(pool_chunks * queue_chunk_rows * queue_row_words, 0));
  layout.place("global_state.slot_spills", filled(slot_total, -1));
  layout.place("global_state.spill_pool", filled(spill_total, -1));
  layout.place("global_state.spill_next", filled(spill_total * 64, -1));
  layout.place("global_state.spill_packets",
               filled(spill_total * 64 * queue_chunk_rows * packet_words, 0));
  layout.place("sim_image.spill_first", held(spill_first));

  layout.finish();
  sim_image.cta_count =
      (nics + static_cast<int64_t>(listed.front().port_links.size())) * n;
  sim_image.pin_bytes =
      pin_bytes(total_words(sim_image) * 8, o.pin_bytes_per_gib);
  sim_image.memories_budget_bytes =
      o.budget_bytes - 3 * granule_bytes - sim_image.pin_bytes;
  Column& header = sim_image.header;
  header[header_index(quantum_ns)] = first.quantum_ns;
  header[header_index(num_workloads)] = n;
  header[header_index(nic_count)] = nics * n;
  header[header_index(link_count)] = links * n;
  header[header_index(flow_count)] = flows * n;
  header[header_index(operation_count)] = operations * n;
  header[header_index(data_packet_count)] = data_packets * n;
  header[header_index(epoch_limit)] = o.epoch_limit;
  header[header_index(profile)] = o.profile;
  header[header_index(keeps_packets)] = !o.normal;
  header[header_index(payload_mtu_bytes)] = first.mtu;
  header[header_index(header_bytes)] = first.header;
  header[header_index(ack_wire_bytes)] = first.ack_wire;
  header[header_index(reserve_bytes)] = first.reserve;
  header[header_index(resume_offset_bytes)] = first.resume_offset;
  header[header_index(hold_capacity)] = hold_capacity;
  header[header_index(epoch_quanta)] = first.epoch_quanta;
  header[header_index(num_gpus)] = num_gpus;
  header[header_index(part)] = part;
}

void report(const Refusal& refusal, int64_t* status, uint8_t* text,
            int64_t capacity) {
  status[0] = refusal.kind;
  if (capacity <= 0) {
    return;
  }
  const int64_t length = std::min<int64_t>(
      capacity - 1, static_cast<int64_t>(refusal.text.size()));
  std::memcpy(text, refusal.text.data(), static_cast<size_t>(length));
  text[length] = 0;
}

// The sim image's buffers, by the number `ultrasim_sim_image_size` and
// `ultrasim_sim_image_read` name.
enum SimImageBuffer : int64_t {
  buffer_words = 0,
  buffer_sections = 1,
  buffer_images = 2,
  buffer_fills = 3,
  buffer_layers = 4,
  buffer_cta_count = 5,
  buffer_note = 6,
  buffer_module_state = 7,
  buffer_budget = 8,
};

int64_t device_words(const HostSimImage& sim_image) {
  return sim_image.layer_base[2] + sim_image.layer_length[2];
}

int64_t gpu_bytes(const HostSimImage& sim_image, int64_t pin_bytes_per_gib) {
  return device_words(sim_image) * 8 + 3 * granule_bytes +
         pin_bytes(total_words(sim_image) * 8, pin_bytes_per_gib);
}

// A sim image past the bytes a gpu gives it is refused, naming its largest
// sections, rather than run with its control pool cut to the pinned chunks.
void refuse_past_budget(const HostSimImage& sim_image, const Options& o) {
  const int64_t bytes = gpu_bytes(sim_image, o.pin_bytes_per_gib);
  const int64_t budget_bytes = o.budget_bytes;
  if (bytes <= budget_bytes) {
    return;
  }
  std::vector<std::pair<int64_t, std::string>> sections;
  for (const auto& [name, words] : sim_image.values) {
    sections.push_back({words->count * 8, name});
  }
  std::sort(sections.rbegin(), sections.rend());
  std::string largest;
  for (size_t at = 0; at < std::min<size_t>(3, sections.size()); ++at) {
    largest += (at > 0 ? ", " : "") + sections[at].second + " " +
               std::to_string(sections[at].first) + " B";
  }
  refuse("the sim image takes " + std::to_string(bytes) +
         " bytes, past its budget of " + std::to_string(budget_bytes) +
         " bytes; its largest sections: " + largest);
}

Column placed_rows(const std::vector<Placed>& placed) {
  Column rows;
  for (const Placed& row : placed) {
    rows.insert(rows.end(), {section_index(row.name), row.offset, row.count});
  }
  return rows;
}

Column buffer_column(const HostSimImage& sim_image, int64_t buffer) {
  switch (buffer) {
    case buffer_sections:
      return placed_rows(sim_image.sections);
    case buffer_images:
      return placed_rows(sim_image.images);
    case buffer_fills: {
      Column rows;
      for (const auto& [name, byte] : sim_image.fills) {
        rows.insert(rows.end(), {section_index(name), byte});
      }
      return rows;
    }
    case buffer_layers: {
      Column rows;
      for (int layer = 0; layer < 3; ++layer) {
        rows.insert(rows.end(), {sim_image.layer_base[layer],
                                 sim_image.layer_length[layer]});
      }
      return rows;
    }
    case buffer_cta_count:
      return {sim_image.cta_count};
    case buffer_note:
      return Column(sim_image.note.begin(), sim_image.note.end());
    case buffer_module_state: {
      // A row a module State: the module's place in fold order, offset, words,
      // head words.
      Column rows;
      for (size_t at = 0; at < sim_image.module_state.size(); ++at) {
        const Placed& row = sim_image.module_state[at];
        rows.insert(rows.end(), {std::stoll(row.name), row.offset, row.count,
                                 sim_image.module_state_heads[at]});
      }
      return rows;
    }
    case buffer_budget:
      return {sim_image.pin_bytes, sim_image.memories_budget_bytes,
              sim_image.control_chunks_cut};
    default:
      return {};
  }
}

// ---------------------------------------------------------------------------
// The topology cut by pod into parts, one a gpu.

struct Cut {
  int64_t pods = 0;
  Column node_part, spine;
};

// Spines are the fabric switches farthest from the GPUs, and a pod is what
// stays connected once they are taken out, numbered by its least node. Pod i
// goes to part i * num_gpus / pods, the j-th spine to part j mod num_gpus.
Cut cut_by_pod(const Program& p, int64_t num_gpus) {
  const int64_t nodes = static_cast<int64_t>(p.node_kinds.size());
  std::vector<Column> next(nodes);
  for (int64_t link = 0; link < p.links; ++link) {
    next[p.link_source[link]].push_back(p.link_destination[link]);
    next[p.link_destination[link]].push_back(p.link_source[link]);
  }
  Column hops(nodes, -1);
  std::deque<int64_t> frontier;
  for (int64_t node = 0; node < nodes; ++node) {
    if (is_nic_kind(p.node_kinds[node])) {
      hops[node] = 0;
      frontier.push_back(node);
    }
  }
  while (!frontier.empty()) {
    const int64_t node = frontier.front();
    frontier.pop_front();
    for (int64_t other : next[node]) {
      if (hops[other] < 0) {
        hops[other] = hops[node] + 1;
        frontier.push_back(other);
      }
    }
  }
  int64_t top = 0;
  for (int64_t node = 0; node < nodes; ++node) {
    if (p.node_kinds[node] == fabric_switch_kind) {
      top = std::max(top, hops[node]);
    }
  }
  Cut cut;
  cut.spine.assign(nodes, 0);
  Column spines;
  for (int64_t node = 0; node < nodes; ++node) {
    if (top > 0 && p.node_kinds[node] == fabric_switch_kind &&
        hops[node] == top) {
      cut.spine[node] = 1;
      spines.push_back(node);
    }
  }
  Column pod(nodes, -1);
  for (int64_t node = 0; node < nodes; ++node) {
    if (cut.spine[node] || pod[node] >= 0) {
      continue;
    }
    pod[node] = cut.pods;
    frontier.push_back(node);
    while (!frontier.empty()) {
      const int64_t at = frontier.front();
      frontier.pop_front();
      for (int64_t other : next[at]) {
        if (!cut.spine[other] && pod[other] < 0) {
          pod[other] = cut.pods;
          frontier.push_back(other);
        }
      }
    }
    ++cut.pods;
  }
  if (num_gpus < 1 || num_gpus > cut.pods) {
    refuse(
        "a cut is contiguous pods a part, at least one each, and the "
        "topology's " +
            std::to_string(cut.pods) + " pods do not fill " +
            std::to_string(num_gpus) + " GPUs",
        1);
  }
  cut.node_part.assign(nodes, 0);
  for (int64_t node = 0; node < nodes; ++node) {
    if (!cut.spine[node]) {
      cut.node_part[node] = pod[node] * num_gpus / cut.pods;
    }
  }
  for (size_t j = 0; j < spines.size(); ++j) {
    cut.node_part[spines[j]] = static_cast<int64_t>(j) % num_gpus;
  }
  return cut;
}

// A part's switch ports, demux runs and metered links: the work its gpu steps.
Built part_listing(const Built& whole, const Cut& cut, int64_t part) {
  Built lists;
  for (const Range& run : whole.demux_runs) {
    const int64_t node =
        whole.links[whole.node_ingress[run.first]].destination_node;
    if (cut.node_part[node] != part) {
      continue;
    }
    const int64_t first = static_cast<int64_t>(lists.node_ingress.size());
    lists.node_ingress.insert(lists.node_ingress.end(),
                              whole.node_ingress.begin() + run.first,
                              whole.node_ingress.begin() + run.end);
    lists.demux_runs.push_back(
        {first, static_cast<int64_t>(lists.node_ingress.size())});
  }
  for (int64_t link : whole.port_links) {
    if (cut.node_part[whole.links[link].source_node] == part) {
      lists.port_links.push_back(link);
    }
  }
  for (int64_t link : whole.metered_links) {
    if (cut.node_part[whole.links[link].destination_node] == part) {
      lists.metered_links.push_back(link);
    }
  }
  return lists;
}

std::vector<std::unique_ptr<HostSimImage>> place_parts(
    const std::vector<Built>& workloads, const Cut& cut, int64_t num_gpus,
    const Options& o) {
  std::vector<std::unique_ptr<HostSimImage>> sim_images;
  for (int64_t part = 0; part < num_gpus; ++part) {
    sim_images.push_back(std::make_unique<HostSimImage>());
    if (num_gpus == 1) {
      place_batch(*sim_images.back(), workloads, o);
      continue;
    }
    const Share share{cut.node_part,
                      num_gpus,
                      part,
                      {part_listing(workloads.front(), cut, part)}};
    place_batch(*sim_images.back(), workloads, o, &share);
  }
  return sim_images;
}

int64_t largest_part_bytes(
    const std::vector<std::unique_ptr<HostSimImage>>& sim_images,
    int64_t pin_bytes_per_gib) {
  int64_t most = 0;
  for (const auto& sim_image : sim_images) {
    most = std::max(most, gpu_bytes(*sim_image, pin_bytes_per_gib));
  }
  return most;
}

// A part's own, a row a part: nodes, links it reads (a delay line each) and
// their slots, switch ports, NICs, flows (by the rank they leave) and
// operations (by rank).
constexpr int64_t count_fields = 7;

Column part_counts(const Program& p, const Built& built, const Cut& cut,
                   int64_t num_gpus) {
  Column counts(num_gpus * count_fields, 0);
  auto add = [&](int64_t node, int64_t field, int64_t increment) {
    counts[cut.node_part[node] * count_fields + field] += increment;
  };
  for (int64_t node = 0; node < static_cast<int64_t>(cut.node_part.size());
       ++node) {
    add(node, 0, 1);
  }
  for (const epoch::Link& link : built.links) {
    add(link.destination_node, 1, 1);
    add(link.destination_node, 2, link.slot_count);
  }
  for (int64_t link : built.port_links) {
    add(built.links[link].source_node, 3, 1);
  }
  for (const epoch::Nic& nic : built.nics) {
    add(built.links[nic.egress].source_node, 4, 1);
  }
  for (int64_t flow = 0; flow < p.flows; ++flow) {
    add(p.flow_source[flow], 5, 1);
  }
  for (int64_t op = 0; op < p.operations; ++op) {
    add(p.op_rank[op], 6, 1);
  }
  return counts;
}

struct Parts {
  std::vector<std::unique_ptr<HostSimImage>> sim_images;
  // A row a link whose pusher is on another gpu: link, pusher's part, home
  // part, the delay line's first slot in the home part, latency.
  Column cut_links;
  Column node_part, spine, counts, part_bytes;
  // Pods, the least gpu count, a part's budget in bytes.
  Column scalars;
};

std::unique_ptr<Parts> build_parts(const Program& p, const Options& o,
                                   int64_t num_gpus, int64_t device_bytes) {
  std::vector<Built> workloads;
  workloads.push_back(build_workload(p));
  const int64_t budget = device_bytes;
  Options budgeted = o;
  budgeted.budget_bytes = budget;
  const Cut cut = cut_by_pod(p, num_gpus);
  int64_t least = -1;
  for (int64_t tried = 1; tried <= cut.pods && least < 0; ++tried) {
    if (largest_part_bytes(
            place_parts(workloads, cut_by_pod(p, tried), tried, budgeted),
            o.pin_bytes_per_gib) <= budget) {
      least = tried;
    }
  }
  if (least < 0 || num_gpus < least) {
    refuse(std::to_string(num_gpus) + " GPUs are under the least GPU count " +
               (least < 0 ? std::string("(none: no cut up to ") +
                                std::to_string(cut.pods) + " parts fits)"
                          : std::to_string(least)) +
               ": a part may take " + std::to_string(budget) +
               " bytes of a gpu",
           1);
  }
  auto parts = std::make_unique<Parts>();
  parts->sim_images = place_parts(workloads, cut, num_gpus, budgeted);
  const Built& built = workloads.front();
  const Words& link_words =
      *parts->sim_images.front()->values.at("sim_image.links");
  for (int64_t link = 0; link < static_cast<int64_t>(built.links.size());
       ++link) {
    const epoch::Link& row = built.links[link];
    const int64_t pusher = cut.node_part[row.source_node];
    const int64_t home = cut.node_part[row.destination_node];
    if (pusher != home) {
      const int64_t slot_first =
          link_words.at(link * record_word_count(epoch::Link) +
                        word_offset(epoch::Link, slot_first));
      parts->cut_links.insert(parts->cut_links.end(),
                              {link, pusher, home, slot_first, row.latency_ns});
    }
  }
  parts->node_part = cut.node_part;
  parts->spine = cut.spine;
  parts->counts = part_counts(p, built, cut, num_gpus);
  for (const auto& sim_image : parts->sim_images) {
    parts->part_bytes.push_back(device_words(*sim_image) * 8);
  }
  parts->scalars = {cut.pods, least, budget};
  return parts;
}

}  // namespace

// The spec a cubin is built for (`compile.KernelSpec`), from the topology's
// link wires, the config and the simulation alone; a sim image's header
// carries the same words, by the same laws. `settings` is the launch latency
// floor (0: none), the workload count, the MTU, header, ACK, reserve and resume
// bytes and the GPUs; `out` takes the quantum, the workload count, the epoch's
// quanta, the five byte counts and the GPUs. Returns 0 on refusal, as the
// sim image build does.
extern "C" int64_t simulation_kernel_spec(const int64_t* link_wire,
                                          int64_t links,
                                          const int64_t* settings, int64_t* out,
                                          int64_t* status, uint8_t* error_text,
                                          int64_t error_capacity_bytes) {
  try {
    const int64_t quantum_ns = launch_quantum_ns(link_wire, links, settings[0]);
    const int64_t spec[] = {
        quantum_ns,  settings[1], epoch_quanta_count(quantum_ns),
        settings[2], settings[3], settings[4],
        settings[5], settings[6], settings[7]};
    std::copy(std::begin(spec), std::end(spec), out);
  } catch (const Refusal& refusal) {
    report(refusal, status, error_text, error_capacity_bytes);
    return 0;
  }
  status[0] = 0;
  return 1;
}

// The programs under `lowering_handles`, one a workload, laid out as the
// kernel's one buffer. `options` is a block a workload, as
// `launch.build_sim_image` flattens it; the simulation's own three words are
// workload 0's; `device_bytes` is the gpu's free bytes and `pin_bytes_per_gib`
// what pinning one GiB of host words takes of them. Returns 0 on refusal, with
// `status[0]` naming the exception Python raises and `error_text` its message.
extern "C" int64_t ultrasim_build_sim_image(
    int64_t num_workloads, const int64_t* lowering_handles,
    const int64_t* options, int64_t device_bytes, int64_t pin_bytes_per_gib,
    int64_t* status, uint8_t* error_text, int64_t error_capacity_bytes) {
  auto sim_image = std::make_unique<HostSimImage>();
  try {
    std::vector<Built> workloads;
    for (int64_t s = 0; s < num_workloads; ++s) {
      const Program program =
          read_program(lowering_handles[s], options + s * option_words);
      workloads.push_back(build_workload(program));
    }
    Options chosen;
    chosen.epoch_limit = options[0];
    chosen.profile = options[1] != 0;
    chosen.normal = options[2] != 0;
    std::copy(options + option_words - modules_most, options + option_words,
              chosen.state_words);
    chosen.budget_bytes = device_bytes;
    chosen.pin_bytes_per_gib = pin_bytes_per_gib;
    place_batch(*sim_image, workloads, chosen);
    refuse_past_budget(*sim_image, chosen);
  } catch (const Refusal& refusal) {
    report(refusal, status, error_text, error_capacity_bytes);
    return 0;
  }
  status[0] = 0;
  return reinterpret_cast<int64_t>(sim_image.release());
}

// How many int64 values one buffer of the sim image holds.
extern "C" int64_t ultrasim_sim_image_size(int64_t handle, int64_t buffer) {
  const HostSimImage& sim_image = *reinterpret_cast<HostSimImage*>(handle);
  if (buffer == buffer_words) {
    return total_words(sim_image);
  }
  return static_cast<int64_t>(buffer_column(sim_image, buffer).size());
}

// One buffer copied into the caller's buffer; the words are written there and
// nowhere else, into a buffer that starts at zero. Returns 0, or -1 when the
// buffer is short of what `ultrasim_sim_image_size` reports.
extern "C" int64_t ultrasim_sim_image_read(int64_t handle, int64_t buffer,
                                           int64_t* out, int64_t capacity) {
  const HostSimImage& sim_image = *reinterpret_cast<HostSimImage*>(handle);
  if (buffer != buffer_words) {
    const Column values = buffer_column(sim_image, buffer);
    if (capacity < static_cast<int64_t>(values.size())) {
      return -1;
    }
    std::copy(values.begin(), values.end(), out);
    return 0;
  }
  if (capacity < total_words(sim_image)) {
    return -1;
  }
  for (const Piece& piece : sim_image.pieces) {
    if (piece.source) {
      piece.source->write(out + piece.offset);
    } else if (piece.value != 0) {
      std::fill(out + piece.offset, out + piece.offset + piece.count,
                piece.value);
    }
  }
  std::copy(sim_image.header.begin(), sim_image.header.end(), out);
  return 0;
}

extern "C" void ultrasim_sim_image_free(int64_t handle) {
  delete reinterpret_cast<HostSimImage*>(handle);
}

// One program cut by pod into `num_gpus` parts, a sim image a part, with the
// cut-link table and the least GPU count; `options` is one workload's block.
// Returns 0 on refusal, as `ultrasim_build_sim_image`.
extern "C" int64_t ultrasim_build_parts(int64_t lowering_handle,
                                        const int64_t* options,
                                        int64_t num_gpus, int64_t device_bytes,
                                        int64_t pin_bytes_per_gib,
                                        int64_t* status, uint8_t* error_text,
                                        int64_t error_capacity_bytes) {
  std::unique_ptr<Parts> parts;
  try {
    const Program program = read_program(lowering_handle, options);
    Options chosen;
    chosen.epoch_limit = options[0];
    chosen.profile = options[1] != 0;
    chosen.normal = options[2] != 0;
    std::copy(options + option_words - modules_most, options + option_words,
              chosen.state_words);
    chosen.pin_bytes_per_gib = pin_bytes_per_gib;
    parts = build_parts(program, chosen, num_gpus, device_bytes);
  } catch (const Refusal& refusal) {
    report(refusal, status, error_text, error_capacity_bytes);
    return 0;
  }
  status[0] = 0;
  return reinterpret_cast<int64_t>(parts.release());
}

// The parts' columns, by number: 0 the cut links, 1 a node's part, 2 spines, 3
// counts, 4 a part's bytes, 5 the scalars.
static const Column& parts_column(int64_t handle, int64_t what) {
  const Parts& parts = *reinterpret_cast<Parts*>(handle);
  const Column* columns[] = {&parts.cut_links,  &parts.node_part,
                             &parts.spine,      &parts.counts,
                             &parts.part_bytes, &parts.scalars};
  return *columns[what];
}

extern "C" int64_t ultrasim_parts_size(int64_t handle, int64_t what) {
  return static_cast<int64_t>(parts_column(handle, what).size());
}

extern "C" int64_t ultrasim_parts_read(int64_t handle, int64_t what,
                                       int64_t* out, int64_t capacity) {
  const Column& values = parts_column(handle, what);
  if (capacity < static_cast<int64_t>(values.size())) {
    return -1;
  }
  std::copy(values.begin(), values.end(), out);
  return 0;
}

// Part `part`'s sim image, read as `ultrasim_sim_image_size` and
// `ultrasim_sim_image_read` read one; the parts own it.
extern "C" int64_t ultrasim_parts_sim_image(int64_t handle, int64_t part) {
  return reinterpret_cast<int64_t>(
      reinterpret_cast<Parts*>(handle)->sim_images.at(part).get());
}

extern "C" void ultrasim_parts_free(int64_t handle) {
  delete reinterpret_cast<Parts*>(handle);
}
