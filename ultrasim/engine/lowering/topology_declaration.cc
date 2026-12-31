// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The declaration read: a builder's parameters or a machine document's bytes
// go in; the fabric's columns, the rank placement and the canonical machine
// document come out. A declared node or link is visited here and nowhere else.
//
// Built out of band by `python -m ultrasim.build` and reached through ctypes.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <tuple>

#include "engine.h"

namespace py = pybind11;

namespace {

constexpr int64_t TOPOLOGY_EXPLICIT = 0;
constexpr int64_t TOPOLOGY_SINGLE_SWITCH = 1;
constexpr int64_t TOPOLOGY_CLOS = 2;
constexpr int64_t TOPOLOGY_DOCUMENT = 3;

// One declared element, in the fields `PhysicalNode` and `PhysicalLink` name.
struct DeclaredNode {
  int64_t id = 0;
  std::string type;
  int64_t server = 0;
  bool has_server = false;
};

struct DeclaredLink {
  int64_t source = 0;
  int64_t destination = 0;
  std::string kind;
  std::string bandwidth;
  std::string latency;
};

struct Declaration {
  std::vector<DeclaredNode> nodes;
  std::vector<int64_t> switch_ids;
  std::vector<DeclaredLink> links;
};

// The net devices `device_protocol` declares and the link kind that carries the
// scale-up tier. The vocabulary is the caller's, so a node type added there
// needs no second list.
struct Vocabulary {
  std::vector<std::string> node_types;
  std::vector<int64_t> kinds;
  std::vector<int64_t> does_mark_ecn, does_send_pfc, can_be_spine;
  std::string scale_up_link_kind;

  bool lookup_device(const std::string& type, int64_t* kind,
                     int64_t* does_mark_ecn_out, int64_t* does_send_pfc_out,
                     int64_t* can_be_spine_out) const {
    for (size_t index = 0; index < node_types.size(); ++index) {
      if (node_types[index] == type) {
        *kind = kinds[index];
        *does_mark_ecn_out = does_mark_ecn[index];
        *does_send_pfc_out = does_send_pfc[index];
        *can_be_spine_out = can_be_spine[index];
        return true;
      }
    }
    return false;
  }

  std::string expected() const {
    std::vector<std::string> names = node_types;
    std::sort(names.begin(), names.end());
    std::string text = "[";
    for (size_t index = 0; index < names.size(); ++index) {
      text += quoted(names[index]);
      if (index + 1 < names.size()) {
        text += ", ";
      }
    }
    return text + "]";
  }
};

// The declaration as the columns the fabric is lowered from, beside the
// canonical machine document the declaration's provenance is taken over.
struct TopologyLowering {
  Failure failure;
  std::string text;
  std::vector<int64_t> link_source_id, link_destination_id, link_bandwidth;
  std::vector<int64_t> link_wire_delay_ns, link_scale_up;
  std::vector<int64_t> node_id, node_kind;
  std::vector<int64_t> does_node_mark_ecn, does_node_send_pfc;
  std::vector<int64_t> can_node_be_spine;
  std::vector<int64_t> switch_ids, gpu_ids, gpu_servers;

  bool refuse(std::string message) {
    failure.kind = RAISE_VALUE_ERROR;
    failure.text = std::move(message);
    return false;
  }
};

// --- the machine document
// ---------------------------------------------------------

struct JsonValue {
  enum Kind { NONE, BOOLEAN, INTEGER, REAL, STRING, ARRAY, OBJECT };
  Kind kind = NONE;
  int64_t integer = 0;
  std::string text;
  std::vector<JsonValue> items;
  std::vector<std::pair<std::string, JsonValue>> members;

  const JsonValue* member(const char* name) const {
    for (const auto& entry : members) {
      if (entry.first == name) {
        return &entry.second;
      }
    }
    return nullptr;
  }
};

class JsonReader {
 public:
  JsonReader(const char* data, size_t size) : data_(data), size_(size) {}

  bool document(JsonValue* value) {
    if (!parse(value)) {
      return false;
    }
    skip();
    return at_ == size_;
  }

 private:
  void skip() {
    while (at_ < size_ &&
           std::isspace(static_cast<unsigned char>(data_[at_]))) {
      ++at_;
    }
  }

  bool literal(const char* text, JsonValue::Kind kind, int64_t integer,
               JsonValue* value) {
    const size_t length = std::strlen(text);
    if (size_ - at_ < length || std::memcmp(data_ + at_, text, length) != 0) {
      return false;
    }
    at_ += length;
    value->kind = kind;
    value->integer = integer;
    return true;
  }

  void append_utf8(uint32_t code, std::string* out) {
    if (code < 0x80) {
      out->push_back(static_cast<char>(code));
    } else if (code < 0x800) {
      out->push_back(static_cast<char>(0xC0 | (code >> 6)));
      out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
      out->push_back(static_cast<char>(0xE0 | (code >> 12)));
      out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
      out->push_back(static_cast<char>(0xF0 | (code >> 18)));
      out->push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out->push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }

  bool hex4(uint32_t* code) {
    if (size_ - at_ < 4) {
      return false;
    }
    uint32_t value = 0;
    for (int index = 0; index < 4; ++index) {
      const char digit = data_[at_ + index];
      value <<= 4;
      if (digit >= '0' && digit <= '9') {
        value |= static_cast<uint32_t>(digit - '0');
      } else if (digit >= 'a' && digit <= 'f') {
        value |= static_cast<uint32_t>(digit - 'a' + 10);
      } else if (digit >= 'A' && digit <= 'F') {
        value |= static_cast<uint32_t>(digit - 'A' + 10);
      } else {
        return false;
      }
    }
    at_ += 4;
    *code = value;
    return true;
  }

  bool string(std::string* out) {
    ++at_;
    out->clear();
    while (at_ < size_) {
      const char byte = data_[at_++];
      if (byte == '"') {
        return true;
      }
      if (byte != '\\') {
        out->push_back(byte);
        continue;
      }
      if (at_ >= size_) {
        return false;
      }
      const char escape = data_[at_++];
      switch (escape) {
        case '"':
          out->push_back('"');
          break;
        case '\\':
          out->push_back('\\');
          break;
        case '/':
          out->push_back('/');
          break;
        case 'b':
          out->push_back('\b');
          break;
        case 'f':
          out->push_back('\f');
          break;
        case 'n':
          out->push_back('\n');
          break;
        case 'r':
          out->push_back('\r');
          break;
        case 't':
          out->push_back('\t');
          break;
        case 'u': {
          uint32_t code = 0;
          if (!hex4(&code)) {
            return false;
          }
          if (code >= 0xD800 && code < 0xDC00 && size_ - at_ >= 6 &&
              data_[at_] == '\\' && data_[at_ + 1] == 'u') {
            const size_t mark = at_;
            at_ += 2;
            uint32_t low = 0;
            if (hex4(&low) && low >= 0xDC00 && low < 0xE000) {
              code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            } else {
              at_ = mark;
            }
          }
          append_utf8(code, out);
          break;
        }
        default:
          return false;
      }
    }
    return false;
  }

  bool number(JsonValue* value) {
    const size_t begin = at_;
    bool real = false;
    if (at_ < size_ && (data_[at_] == '-' || data_[at_] == '+')) {
      ++at_;
    }
    while (at_ < size_) {
      const char byte = data_[at_];
      if (byte >= '0' && byte <= '9') {
        ++at_;
        continue;
      }
      if (byte == '.' || byte == 'e' || byte == 'E' || byte == '+' ||
          byte == '-') {
        real = true;
        ++at_;
        continue;
      }
      break;
    }
    if (at_ == begin) {
      return false;
    }
    const std::string text(data_ + begin, at_ - begin);
    value->kind = real ? JsonValue::REAL : JsonValue::INTEGER;
    value->text = text;
    if (!real) {
      value->integer = std::strtoll(text.c_str(), nullptr, 10);
    }
    return true;
  }

  bool array(JsonValue* value) {
    value->kind = JsonValue::ARRAY;
    ++at_;
    skip();
    if (at_ < size_ && data_[at_] == ']') {
      ++at_;
      return true;
    }
    while (true) {
      JsonValue item;
      if (!parse(&item)) {
        return false;
      }
      value->items.push_back(std::move(item));
      skip();
      if (at_ < size_ && data_[at_] == ',') {
        ++at_;
        continue;
      }
      if (at_ < size_ && data_[at_] == ']') {
        ++at_;
        return true;
      }
      return false;
    }
  }

  bool object(JsonValue* value) {
    value->kind = JsonValue::OBJECT;
    ++at_;
    skip();
    if (at_ < size_ && data_[at_] == '}') {
      ++at_;
      return true;
    }
    while (true) {
      skip();
      if (at_ >= size_ || data_[at_] != '"') {
        return false;
      }
      std::string name;
      if (!string(&name)) {
        return false;
      }
      skip();
      if (at_ >= size_ || data_[at_] != ':') {
        return false;
      }
      ++at_;
      JsonValue item;
      if (!parse(&item)) {
        return false;
      }
      value->members.emplace_back(std::move(name), std::move(item));
      skip();
      if (at_ < size_ && data_[at_] == ',') {
        ++at_;
        continue;
      }
      if (at_ < size_ && data_[at_] == '}') {
        ++at_;
        return true;
      }
      return false;
    }
  }

  bool parse(JsonValue* value) {
    skip();
    if (at_ >= size_) {
      return false;
    }
    const char head = data_[at_];
    if (head == '{') {
      return object(value);
    }
    if (head == '[') {
      return array(value);
    }
    if (head == '"') {
      value->kind = JsonValue::STRING;
      return string(&value->text);
    }
    if (head == 't') {
      return literal("true", JsonValue::BOOLEAN, 1, value);
    }
    if (head == 'f') {
      return literal("false", JsonValue::BOOLEAN, 0, value);
    }
    if (head == 'n') {
      return literal("null", JsonValue::NONE, 0, value);
    }
    return number(value);
  }

  const char* data_;
  size_t size_;
  size_t at_ = 0;
};

void write_json_string(std::string& out, const std::string& text) {
  out += '"';
  for (const char letter : text) {
    const unsigned char byte = static_cast<unsigned char>(letter);
    switch (byte) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (byte < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", byte);
          out += buffer;
        } else {
          out += letter;
        }
    }
  }
  out += '"';
}

// A machine document carrying this topology and no accelerator, with the keys
// sorted the way `json.dumps(sort_keys=True, separators=(",", ":"))` sorts
// them.
std::string canonical_document(const Declaration& declaration) {
  std::string out = "{\"topology\":{\"links\":[";
  for (size_t index = 0; index < declaration.links.size(); ++index) {
    const DeclaredLink& link = declaration.links[index];
    if (index) {
      out += ',';
    }
    out += "{\"bandwidth\":";
    write_json_string(out, link.bandwidth);
    out += ",\"dst\":" + std::to_string(link.destination) + ",\"kind\":";
    write_json_string(out, link.kind);
    out += ",\"latency\":";
    write_json_string(out, link.latency);
    out += ",\"src\":" + std::to_string(link.source) + "}";
  }
  out += "],\"nodes\":[";
  for (size_t index = 0; index < declaration.nodes.size(); ++index) {
    const DeclaredNode& node = declaration.nodes[index];
    if (index) {
      out += ',';
    }
    out += "{\"id\":" + std::to_string(node.id);
    if (node.has_server) {
      out += ",\"server\":" + std::to_string(node.server);
    }
    out += ",\"type\":";
    write_json_string(out, node.type);
    out += "}";
  }
  out += "],\"switch_ids\":[";
  for (size_t index = 0; index < declaration.switch_ids.size(); ++index) {
    if (index) {
      out += ',';
    }
    out += std::to_string(declaration.switch_ids[index]);
  }
  return out + "]}}";
}

bool read_document(TopologyLowering& out, const std::string& text,
                   Declaration* declaration) {
  JsonValue document;
  JsonReader reader(text.data(), text.size());
  if (!reader.document(&document) || document.kind != JsonValue::OBJECT) {
    return out.refuse("machine document must be a JSON object");
  }
  const JsonValue* topology = document.member("topology");
  if (topology == nullptr || topology->kind != JsonValue::OBJECT) {
    return out.refuse("topology must be an object");
  }
  if (document.member("collective_efficiency") != nullptr) {
    return out.refuse(
        "collective_efficiency is not a machine document section: no measured "
        "collective time is an input");
  }
  const JsonValue* nodes = topology->member("nodes");
  const JsonValue* switch_ids = topology->member("switch_ids");
  const JsonValue* links = topology->member("links");
  if (nodes == nullptr || nodes->kind != JsonValue::ARRAY) {
    return out.refuse("nodes must be an array");
  }
  if (switch_ids == nullptr || switch_ids->kind != JsonValue::ARRAY) {
    return out.refuse("switch_ids must be an array");
  }
  if (links == nullptr || links->kind != JsonValue::ARRAY) {
    return out.refuse("links must be an array");
  }
  for (const JsonValue& entry : nodes->items) {
    if (entry.kind != JsonValue::OBJECT) {
      return out.refuse("node must be an object");
    }
    const JsonValue* id = entry.member("id");
    const JsonValue* type = entry.member("type");
    const JsonValue* server = entry.member("server");
    if (id == nullptr || id->kind != JsonValue::INTEGER) {
      return out.refuse("id must be an integer");
    }
    if (type == nullptr || type->kind != JsonValue::STRING) {
      return out.refuse("type must be a string");
    }
    DeclaredNode node;
    node.id = id->integer;
    node.type = type->text;
    if (server != nullptr && server->kind != JsonValue::NONE) {
      if (server->kind != JsonValue::INTEGER) {
        return out.refuse("server must be an integer");
      }
      node.server = server->integer;
      node.has_server = true;
    }
    declaration->nodes.push_back(std::move(node));
  }
  for (const JsonValue& entry : switch_ids->items) {
    if (entry.kind != JsonValue::INTEGER) {
      return out.refuse("switch id must be an integer");
    }
    declaration->switch_ids.push_back(entry.integer);
  }
  for (const JsonValue& entry : links->items) {
    if (entry.kind != JsonValue::OBJECT) {
      return out.refuse("link must be an object");
    }
    const JsonValue* source = entry.member("src");
    const JsonValue* destination = entry.member("dst");
    if (source == nullptr || source->kind != JsonValue::INTEGER) {
      return out.refuse("src must be an integer");
    }
    if (destination == nullptr || destination->kind != JsonValue::INTEGER) {
      return out.refuse("dst must be an integer");
    }
    DeclaredLink link;
    link.source = source->integer;
    link.destination = destination->integer;
    const char* const names[3] = {"kind", "bandwidth", "latency"};
    std::string* fields[3] = {&link.kind, &link.bandwidth, &link.latency};
    for (int index = 0; index < 3; ++index) {
      const JsonValue* field = entry.member(names[index]);
      if (field == nullptr || field->kind != JsonValue::STRING) {
        return out.refuse(std::string(names[index]) + " must be a string");
      }
      *fields[index] = field->text;
    }
    declaration->links.push_back(std::move(link));
  }
  return true;
}

// --- the declared units
// -----------------------------------------------------------

bool scaled_value(const std::string& text, const char* const* units,
                  const double* scales, int unit_count, double* value) {
  size_t at = 0;
  while (at < text.size() &&
         std::isspace(static_cast<unsigned char>(text[at]))) {
    ++at;
  }
  const size_t begin = at;
  while (at < text.size() &&
         std::isdigit(static_cast<unsigned char>(text[at]))) {
    ++at;
  }
  if (at == begin) {
    return false;
  }
  if (at < text.size() && text[at] == '.') {
    ++at;
    const size_t fraction = at;
    while (at < text.size() &&
           std::isdigit(static_cast<unsigned char>(text[at]))) {
      ++at;
    }
    if (at == fraction) {
      return false;
    }
  }
  const std::string mantissa = text.substr(begin, at - begin);
  while (at < text.size() &&
         std::isspace(static_cast<unsigned char>(text[at]))) {
    ++at;
  }
  for (int index = 0; index < unit_count; ++index) {
    const std::string unit = units[index];
    if (text.compare(at, unit.size(), unit) != 0) {
      continue;
    }
    size_t tail = at + unit.size();
    while (tail < text.size() &&
           std::isspace(static_cast<unsigned char>(text[tail]))) {
      ++tail;
    }
    if (tail != text.size()) {
      continue;
    }
    *value = std::strtod(mantissa.c_str(), nullptr) * scales[index];
    return true;
  }
  return false;
}

bool data_rate_bits_per_second(const std::string& text, double* value) {
  static const char* const units[4] = {"Kbps", "Mbps", "Gbps", "Tbps"};
  static const double scales[4] = {1e3, 1e6, 1e9, 1e12};
  return scaled_value(text, units, scales, 4, value);
}

bool time_nanoseconds(const std::string& text, double* value) {
  static const char* const units[4] = {"ns", "us", "ms", "s"};
  static const double scales[4] = {1.0, 1e3, 1e6, 1e9};
  return scaled_value(text, units, scales, 4, value);
}

bool exact_integer(TopologyLowering& out, const char* name, double value,
                   int64_t* integer) {
  *integer = static_cast<int64_t>(value);
  if (static_cast<double>(*integer) == value) {
    return true;
  }
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  return out.refuse(std::string(name) + " must resolve to an integer, got " +
                    buffer);
}

// --- the builders
// -----------------------------------------------------------------

// One cell of a fixed-width string table, which is how a caller's own declared
// elements reach here: `numpy` writes each field NUL-padded to the table's
// widest.
std::string table_cell(const uint8_t* table, int64_t width, int64_t fields,
                       int64_t row, int64_t field) {
  const uint8_t* at = table + (row * fields + field) * width;
  int64_t length = 0;
  while (length < width && at[length] != 0) {
    ++length;
  }
  return std::string(reinterpret_cast<const char*>(at),
                     static_cast<size_t>(length));
}

bool parse_integer(const std::string& text, int64_t* value) {
  if (text.empty()) {
    return false;
  }
  size_t at = (text[0] == '-' || text[0] == '+') ? 1 : 0;
  if (at >= text.size()) {
    return false;
  }
  for (size_t index = at; index < text.size(); ++index) {
    if (!std::isdigit(static_cast<unsigned char>(text[index]))) {
      return false;
    }
  }
  *value = std::strtoll(text.c_str(), nullptr, 10);
  return true;
}

struct TextTable {
  const uint8_t* data = nullptr;
  int64_t rows = 0;
  int64_t fields = 0;
  int64_t width = 0;

  std::string cell(int64_t row, int64_t field) const {
    return table_cell(data, width, fields, row, field);
  }
};

bool build_explicit(TopologyLowering& out, const TextTable& nodes,
                    const TextTable& links, const int64_t* switch_ids,
                    int64_t switch_count, Declaration* declaration) {
  for (int64_t row = 0; row < nodes.rows; ++row) {
    DeclaredNode node;
    if (!parse_integer(nodes.cell(row, 0), &node.id)) {
      return out.refuse("node id must be an integer");
    }
    node.type = nodes.cell(row, 1);
    const std::string server = nodes.cell(row, 2);
    if (!server.empty() && server != "None") {
      if (!parse_integer(server, &node.server)) {
        return out.refuse("server must be an integer");
      }
      node.has_server = true;
    }
    declaration->nodes.push_back(std::move(node));
  }
  declaration->switch_ids.assign(switch_ids, switch_ids + switch_count);
  for (int64_t row = 0; row < links.rows; ++row) {
    DeclaredLink link;
    if (!parse_integer(links.cell(row, 0), &link.source)) {
      return out.refuse("link src must be an integer");
    }
    if (!parse_integer(links.cell(row, 1), &link.destination)) {
      return out.refuse("link dst must be an integer");
    }
    link.kind = links.cell(row, 2);
    link.bandwidth = links.cell(row, 3);
    link.latency = links.cell(row, 4);
    declaration->links.push_back(std::move(link));
  }
  return true;
}

bool build_single_switch(TopologyLowering& out, int64_t rank_count,
                         const std::string& bandwidth,
                         const std::string& latency, Declaration* declaration) {
  if (rank_count <= 0) {
    return out.refuse("rank_count must be positive");
  }
  const int64_t switch_id = rank_count;
  for (int64_t rank = 0; rank < rank_count; ++rank) {
    DeclaredNode node;
    node.id = rank;
    node.type = "gpu";
    node.server = 0;
    node.has_server = true;
    declaration->nodes.push_back(std::move(node));
    DeclaredLink link;
    link.source = rank;
    link.destination = switch_id;
    link.kind = "gpu-leaf";
    link.bandwidth = bandwidth;
    link.latency = latency;
    declaration->links.push_back(std::move(link));
  }
  DeclaredNode leaf;
  leaf.id = switch_id;
  leaf.type = "leaf_switch";
  declaration->nodes.push_back(std::move(leaf));
  declaration->switch_ids.push_back(switch_id);
  return true;
}

bool build_clos(TopologyLowering& out, int64_t spine_count,
                const std::vector<int64_t>& ranks_per_leaf,
                const std::string* wires, Declaration* declaration) {
  if (ranks_per_leaf.empty()) {
    return out.refuse("ranks_per_leaf must not be empty");
  }
  int64_t rank_count = 0;
  for (const int64_t count : ranks_per_leaf) {
    if (count <= 0) {
      return out.refuse("ranks_per_leaf entry must be positive");
    }
    rank_count += count;
  }
  if (spine_count <= 0) {
    return out.refuse("spine_count must be positive");
  }
  const int64_t leaf_count = static_cast<int64_t>(ranks_per_leaf.size());
  const int64_t first_leaf = rank_count;
  const int64_t first_spine = first_leaf + leaf_count;

  int64_t rank = 0;
  for (int64_t server = 0; server < leaf_count; ++server) {
    for (int64_t index = 0; index < ranks_per_leaf[static_cast<size_t>(server)];
         ++index) {
      DeclaredNode node;
      node.id = rank;
      node.type = "gpu";
      node.server = server;
      node.has_server = true;
      declaration->nodes.push_back(std::move(node));
      DeclaredLink link;
      link.source = rank;
      link.destination = first_leaf + server;
      link.kind = "gpu-leaf";
      link.bandwidth = wires[0];
      link.latency = wires[1];
      declaration->links.push_back(std::move(link));
      ++rank;
    }
  }
  for (int64_t leaf = 0; leaf < leaf_count; ++leaf) {
    DeclaredNode node;
    node.id = first_leaf + leaf;
    node.type = "leaf_switch";
    declaration->nodes.push_back(std::move(node));
  }
  for (int64_t spine = 0; spine < spine_count; ++spine) {
    DeclaredNode node;
    node.id = first_spine + spine;
    node.type = "spine_switch";
    declaration->nodes.push_back(std::move(node));
  }
  for (int64_t leaf = 0; leaf < leaf_count; ++leaf) {
    for (int64_t spine = 0; spine < spine_count; ++spine) {
      DeclaredLink link;
      link.source = first_leaf + leaf;
      link.destination = first_spine + spine;
      link.kind = "leaf-spine";
      link.bandwidth = wires[2];
      link.latency = wires[3];
      declaration->links.push_back(std::move(link));
    }
  }
  for (int64_t leaf = 0; leaf < leaf_count; ++leaf) {
    declaration->switch_ids.push_back(first_leaf + leaf);
  }
  for (int64_t spine = 0; spine < spine_count; ++spine) {
    declaration->switch_ids.push_back(first_spine + spine);
  }
  return true;
}

// --- the validated declaration
// ----------------------------------------------------

// Every GPU pair no physical route joins, which is one traversal of the
// components rather than a search a pair: the pairs are enumerated only for the
// refusal that names them.
bool refuse_unreachable_gpu_pairs(
    TopologyLowering& out, const Declaration& declaration,
    const std::unordered_map<int64_t, int64_t>& slot_of_id,
    const std::vector<int64_t>& gpu_slots) {
  const size_t node_count = declaration.nodes.size();
  std::vector<std::vector<int64_t>> adjacency(node_count);
  for (const DeclaredLink& link : declaration.links) {
    const int64_t source = slot_of_id.at(link.source);
    const int64_t destination = slot_of_id.at(link.destination);
    adjacency[static_cast<size_t>(source)].push_back(destination);
    adjacency[static_cast<size_t>(destination)].push_back(source);
  }
  std::vector<int64_t> component(node_count, -1);
  int64_t next = 0;
  for (const int64_t source : gpu_slots) {
    if (component[static_cast<size_t>(source)] >= 0) {
      continue;
    }
    component[static_cast<size_t>(source)] = next;
    std::vector<int64_t> pending{source};
    for (size_t at = 0; at < pending.size(); ++at) {
      for (const int64_t neighbor :
           adjacency[static_cast<size_t>(pending[at])]) {
        if (component[static_cast<size_t>(neighbor)] >= 0) {
          continue;
        }
        component[static_cast<size_t>(neighbor)] = next;
        pending.push_back(neighbor);
      }
    }
    ++next;
  }
  int64_t first = component[static_cast<size_t>(gpu_slots[0])];
  bool split = false;
  for (const int64_t slot : gpu_slots) {
    split = split || component[static_cast<size_t>(slot)] != first;
  }
  if (!split) {
    return true;
  }
  int64_t unreachable = 0;
  std::string preview;
  for (const int64_t source : gpu_slots) {
    for (const int64_t destination : gpu_slots) {
      if (component[static_cast<size_t>(source)] ==
          component[static_cast<size_t>(destination)]) {
        continue;
      }
      if (unreachable < 8) {
        if (unreachable) {
          preview += ", ";
        }
        preview +=
            std::to_string(declaration.nodes[static_cast<size_t>(source)].id) +
            "->" +
            std::to_string(
                declaration.nodes[static_cast<size_t>(destination)].id);
      }
      ++unreachable;
    }
  }
  return out.refuse("physical topology has " + std::to_string(unreachable) +
                    " unreachable GPU rank pair(s): " + preview);
}

bool lower_declaration(TopologyLowering& out, const Declaration& declaration,
                       const Vocabulary& vocabulary) {
  if (declaration.nodes.empty()) {
    return out.refuse("physical topology must declare at least one node");
  }
  std::unordered_map<int64_t, int64_t> slot_of_id;
  std::vector<int64_t> gpu_slots;
  for (size_t slot = 0; slot < declaration.nodes.size(); ++slot) {
    const DeclaredNode& node = declaration.nodes[slot];
    if (!slot_of_id.emplace(node.id, static_cast<int64_t>(slot)).second) {
      return out.refuse("duplicate node id");
    }
    int64_t kind = 0;
    int64_t does_mark_ecn = 0;
    int64_t does_send_pfc = 0;
    int64_t can_be_spine = 0;
    if (!vocabulary.lookup_device(node.type, &kind, &does_mark_ecn,
                                  &does_send_pfc, &can_be_spine)) {
      return out.refuse("node type " + quoted(node.type) +
                        " declares no net device; expected one of " +
                        vocabulary.expected());
    }
    out.node_id.push_back(node.id);
    out.node_kind.push_back(kind);
    out.does_node_mark_ecn.push_back(does_mark_ecn);
    out.does_node_send_pfc.push_back(does_send_pfc);
    out.can_node_be_spine.push_back(can_be_spine);
    if (is_nic_kind(kind)) {
      gpu_slots.push_back(static_cast<int64_t>(slot));
    }
  }
  if (gpu_slots.empty()) {
    return out.refuse("physical topology must declare at least one GPU");
  }

  std::vector<int64_t> declared_switches;
  std::unordered_map<int64_t, int64_t> switch_seen;
  for (const int64_t switch_id : declaration.switch_ids) {
    if (!switch_seen.emplace(switch_id, 0).second) {
      return out.refuse("duplicate switch id");
    }
    if (slot_of_id.find(switch_id) == slot_of_id.end()) {
      return out.refuse("switch_ids contains an unknown node");
    }
    declared_switches.push_back(switch_id);
  }
  int64_t switch_nodes = 0;
  for (size_t slot = 0; slot < declaration.nodes.size(); ++slot) {
    const DeclaredNode& node = declaration.nodes[slot];
    if (is_nic_kind(out.node_kind[slot])) {
      continue;
    }
    ++switch_nodes;
    if (switch_seen.find(node.id) == switch_seen.end()) {
      return out.refuse(
          "switch_ids must list every switch node and no GPU nodes");
    }
  }
  if (switch_nodes != static_cast<int64_t>(declared_switches.size())) {
    return out.refuse(
        "switch_ids must list every switch node and no GPU nodes");
  }
  out.switch_ids = declared_switches;

  for (const DeclaredLink& link : declaration.links) {
    if (slot_of_id.find(link.source) == slot_of_id.end() ||
        slot_of_id.find(link.destination) == slot_of_id.end()) {
      return out.refuse("unknown endpoint");
    }
    double rate = 0;
    double delay = 0;
    if (!data_rate_bits_per_second(link.bandwidth, &rate)) {
      return out.refuse("invalid data rate " + quoted(link.bandwidth));
    }
    if (!time_nanoseconds(link.latency, &delay)) {
      return out.refuse("invalid time " + quoted(link.latency));
    }
    int64_t bandwidth = 0;
    int64_t wire_delay_ns = 0;
    if (!exact_integer(out, "link rate", rate, &bandwidth) ||
        !exact_integer(out, "wire delay", delay, &wire_delay_ns)) {
      return false;
    }
    out.link_source_id.push_back(link.source);
    out.link_destination_id.push_back(link.destination);
    out.link_bandwidth.push_back(bandwidth);
    out.link_wire_delay_ns.push_back(wire_delay_ns);
    out.link_scale_up.push_back(link.kind == vocabulary.scale_up_link_kind);
  }

  // Which server each rank sits on, in declaration order, which is rank order;
  // servers may hold unequal GPU counts.
  for (const int64_t slot : gpu_slots) {
    const DeclaredNode& node = declaration.nodes[static_cast<size_t>(slot)];
    if (!node.has_server) {
      return out.refuse("physical topology GPU nodes must declare a server");
    }
    out.gpu_ids.push_back(node.id);
    out.gpu_servers.push_back(node.server);
  }

  if (!refuse_unreachable_gpu_pairs(out, declaration, slot_of_id, gpu_slots)) {
    return false;
  }
  out.text = canonical_document(declaration);
  return true;
}

const std::vector<int64_t>* topology_section(const TopologyLowering& lowering,
                                             int64_t section) {
  switch (section) {
    case 0:
      return &lowering.link_source_id;
    case 1:
      return &lowering.link_destination_id;
    case 2:
      return &lowering.link_bandwidth;
    case 3:
      return &lowering.link_wire_delay_ns;
    case 4:
      return &lowering.link_scale_up;
    case 5:
      return &lowering.node_id;
    case 6:
      return &lowering.node_kind;
    case 7:
      return &lowering.does_node_mark_ecn;
    case 8:
      return &lowering.does_node_send_pfc;
    case 9:
      return &lowering.can_node_be_spine;
    case 10:
      return &lowering.switch_ids;
    case 11:
      return &lowering.gpu_ids;
    case 12:
      return &lowering.gpu_servers;
    default:
      return nullptr;
  }
}

using Bytes = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using Words = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
// A fixed-width string table: its bytes, rows, fields and field width.
using Table = std::tuple<Bytes, int64_t, int64_t, int64_t>;

// A builder's parameters or a machine document's bytes in; the fabric's columns
// and the canonical machine document out. `node_text` and `link_text` are the
// fixed-width string tables a caller's own declared elements arrive in, and
// `numbers` the declaration's integers: the switch ids for an explicit
// topology, the rank count for a single switch, and the spine count before the
// leaf populations for a Clos. `vocabulary` is the node type names' table (one
// field a row), four integers a type (its device number, then whether it marks
// ECN, sends PFC and can be a spine), and the scale-up link kind. A
// refused declaration is a `ValueError` carrying the refusal.
std::unique_ptr<TopologyLowering> create_topology(
    int64_t kind, const Words& declared, const std::string& source,
    const Table& node_text, const Table& link_text,
    const std::tuple<Bytes, int64_t, int64_t, Words, Bytes>& vocabulary_text) {
  const auto& [node_type_names, node_type_count, node_type_width,
               node_type_values, scale_up_kind] = vocabulary_text;
  if (node_type_values.size() < 4 * node_type_count) {
    throw py::value_error("a node type declares a number and three properties");
  }
  Vocabulary vocabulary;
  for (int64_t index = 0; index < node_type_count; ++index) {
    vocabulary.node_types.push_back(
        table_cell(node_type_names.data(), node_type_width, 1, index, 0));
    const int64_t* row = node_type_values.data() + 4 * index;
    vocabulary.kinds.push_back(row[0]);
    vocabulary.does_mark_ecn.push_back(row[1]);
    vocabulary.does_send_pfc.push_back(row[2]);
    vocabulary.can_be_spine.push_back(row[3]);
  }
  vocabulary.scale_up_link_kind.assign(
      reinterpret_cast<const char*>(scale_up_kind.data()),
      static_cast<size_t>(scale_up_kind.size()));

  const TextTable nodes{std::get<0>(node_text).data(), std::get<1>(node_text),
                        std::get<2>(node_text), std::get<3>(node_text)};
  const TextTable links{std::get<0>(link_text).data(), std::get<1>(link_text),
                        std::get<2>(link_text), std::get<3>(link_text)};
  const int64_t* numbers = declared.data();
  const int64_t number_count = declared.size();

  auto lowering = std::make_unique<TopologyLowering>();
  bool lowered = false;
  {
    py::gil_scoped_release release;
    Declaration declaration;
    bool built = lowering->refuse("unknown topology declaration");
    if (kind == TOPOLOGY_EXPLICIT) {
      built = build_explicit(*lowering, nodes, links, numbers, number_count,
                             &declaration);
    } else if (kind == TOPOLOGY_SINGLE_SWITCH && number_count == 1 &&
               links.rows == 1) {
      built = build_single_switch(*lowering, numbers[0], links.cell(0, 0),
                                  links.cell(0, 1), &declaration);
    } else if (kind == TOPOLOGY_CLOS && number_count >= 1 && links.rows == 1) {
      const std::vector<int64_t> ranks_per_leaf(numbers + 1,
                                                numbers + number_count);
      const std::string wires[4] = {links.cell(0, 0), links.cell(0, 1),
                                    links.cell(0, 2), links.cell(0, 3)};
      built = build_clos(*lowering, numbers[0], ranks_per_leaf, wires,
                         &declaration);
    } else if (kind == TOPOLOGY_DOCUMENT) {
      built = read_document(*lowering, source, &declaration);
    }
    lowered = built && lower_declaration(*lowering, declaration, vocabulary);
  }
  if (!lowered) {
    throw py::value_error(lowering->failure.text);
  }
  return lowering;
}

Words read_section(const TopologyLowering& lowering, int64_t section) {
  const std::vector<int64_t>* values = topology_section(lowering, section);
  if (values == nullptr) {
    throw py::index_error("the topology has no section " +
                          std::to_string(section));
  }
  Words out(static_cast<py::ssize_t>(values->size()));
  copy_words(out.mutable_data(), values->data(),
             static_cast<int64_t>(values->size()));
  return out;
}

}  // namespace

void bind_topology(py::module_& module) {
  py::class_<TopologyLowering>(module, "Topology")
      .def(py::init(&create_topology), py::arg("kind"), py::arg("numbers"),
           py::arg("source"), py::arg("node_text"), py::arg("link_text"),
           py::arg("vocabulary"))
      .def("section", &read_section, py::arg("section"))
      .def("document",
           [](const TopologyLowering& lowering) { return lowering.text; });
}
