// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The layout `layout.h` declares, described to Python once: one line a fact,
// its fields separated by tabs, which `library.layout` decodes. Python declares
// no layout of its own.
//
// Built out of band by `python -m ultrasim.build` and reached through ctypes.

#include "../kernel/layout.h"

#include <cstring>
#include <string>

namespace {

using namespace mega::described;

void line(std::string& text, std::initializer_list<std::string> fields) {
  const char* separator = "";
  for (const std::string& field : fields) {
    text += separator;
    text += field;
    separator = "\t";
  }
  text += "\n";
}

// A record's field as Python spells it: `name`, `name[extent]`, `name:Record`
// or both.
std::string field_text(const Field& field) {
  std::string text = field.name;
  if (field.extent != 0) {
    text += "[" + std::to_string(field.extent) + "]";
  }
  if (field.record[0] != 0) {
    text += ":";
    text += field.record;
  }
  return text;
}

std::string description() {
  std::string text;
  for (const Scalar& scalar : scalars) {
    line(text, {"scalar", scalar.name, std::to_string(scalar.value)});
  }
  for (const Scalar& failure : failures) {
    line(text, {"failure", failure.name, std::to_string(failure.value)});
  }
  for (const Field& field : header_fields) {
    line(text, {"header", field.name});
  }
  line(text, {"header_view", header_view, header_symbol});
  for (const Record& record : records) {
    line(text, {"record", record.name, std::to_string(record.words),
                std::to_string(record.shipped_fields)});
    for (size_t index = 0; index < record.count; ++index) {
      line(text, {"field", record.name, field_text(record.fields[index])});
    }
  }
  for (const Layer& layer : layers) {
    line(text, {"layer", layer.name, layer.path, layer.symbol});
    for (size_t index = 0; index < layer.count; ++index) {
      const Section& section = layer.sections[index];
      line(text, {"section", layer.name, section.name, section.element,
                  section.unit});
    }
  }
  for (const char* path : debug_only_sections) {
    line(text, {"debug_only", path});
  }
  return text;
}

}  // namespace

// The description's bytes into `out`. Returns its length, and writes only where
// `capacity` holds all of it, so a caller asks with nothing first and then with
// that length.
extern "C" int64_t ultrasim_layout_describe(uint8_t* out, int64_t capacity) {
  static const std::string text = description();
  const int64_t length = static_cast<int64_t>(text.size());
  if (out != nullptr && capacity >= length) {
    std::memcpy(out, text.data(), text.size());
  }
  return length;
}
