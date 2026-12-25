// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// `_pybind_bindings`, UltraSim's one pybind11 extension: an `OpGraph` read as
// objects (the graph `decode_op_graph` accepts), the conversion of Chakra
// traces to a stream, a declared topology, the ns-3 scenario export, and the
// frontend's size DAG in the submodule `symbolic_dag`. A report and a test read
// an `OpGraph` through it, so both read what the lowering reads.
//
// Built by `pybind_bindings_build.py` as an extension of the Python that
// builds it; it is no part of `libmsk.so`.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine.h"

namespace py = pybind11;

// `topology_declaration.cc`'s, `ns3_export.cc`'s and `symbolic_dag.cc`'s own
// registrations.
void bind_topology(py::module_& module);
void bind_ns3_export(py::module_& module);
void bind_symbolic_dag(py::module_& module);

namespace {

// One operation of a rank. The fields of the other actions are None.
struct OperationView {
  std::string name;
  int64_t hardware_kind = 0;
  int64_t lane = 0;
  std::string action;
  std::vector<int64_t> after;
  std::optional<int64_t> duration_ns;
  std::optional<int64_t> collective;
  std::optional<int64_t> message;
  std::vector<int64_t> launches;
  std::optional<int64_t> launch_latency_ns;
};

const char* action_name(int64_t action) {
  switch (action) {
    case ACTION_COMPUTE:
      return "compute";
    case ACTION_COLLECTIVE:
      return "collective";
    case ACTION_WAIT:
      return "wait";
    case ACTION_SEND:
      return "send";
    default:
      return "receive";
  }
}

// A decoded graph and the bytes it was decoded from, which its names point
// into.
class OpGraphView {
 public:
  explicit OpGraphView(const py::buffer& stream) {
    const py::buffer_info info = stream.request();
    if (info.itemsize != 1) {
      throw py::value_error("an OpGraph stream is a buffer of bytes");
    }
    bytes_.assign(static_cast<const char*>(info.ptr),
                  static_cast<size_t>(info.size));
    Failure failure;
    if (!decode_op_graph(reinterpret_cast<const uint8_t*>(bytes_.data()),
                         static_cast<int64_t>(bytes_.size()), graph_,
                         &failure)) {
      throw py::value_error(failure.text);
    }
  }

  const OpGraph& graph() const { return graph_; }

  std::vector<OperationView> operations(int64_t rank) const {
    check_rank(rank);
    const int64_t begin = graph_.rank_offsets[static_cast<size_t>(rank)];
    const int64_t end = graph_.rank_offsets[static_cast<size_t>(rank) + 1];
    std::vector<OperationView> views;
    views.reserve(static_cast<size_t>(end - begin));
    for (int64_t index = begin; index < end; ++index) {
      const OpGraphOperation& operation =
          graph_.operations[static_cast<size_t>(index)];
      OperationView view;
      view.name = graph_.name(operation);
      view.hardware_kind = operation.hardware_kind;
      view.lane = operation.lane;
      view.action = action_name(operation.action);
      view.after.assign(graph_.after.begin() + operation.after_begin,
                        graph_.after.begin() + operation.after_end);
      view.launches.assign(graph_.waited.begin() + operation.waited_begin,
                           graph_.waited.begin() + operation.waited_end);
      if (operation.action == ACTION_COMPUTE) {
        view.duration_ns = operation.value;
      } else if (operation.action == ACTION_COLLECTIVE) {
        view.collective = operation.value;
      } else if (operation.action == ACTION_SEND ||
                 operation.action == ACTION_RECEIVE) {
        view.message = operation.value;
      }
      view.launch_latency_ns = operation.launch_latency_ns;
      views.push_back(std::move(view));
    }
    return views;
  }

  // The sum of the rank's compute durations on GPU lanes: its kernels' time,
  // without the host's.
  int64_t gpu_compute_ns(int64_t rank) const {
    check_rank(rank);
    int64_t total = 0;
    for (int64_t index = graph_.rank_offsets[static_cast<size_t>(rank)];
         index < graph_.rank_offsets[static_cast<size_t>(rank) + 1]; ++index) {
      const OpGraphOperation& operation =
          graph_.operations[static_cast<size_t>(index)];
      if (operation.action == ACTION_COMPUTE &&
          operation.hardware_kind == HARDWARE_GPU) {
        total += operation.value;
      }
    }
    return total;
  }

 private:
  void check_rank(int64_t rank) const {
    if (rank < 0 || rank >= graph_.rank_count) {
      throw py::index_error("rank " + std::to_string(rank) + " of " +
                            std::to_string(graph_.rank_count));
    }
  }

  std::string bytes_;
  OpGraph graph_;
};

// Rank r's Chakra ET bytes are `traces[r]`. The conversion holds no Python
// object, so the other threads of a sweep run while it works.
py::bytes convert_chakra(const std::vector<std::string>& traces) {
  std::string blob;
  std::vector<int64_t> rank_offsets{0};
  for (const std::string& trace : traces) {
    blob += trace;
    rank_offsets.push_back(static_cast<int64_t>(blob.size()));
  }
  std::string stream;
  Failure failure;
  bool converted = false;
  {
    py::gil_scoped_release release;
    converted = convert_chakra_traces(
        reinterpret_cast<const uint8_t*>(blob.data()), rank_offsets.data(),
        static_cast<int64_t>(traces.size()), &stream, &failure);
  }
  if (converted) {
    return py::bytes(stream);
  }
  if (failure.kind == RAISE_VALUE_ERROR) {
    throw py::value_error(failure.text);
  }
  const py::object program_error =
      py::module_::import("ultrasim.engine.lowering.program_types")
          .attr("ProgramError");
  PyErr_SetString(program_error.ptr(), failure.text.c_str());
  throw py::error_already_set();
}

}  // namespace

PYBIND11_MODULE(_pybind_bindings, module) {
  module.doc() = "UltraSim's C++ objects in Python.";
  bind_topology(module);
  bind_ns3_export(module);
  py::module_ symbolic_dag = module.def_submodule(
      "symbolic_dag",
      "The size DAG of ultrasim.frontend.symbolic and its evaluation over a "
      "symbol domain.");
  bind_symbolic_dag(symbolic_dag);
  module.def("convert_chakra", &convert_chakra, py::arg("traces"));

  py::class_<OpGraphCollective>(module, "Collective")
      .def_readonly("kind", &OpGraphCollective::kind)
      .def_readonly("bytes", &OpGraphCollective::bytes)
      .def_readonly("group", &OpGraphCollective::group)
      .def_readonly("root", &OpGraphCollective::root)
      .def_readonly("split_bytes", &OpGraphCollective::split_bytes)
      .def_readonly("uses_vllm_all_reduce",
                    &OpGraphCollective::uses_vllm_all_reduce)
      .def_readonly("custom_input_copy_ns",
                    &OpGraphCollective::custom_input_copy_ns);

  py::class_<OpGraphMessage>(module, "Message")
      .def_readonly("source", &OpGraphMessage::source)
      .def_readonly("destination", &OpGraphMessage::destination)
      .def_readonly("bytes", &OpGraphMessage::bytes);

  py::class_<OperationView>(module, "Operation")
      .def_readonly("name", &OperationView::name)
      .def_readonly("hardware_kind", &OperationView::hardware_kind)
      .def_readonly("lane", &OperationView::lane)
      .def_readonly("action", &OperationView::action)
      .def_readonly("after", &OperationView::after)
      .def_readonly("duration_ns", &OperationView::duration_ns)
      .def_readonly("collective", &OperationView::collective)
      .def_readonly("message", &OperationView::message)
      .def_readonly("launches", &OperationView::launches)
      .def_readonly("launch_latency_ns", &OperationView::launch_latency_ns);

  py::class_<OpGraphView>(module, "OpGraph")
      .def(py::init<const py::buffer&>(), py::arg("stream"))
      .def_property_readonly(
          "rank_count",
          [](const OpGraphView& view) { return view.graph().rank_count; })
      .def_property_readonly(
          "groups", [](const OpGraphView& view) { return view.graph().groups; })
      .def_property_readonly(
          "collectives",
          [](const OpGraphView& view) { return view.graph().collectives; })
      .def_property_readonly(
          "messages",
          [](const OpGraphView& view) { return view.graph().messages; })
      .def("operations", &OpGraphView::operations, py::arg("rank"))
      .def("gpu_compute_ns", &OpGraphView::gpu_compute_ns, py::arg("rank"));
}
