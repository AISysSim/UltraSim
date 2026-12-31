# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""ctypes binding for `libmsk.so`, which `pip install` builds beside this file (`python -m
ultrasim.build` in a checkout); unlike the cubin nothing compiles it on demand. Nothing here loads
it at module scope, so importing needs no library; the sim image build and every simulation need
it, because the layout itself is read off it (`layout`).
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

LIBRARY = Path(__file__).with_name("libmsk.so")

_INT64_ARRAY = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_DOUBLE_ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_BYTE_ARRAY = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
_EMPTY_BYTES = np.empty(0, dtype=np.uint8)


@cache
def _library():
    return ctypes.CDLL(str(LIBRARY))


@cache
def _lower_workload_entry():
    library = _library()
    function = library.ultrasim_lower_workload
    function.restype = ctypes.c_int64
    function.argtypes = [
        _BYTE_ARRAY,  # op_graph
        ctypes.c_int64,  # op_graph_length
        _INT64_ARRAY,  # placement
        ctypes.c_int64,  # placement_count
        _INT64_ARRAY,  # same_server_ns
        _INT64_ARRAY,  # across_servers_ns
        _INT64_ARRAY,  # base_same_server_ns
        _INT64_ARRAY,  # base_across_servers_ns
        _INT64_ARRAY,  # direct_same_server_ns
        _INT64_ARRAY,  # direct_across_servers_ns
        _INT64_ARRAY,  # nccl_tuner_words
        ctypes.c_int64,  # nccl_tuner_word_count
        _DOUBLE_ARRAY,  # nccl_table_rows
        ctypes.c_int64,  # nccl_table_row_count
        _DOUBLE_ARRAY,  # vllm_table_rows
        ctypes.c_int64,  # vllm_table_row_count
        _INT64_ARRAY,  # protocol_max_bytes
        ctypes.c_int64,  # membus_tick_ns
        _INT64_ARRAY,  # status
        _BYTE_ARRAY,  # error_text
        ctypes.c_int64,  # error_capacity_bytes
    ]
    return function


@cache
def _lower_fabric_entry():
    library = _library()
    function = library.ultrasim_lower_fabric
    function.restype = ctypes.c_int64
    function.argtypes = [
        ctypes.c_int64,  # handle
        _INT64_ARRAY,  # link_source_id
        _INT64_ARRAY,  # link_destination_id
        _INT64_ARRAY,  # link_bandwidth
        _INT64_ARRAY,  # link_wire_delay_ns
        _INT64_ARRAY,  # link_scale_up
        ctypes.c_int64,  # link_count
        _INT64_ARRAY,  # node_id
        _INT64_ARRAY,  # node_kind
        _INT64_ARRAY,  # does_node_mark_ecn
        _INT64_ARRAY,  # does_node_send_pfc
        _INT64_ARRAY,  # can_node_be_spine
        ctypes.c_int64,  # node_count
        _INT64_ARRAY,  # rank_node_id
        _INT64_ARRAY,  # rank_server
        ctypes.c_int64,  # world_size
        _INT64_ARRAY,  # settings
        _INT64_ARRAY,  # status
        _BYTE_ARRAY,  # error_text
        ctypes.c_int64,  # error_capacity_bytes
    ]
    return function


@cache
def _set_nic_plan_entry():
    library = _library()
    function = library.ultrasim_set_nic_plan
    function.restype = ctypes.c_int64
    function.argtypes = [
        ctypes.c_int64,  # handle
        _INT64_ARRAY,  # pix
        _INT64_ARRAY,  # home
        ctypes.c_int64,  # count
        _INT64_ARRAY,  # staged_bps
        ctypes.c_int64,  # staged_count
        _INT64_ARRAY,  # p2p
        ctypes.c_int64,  # p2p_count
        ctypes.c_int64,  # is_pxn_disabled
        _INT64_ARRAY,  # status
        _BYTE_ARRAY,  # error_text
        ctypes.c_int64,  # error_capacity_bytes
    ]
    return function


@cache
def _lower_program_entry():
    library = _library()
    function = library.ultrasim_lower_program
    function.restype = ctypes.c_int64
    # The handle, the settings block, the status word, and the buffer a refusal writes
    # its message into.
    function.argtypes = [ctypes.c_int64, _INT64_ARRAY, _INT64_ARRAY, _BYTE_ARRAY, ctypes.c_int64]
    return function


_WORD_POINTER = ctypes.POINTER(ctypes.c_int64)


@cache
def _pack_rows_entry():
    library = _library()
    function = library.ultrasim_pack_rows
    function.restype = ctypes.c_int64
    function.argtypes = [
        ctypes.POINTER(_WORD_POINTER),  # columns
        ctypes.c_int64,  # field_count
        ctypes.c_int64,  # count
        _INT64_ARRAY,  # rows
    ]
    return function


def pack_rows(columns: list[np.ndarray]) -> np.ndarray:
    """One row per entry, carrying each column's word in the order the columns come."""
    held = [np.ascontiguousarray(column, dtype=np.int64) for column in columns]
    count = int(held[0].size) if held else 0
    rows = np.empty(len(held) * count, dtype=np.int64)
    if count:
        pointers = (_WORD_POINTER * len(held))(
            *(column.ctypes.data_as(_WORD_POINTER) for column in held)
        )
        _pack_rows_entry()(pointers, len(held), count, rows)
    return rows


@cache
def _lower_section_entries():
    library = _library()
    size = library.ultrasim_lower_size
    size.restype = ctypes.c_int64
    size.argtypes = [ctypes.c_int64, ctypes.c_int64]
    read = library.ultrasim_lower_read
    read.restype = ctypes.c_int64
    read.argtypes = [ctypes.c_int64, ctypes.c_int64, _INT64_ARRAY, ctypes.c_int64]
    release = library.ultrasim_lower_free
    release.restype = None
    release.argtypes = [ctypes.c_int64]
    return size, read, release


class Layout(NamedTuple):
    """`ultrasim/engine/kernel/layout.h` as `ultrasim_layout_describe` says it, in Python's shapes.

    A record's fields are spelt `name`, `name[extent]`, `name:Record` or both; a layer is its
    path and its `__constant__` symbol; a section is its name, element and unit.
    """

    scalars: dict[str, int]
    failures: dict[str, int]
    header_scalars: tuple[str, ...]
    header_view: tuple[str, str]
    records: dict[str, tuple[str, ...]]
    record_words: dict[str, int]
    layers: dict[str, tuple[str, str]]
    sections: dict[str, tuple[tuple[str, str, str], ...]]
    debug_only_sections: tuple[str, ...]


@cache
def layout() -> Layout:
    """The layout, read once off the library."""
    describe = _library().ultrasim_layout_describe
    describe.restype = ctypes.c_int64
    describe.argtypes = [_BYTE_ARRAY, ctypes.c_int64]
    length = describe(_EMPTY_BYTES, 0)
    text = np.empty(length, dtype=np.uint8)
    describe(text, length)
    rows = [line.split("\t") for line in text.tobytes().decode().splitlines()]

    scalars, failures, records, record_words = {}, {}, {}, {}
    layers, sections = {}, {}
    header_scalars, debug_only = [], []
    header_view = ("", "")
    numbered = {"scalar": scalars, "failure": failures}
    for kind, *fields in rows:
        if kind in numbered:
            numbered[kind][fields[0]] = int(fields[1])
        elif kind == "header":
            header_scalars.append(fields[0])
        elif kind == "header_view":
            header_view = (fields[0], fields[1])
        elif kind == "record":
            records[fields[0]] = []
            record_words[fields[0]] = int(fields[1])
        elif kind == "field":
            records[fields[0]].append(fields[1])
        elif kind == "layer":
            layers[fields[0]] = (fields[1], fields[2])
            sections[fields[0]] = []
        elif kind == "section":
            sections[fields[0]].append((fields[1], fields[2], fields[3]))
        elif kind == "debug_only":
            debug_only.append(fields[0])
        else:
            raise RuntimeError(f"{LIBRARY.name} describes a layout fact Python cannot read: {kind}")
    return Layout(
        scalars=scalars,
        failures=failures,
        header_scalars=tuple(header_scalars),
        header_view=header_view,
        records={name: tuple(fields) for name, fields in records.items()},
        record_words=record_words,
        layers=layers,
        sections={layer: tuple(members) for layer, members in sections.items()},
        debug_only_sections=tuple(debug_only),
    )


# What a launch answers with. Debug keeps every packet's round trip beside the per-flow and
# per-operation instants; normal keeps those instants alone. A launch that names no mode is normal,
# so a caller that reads packet round trips asks for debug.
debug_mode = "debug"
normal_mode = "normal"
launch_modes = (debug_mode, normal_mode)
default_launch_mode = normal_mode


class SimImageError(RuntimeError):
    """A program this layout cannot carry."""


def split_path(path: str) -> tuple[str, str]:
    """A path's section and the field path inside its records (empty for the section)."""
    memory, array, *field = path.split(".", 2)
    return f"{memory}.{array}", field[0] if field else ""


# A field is `name` (one word), `name[extent]` (an array of words), `name:Record` (a record
# nested in place) or `name[extent]:Record` (an array of them).
def field_name(field: str) -> str:
    return field.partition(":")[0].split("[")[0]


def __getattr__(name: str):
    """The layout's views, read off the library the first time one is named, so a tree with
    no library built still imports this module. `from .library import name` asks for
    `__path__` first, so a name of Python's own is refused before the library is read."""
    if name.startswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    views = _views()
    if name not in views:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return views[name]


def _layer_tables(described: Layout) -> dict:
    """The memory objects of a launch and where each section stands, as `_views` publishes
    them."""
    # The three memory objects of a launch, each its sections in order with what one element
    # is and what the section's length scales with. The sim image is what the host builds and
    # uploads once and the kernel only reads; the GlobalState is the kernel's own working
    # memory, reset on the device before every launch; the SimResult is the only thing
    # downloaded.
    memory_layers = tuple(described.layers)
    sim_image_layer, global_state_layer, sim_result_layer = memory_layers
    memory_sections = dict(described.sections)
    memory_path = {layer: path for layer, (path, _symbol) in described.layers.items()}

    section_entries = {
        f"{memory_path[layer]}.{name}": (layer, element, unit)
        for layer, memory in memory_sections.items()
        for name, element, unit in memory
    }
    all_sections = tuple(section_entries)
    layer_of_section = {name: layer for name, (layer, _, _) in section_entries.items()}
    element_of_section = {name: element for name, (_, element, _) in section_entries.items()}
    unit_of_section = {name: unit for name, (_, _, unit) in section_entries.items()}
    view_symbol = {
        **{layer: symbol for layer, (_path, symbol) in described.layers.items()},
        "header": described.header_view[1],
    }
    return {
        "memory_layers": memory_layers,
        "sim_image_layer": sim_image_layer,
        "global_state_layer": global_state_layer,
        "sim_result_layer": sim_result_layer,
        "memory_sections": memory_sections,
        "memory_path": memory_path,
        "section_entries": section_entries,
        "all_sections": all_sections,
        "layer_of_section": layer_of_section,
        "element_of_section": element_of_section,
        "unit_of_section": unit_of_section,
        "view_symbol": view_symbol,
    }


def _record_sizes(fields_of_record: dict[str, tuple[str, ...]]) -> dict:
    """The record helpers `_views` publishes that size a field or a record, over the records
    `fields_of_record` holds."""

    def field_words(field: str) -> int:
        """The words one field holds: its extent times one word or its record's."""
        name, _, record = field.partition(":")
        extent = int(name[name.index("[") + 1 : -1]) if "[" in name else 1
        return extent * (record_words(record) if record else 1)

    def record_fields(name: str) -> tuple[str, ...]:
        """The fields one element of a record holds."""
        return fields_of_record[name]

    def record_words(name: str) -> int:
        """The words one element of a record holds."""
        return sum(field_words(field) for field in record_fields(name))

    return {
        "field_words": field_words,
        "record_fields": record_fields,
        "record_words": record_words,
    }


def _record_paths(record_fields, field_words) -> dict:
    """The record helpers `_views` publishes that find a field by its dotted path."""

    def field_place(record: str, path: str) -> tuple[int, int]:
        """Where a field of a record stands, as its first word and its words; a nested field
        is named by its dotted path."""
        head, _, rest = path.partition(".")
        offset = 0
        for record_field in record_fields(record):
            if field_name(record_field) == head:
                if rest:
                    inner, words = field_place(record_field.partition(":")[2], rest)
                    return offset + inner, words
                return offset, field_words(record_field)
            offset += field_words(record_field)
        raise SimImageError(f"{record} has no field {path!r}")

    def leaf_fields(record: str) -> list[tuple[str, int]]:
        """Every field that is not itself a record, by its dotted path, with its words."""
        leaves = []
        for record_field in record_fields(record):
            name, _, inner = record_field.partition(":")
            if inner and "[" not in name:
                leaves += [
                    (f"{field_name(name)}.{path}", words) for path, words in leaf_fields(inner)
                ]
            else:
                leaves.append((field_name(name), field_words(record_field)))
        return leaves

    return {"field_place": field_place, "leaf_fields": leaf_fields}


@cache
def _views() -> dict:
    """Every name `layout.h` gives the host, as views of `layout()`, placed beside this
    module's own names once."""
    described = layout()

    fields_of_record = dict(described.records)

    def _fields(record: str) -> tuple[tuple[str, ...], dict[str, int], int]:
        """A record's fields, each one's word, and its words: the three names every record
        keeps."""
        names = fields_of_record[record]
        return names, {name: index for index, name in enumerate(names)}, len(names)

    run_result_fields, run_result_field, run_result_words = _fields("RunResult")

    section_guard_base = described.scalars["section_guard_base"]
    threads_per_block = described.scalars["threads_per_block"]
    blocks_most = described.scalars["blocks_most"]

    _tables = _layer_tables(described)
    memory_sections = _tables["memory_sections"]
    memory_path = _tables["memory_path"]
    all_sections = _tables["all_sections"]
    layer_of_section = _tables["layer_of_section"]
    view_symbol = _tables["view_symbol"]

    debug_only_sections = described.debug_only_sections
    assert set(debug_only_sections) <= set(all_sections)

    def section_layers(mode: str) -> dict[str, str]:
        """Which memory each section lives in, for a mode."""
        if mode not in launch_modes:
            raise SimImageError(f"a launch is {' or '.join(launch_modes)}, not {mode!r}")
        return dict(layer_of_section)

    _sizes = _record_sizes(fields_of_record)
    record_words = _sizes["record_words"]
    _paths = _record_paths(_sizes["record_fields"], _sizes["field_words"])

    assert all(record_words(name) == words for name, words in described.record_words.items())

    # The header's scalars, which the kernel reads as `SimImageHeader` out of constant memory.
    header_scalars = described.header_scalars
    header_names = (
        *header_scalars,
        *(f"{name}.offset" for name in all_sections),
        *(f"{name}.length" for name in all_sections),
    )
    header_index = {name: index for index, name in enumerate(header_names)}
    header_words = len(header_names)

    # What a kernel that cannot go on seals before it returns. A failure is named and the
    # run claims no partial result.
    Failure = IntEnum("Failure", described.failures, module=__name__)  # noqa: N806
    failure_names = {failure.value: failure.name for failure in Failure}

    def constant_views(sim_image, bases: dict[str, int]) -> dict[str, np.ndarray]:
        """What the kernel reads every section through: the header's scalars, and one view a
        memory object -- a typed pointer and an element count a section, in its definition's
        order -- each placed at its own `__constant__` symbol before the launch.

        A section's pointer is taken off its own memory's allocation and nothing else, so no
        offset into one memory is ever taken from another's base.
        """
        views = {view_symbol["header"]: sim_image.words[: len(header_scalars)].copy()}
        for layer, memory in memory_sections.items():
            words = []
            for name, element, _unit in memory:
                offset, count = sim_image.sections[f"{memory_path[layer]}.{name}"]
                within = offset - sim_image.layers[layer][0]
                stride = record_words(element) if element in fields_of_record else 1
                words += [bases[layer] + within * sim_image.words.itemsize, count // stride]
            views[view_symbol[layer]] = np.array(words, dtype=np.uint64).view(np.int64)
        return views

    named = _tables | _sizes | _paths | dict(locals())
    views = {
        name: value
        for name, value in named.items()
        if not name.startswith("_") and name != "described"
    }
    globals().update(views)
    return views


@dataclass(frozen=True)
class SimImage:
    """The buffer itself, and what the host needs to read the simulation back out of it."""

    words: np.ndarray
    sections: dict[str, tuple[int, int]]
    guards: np.ndarray
    cta_count: int
    pin_bytes: int
    memories_budget_bytes: int
    # The control chunks the budget left out of the control pool, which a simulation may then
    # exhaust; 0 where the pool holds them all, and the sim image is the one any larger budget
    # builds.
    control_chunks_cut: int = 0
    # A section whose initial content is one byte repeated needs no image: it is named
    # here by that byte instead, and reset by a device memset of it.
    layers: dict[str, tuple[int, int]] | None = None
    images: dict[str, tuple[int, int]] | None = None
    fills: dict[str, int] | None = None
    mode: str = debug_mode
    # The device modules the kernel is composed of for this sim image, in fold order.
    modules: list[str] = field(default_factory=list)
    # Each module's class, `nic` or `switch`, as the config declares it.
    module_classes: list[str] = field(default_factory=list)
    # The machine's custom device directory, or nothing where it declares none.
    device_directory: str | None = None
    # Each module State's section in the GlobalState, by module: its offset, words and head words.
    module_state: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    section_layer: dict[str, str] = field(
        default_factory=lambda: dict(_views()["layer_of_section"])
    )

    def __post_init__(self) -> None:
        # The methods below read the layout's views as this module's names.
        _views()

    def __repr__(self) -> str:
        """What the kernel is handed: the network and workload it simulates, and its memory."""
        mib = {
            layer: count * self.words.itemsize / 2**20
            for layer, (_base, count) in (self.layers or {}).items()
        }
        return "\n".join(
            [
                "SimImage(",
                f"  NICs           = {self.header('nic_count'):,}",
                f"  links          = {self.header('link_count'):,}  (directed)",
                f"  operations     = {self.header('operation_count'):,}",
                f"  flows          = {self.header('flow_count'):,}",
                f"  data packets   = {self.header('data_packet_count'):,}  "
                f"(payload up to {self.header('payload_mtu_bytes'):,} B)",
                f"  quantum        = {self.header('quantum_ns'):,} ns",
                f"  memory         = {self.words.nbytes / 2**20:,.1f} MiB  ("
                + ", ".join(f"{layer} {size:,.1f}" for layer, size in mib.items())
                + ")",
                ")",
            ]
        )

    def header(self, name: str) -> int:
        return int(self.words[header_index[name]])  # noqa: F821

    def section(self, name: str) -> np.ndarray:
        """A section's words, or one field of its records by `array.field` path."""
        array, path = split_path(name)
        offset, length = self.sections[array]
        words = self.words[offset : offset + length]
        if not path:
            return words
        element = element_of_section[array]  # noqa: F821
        at, width = field_place(element, path)  # noqa: F821
        element_words = record_words(element)  # noqa: F821
        return words.reshape(-1, element_words)[:, at : at + width].reshape(-1)

    def byte_account(self) -> list[dict]:
        """Every byte of the buffer against the section it belongs to: its layer, what its
        length scales with, payload, guard, and the padding before it; the header falls to the
        sim image's first row. Each of the three memories' rows sum to that layer's own
        allocation. A section's initial image is a row of its own in layer `host`, the words
        past the three memories that stay on the host."""
        sim_result_base, sim_result_count = self.layers[sim_result_layer]  # noqa: F821
        host_base = sim_result_base + sim_result_count
        spans = [(layer, *self.layers[layer]) for layer in memory_layers]  # noqa: F821
        spans.append(("host", host_base, len(self.words) - host_base))
        rows: list[dict] = []
        for layer, base, count in spans:
            placed = base
            if layer == "host":
                standing = [
                    (offset, name, length, True) for name, (offset, length) in self.images.items()
                ]
            else:
                standing = [
                    (offset, name, length, False)
                    for name, (offset, length) in self.sections.items()
                    if self.section_layer[name] == layer
                ]
            for offset, name, length, image in sorted(standing):
                # An image carries no guard: nothing writes it and nothing reads past it.
                end = offset + length + (0 if image else 1)
                rows.append(
                    {
                        "section": f"{name} (image)" if image else name,
                        "layer": layer,
                        "unit": unit_of_section[name],  # noqa: F821
                        "bytes": (end - placed) * self.words.itemsize,
                    }
                )
                placed = end
            if placed < base + count:
                rows[-1]["bytes"] += (base + count - placed) * self.words.itemsize
        return rows


# The program's columns, in the order `msk.cc` names them.
(
    OP_RANK,
    OP_POSITION,
    OP_DURATION_NS,
    OP_KIND,
    SUCCESSOR_OFFSETS,
    SUCCESSOR_INDICES,
    WAIT_OFFSETS,
    WAIT_INDICES,
    PREDECESSOR_COUNTS,
    FLOW_FIELDS,
    ROUTE_OFFSETS,
    ROUTE_LINKS,
    TUNER_CHOICES,
) = range(13)
(
    SCALARS,
    LINK_FIELDS,
    NODE_DEVICE_KINDS,
    SWITCH_MEMORY,
    NEXTHOP_OFFSETS,
    NEXTHOP_LINKS,
    WAITER_OFFSETS,
    WAITER_INDICES,
) = range(14, 22)
# Each flow's source fill rate (`tf_fill`), empty when no flow has one.
FLOW_FILL = 23
# What each node's type declares, one 0 or 1 a node.
DOES_NODE_MARK_ECN = 24
DOES_NODE_SEND_PFC = 25
CAN_NODE_BE_SPINE = 26

# `SCALARS`, in order.
(
    PACKET_CAPACITY,
    NODE_COUNT,
    FLOW_COUNT,
    OPERATION_COUNT,
    STEPS_RIDE_ONE_PEER_CONNECTION,
    PEER_CONNECTION_COUNT,
    LARGEST_PAIR_BDP_BYTES,
) = range(7)

_ERROR_CAPACITY_BYTES = 4096


class LoweringRefusedError(Exception):
    """What the library refused, carrying the exception Python raises for it."""

    def __init__(self, kind: int, text: str) -> None:
        self.kind = kind
        super().__init__(text)


def _text(buffer: np.ndarray) -> str:
    """A NUL-terminated text the library wrote."""
    return bytes(buffer[: int(np.argmax(buffer == 0))]).decode()


@contextlib.contextmanager
def raise_refusals_as_errors():
    """The library's refusals, raised as the exceptions the callers expect: a `ValueError` for an
    input the library refuses, a `ProgramError` for a program it cannot run."""
    from .program_types import ProgramError

    try:
        yield
    except LoweringRefusedError as refusal:
        error = ValueError if refusal.kind == 1 else ProgramError
        raise error(str(refusal)) from None


def _refusal(status: np.ndarray, text: np.ndarray) -> LoweringRefusedError:
    message = bytes(text[: int(np.argmax(text == 0))]).decode(errors="replace")
    return LoweringRefusedError(int(status[0]), message)


class Lowered:
    """One lowering the library holds, read column by column; the program it was assembled
    into keeps it for the sim image build, and it is released with the last reference to it."""

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None:
        self._handle = handle

    def section(self, section: int) -> np.ndarray:
        size, read, _release = _lower_section_entries()
        values = np.empty(size(self._handle, section), dtype=np.int64)
        if read(self._handle, section, values, values.size) != 0:
            raise RuntimeError(f"the lowering has no section {section}")
        return values

    def section_size(self, section: int) -> int:
        return _lower_section_entries()[0](self._handle, section)

    def lower_fabric(
        self, columns: list[np.ndarray], counts: list[int], settings: np.ndarray
    ) -> None:
        """The declared topology's columns in; the fabric the routes read, on the handle."""
        status = np.zeros(1, dtype=np.int64)
        text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
        links, nodes, ranks = columns[0:5], columns[5:10], columns[10:12]
        if (
            _lower_fabric_entry()(
                self._handle,
                *links,
                counts[0],
                *nodes,
                counts[1],
                *ranks,
                counts[2],
                settings,
                status,
                text,
                _ERROR_CAPACITY_BYTES,
            )
            != 0
        ):
            raise _refusal(status, text)

    def set_nic_plan(
        self,
        pix: np.ndarray,
        home: np.ndarray,
        staged_bps: np.ndarray,
        p2p: np.ndarray,
        is_pxn_disabled: bool,
    ) -> None:
        """NCCL's network device choice by rank (`ultrasim_set_nic_plan`), before
        `lower_program`."""
        status = np.zeros(1, dtype=np.int64)
        text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
        pix = np.ascontiguousarray(pix, dtype=np.int64)
        home = np.ascontiguousarray(home, dtype=np.int64)
        staged_bps = np.ascontiguousarray(staged_bps, dtype=np.int64)
        p2p = np.ascontiguousarray(p2p, dtype=np.int64)
        entry = _set_nic_plan_entry()
        if (
            entry(
                self._handle,
                pix,
                home,
                pix.size,
                staged_bps,
                staged_bps.size,
                p2p,
                p2p.size,
                int(is_pxn_disabled),
                status,
                text,
                _ERROR_CAPACITY_BYTES,
            )
            != 0
        ):
            raise _refusal(status, text)

    def lower_program(self, settings: np.ndarray) -> None:
        status = np.zeros(1, dtype=np.int64)
        text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
        entry = _lower_program_entry()
        if entry(self._handle, settings, status, text, _ERROR_CAPACITY_BYTES) != 0:
            raise _refusal(status, text)

    def close(self) -> None:
        if self._handle:
            _lower_section_entries()[2](self._handle)
            self._handle = 0

    __del__ = close


def lower_workload(
    op_graph: np.ndarray,
    placement: np.ndarray,
    same_server_ns: np.ndarray,
    across_servers_ns: np.ndarray,
    base_same_server_ns: np.ndarray,
    base_across_servers_ns: np.ndarray,
    direct_same_server_ns: np.ndarray,
    direct_across_servers_ns: np.ndarray,
    nccl_tuner_words: np.ndarray,
    nccl_table: np.ndarray,
    vllm_table: np.ndarray,
    protocol_max_bytes: np.ndarray,
    membus_tick_ns: int,
) -> Lowered:
    """The operation graph and every collective's flows of the `OpGraph` stream `op_graph`
    (its bytes), lowered in the library; each operation is labelled by its position in its rank's
    list (`OP_POSITION`)."""
    status = np.zeros(1, dtype=np.int64)
    text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
    handle = _lower_workload_entry()(
        op_graph,
        op_graph.size,
        placement,
        placement.size,
        same_server_ns,
        across_servers_ns,
        base_same_server_ns,
        base_across_servers_ns,
        direct_same_server_ns,
        direct_across_servers_ns,
        nccl_tuner_words,
        nccl_tuner_words.size,
        nccl_table,
        nccl_table.shape[0],
        vllm_table,
        vllm_table.shape[0],
        protocol_max_bytes,
        membus_tick_ns,
        status,
        text,
        _ERROR_CAPACITY_BYTES,
    )
    if handle == 0:
        raise _refusal(status, text)
    return Lowered(handle)


# The parts of a built sim image, in the order `sim_image.cc` names them.
(
    SIM_IMAGE_WORDS,
    SIM_IMAGE_SECTIONS,
    SIM_IMAGE_IMAGES,
    SIM_IMAGE_FILLS,
    SIM_IMAGE_LAYERS,
    SIM_IMAGE_CTA_COUNT,
    SIM_IMAGE_NOTE,
    SIM_IMAGE_MODULE_STATE,
    SIM_IMAGE_BUDGET,
) = range(9)


def build_sim_image(
    lowered: list[Lowered], options: np.ndarray, device_bytes: int, pin_bytes_per_gib: int
) -> list:
    """The batch's sim image `sim_image.cc` builds off one lowering a scenario, `options` a
    row a scenario, for a gpu of `device_bytes` whose pin of a GiB of host words takes
    `pin_bytes_per_gib` of them, every part read once and released; the words are
    written straight into the one array Python keeps."""
    library = _library()
    build = library.ultrasim_build_sim_image
    build.restype = ctypes.c_int64
    build.argtypes = [
        ctypes.c_int64,
        _INT64_ARRAY,
        _INT64_ARRAY,
        ctypes.c_int64,
        ctypes.c_int64,
        _INT64_ARRAY,
        _BYTE_ARRAY,
        ctypes.c_int64,
    ]
    release = library.ultrasim_sim_image_free
    release.restype = None
    release.argtypes = [ctypes.c_int64]
    status = np.zeros(1, dtype=np.int64)
    text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
    handles = np.array([one._handle for one in lowered], dtype=np.int64)
    handle = build(
        len(lowered),
        handles,
        np.ascontiguousarray(options, dtype=np.int64).reshape(-1),
        device_bytes,
        pin_bytes_per_gib,
        status,
        text,
        _ERROR_CAPACITY_BYTES,
    )
    if handle == 0:
        raise _refusal(status, text)
    try:
        return _sim_image_buffers(library, handle)
    finally:
        release(handle)


def kernel_spec(link_wire: np.ndarray, settings: np.ndarray) -> np.ndarray:
    """`simulation_kernel_spec`: the spec's words off the topology's link wires and the settings
    `launch.kernel_spec` lays out."""
    library = _library()
    derive = library.simulation_kernel_spec
    derive.restype = ctypes.c_int64
    derive.argtypes = [
        _INT64_ARRAY,
        ctypes.c_int64,
        _INT64_ARRAY,
        _INT64_ARRAY,
        _INT64_ARRAY,
        _BYTE_ARRAY,
        ctypes.c_int64,
    ]
    wires = np.ascontiguousarray(link_wire, dtype=np.int64)
    out = np.zeros(9, dtype=np.int64)
    status = np.zeros(1, dtype=np.int64)
    text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
    if (
        derive(
            wires,
            wires.size,
            np.ascontiguousarray(settings, dtype=np.int64),
            out,
            status,
            text,
            _ERROR_CAPACITY_BYTES,
        )
        == 0
    ):
        raise _refusal(status, text)
    return out


def _sim_image_buffers(library, handle: int) -> list:
    size = library.ultrasim_sim_image_size
    size.restype = ctypes.c_int64
    size.argtypes = [ctypes.c_int64, ctypes.c_int64]
    read = library.ultrasim_sim_image_read
    read.restype = ctypes.c_int64
    read.argtypes = [ctypes.c_int64, ctypes.c_int64, _INT64_ARRAY, ctypes.c_int64]
    buffers = []
    for buffer in range(SIM_IMAGE_BUDGET + 1):
        values = np.zeros(size(handle, buffer), dtype=np.int64)
        if read(handle, buffer, values, values.size) != 0:
            raise RuntimeError(f"the sim image has no buffer {buffer}")
        buffers.append(values)
    return buffers


# The columns of a cut, in the order `sim_image.cc` names them.
(
    PARTS_CUT_LINKS,
    PARTS_NODE_PART,
    PARTS_SPINE,
    PARTS_COUNTS,
    PARTS_BYTES,
    PARTS_SCALARS,
) = range(6)


def build_parts(
    lowered: Lowered, options: np.ndarray, num_gpus: int, device_bytes: int, pin_bytes_per_gib: int
) -> tuple:
    """One program cut by pod into `num_gpus` parts (`ultrasim_build_parts`): each part's sim
    image buffers, as `build_sim_image` reads them, and the cut's columns."""
    library = _library()
    build = library.ultrasim_build_parts
    build.restype = ctypes.c_int64
    build.argtypes = [
        ctypes.c_int64,
        _INT64_ARRAY,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        _INT64_ARRAY,
        _BYTE_ARRAY,
        ctypes.c_int64,
    ]
    size = library.ultrasim_parts_size
    size.restype = ctypes.c_int64
    size.argtypes = [ctypes.c_int64, ctypes.c_int64]
    read = library.ultrasim_parts_read
    read.restype = ctypes.c_int64
    read.argtypes = [ctypes.c_int64, ctypes.c_int64, _INT64_ARRAY, ctypes.c_int64]
    sim_image = library.ultrasim_parts_sim_image
    sim_image.restype = ctypes.c_int64
    sim_image.argtypes = [ctypes.c_int64, ctypes.c_int64]
    release = library.ultrasim_parts_free
    release.restype = None
    release.argtypes = [ctypes.c_int64]
    status = np.zeros(1, dtype=np.int64)
    text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
    handle = build(
        lowered._handle,
        np.ascontiguousarray(options, dtype=np.int64).reshape(-1),
        num_gpus,
        device_bytes,
        pin_bytes_per_gib,
        status,
        text,
        _ERROR_CAPACITY_BYTES,
    )
    if handle == 0:
        raise _refusal(status, text)
    try:
        columns = []
        for what in range(PARTS_SCALARS + 1):
            values = np.zeros(size(handle, what), dtype=np.int64)
            read(handle, what, values, values.size)
            columns.append(values)
        return [
            _sim_image_buffers(library, sim_image(handle, part)) for part in range(num_gpus)
        ], columns
    finally:
        release(handle)


def refuse_shared_queue_pairs(
    source: np.ndarray,
    destination: np.ndarray,
    scopes: np.ndarray,
    world_size: int,
    source_port_base: int,
    source_port_span: int,
) -> None:
    """The refusal the lowering runs, on flow columns of the caller's own."""
    library = _library()
    entry = library.ultrasim_refuse_shared_queue_pairs
    entry.restype = ctypes.c_int64
    entry.argtypes = [
        _INT64_ARRAY,
        _INT64_ARRAY,
        ctypes.c_int64,
        _INT64_ARRAY,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        _INT64_ARRAY,
        _BYTE_ARRAY,
        ctypes.c_int64,
    ]
    status = np.zeros(1, dtype=np.int64)
    text = np.zeros(_ERROR_CAPACITY_BYTES, dtype=np.uint8)
    refused = entry(
        source,
        destination,
        source.size,
        scopes,
        scopes.size,
        world_size,
        source_port_base,
        source_port_span,
        status,
        text,
        _ERROR_CAPACITY_BYTES,
    )
    if refused != 0:
        raise _refusal(status, text)


# The declarations `create_topology` reads a fabric from.
(
    TOPOLOGY_EXPLICIT,
    TOPOLOGY_SINGLE_SWITCH,
    TOPOLOGY_CLOS,
    TOPOLOGY_DOCUMENT,
) = range(4)

# The declared topology's columns, in the order `topology_declaration.cc` names them.
(
    LINK_SOURCE_ID,
    LINK_DESTINATION_ID,
    LINK_BANDWIDTH,
    LINK_WIRE_DELAY,
    LINK_SCALE_UP,
    TOPOLOGY_NODE_ID,
    TOPOLOGY_NODE_KIND,
    TOPOLOGY_DOES_NODE_MARK_ECN,
    TOPOLOGY_DOES_NODE_SEND_PFC,
    TOPOLOGY_CAN_NODE_BE_SPINE,
    SWITCH_IDS,
    GPU_IDS,
    GPU_SERVERS,
) = range(13)

EMPTY_TABLE = (_EMPTY_BYTES, 0, 0, 0)


def text_table(values, fields: int) -> tuple[np.ndarray, int, int, int]:
    """A caller's own declared rows as one fixed-width byte table.

    `numpy` writes every field NUL-padded to the table's widest, so the library reads the
    rows the caller wrote out without a Python step per row.
    """
    rows = np.asarray(values, dtype=object).reshape(-1, fields)
    if rows.size == 0:
        return EMPTY_TABLE
    encoded = np.ascontiguousarray(rows.astype(np.str_).astype(np.bytes_))
    if encoded.itemsize == 0:
        encoded = encoded.astype("S1")
    return (
        encoded.view(np.uint8).reshape(-1),
        int(rows.shape[0]),
        fields,
        encoded.itemsize,
    )


@cache
def _reference_folds_entry():
    library = _library()
    function = library.ultrasim_reference_folds
    function.restype = ctypes.c_int64
    function.argtypes = [
        ctypes.c_char_p,  # path
        ctypes.c_int64,  # flow_count
        ctypes.c_int64,  # packet_count
        _INT64_ARRAY,  # packet_rtt_ns
        _INT64_ARRAY,  # flow_fct_ns
        _INT64_ARRAY,  # bounds
    ]
    return function


def create_topology(
    kind: int,
    vocabulary: tuple,
    numbers=(),
    source: str = "",
    node_text: tuple = EMPTY_TABLE,
    link_text: tuple = EMPTY_TABLE,
):
    """A builder's parameters or a machine document's bytes in; the `_pybind_bindings.Topology` that
    holds the fabric's columns and the machine document out. A refused declaration is a
    `ValueError`."""
    from ultrasim import _pybind_bindings

    return _pybind_bindings.Topology(
        kind, np.asarray(numbers, dtype=np.int64), source, node_text, link_text, vocabulary
    )


@cache
def _relative_error_entry():
    library = _library()
    function = library.ultrasim_relative_error
    function.restype = ctypes.c_int64
    function.argtypes = [
        _INT64_ARRAY,  # ours
        _INT64_ARRAY,  # theirs
        ctypes.c_int64,  # count
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),  # out
    ]
    return function


class ReferenceFolds(NamedTuple):
    """One reference arm's own RTT and FCT runs, and where the projection's rows sat."""

    packet_rtt_ns: np.ndarray
    flow_fct_ns: np.ndarray
    rows_begin: int
    rows_end: int
    finish_ns: int


def reference_folds(path, packet_offsets: np.ndarray) -> ReferenceFolds:
    """The two runs a reference arm folded itself, beside its projection.

    The arm holds one word a data packet and one a flow, indexed by `packet_offsets`'
    own numbering, so a fold that answers a different program is refused here rather than
    compared subject by subject against ours.
    """
    fold = _reference_folds_entry()
    offsets = np.ascontiguousarray(packet_offsets, dtype=np.int64)
    flow_count = offsets.size - 1
    packet_count = int(offsets[-1])
    packet_rtt_ns = np.empty(packet_count, dtype=np.int64)
    flow_fct_ns = np.empty(flow_count, dtype=np.int64)
    bounds = np.zeros(3, dtype=np.int64)
    status = fold(
        str(path).encode(),
        flow_count,
        packet_count,
        packet_rtt_ns,
        flow_fct_ns,
        bounds,
    )
    if status == -1:
        raise FileNotFoundError(f"{path} has no folds beside it; the arm ran without --observe")
    if status == -2:
        raise ValueError(f"the folds beside {path} end early")
    if status == -3:
        raise ValueError(
            f"the folds beside {path} answer another program than this one's "
            f"{packet_count} data packets over {flow_count} flows"
        )
    if status < 0:
        raise ValueError(f"{path} carries no observables block")
    return ReferenceFolds(packet_rtt_ns, flow_fct_ns, *(int(word) for word in bounds))


# What `ultrasim_relative_error` writes, in order.
RELATIVE_ERROR_WORDS = 11


def relative_error(ours: np.ndarray, theirs: np.ndarray) -> np.ndarray:
    """Two arms' runs of one metric, as the twelve numbers the RTT and FCT error is read off."""
    measure = _relative_error_entry()
    if ours.size != theirs.size:
        raise ValueError(f"the two arms answer different runs: {ours.size} against {theirs.size}")
    out = np.zeros(RELATIVE_ERROR_WORDS, dtype=np.float64)
    compared = measure(
        np.ascontiguousarray(ours, dtype=np.int64),
        np.ascontiguousarray(theirs, dtype=np.int64),
        ours.size,
        out,
    )
    if compared < 0:
        raise ValueError("a relative error needs a subject both arms closed")
    return np.concatenate(([float(compared)], out))
