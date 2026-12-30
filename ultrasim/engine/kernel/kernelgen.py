# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The translation unit nvcc compiles for a config: its device modules, named off its node types and
instantiated with their nodes' `params`, rendered as the instance `compile_cubin` writes beside the cubin.

A module is a file and its descriptor: the two built-ins under `devices/`, a custom one `<type>.cuh`
and `<type>.py` in the machine's device directory (`topology.device_directory`), named `devices`. The descriptor declares the module's class, which
its `device_class` must say again, as the instance asserts, and its parameters, the template arguments of
its instantiation in declared order; every node of a type declares the same.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from ultrasim.engine.config.device_protocol import custom_descriptors, module_descriptor

# The module file each built-in node type runs.
_builtin_files = {
    "gpu": "dcqcn_nic",
    "leaf_switch": "pfc_ecn_switch",
    "spine_switch": "pfc_ecn_switch",
    "pcie_switch": "pfc_ecn_switch",
    "nvswitch": "pfc_ecn_switch",
}


def node_types(config) -> list[tuple[str, str]]:
    """The module instantiation and class, `nic` or `switch`, of each node a config's machine
    document declares; a node whose `params` are not its descriptor's, or differ from another node's
    of its type, is refused naming the node and the parameter."""
    if config.physical_topology is None:
        return []
    topology = json.loads(config.physical_topology.text)["topology"]
    nodes = topology["nodes"]
    devices = Path(__file__).parent / "devices"
    descriptors = custom_descriptors(topology.get("device_directory")) | {stem: module_descriptor(devices / f"{stem}.py")
                                          for stem in set(_builtin_files.values())}
    first = {}
    types = []
    for node in nodes:
        stem = _builtin_files.get(node["type"], node["type"])
        descriptor = descriptors[stem]
        module = _camel(stem) + _arguments(node, descriptor["params"])
        seen_id, seen_module = first.setdefault(node["type"], (node["id"], module))
        if seen_module != module:
            raise ValueError(f"nodes {seen_id} and {node['id']} of type {node['type']!r} declare different params: "
                             f"every node of a type runs one instantiation")
        types.append((module, descriptor["device_class"]))
    return types


def device_directory(config) -> str | None:
    """The absolute directory of a config's custom device modules, or nothing where it declares none."""
    if config.physical_topology is None:
        return None
    return json.loads(config.physical_topology.text)["topology"].get("device_directory")


def _arguments(node, declared: tuple) -> str:
    """The template arguments a node's `params` give its module, in the descriptor's order."""
    params = node.get("params", {})
    names = [name for name, _kind in declared]
    for name in names:
        if name not in params:
            raise ValueError(f"node {node['id']} declares no parameter {name!r} of its type {node['type']!r}")
    for name in params:
        if name not in names:
            raise ValueError(f"node {node['id']} declares parameter {name!r}, which its type {node['type']!r} "
                             f"does not take")
    arguments = []
    for name, kind in declared:
        value = params[name]
        if kind is int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"node {node['id']} declares parameter {name!r} as {value!r}, not an integer")
            arguments.append(str(value))
        else:
            if value not in kind:
                raise ValueError(f"node {node['id']} declares parameter {name!r} as {value!r}, not one of "
                                 f"{sorted(kind)}")
            arguments.append(kind[value])
    return f"<{', '.join(arguments)}>" if arguments else ""


def device_modules(types: Iterable[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """The device modules of these module instantiations and classes, in the order the kernel folds them --
    the switch modules, then the NIC modules, a class's built-in before its custom one, as the
    lowering lists them -- and each one's class. A custom module steps the objects its State lists,
    which the lowering tells apart from the built-in's by class alone, and DcqcnNic steps every NIC
    port: a class runs one custom module, and a custom NIC no DcqcnNic beside it."""
    builtin = {_camel(file) for file in _builtin_files.values()}
    names = set(types)
    modules, classes = [], []
    for kind in ("switch", "nic"):
        own = [name for name, declared in names if declared == kind]
        custom = sorted(set(own) - builtin)
        if len(custom) > 1:
            raise ValueError(f"a topology runs one custom {kind} module and this one declares {' and '.join(custom)}")
        if custom and "DcqcnNic" in own:
            raise ValueError(f"DcqcnNic steps every NIC port and this topology declares {custom[0]} beside it")
        declared = sorted(set(own) & builtin) + custom
        modules += declared
        classes += [kind] * len(declared)
    return modules, classes


def _camel(stem: str) -> str:
    return "".join(word.capitalize() for word in stem.split("_"))


def module_header(name: str) -> str:
    """A module's header under `devices/`: its name in lower snake case."""
    name = name.partition("<")[0]
    stem = "".join(f"_{letter.lower()}" if letter.isupper() else letter for letter in name).lstrip("_")
    return f"devices/{stem}.cuh"


def instance_text(modules: list[str], classes: list[str]) -> str:
    """The kernel body over these modules, each checked against the concept and its declared class.
    An instantiated module's State has the size its arguments give it, so its State view is defined
    here, which its header declares."""
    includes = '#include "simulation_kernel.cuh"\n'
    checks = ""
    for name in modules:
        includes += f'#include "{module_header(name)}"\n'
        checks += f"static_assert(mega::DeviceModule<mega::{name}>);\n"
    for name, declared in zip(modules, classes):
        enumerator = "nic" if declared == "nic" else "switch_"
        checks += f"static_assert(mega::{name}::device_class == mega::DeviceClass::{enumerator});\n"
    for name in modules:
        if "<" in name:
            checks += (f'extern "C" __constant__ mega::ModuleStateView ultrasim_state_{name.partition("<")[0]} = '
                       f"{{sizeof(mega::{name}::State) / 8, nullptr, 0}};\n")
    pack = ", ".join(f"mega::{name}" for name in modules)
    return (includes + checks
            + 'extern "C" __global__ void __launch_bounds__(mega::epoch::block_threads, 4) simulation_kernel() {\n'
            + f"  mega::phases::simulation_kernel_impl<{pack}>();\n"
            + "}\n")
