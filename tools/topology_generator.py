# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A topology (`nodes`, `switch_ids`, `links`) from a spec file: the network of a cluster of equal
servers, in the form `hardware.machine.topology` of a chakra_et or simai experiment and
`machine.topology` of a machine profile's `machine.json` take.

    python -m tools.topology_generator --spec examples/topologies/rail_optimized_128.yaml \\
        --out topology.yaml

The spec:

    shape: rail_optimized     # leaf_spine, rail_optimized or fat_tree
    servers: 16
    gpus_per_server: 8
    servers_per_leaf: 8
    spines: 4
    scale_up: {bandwidth: 3600Gbps, latency: 0.0002ms}   # omitted for servers with no NVSwitch
    gpu_leaf: {bandwidth: 400Gbps, latency: 0.001ms}
    leaf_spine: {bandwidth: 400Gbps, latency: 0.001ms}   # omitted for no spine
    gpu_type: H20             # a GPU model of machine.accelerators; omitted where it holds one

`leaf_spine`: every GPU of a server on one leaf, `servers_per_leaf` servers a leaf, every leaf on
every spine. `rail_optimized`: GPU r of every server of a group of `servers_per_leaf` servers on
the group's leaf r, every leaf on every spine. `fat_tree`: a three-layer fat tree of switches with
`ports` ports, which holds ports^3 / 4 GPUs; it takes `ports` in place of `servers`,
`servers_per_leaf` and `spines`, and `leaf_spine` is the link between two switches of any layers.

`gpu_type` is every GPU's, or a list of one for each server, such as [H20, H20, H100, H100].

Ids run GPUs, then NVSwitches, then leaves, then spines; the GPUs of one server are consecutive,
and a GPU's `local_index` is its index among them.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

SHAPE_TO_SIZE_KEYS = {
    "leaf_spine": ("servers", "servers_per_leaf", "spines"),
    "rail_optimized": ("servers", "servers_per_leaf", "spines"),
    "fat_tree": ("ports",),
}
LINK_KEYS = ("bandwidth", "latency")


@dataclass(frozen=True)
class LinkSettings:
    bandwidth: str
    latency: str


@dataclass(frozen=True)
class Spec:
    """A topology spec as read. `sizes` holds the shape's own counts (`SHAPE_TO_SIZE_KEYS`);
    `gpu_types` each server's GPU model, None where the spec names none."""

    shape: str
    gpus_per_server: int
    sizes: dict
    scale_up: LinkSettings | None
    gpu_leaf: LinkSettings
    leaf_spine: LinkSettings | None
    gpu_types: tuple[str, ...] | None


def read_link_settings(where: str, declared) -> LinkSettings:
    if not isinstance(declared, dict) or sorted(declared) != sorted(LINK_KEYS):
        raise ValueError(f"{where} is {{bandwidth, latency}}, not {declared!r}")
    return LinkSettings(str(declared["bandwidth"]), str(declared["latency"]))


def read_count(where: str, declared, min_count: int = 1) -> int:
    if type(declared) is not int or declared < min_count:
        raise ValueError(f"{where} is an integer of at least {min_count}, not {declared!r}")
    return declared


def read_spec(path: Path) -> Spec:
    return parse_spec(yaml.safe_load(Path(path).read_text(encoding="utf-8")), path)


def parse_spec(declared: dict, path="spec") -> Spec:
    """A spec's declared fields, every one checked; the one place a spec is validated."""
    if not isinstance(declared, dict) or declared.get("shape") not in SHAPE_TO_SIZE_KEYS:
        raise ValueError(f"{path}: shape is one of {sorted(SHAPE_TO_SIZE_KEYS)}")
    shape = declared["shape"]
    size_keys = SHAPE_TO_SIZE_KEYS[shape]
    # A network with no spine has no link between two switches to declare.
    has_switch_links = shape == "fat_tree" or declared.get("spines") != 0
    required = ("shape", "gpus_per_server", *size_keys, "gpu_leaf")
    required += ("leaf_spine",) if has_switch_links else ()
    known = tuple(dict.fromkeys((*required, "leaf_spine", "scale_up", "gpu_type")))
    missing = [key for key in required if key not in declared]
    unknown = [key for key in declared if key not in known]
    if missing or unknown:
        raise ValueError(
            f"{path}: a {shape} spec has {list(known)}; missing {missing}, unknown {unknown}"
        )
    gpus_per_server = read_count(f"{path}: gpus_per_server", declared["gpus_per_server"])
    sizes = {
        key: read_count(f"{path}: {key}", declared[key], 0 if key == "spines" else 1)
        for key in size_keys
    }
    if shape == "fat_tree":
        ports = sizes["ports"]
        if ports % 2 or (ports**3 // 4) % gpus_per_server:
            raise ValueError(
                f"{path}: a fat tree takes an even ports whose ports^3 / 4 GPUs "
                f"gpus_per_server {gpus_per_server} divides; ports is {ports}"
            )
    else:
        if sizes["servers"] % sizes["servers_per_leaf"]:
            raise ValueError(
                f"{path}: servers_per_leaf {sizes['servers_per_leaf']} divides servers "
                f"{sizes['servers']}"
            )
        leaf_count = count_leaves(shape, gpus_per_server, sizes)
        if sizes["spines"] == 0 and leaf_count > 1:
            raise ValueError(f"{path}: {leaf_count} leaves take at least one spine; spines is 0")
    scale_up = declared.get("scale_up")
    return Spec(
        shape,
        gpus_per_server,
        sizes,
        None if scale_up is None else read_link_settings(f"{path}: scale_up", scale_up),
        read_link_settings(f"{path}: gpu_leaf", declared["gpu_leaf"]),
        (
            read_link_settings(f"{path}: leaf_spine", declared["leaf_spine"])
            if "leaf_spine" in declared
            else None
        ),
        read_gpu_types(
            f"{path}: gpu_type",
            declared.get("gpu_type"),
            count_gpus(shape, gpus_per_server, sizes) // gpus_per_server,
        ),
    )


def read_gpu_types(where: str, declared, server_count: int) -> tuple[str, ...] | None:
    """Each server's GPU model: `declared` for all, or its item for each."""
    if declared is None:
        return None
    gpu_types = [declared] * server_count if isinstance(declared, str) else declared
    if (
        not isinstance(gpu_types, list)
        or len(gpu_types) != server_count
        or not all(isinstance(gpu_type, str) for gpu_type in gpu_types)
    ):
        raise ValueError(
            f"{where} is a GPU model's name, or a list of names, one for each of the "
            f"{server_count} servers, not {declared!r}"
        )
    return tuple(gpu_types)


def count_gpus(shape: str, gpus_per_server: int, sizes: dict) -> int:
    if shape == "fat_tree":
        return sizes["ports"] ** 3 // 4
    return sizes["servers"] * gpus_per_server


def count_leaves(shape: str, gpus_per_server: int, sizes: dict) -> int:
    group_count = sizes["servers"] // sizes["servers_per_leaf"]
    return group_count * (gpus_per_server if shape == "rail_optimized" else 1)


def build_switch_links(spec: Spec, gpu_count: int) -> tuple[list[str], list[tuple]]:
    """The fabric switches' types, in id order from 0, and the links of the topology as (kind, src,
    dst): a GPU by its id, a switch by its index among the fabric switches plus `gpu_count`."""
    links = []
    if spec.shape == "fat_tree":
        half = spec.sizes["ports"] // 2
        pod_count = spec.sizes["ports"]
        leaf_count = aggregation_count = pod_count * half
        aggregation = gpu_count + leaf_count
        core = aggregation + aggregation_count
        links += [("gpu-leaf", gpu, gpu_count + gpu // half) for gpu in range(gpu_count)]
        for pod in range(pod_count):
            for edge in range(half):
                links += [
                    ("leaf-spine", gpu_count + pod * half + edge, aggregation + pod * half + upper)
                    for upper in range(half)
                ]
        for pod in range(pod_count):
            for upper in range(half):
                links += [
                    ("spine-spine", aggregation + pod * half + upper, core + upper * half + port)
                    for port in range(half)
                ]
        spine_count = aggregation_count + half * half
        return ["leaf_switch"] * leaf_count + ["spine_switch"] * spine_count, links
    leaf_count = count_leaves(spec.shape, spec.gpus_per_server, spec.sizes)
    for gpu in range(gpu_count):
        group = gpu // spec.gpus_per_server // spec.sizes["servers_per_leaf"]
        if spec.shape == "rail_optimized":
            leaf = group * spec.gpus_per_server + gpu % spec.gpus_per_server
        else:
            leaf = group
        links.append(("gpu-leaf", gpu, gpu_count + leaf))
    for leaf in range(leaf_count):
        links += [
            ("leaf-spine", gpu_count + leaf, gpu_count + leaf_count + spine)
            for spine in range(spec.sizes["spines"])
        ]
    return ["leaf_switch"] * leaf_count + ["spine_switch"] * spec.sizes["spines"], links


def generate(spec: Spec) -> dict:
    """The topology of `spec`."""
    gpu_count = count_gpus(spec.shape, spec.gpus_per_server, spec.sizes)
    server_count = gpu_count // spec.gpus_per_server
    nvswitch_count = 0 if spec.scale_up is None else server_count
    switch_types, switch_links = build_switch_links(spec, gpu_count)
    nodes = []
    for gpu in range(gpu_count):
        server = gpu // spec.gpus_per_server
        local_index = gpu % spec.gpus_per_server
        node = {"id": gpu, "type": "gpu", "server": server, "local_index": local_index}
        if spec.gpu_types is not None:
            node["gpu_type"] = spec.gpu_types[server]
        nodes.append(node)
    nodes += [
        {"id": gpu_count + server, "type": "nvswitch", "server": server}
        for server in range(nvswitch_count)
    ]
    first_switch_id = gpu_count + nvswitch_count
    nodes += [
        {"id": first_switch_id + index, "type": switch_type}
        for index, switch_type in enumerate(switch_types)
    ]
    links = []
    if spec.scale_up is not None:
        links += [
            {
                "src": gpu,
                "dst": gpu_count + gpu // spec.gpus_per_server,
                "kind": "gpu-nvswitch",
                "bandwidth": spec.scale_up.bandwidth,
                "latency": spec.scale_up.latency,
            }
            for gpu in range(gpu_count)
        ]
    for kind, src, dst in switch_links:
        settings = spec.gpu_leaf if kind == "gpu-leaf" else spec.leaf_spine
        links.append(
            {
                "src": src if src < gpu_count else src + nvswitch_count,
                "dst": dst + nvswitch_count,
                "kind": kind,
                "bandwidth": settings.bandwidth,
                "latency": settings.latency,
            }
        )
    switch_ids = list(range(gpu_count, first_switch_id + len(switch_types)))
    return {"nodes": nodes, "switch_ids": switch_ids, "links": links}


def format_yaml(topology: dict) -> str:
    """`topology` as YAML, one node and one link a line."""
    lines = ["nodes:"]
    lines += [f"- {json.dumps(node)}" for node in topology["nodes"]]
    lines.append(f"switch_ids: {json.dumps(topology['switch_ids'])}")
    lines.append("links:")
    lines += [f"- {json.dumps(link)}" for link in topology["links"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--spec", type=Path, required=True, help="the topology spec YAML (this module's docstring)"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the topology written, a .yaml or a .json file"
    )
    arguments = parser.parse_args()
    if arguments.out.suffix not in (".yaml", ".json"):
        parser.error(f"--out is a .yaml or a .json file, not {arguments.out}")
    try:
        spec = read_spec(arguments.spec)
    except ValueError as error:
        parser.error(str(error))
    topology = generate(spec)
    text = format_yaml(topology) if arguments.out.suffix == ".yaml" else json.dumps(topology) + "\n"
    arguments.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
