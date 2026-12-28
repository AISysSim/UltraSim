# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The topology generator: the topology of each shape as its spec declares it; a malformed spec
refused."""

import json
import sys
from pathlib import Path

import pytest
import yaml

from tools import topology_generator
from tools.topology_generator import generate, parse_spec

pytestmark = pytest.mark.cpu_only

REPO = Path(__file__).resolve().parents[2]
FAST = {"bandwidth": "3600Gbps", "latency": "200ns"}
EDGE = {"bandwidth": "400Gbps", "latency": "1us"}
UPLINK = {"bandwidth": "800Gbps", "latency": "2us"}


def two_servers(shape: str, **fields) -> dict:
    return {
        "shape": shape,
        "servers": 2,
        "gpus_per_server": 2,
        "servers_per_leaf": 1,
        "spines": 1,
        "gpu_leaf": EDGE,
        "leaf_spine": UPLINK,
        **fields,
    }


def link(src: int, dst: int, kind: str, settings: dict) -> dict:
    return {"src": src, "dst": dst, "kind": kind, **settings}


def test_leaf_spine_puts_server_on_one_leaf():
    topology = generate(parse_spec(two_servers("leaf_spine", scale_up=FAST)))

    assert topology == {
        "nodes": [
            {"id": 0, "type": "gpu", "server": 0, "local_index": 0},
            {"id": 1, "type": "gpu", "server": 0, "local_index": 1},
            {"id": 2, "type": "gpu", "server": 1, "local_index": 0},
            {"id": 3, "type": "gpu", "server": 1, "local_index": 1},
            {"id": 4, "type": "nvswitch", "server": 0},
            {"id": 5, "type": "nvswitch", "server": 1},
            {"id": 6, "type": "leaf_switch"},
            {"id": 7, "type": "leaf_switch"},
            {"id": 8, "type": "spine_switch"},
        ],
        "switch_ids": [4, 5, 6, 7, 8],
        "links": [
            link(0, 4, "gpu-nvswitch", FAST),
            link(1, 4, "gpu-nvswitch", FAST),
            link(2, 5, "gpu-nvswitch", FAST),
            link(3, 5, "gpu-nvswitch", FAST),
            link(0, 6, "gpu-leaf", EDGE),
            link(1, 6, "gpu-leaf", EDGE),
            link(2, 7, "gpu-leaf", EDGE),
            link(3, 7, "gpu-leaf", EDGE),
            link(6, 8, "leaf-spine", UPLINK),
            link(7, 8, "leaf-spine", UPLINK),
        ],
    }


def test_rail_optimized_puts_rail_on_one_leaf():
    topology = generate(parse_spec(two_servers("rail_optimized", servers_per_leaf=2)))

    assert topology["nodes"][4:] == [
        {"id": 4, "type": "leaf_switch"},
        {"id": 5, "type": "leaf_switch"},
        {"id": 6, "type": "spine_switch"},
    ]
    assert topology["links"] == [
        link(0, 4, "gpu-leaf", EDGE),
        link(1, 5, "gpu-leaf", EDGE),
        link(2, 4, "gpu-leaf", EDGE),
        link(3, 5, "gpu-leaf", EDGE),
        link(4, 6, "leaf-spine", UPLINK),
        link(5, 6, "leaf-spine", UPLINK),
    ]


def test_fat_tree_matches_example_topology():
    example_path = REPO / "examples/simai_all_to_all/16gpu_16srv.yaml"
    experiment = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    example = experiment["hardware"]["machine"]["topology"]
    spec = {
        "shape": "fat_tree",
        "ports": 4,
        "gpus_per_server": 1,
        "gpu_leaf": {"bandwidth": "400Gbps", "latency": "0.001ms"},
        "leaf_spine": {"bandwidth": "400Gbps", "latency": "0.001ms"},
    }

    topology = generate(parse_spec(spec))

    def wires(links):
        return sorted((wire["src"], wire["dst"], wire["bandwidth"]) for wire in links)

    # a SimAI topology file gives no local_index; each server here has one GPU
    example_gpus = [{**node, "local_index": 0} for node in example["nodes"][:16]]
    assert topology["nodes"] == example_gpus + example["nodes"][16:]
    assert topology["switch_ids"] == example["switch_ids"]
    assert wires(topology["links"]) == wires(example["links"])


def test_one_leaf_takes_no_spine():
    spec = two_servers("leaf_spine", servers_per_leaf=2, spines=0)
    del spec["leaf_spine"]

    topology = generate(parse_spec(spec))

    assert topology["switch_ids"] == [4]
    assert [wire["dst"] for wire in topology["links"]] == [4, 4, 4, 4]


def test_gpu_type_names_every_gpu():
    topology = generate(parse_spec(two_servers("leaf_spine", gpu_type="H20")))

    assert [node.get("gpu_type") for node in topology["nodes"]] == ["H20"] * 4 + [None] * 3


def test_gpu_types_name_gpus_per_server():
    spec = two_servers("leaf_spine", scale_up=FAST, gpu_type=["H20", "H100"])

    topology = generate(parse_spec(spec))

    gpu_types = [node.get("gpu_type") for node in topology["nodes"]]
    assert gpu_types == ["H20", "H20", "H100", "H100"] + [None] * 5


def test_local_index_counts_gpus_per_server():
    spec = {"shape": "fat_tree", "ports": 4, "gpus_per_server": 8, "gpu_leaf": EDGE}

    topology = generate(parse_spec({**spec, "leaf_spine": UPLINK}))

    # 4^3 / 4 = 16 GPUs in two servers of eight, whatever leaf each GPU is on
    gpus = [node for node in topology["nodes"] if node["type"] == "gpu"]
    assert [node["server"] for node in gpus] == [0] * 8 + [1] * 8
    assert [node["local_index"] for node in gpus] == [0, 1, 2, 3, 4, 5, 6, 7] * 2


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"racks": 2}, "unknown"),
        ({"servers": 3, "servers_per_leaf": 2}, "divides servers"),
        ({"spines": 0}, "at least one spine"),
        ({"gpus_per_server": 0}, "gpus_per_server"),
        ({"gpu_leaf": {"bandwidth": "400Gbps"}}, "gpu_leaf"),
        ({"gpu_type": 20}, "gpu_type"),
        ({"gpu_type": ["H20"]}, "one for each of the 2 servers"),
    ],
)
def test_spec_rejects_malformed(fields, message):
    with pytest.raises(ValueError, match=message):
        parse_spec(two_servers("leaf_spine", **fields))


def test_spec_rejects_unknown_shape():
    with pytest.raises(ValueError, match="shape is one of"):
        parse_spec(two_servers("ring"))


def test_fat_tree_rejects_odd_ports():
    spec = {"shape": "fat_tree", "ports": 3, "gpus_per_server": 1, "gpu_leaf": EDGE}

    with pytest.raises(ValueError, match="even ports"):
        parse_spec({**spec, "leaf_spine": UPLINK})


def test_yaml_and_json_files_hold_one_topology(tmp_path, monkeypatch):
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(two_servers("leaf_spine", scale_up=FAST)), "utf-8")
    for name in ("topology.yaml", "topology.json"):
        arguments = ["topology_generator", "--spec", str(spec_path), "--out", str(tmp_path / name)]
        monkeypatch.setattr(sys, "argv", arguments)
        topology_generator.main()

    as_yaml = yaml.safe_load((tmp_path / "topology.yaml").read_text(encoding="utf-8"))

    assert as_yaml == json.loads((tmp_path / "topology.json").read_text(encoding="utf-8"))
    assert len(as_yaml["links"]) == 10
