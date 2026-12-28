# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A machine profile: the datasheet of one machine, `machine.json` in its directory. It holds a
config's machine facts (its `machine` section, `payload_mtu_bytes`, `nccl_channels`) and
`pcie_bytes_per_s` (the host link's datasheet peak, one direction). The machine section's
`accelerators` map each GPU model's name to its datasheet, and a GPU node names its GPU model with
`gpu_type`, which it may leave out where `accelerators` hold one entry; an entry no node names is
not read. An entry holds the GPU's datasheet facts an estimate reads; `gpu_memory_bytes`, the
simulated GPU's memory as the driver reports its total (what vLLM sizes its KV cache from; a profile
with no driver reading writes the datasheet capacity in decimal bytes); `graph_kernel_gap_ns` (the
device gap before each kernel a CUDA graph launches on this GPU, in ns); and `eager_kernel_gap_ns`
(the device gap before each device event, a kernel, memset or memcpy, launched outside a CUDA graph
while the host keeps the stream fed, in ns: the device-wide idle of a steady eager step in gaps a
host stall does not explain and its collectives do not end, over its device events but its
collectives' launches). The machine section's `collective_tables` are the published collective
tables the lowering prices each tuned collective from, and its `collective_library` (`name`,
`version`) the collective library the machine's runs load, which NCCL's tuner checks against the
libraries whose decisions it reproduces.

A calibration: a directory of points measured on that machine, which an Experiment names in
`hardware.calibrations` and `ultrasim calibrate` writes. `operators/<gpu>/`, a GPU model's name in
lower case, holds what was measured on that GPU model (`get_gpu_directory`): each `<run id>/` is a
run of its profiling table (`ProfilingTable`), which merges every run of every calibration the
Experiment names, and the default calibration's, and `cuda_terms.csv` is its CUDA terms
(`HostProfile`), beside the host's rows that the same measurement writes. The top level holds the
host's: `host_costs.csv` its category table and `non_torch_units.json` the memory units:
`nccl_connect_bytes` (group size → the bytes an NCCL group's first collective adds beyond torch's
allocation, `scripts.non_torch_units`; `memory.formulas.runtime_non_torch_bytes` prices the serving
engine's non-torch growth from them), `expert_parallel_bytes` (the bytes an engine's expert
parallelism adds at DP 1: a standalone engine's growth with it on less the same engine's with it
off), `cuda_graph_bytes` (`graph` and `kernel_node` → the device bytes an instantiated CUDA graph
holds outside torch a graph and a kernel node, `scripts.non_torch_units --graphs`; `profile_end` →
the end step of vLLM's CUDA graph memory profile a rank, as read), `kernel_image_bytes`
(operator part → the device bytes its first launch in a fresh process adds,
`scripts.kernel_image_units`; priced beside them) and `trainer_non_torch_bytes` (the most a
training process held beyond PyTorch's reserved memory: what the driver reports in use less what
PyTorch reserves) and `workspace_bytes` (the PyTorch bytes a thread's cuBLAS and cuBLASLt
workspaces hold until the process ends, `scripts.non_torch_units --workspace-threads`; no op's
scratch). Each row of `host_costs.csv` and `cuda_terms.csv` is read from the first calibration
holding that row, and `non_torch_units.json` from the first holding the file, the default
calibration's (`get_default_calibration_directory`) where none does. A GPU's profiling table always
holds the default calibration's runs of that GPU. A GPU model is uncalibrated when no run holds it:
every op call time is then estimated on the default calibration's efficiency models at its own
datasheet's peaks (`list_default_calibration_runs`).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from .paths import data_dir

if TYPE_CHECKING:
    from .frontend.compute_modeling.pricer import Pricer

non_torch_keys = (
    "nccl_connect_bytes",
    "expert_parallel_bytes",
    "cuda_graph_bytes",
    "kernel_image_bytes",
    "trainer_non_torch_bytes",
    "workspace_bytes",
)
profile_keys = ("pcie_bytes_per_s",)
CUDA_TERMS_FILE = "cuda_terms.csv"
DEFAULT_CALIBRATION_GPU_MODEL = "H20"
KERNEL_GAP_KEYS = ("graph_kernel_gap_ns", "eager_kernel_gap_ns")
ACCELERATORS_FORM = (
    'the machine section holds each GPU model\'s datasheet by its name, "accelerators": '
    '{"<gpu_type>": {"peak_tflops_mm": ..., ...}}, and a machine profile\'s entries also hold '
    f"{' and '.join(KERNEL_GAP_KEYS)}"
)
# The hints of an uncalibrated GPU model, each a format of its name and of the first `rank` on it.
CALIBRATE_HINT = (
    "this simulation is uncalibrated: no calibration holds a run of {gpu_model}, so every op call "
    "time of its ranks is a datasheet estimate (the roofline at the machine profile's peaks over "
    "the default calibration's efficiency). "
    "ultrasim calibrate --type gpu --rank {rank} --input <this experiment> --out <dir> measures "
    "this experiment on {gpu_model} into a calibration; name it in hardware.calibrations"
)
CALLER_PRICER_HINT = (
    "this simulation is uncalibrated: no calibration holds a run of {gpu_model}. The operation "
    "times of its ranks, the host's time to issue each operation and to wait for the device, and "
    "its scratch bytes come from the pricer given in pricers of MachineProfile.from_path"
)


def build_gpu_model_to_ranks(rank_gpu_models: list[str]) -> dict[str, list[int]]:
    """Each GPU model of `rank_gpu_models`, one a rank, to its ranks, rank 0's GPU model first."""
    gpu_model_to_ranks: dict[str, list[int]] = {}
    for rank, gpu_model in enumerate(rank_gpu_models):
        gpu_model_to_ranks.setdefault(gpu_model, []).append(rank)
    return gpu_model_to_ranks


def _composed_topology(topology: dict, gpu_count: int) -> dict:
    """`topology`, the profile's one server, composed ceil(`gpu_count` / its GPUs) times. Each copy
    has its own GPUs and the switches that name a `server`; a switch that names none is shared,
    and a link copies with the ends it joins. GPUs are numbered first, server by server, then the
    switches in the profile's node order, a server's switch once a copy. One copy is `topology`
    itself; raises `ValueError` for more of a profile that is not one server."""
    nodes = topology["nodes"]
    gpus = [node for node in nodes if node["type"] == "gpu"]
    copies = max(1, -(-gpu_count // len(gpus)))
    if copies == 1:
        return topology
    if {node["server"] for node in nodes if "server" in node} != {0}:
        raise ValueError(f"a machine of {gpu_count} GPUs composes a profile of one server only")
    per_server = {node["id"] for node in nodes if "server" in node}
    order = [(server, gpu) for server in range(copies) for gpu in gpus]
    order += [
        (server, switch)
        for switch in nodes
        if switch["type"] != "gpu"
        for server in (range(copies) if switch["id"] in per_server else (None,))
    ]
    composed_id = {(server, node["id"]): index for index, (server, node) in enumerate(order)}
    composed_nodes = [
        {**node, "id": index} | ({} if server is None else {"server": server})
        for index, (server, node) in enumerate(order)
    ]

    def copy_id(server, node_id):
        return composed_id[(server if node_id in per_server else None, node_id)]

    links = [
        {**link, "src": copy_id(server, link["src"]), "dst": copy_id(server, link["dst"])}
        for server in range(copies)
        for link in topology["links"]
        if server == 0 or {link["src"], link["dst"]} & per_server
    ]
    switch_ids = [
        index for (_, node_id), index in composed_id.items() if node_id in topology["switch_ids"]
    ]
    return {"nodes": composed_nodes, "switch_ids": switch_ids, "links": links}


def get_default_calibration_directory() -> Path:
    """The default calibration an uncalibrated machine's host costs, memory units and op
    efficiency are read from, and a calibrated one's that its own calibration lacks."""
    return data_dir() / "calibrations" / "h20-node"


def get_gpu_directory(calibration: Path, gpu_model: str) -> Path:
    """The directory of `calibration` that holds what was measured on `gpu_model`."""
    return calibration / "operators" / gpu_model.lower()


def get_default_cuda_terms_path() -> Path:
    """The CUDA terms of the default calibration."""
    calibration = get_default_calibration_directory()
    return get_gpu_directory(calibration, DEFAULT_CALIBRATION_GPU_MODEL) / CUDA_TERMS_FILE


def list_default_calibration_runs() -> tuple[Path, ...]:
    """The runs of the default calibration's profiling tables, whose efficiency models price a GPU
    with no table of its own: an efficiency is a fraction of the datasheet peaks, so an efficiency
    model carries to another GPU's peaks, where its measured times would not."""
    from .frontend.compute_modeling.pricing import list_calibration_runs

    calibration = get_default_calibration_directory()
    return tuple(
        list_calibration_runs(get_gpu_directory(calibration, DEFAULT_CALIBRATION_GPU_MODEL))
    )


def read_default_calibration_accelerator() -> dict:
    """The datasheet of the GPU model the default calibration was measured on, at whose peaks its
    points' efficiencies are read."""
    path = (
        data_dir() / "machine_profiles" / get_default_calibration_directory().name / "machine.json"
    )
    accelerators = json.loads(path.read_text(encoding="utf-8"))["machine"]["accelerators"]
    return accelerators[DEFAULT_CALIBRATION_GPU_MODEL]


def check_accelerators_form(machine: dict) -> None:
    """Raises `ValueError` for a `machine` section that holds `accelerator`, or `accelerators` that
    are no mapping of mappings or hold two names that differ only by case: a calibration holds a
    GPU model's files under its name in lower case (`get_gpu_directory`)."""
    if "accelerator" in machine:
        raise ValueError(f"machine.accelerator is not a field: {ACCELERATORS_FORM}")
    accelerators = machine.get("accelerators", {})
    if not isinstance(accelerators, dict) or not all(
        isinstance(accelerator, dict) for accelerator in accelerators.values()
    ):
        raise ValueError(f"machine.accelerators is {accelerators!r}: {ACCELERATORS_FORM}")
    if len({gpu_model.lower() for gpu_model in accelerators}) < len(accelerators):
        raise ValueError(
            f"machine.accelerators holds names that differ only by case, {list(accelerators)}: a "
            "calibration holds the files of a GPU model under its name in lower case"
        )


def build_gpu_to_model(machine: dict) -> dict[int, str | None]:
    """Each GPU node's id to its GPU model, in the order of the nodes of `machine`, a machine
    section `check_accelerators_form` passes: the node's `gpu_type`, else the one entry of
    `accelerators`; None in a machine that declares neither. Raises `ValueError` for a `gpu_type`
    that `accelerators` lack, and for a node with none where they hold several."""
    accelerators = machine.get("accelerators", {})
    only_gpu_model = next(iter(accelerators)) if len(accelerators) == 1 else None
    gpu_to_model = {}
    for node in machine["topology"]["nodes"]:
        if node["type"] != "gpu":
            continue
        gpu_model = node.get("gpu_type") or only_gpu_model
        if gpu_model is None and accelerators:
            raise ValueError(
                f"GPU node {node['id']} has no gpu_type: where machine.accelerators holds several "
                f"GPU models, here {list(accelerators)}, each GPU node names its own"
            )
        if gpu_model is not None and gpu_model not in accelerators:
            raise ValueError(
                f"GPU node {node['id']}'s gpu_type {gpu_model!r} has no entry in "
                f"machine.accelerators, which holds {list(accelerators)}: add its datasheet"
            )
        gpu_to_model[node["id"]] = gpu_model
    return gpu_to_model


def _check_calibration_layout(calibration: Path, accelerators: dict) -> None:
    """Raises `ValueError` for a `calibration` that holds its CUDA terms at its top level: they are
    one GPU model's, a name in `accelerators`."""
    misplaced = calibration / CUDA_TERMS_FILE
    if misplaced.exists():
        paths = [
            str(get_gpu_directory(calibration, gpu_model) / CUDA_TERMS_FILE)
            for gpu_model in accelerators
        ]
        raise ValueError(
            f"{misplaced}: a calibration holds no CUDA terms at its top level, since they are one "
            f"GPU model's; move the file to that of the GPU model it was measured on: "
            f"{' or '.join(paths)}"
        )


def _get_card(node: dict, path: Path) -> tuple[int, int]:
    """(server, `local_index`) of a GPU `node` of the machine profile `path`. Raises `ValueError`
    for a node that lacks either."""
    lacking = [key for key in ("server", "local_index") if key not in node]
    if lacking:
        raise ValueError(
            f"{path}/machine.json: GPU node {node['id']} has no {' and no '.join(lacking)}: a "
            "calibration finds the card of a GPU node by its server and its local_index, the "
            "card's index on that server in the order of nvidia-smi"
        )
    return node["server"], node["local_index"]


def _check_gpus_exist(gpus, topology: dict, path: Path) -> None:
    """Raises `ValueError` for `gpus` that `topology`, the profile `path`'s composed for them,
    lacks."""
    gpu_ids = {node["id"] for node in topology["nodes"] if node["type"] == "gpu"}
    missing = [gpu for gpu in gpus if gpu not in gpu_ids]
    if missing:
        raise ValueError(
            f"GPUs {missing}: the machine profile {path} composed for {len(gpus)} GPUs has GPUs "
            f"{sorted(gpu_ids)}"
        )


class MachineProfile:
    """A machine's datasheet directory (`machine.json`) with the calibration directories measured
    on it. Read one with `from_path`; pass it to `ultrasim.trace` as `machine`."""

    def __init__(
        self,
        path: Path,
        declared: dict,
        calibrations=(),
        pricers: Mapping[str, Pricer] | None = None,
    ) -> None:
        """`declared`: the datasheet `path`/machine.json; `calibrations`: the calibration
        directories, a file read from the first that holds it; `pricers`: the caller's pricer of
        each device that has one, by its name in `machine.accelerators`. Raises `ValueError` for a
        datasheet that holds a memory unit (a unit is measured, so a calibration holds it), that
        holds a kernel gap outside its GPU model's entry or no `machine.accelerators`, as
        `check_accelerators_form` and `build_gpu_to_model` do, for a name of `pricers` that
        `machine.accelerators` lacks, and for a calibration that holds `cuda_terms.csv` at its top
        level; `TypeError` for a pricer that lacks a method
        (`check_pricer`)."""
        from .frontend.compute_modeling.pricer import check_pricer

        self.path = path
        """The profile directory."""
        self.declared = declared
        """The datasheet, `machine.json` as read."""
        self.calibrations = tuple(Path(calibration) for calibration in calibrations)
        """The calibration directories."""
        measured = [key for key in non_torch_keys if key in declared]
        if measured:
            raise ValueError(
                f"{path}/machine.json holds the measured {measured}: a calibration's "
                "non_torch_units.json holds them"
            )
        try:
            check_accelerators_form(declared["machine"])
            misplaced = [key for key in KERNEL_GAP_KEYS if key in declared]
            if misplaced:
                raise ValueError(f"{misplaced} are not top-level fields: {ACCELERATORS_FORM}")
            if not declared["machine"].get("accelerators"):
                raise ValueError(f"machine.accelerators holds no GPU model: {ACCELERATORS_FORM}")
            build_gpu_to_model(declared["machine"])
        except ValueError as error:
            raise ValueError(f"{path}/machine.json: {error}") from error
        self.pricers = dict(pricers or {})
        """The caller's pricers, by GPU model."""
        accelerators = declared["machine"]["accelerators"]
        unknown = [gpu_model for gpu_model in self.pricers if gpu_model not in accelerators]
        if unknown:
            raise ValueError(
                f"pricers names {unknown}, which machine.accelerators of {path}/machine.json does "
                f"not hold: it holds {list(accelerators)}"
            )
        for gpu_model, pricer in self.pricers.items():
            check_pricer(gpu_model, pricer)
        for calibration in self.calibrations:
            _check_calibration_layout(calibration, accelerators)
        units_path = self.calibrated("non_torch_units.json")
        units = json.loads(units_path.read_text(encoding="utf-8")) if units_path else {}
        self.nccl_connect_bytes = None
        """The bytes an NCCL group's first collective adds beyond torch's, by group size; None if
        unmeasured."""
        if "nccl_connect_bytes" in units:
            self.nccl_connect_bytes = {
                int(size): count for size, count in units["nccl_connect_bytes"].items()
            }
        self.expert_parallel_bytes = units.get("expert_parallel_bytes")
        """The measured non-torch bytes of the expert-parallel group; None if unmeasured."""
        self.cuda_graph_bytes = units.get("cuda_graph_bytes")
        """The measured non-torch bytes of CUDA graphs; None if unmeasured."""
        self.kernel_image_bytes = units.get("kernel_image_bytes")
        """The measured bytes of the kernel image; None if unmeasured."""
        self.trainer_non_torch_bytes = units.get("trainer_non_torch_bytes")
        """The measured bytes a training process holds beyond PyTorch's; None if unmeasured."""
        self.workspace_bytes = units.get("workspace_bytes")
        """The bytes of PyTorch memory a thread's math library workspaces (cuBLAS and cuBLASLt)
        hold until the process ends, for each thread that runs a GEMM, `scripts.non_torch_units
        --workspace-threads`; None if unmeasured."""

    def is_calibrated(self, gpu_model: str) -> bool:
        """Whether a run of a calibration, the default calibration's included, holds
        `gpu_model`."""
        return bool(self.list_profiling_runs(gpu_model))

    def list_rank_gpu_models(self, gpus) -> list[str]:
        """The GPU model of each rank, rank r on `gpus[r]`, a GPU node id of the machine composed
        for `gpus` (`sim_config`). Raises `ValueError` for a GPU it lacks."""
        gpu_to_node = self._build_gpu_to_node(gpus)
        return [gpu_to_node[gpu]["gpu_type"] for gpu in gpus]

    def _build_gpu_to_node(self, gpus) -> dict[int, dict]:
        """Each GPU node id of the machine composed for `gpus` to its node as the profile declares
        it, its `gpu_type` the GPU model it has (`build_gpu_to_model`)."""
        gpus = list(gpus)
        machine = self.declared["machine"]
        topology = _composed_topology(machine["topology"], len(gpus))
        _check_gpus_exist(gpus, topology, self.path)
        gpu_to_model = build_gpu_to_model({**machine, "topology": topology})
        return {
            node["id"]: {**node, "gpu_type": gpu_to_model[node["id"]]}
            for node in topology["nodes"]
            if node["type"] == "gpu"
        }

    def get_rank_cards(self, gpus, rank: int) -> tuple[str, list[int]]:
        """The GPU model of `rank`, which runs on `gpus[rank]`, and the `local_index` of each card
        of that GPU model on the rank's server, in rising order, whether or not a rank runs on it.
        Raises `ValueError` for a `rank` that `gpus` lack."""
        if not 0 <= rank < len(gpus):
            raise ValueError(f"rank {rank}: the experiment has ranks 0 to {len(gpus) - 1}")
        gpu_to_node = self._build_gpu_to_node(gpus)
        gpu_model = gpu_to_node[gpus[rank]]["gpu_type"]
        rank_server, _ = _get_card(gpu_to_node[gpus[rank]], self.path)
        cards = [
            _get_card(node, self.path)
            for node in gpu_to_node.values()
            if node["gpu_type"] == gpu_model
        ]
        return gpu_model, sorted(
            local_index for server, local_index in cards if server == rank_server
        )

    def get_rank_gpu_model(self, gpus) -> str:
        """The one GPU model of `gpus` (`list_rank_gpu_models`), for a serving simulation the GPUs
        of the whole machine: its programs run on every one. Raises `ValueError` for several: a
        serving simulation gives every rank the times of one GPU model."""
        gpu_models = list(dict.fromkeys(self.list_rank_gpu_models(gpus)))
        if len(gpu_models) > 1:
            raise ValueError(
                f"the GPUs {list(gpus)} of the machine profile {self.path} are on several GPU "
                f"models {gpu_models}, and a serving simulation runs its programs on every GPU of "
                "the machine at the times of one; use a machine profile of one GPU model"
            )
        return gpu_models[0]

    def calibrated(self, name: str | Path) -> Path | None:
        """The file `name`, a path relative to a calibration, in the first calibration
        that holds it; None in none."""
        return next(iter(self.list_calibration_files(name)), None)

    def list_calibration_files(self, name: str | Path) -> tuple[Path, ...]:
        """The file `name`, a path relative to a calibration, of each calibration that holds it, in
        the order listed."""
        paths = (calibration / name for calibration in self.calibrations)
        return tuple(path for path in paths if path.exists())

    @classmethod
    def from_path(
        cls, path, calibrations=(), pricers: Mapping[str, Pricer] | None = None
    ) -> MachineProfile:
        """The machine profile of the directory `path` (it holds `machine.json`), with
        `calibrations`, the directories of points measured on it, read before the default
        calibration, and `pricers`, a mapping from a device's name in `machine.accelerators` to the
        `ultrasim.Pricer` that prices it in an `ultrasim.trace`, in place of the built-in GPU
        pricing. Raises `ValueError` and `TypeError` as the constructor does."""
        path = Path(path)
        declared = json.loads((path / "machine.json").read_text(encoding="utf-8"))
        return cls(path, declared, calibrations, pricers)

    def config(self) -> dict:
        """The machine's part of an `ultrasim.config.v1` config."""
        return {key: value for key, value in self.declared.items() if key not in profile_keys}

    def sim_config(self, gpus) -> dict:
        """The `ultrasim.config.v1` config of `gpus`: the profile's server composed ceil(gpus /
        its GPU count) times, then cut to `gpus`, GPUs first and renumbered in their order, then
        the switches. `gpus` are GPU node ids of the composed machine; raises `ValueError` for one
        it lacks, or, where the profile's server is composed, for `gpus` that hold more GPUs on one
        of its copies than on another. A profile that declares its servers keeps the share `gpus`
        take of them (8 + 4 of two servers of eight)."""
        gpus = list(gpus)
        machine = copy.deepcopy(self.declared["machine"])
        profile_gpu_count = sum(1 for node in machine["topology"]["nodes"] if node["type"] == "gpu")
        composed = len(gpus) > profile_gpu_count
        topology = _composed_topology(machine["topology"], len(gpus))
        _check_gpus_exist(gpus, topology, self.path)
        gpu_nodes = {node["id"]: node for node in topology["nodes"] if node["type"] == "gpu"}
        switches = [node for node in topology["nodes"] if node["type"] != "gpu"]
        renumbered = {gpu: index for index, gpu in enumerate(gpus)}
        renumbered.update({node["id"]: len(gpus) + index for index, node in enumerate(switches)})
        servers = [gpu_nodes[gpu].get("server") for gpu in gpus]
        if composed and len({servers.count(server) for server in servers}) > 1:
            raise ValueError(
                f"GPUs {gpus} take an uneven share of the servers composed from the machine "
                f"profile {self.path}: a composed machine holds the same GPU count on each server"
            )
        nodes = [
            {**gpu_nodes[gpu], "id": index, "local_index": servers[:index].count(servers[index])}
            for index, gpu in enumerate(gpus)
        ]
        for node in nodes:
            if "nic" in node:
                home = node["nic"]["home"]
                if home not in renumbered:
                    raise ValueError(
                        f"GPU {gpus[node['id']]}'s NIC home is GPU {home}, which the cut to "
                        f"{gpus} leaves out of the machine profile {self.path}"
                    )
                nic = {**node["nic"], "home": renumbered[home]}
                if "p2p" in nic:
                    lacking = [
                        gpu for arm in nic["p2p"].values() for gpu in arm if gpu not in renumbered
                    ]
                    if lacking:
                        raise ValueError(
                            f"GPU {gpus[node['id']]}'s p2p NICs {lacking} are left out of the cut "
                            f"to {gpus} of the machine profile {self.path}"
                        )
                    nic["p2p"] = {
                        arm: [renumbered[gpu] for gpu in ids] for arm, ids in nic["p2p"].items()
                    }
                node["nic"] = nic
        nodes += [{**node, "id": renumbered[node["id"]]} for node in switches]
        links = [
            {**link, "src": renumbered[link["src"]], "dst": renumbered[link["dst"]]}
            for link in topology["links"]
            if link["src"] in renumbered and link["dst"] in renumbered
        ]
        machine["topology"] = {
            "nodes": nodes,
            "switch_ids": [renumbered[node] for node in topology["switch_ids"]],
            "links": links,
        }
        metadata = machine["metadata"]
        metadata.update(
            num_nodes=len(set(servers)),
            num_gpus=len(gpus),
            num_gpus_per_node=max(servers.count(server) for server in servers),
        )
        metadata["astra_ns3"].update(
            node_count=len(nodes), switch_count=len(switches), link_count=len(links)
        )
        return {"format": "ultrasim.config.v1", **self.config(), "machine": machine}

    def list_profiling_runs(self, gpu_model: str) -> tuple[Path, ...]:
        """The runs of the profiling table of `gpu_model`, highest precedence first: the runs of its
        directory (`get_gpu_directory`) of each calibration, newest first, the
        calibrations in the order listed, then the default calibration's
        (`get_default_calibration_directory`), listed or not. `ProfilingTable.from_run_directories`
        reads them. Empty when no calibration holds the GPU: every op call time is then
        estimated."""
        from .frontend.compute_modeling.pricing import list_calibration_runs

        runs = []
        seen = set()
        for calibration in (*self.calibrations, get_default_calibration_directory()):
            if calibration.resolve() not in seen:
                seen.add(calibration.resolve())
                runs += list_calibration_runs(get_gpu_directory(calibration, gpu_model))
        return tuple(runs)

    def accelerator(self, gpu_model: str) -> dict:
        """The datasheet of `gpu_model`, its entry of the machine section's `accelerators`, and
        `pcie_bytes_per_s`, refused without a field a simulation reads or without the compute
        capability a trace is at (`ValueError`): a trace never falls back on the tracing host's
        GPU."""
        from .frontend.compute_modeling.pricing import ACCELERATOR_FIELDS

        fields = (
            *ACCELERATOR_FIELDS,
            "compute_capability",
            "gpu_memory_bytes",
            *KERNEL_GAP_KEYS,
        )
        declared = self.declared["machine"]["accelerators"][gpu_model]
        lacking = [field for field in fields if field not in declared]
        lacking += [field for field in ("pcie_bytes_per_s",) if field not in self.declared]
        if lacking:
            raise ValueError(
                f"{self.path}/machine.json: a simulation reads {list(fields)} of "
                f"machine.accelerators[{gpu_model!r}] and pcie_bytes_per_s; it lacks {lacking}"
            )
        return {**declared, "pcie_bytes_per_s": self.declared["pcie_bytes_per_s"]}

    def host_profile(self, gpu_model: str):
        """The `HostProfile` of the ranks on `gpu_model`: each row of the machine's
        `host_costs.csv` and of the `cuda_terms.csv` of `gpu_model` from the first calibration that
        holds it, the default calibration's for a row none holds."""
        from .frontend.host_cost import HostProfile

        return HostProfile.load(
            self.list_calibration_files("host_costs.csv"),
            self.list_calibration_files(get_gpu_directory(Path(), gpu_model) / CUDA_TERMS_FILE),
        )

    def build_pricer(self, gpu_model: str, host_profile) -> Pricer:
        """The pricer of `gpu_model` for one recording: the caller's object where `pricers` names
        it, else a new `GpuPricer`, which adds up the times of the one recording, on the profiling
        runs of `gpu_model` and the recording's `host_profile` (`host_profile`)."""
        from .frontend.operator_cost import GpuPricer, build_recording_pricer

        if gpu_model in self.pricers:
            return self.pricers[gpu_model]
        return GpuPricer(build_recording_pricer(self, gpu_model), host_profile)

    def non_torch_units(self) -> tuple[MachineProfile, bool]:
        """The profile whose memory units price the serving engine's non-torch term, and whether
        they are measured: this one's when a calibration holds them, else the default
        calibration's."""
        if self.nccl_connect_bytes is not None:
            return self, True
        return self._build_default_calibration_profile(), False

    def get_trainer_non_torch_bytes(self) -> tuple[int, bool]:
        """The bytes a training process holds beyond PyTorch's, and whether they are measured: this
        profile's when a calibration holds them, else the default calibration's."""
        if self.trainer_non_torch_bytes is not None:
            return self.trainer_non_torch_bytes, True
        return self._build_default_calibration_profile().trainer_non_torch_bytes, False

    def _build_default_calibration_profile(self) -> MachineProfile:
        return MachineProfile(self.path, self.declared, (get_default_calibration_directory(),))
