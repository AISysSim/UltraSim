# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A machine profile: the datasheet of one machine, `machine.json` in its directory. It holds a
config's machine facts (its `machine` section, `payload_mtu_bytes`, `nccl_channels`),
`graph_kernel_gap_ns` (the device gap before each kernel a CUDA graph launches on this GPU, in ns),
`eager_kernel_gap_ns` (the device gap before each device event, a kernel, memset or memcpy, launched
outside a CUDA graph while the host keeps the stream fed, in ns: the device-wide idle of a steady
eager step in gaps a host stall does not explain and its collectives do not end, over its device
events but its collectives' launches) and `pcie_bytes_per_s` (the host link's datasheet
peak, one direction). The machine section's `accelerator` holds the GPU's datasheet facts an
estimate reads and `gpu_memory_bytes`, the simulated GPU's memory as the driver reports its
total (what vLLM sizes its KV cache from; a profile with no driver reading writes the datasheet
capacity in decimal bytes), its
`collective_tables` the published collective tables the lowering prices each tuned collective from,
and its `collective_library` (`name`, `version`) the collective library the machine's runs load,
which NCCL's tuner checks against the libraries whose decisions it reproduces.

A calibration: a directory of points measured on that machine, which an Experiment names in
`hardware.calibrations` and `ultrasim calibrate` writes. `operators/<gpu>/<run id>/` is a run of
the GPU's profiling table (`ProfilingTable`): the table merges every run of every calibration the
Experiment names, and the default calibration's; `host_costs.csv` the host's category table and
`cuda_terms.csv` its CUDA terms (`HostProfile`); `non_torch_units.json` the memory units:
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
scratch). Each other file is read from the first
calibration holding it, the default calibration's (`get_default_calibration_directory`) where none
does. A GPU's profiling table always holds the default calibration's runs of that GPU. A machine is
uncalibrated when no run holds its GPU: every op call time is then estimated on the default
calibration's efficiency models at its own datasheet's peaks (`list_default_calibration_runs`).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from .paths import data_dir

non_torch_keys = (
    "nccl_connect_bytes",
    "expert_parallel_bytes",
    "cuda_graph_bytes",
    "kernel_image_bytes",
    "trainer_non_torch_bytes",
    "workspace_bytes",
)
profile_keys = ("graph_kernel_gap_ns", "eager_kernel_gap_ns", "pcie_bytes_per_s")
calibrate_hint = (
    "this simulation is uncalibrated: no calibration holds a run of its GPU, so every op call "
    "time is a datasheet estimate (the roofline at the machine profile's peaks over the default "
    "calibration's efficiency). "
    "ultrasim calibrate --type gpu --input <this experiment> --out <dir> measures "
    "this experiment into a calibration; name it in hardware.calibrations"
)
CALLER_PRICER_HINT = (
    "this simulation is uncalibrated: no calibration holds a run of its GPU. Its operation times "
    "come from the pricer passed to ultrasim.trace; the scratch bytes of its GPU kernels are "
    "unmeasured and count 0"
)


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


def list_default_calibration_runs() -> tuple[Path, ...]:
    """The runs of the default calibration's profiling tables, whose efficiency models price a GPU
    with no table of its own: an efficiency is a fraction of the datasheet peaks, so an efficiency
    model carries to another GPU's peaks, where its measured times would not."""
    from .frontend.compute_modeling.pricing import list_calibration_runs

    return tuple(list_calibration_runs(get_default_calibration_directory() / "operators" / "h20"))


def read_default_calibration_accelerator() -> dict:
    """The `accelerator` of the machine the default calibration was measured on, at whose peaks its
    points' efficiencies are read."""
    path = (
        data_dir() / "machine_profiles" / get_default_calibration_directory().name / "machine.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))["machine"]["accelerator"]


class MachineProfile:
    """A machine's datasheet directory (`machine.json`) with the calibration directories measured
    on it. Read one with `from_path`; pass it to `ultrasim.trace` as `machine`."""

    def __init__(self, path: Path, declared: dict, calibrations=()) -> None:
        """`declared`: the datasheet `path`/machine.json; `calibrations`: the calibration
        directories, a file read from the first that holds it. A datasheet holding a memory unit is
        refused: a unit is measured, so a calibration holds it. Raises `ValueError` for that
        datasheet."""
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
        units_path = self.calibrated("non_torch_units.json")
        units = json.loads(units_path.read_text(encoding="utf-8")) if units_path else {}
        self.graph_kernel_gap_ns = declared["graph_kernel_gap_ns"]
        """The gap between two kernels of a CUDA graph, in ns."""
        self.eager_kernel_gap_ns = declared["eager_kernel_gap_ns"]
        """The gap before each kernel launched outside a CUDA graph, in ns."""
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
        self.gpu_memory_bytes = declared["machine"]["accelerator"]["gpu_memory_bytes"]
        """The GPU's memory, in bytes."""

    @property
    def gpu(self) -> str:
        """The GPU type of the machine's GPU nodes (`H20`)."""
        return next(
            node["gpu_type"]
            for node in self.declared["machine"]["topology"]["nodes"]
            if node["type"] == "gpu"
        )

    @property
    def is_calibrated(self) -> bool:
        """Whether a run of a calibration, the default calibration's included, holds the machine's
        GPU."""
        return bool(self.list_profiling_runs(self.gpu))

    def calibrated(self, name: str) -> Path | None:
        """`name` in the first calibration that holds it; None in none."""
        for calibration in self.calibrations:
            if (calibration / name).exists():
                return calibration / name
        return None

    @classmethod
    def from_path(cls, path, calibrations=()) -> MachineProfile:
        """The machine profile of the directory `path` (it holds `machine.json`), with
        `calibrations`, the directories of points measured on it, read before the default
        calibration. Raises `ValueError` as the constructor does."""
        path = Path(path)
        declared = json.loads((path / "machine.json").read_text(encoding="utf-8"))
        return cls(path, declared, calibrations)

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
        gpu_nodes = {node["id"]: node for node in topology["nodes"] if node["type"] == "gpu"}
        missing = [gpu for gpu in gpus if gpu not in gpu_nodes]
        if missing:
            raise ValueError(
                f"GPUs {missing}: the machine profile {self.path} composed for {len(gpus)} GPUs "
                f"has GPUs {sorted(gpu_nodes)}"
            )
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

    def check_gpu(self, gpu: str, machine: dict) -> None:
        """Raises `ValueError` unless `gpu` is the one GPU type of `machine` (a config's machine
        section)."""
        nodes = machine["topology"]["nodes"]
        gpu_types = {node["gpu_type"] for node in nodes if node["type"] == "gpu"}
        if gpu_types != {gpu}:
            raise ValueError(
                f"hardware.gpu {gpu}; the machine profile {self.path} has {sorted(gpu_types)}"
            )

    def list_profiling_runs(self, gpu: str) -> tuple[Path, ...]:
        """The runs of the profiling table of the GPU type `gpu`, highest precedence first: the
        runs of `operators/<gpu>` of each calibration, newest first, the calibrations in the order
        listed, then the default calibration's (`get_default_calibration_directory`), listed or not.
        `ProfilingTable.from_run_directories` reads them. Empty when no calibration holds the GPU:
        every op call time is then estimated."""
        from .frontend.compute_modeling.pricing import list_calibration_runs

        runs = []
        seen = set()
        for calibration in (*self.calibrations, get_default_calibration_directory()):
            if calibration.resolve() not in seen:
                seen.add(calibration.resolve())
                runs += list_calibration_runs(calibration / "operators" / gpu.lower())
        return tuple(runs)

    def accelerator(self) -> dict:
        """The machine section's `accelerator` and `pcie_bytes_per_s`, refused without a field an
        estimate reads or without the compute capability a trace is at (`ValueError`): a trace
        never falls back on the tracing host's GPU."""
        from .frontend.compute_modeling.pricing import ACCELERATOR_FIELDS

        fields = (*ACCELERATOR_FIELDS, "compute_capability")
        declared = self.declared["machine"].get("accelerator", {})
        lacking = [field for field in fields if field not in declared]
        lacking += [field for field in ("pcie_bytes_per_s",) if field not in self.declared]
        if lacking:
            raise ValueError(
                f"{self.path}/machine.json: an estimate and a trace read the GPU's datasheet "
                f"machine.accelerator {list(fields)} and pcie_bytes_per_s; it lacks {lacking}"
            )
        return {**declared, "pcie_bytes_per_s": self.declared["pcie_bytes_per_s"]}

    def host_profile(self):
        """The machine's `HostProfile`: its calibration's `host_costs.csv` and `cuda_terms.csv`,
        the default calibration's for a table no calibration holds."""
        from .frontend.host_cost import HostProfile

        return HostProfile.load(
            self.calibrated("host_costs.csv"), self.calibrated("cuda_terms.csv")
        )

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
