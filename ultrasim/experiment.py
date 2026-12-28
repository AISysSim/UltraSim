# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`Experiment`: one simulation as one YAML file (every input declared, an unknown field or an unset
required one refused): `hardware`, optionally `sweep`, and exactly one kind, `serving`, `training`,
`chakra_et` or `simai`. A serving or training experiment adds its `model` and its `workload`, and
its programs are recorded from the framework; a chakra_et experiment's one program is its Chakra
trace files (`chakra_et`) on the machine and network its `hardware` declares inline, and a simai
experiment's is its SimAI workload file (`simai`) on that machine and network. A section uses its
framework's own option names; an option left unset takes the installed framework's default.
`serving.options`, an instance's `options` and `training.options` are mappings whose keys come from
the framework engine's closed table (`vllm_options`, `megatron_options`: name to type), an unknown
key or a value not of its row's type refused at load. A top-level key the kind does not own is
refused like any unknown key. Every path resolves against the working directory.

    experiment = Experiment.from_yaml(
        "examples/vllm_pd_qwen3_30b_a3b/tp4_8gpu_2srv.yaml",
        overrides=["serving.options.max_num_seqs=512"],
    )
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .machine_profile import check_accelerators_form

experiment_kinds = ("serving", "training", "chakra_et", "simai")


@dataclass(frozen=True)
class Hardware:
    """A serving or training experiment's: `gpus`; `machine_profile`, the machine's datasheet
    directory; `calibrations`, the directories of points measured on it
    (`ultrasim.machine_profile`), read before the default calibration. A chakra_et or simai
    experiment's: `machine`, the machine section (`topology` and, where declared, `accelerators` and
    `collective_tables`); `network`, `SimConfig`'s network settings by their own names
    (`network_keys`), an unset one taking `SimConfig`'s default."""

    gpus: int | None = None
    """The count of GPUs the experiment uses (serving or training)."""
    machine_profile: Path | None = None
    """The machine profile directory (serving or training); None takes none."""
    calibrations: tuple[Path, ...] = ()
    """The calibration directories, read before the default calibration."""
    machine: dict | None = None
    """The machine section of a chakra_et or simai experiment."""
    network: dict = field(default_factory=dict)
    """The network settings a chakra_et or simai experiment overrides, by `SimConfig`'s names."""


@dataclass(frozen=True)
class ChakraEt:
    """`prefix`: rank r's Chakra trace file is `<prefix>.<r>.et`, one a GPU of
    `hardware.machine.topology`."""

    prefix: str
    """The path of every rank's trace file up to `.<r>.et`."""


@dataclass(frozen=True)
class Simai:
    """`workload`: a SimAI workload file, one rank a GPU of `hardware.machine.topology`."""

    workload: Path
    """The SimAI workload file."""


@dataclass(frozen=True)
class Instance:
    """One serving instance."""

    role: str
    """`prefill`, `decode` or `both`."""
    gpus: tuple[int, ...]
    """The GPUs the instance runs on."""
    options: dict = field(default_factory=dict)
    """`vllm_options` keys, over `serving.options`."""


# the forced-routing strategies whose draw the simulation prices (`Serving.routing_draw`)
routing_draws = ("uniform_random",)
# the per-expert loads a launch's routing gives a fused MoE call (`Serving.expert_routing`)
expert_routings = ("uniform", "balanced")


@dataclass(frozen=True)
class Serving:
    """The `serving` section of a serving experiment."""

    engine: str
    """The serving engine's name."""
    options: dict
    """vLLM's `EngineArgs` fields (`vllm_options`), unset ones taking vLLM's defaults."""
    instances: tuple[Instance, ...]
    """The serving instances."""
    kv_transfer_bytes_per_s: float | None = None
    """The measured rate of a KV handed from prefill to decode."""
    routing_draw: str | None = None
    """The forced-routing strategy the launch sets (`VLLM_MOE_ROUTING_SIMULATION_STRATEGY`): its
    engine runs vLLM's draw once a MoE layer a step, and the simulation prices it; None: no draw."""
    expert_routing: str = "uniform"
    """The per-expert loads the launch's routing gives a fused MoE call: `uniform`, a random
    draw's (vLLM's router or `uniform_random`); `balanced`, a forced routing whose token t takes
    the experts (t mod E / k) + j E / k, j < k (exactly balanced). A fused_moe point is measured
    at its own routing, and the hottest rank is the call's own under `balanced`."""
    enable_symbolic_tracing: bool = False
    """Whether the engine's model traces its forward once at a symbolic token count and binds it
    at each step shape (`symbolic_step.SymbolicStep`), the results equal to the concrete trace's;
    off, every step shape is traced concretely."""

    def instance_options(self) -> dict:
        """The `EngineArgs` options every instance runs: `options` under each instance's own, equal
        for all (refused at load otherwise)."""
        return {**self.options, **self.instances[0].options}


@dataclass(frozen=True)
class Workload:
    """The `workload` section of a serving or training experiment."""

    file: Path
    """The workload file."""
    sampling: dict = field(default_factory=dict)
    """Every request's sampling parameters, by vLLM's `SamplingParams` names."""
    clients: int | None = None
    """Closed loop: this many sessions open at once; None is open loop, at `arrival_ns`."""


@dataclass(frozen=True)
class Training:
    """The `training` section of a training experiment."""

    engine: str
    """The training engine's name."""
    options: dict
    """The engine's own option names (`megatron_options`, `TORCHTITAN_OPTIONS`), unset ones taking
    its defaults."""
    gpus: tuple[int, ...]
    """The GPUs the training uses."""


@dataclass(frozen=True)
class Memory:
    """The memory terms no trace reads, each measured on the cell's own real execution: the trainer
    process's share beyond PyTorch's allocation. The serving engine's non-torch term is priced from
    the machine profile's `nccl_connect_bytes` and `kernel_image_bytes`.
    """

    trainer_non_torch_bytes: int | None = None
    """The trainer process's bytes beyond PyTorch's reserved memory, as measured; None reads the
    calibration's."""


@dataclass(frozen=True)
class Experiment:
    """One simulation's declared inputs, read from an Experiment YAML by `from_yaml` or from a
    mapping by `from_dict`. `hardware` is always set; `serving`, `training`, `chakra_et` or `simai`
    is set, only one of them (`kind`); `model` and `workload` belong to a serving or training
    experiment, and `sweep` maps a dotted key to the values it takes."""

    hardware: Hardware
    """The `Hardware` section: the GPUs and machine profile of a serving or training experiment, the
    machine and network of a chakra_et or simai experiment."""
    model: str | None = None
    """A directory (config.json and the weights), a Hugging Face `config.json`, or a Hugging Face
    id (`org/name`); None for a chakra_et or simai experiment."""
    workload: object = None
    """The `Workload` of a serving or training experiment."""
    serving: Serving | None = None
    """The serving section; None for another kind."""
    training: Training | None = None
    """The training section; None for another kind."""
    chakra_et: ChakraEt | None = None
    """The chakra_et section; None for another kind."""
    simai: Simai | None = None
    """The simai section; None for another kind."""
    memory: Memory = field(default_factory=Memory)
    """The measured memory terms no trace reads."""
    sweep: dict = field(default_factory=dict)
    """Dotted key to the values it takes; empty for no sweep."""

    @property
    def kind(self) -> str:
        """The one of `experiment_kinds` the experiment declares."""
        return next(kind for kind in experiment_kinds if getattr(self, kind) is not None)

    @property
    def rank_gpus(self) -> tuple[int, ...]:
        """The GPU node of each rank of a serving or training experiment, in rank order:
        `training.gpus`, or the GPUs of each serving instance in turn."""
        if self.training is not None:
            return self.training.gpus
        return tuple(gpu for instance in self.serving.instances for gpu in instance.gpus)

    @classmethod
    def from_yaml(cls, path, overrides=()) -> Experiment:
        """The Experiment the YAML file at `path` declares. `overrides` is a sequence of
        `dotted.key=value` strings, each applied to the file's mapping before it is checked, its
        value read as YAML (`serving.options.max_num_seqs=512`). Raises `ValueError` for an
        override that is not `key=value` or names a key under a non-section, for a file that is
        not YAML, and for every refusal of `from_dict`."""
        try:
            declared = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"{path} is not valid YAML: {error}") from error
        for override in overrides:
            apply_override(declared, override)
        return cls.from_dict(declared)

    def to_yaml(self) -> str:
        """The experiment as YAML text, in the key order `to_dict` gives."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_dict(cls, declared: dict) -> Experiment:
        """The Experiment `declared` (the mapping an Experiment YAML holds) declares. Raises
        `ValueError` for a `declared` that is no mapping, declares none or more than one kind, has
        an unknown key or lacks a required one, or holds a value its field does not take."""
        if not isinstance(declared, dict):
            raise ValueError(f"experiment is a mapping, not {declared!r}")
        kinds = [kind for kind in experiment_kinds if declared.get(kind) is not None]
        if len(kinds) != 1:
            raise ValueError(
                f"an experiment declares exactly one of {list(experiment_kinds)}, not {kinds}"
            )
        if kinds == ["chakra_et"]:
            top = checked(
                "experiment", declared, required=("hardware", "chakra_et"), optional=("sweep",)
            )
            return cls(
                hardware=trace_hardware_from_dict(top["hardware"]),
                chakra_et=chakra_et_from_dict(top["chakra_et"]),
                sweep=dict(top.get("sweep", {})),
            )
        if kinds == ["simai"]:
            top = checked(
                "experiment", declared, required=("hardware", "simai"), optional=("sweep",)
            )
            return cls(
                hardware=trace_hardware_from_dict(top["hardware"]),
                simai=simai_from_dict(top["simai"]),
                sweep=dict(top.get("sweep", {})),
            )
        top = checked(
            "experiment",
            declared,
            required=("model", "hardware", "workload", kinds[0]),
            optional=("memory", "sweep"),
        )
        hardware = framework_hardware_from_dict(top["hardware"])
        serving = training = None
        if top.get("training") is not None:
            training = training_from_dict(top["training"])
        if top.get("serving") is not None:
            serving = serving_from_dict(top["serving"])
        declared = checked(
            "workload", top["workload"], required=("file",), optional=("sampling", "clients")
        )
        clients = declared.get("clients")
        if clients is not None and (type(clients) is not int or clients < 1):
            raise ValueError(f"workload.clients is a count of 1 or more, not {clients!r}")
        workload = Workload(Path(declared["file"]), dict(declared.get("sampling", {})), clients)
        memory = Memory(
            **checked(
                "memory",
                top.get("memory") or {},
                required=(),
                optional=tuple(item.name for item in fields(Memory)),
            )
        )
        return cls(
            model=str(top["model"]),
            hardware=hardware,
            workload=workload,
            serving=serving,
            training=training,
            memory=memory,
            sweep=dict(top.get("sweep", {})),
        )

    def to_dict(self) -> dict:
        """The experiment as the mapping an Experiment YAML holds; a field left unset is
        omitted."""
        if self.chakra_et is not None:
            return chakra_et_to_dict(self)
        if self.simai is not None:
            return simai_to_dict(self)
        hardware = {"gpus": self.hardware.gpus}
        if self.hardware.machine_profile is not None:
            hardware["machine_profile"] = str(self.hardware.machine_profile)
        if self.hardware.calibrations:
            hardware["calibrations"] = [str(path) for path in self.hardware.calibrations]
        declared = {"model": self.model, "hardware": hardware}
        if self.serving is not None:
            declared["serving"] = serving_to_dict(self.serving)
        if self.training is not None:
            declared["training"] = training_to_dict(self.training)
        declared["workload"] = workload_to_dict(self.workload)
        memory = {
            item.name: getattr(self.memory, item.name)
            for item in fields(Memory)
            if getattr(self.memory, item.name) is not None
        }
        if memory:
            declared["memory"] = memory
        if self.sweep:
            declared["sweep"] = self.sweep
        return declared


def chakra_et_to_dict(experiment: Experiment) -> dict:
    hardware = {"machine": experiment.hardware.machine}
    if experiment.hardware.network:
        hardware["network"] = experiment.hardware.network
    declared = {"hardware": hardware, "chakra_et": dict(vars(experiment.chakra_et))}
    if experiment.sweep:
        declared["sweep"] = experiment.sweep
    return declared


def simai_to_dict(experiment: Experiment) -> dict:
    hardware = {"machine": experiment.hardware.machine}
    if experiment.hardware.network:
        hardware["network"] = experiment.hardware.network
    declared = {"hardware": hardware, "simai": {"workload": str(experiment.simai.workload)}}
    if experiment.sweep:
        declared["sweep"] = experiment.sweep
    return declared


def network_keys() -> tuple[str, ...]:
    """The settings `hardware.network` takes: `SimConfig`'s fields less the machine, which
    `hardware.machine` holds, and the serving loop's instances, which no trace has."""
    from ultrasim.engine.config.sim_config import SimConfig

    return tuple(
        item.name for item in fields(SimConfig) if item.name not in ("physical_topology", "serving")
    )


def build_hardware_config(hardware: Hardware) -> dict:
    """The `ultrasim.config.v1` content of a chakra_et or simai experiment's `hardware`: its
    machine, a relative `topology.device_directory` made absolute against the working directory,
    beside its network settings."""
    from ultrasim.engine.config.sim_config import config_format

    machine = dict(hardware.machine)
    topology = machine.get("topology")
    if isinstance(topology, dict) and "device_directory" in topology:
        directory = str(Path(topology["device_directory"]).resolve())
        machine["topology"] = {**topology, "device_directory": directory}
    return {"format": config_format, "machine": machine, **hardware.network}


def framework_hardware_from_dict(declared) -> Hardware:
    if isinstance(declared, dict) and "gpu" in declared:
        raise ValueError(
            "hardware.gpu is not a field, remove the line: the machine profile's GPU nodes name "
            "their GPU model (gpu_type)"
        )
    declared = checked(
        "hardware",
        declared,
        required=("gpus",),
        optional=("machine_profile", "calibrations"),
    )
    calibrations = declared.get("calibrations") or []
    if not isinstance(calibrations, list) or not all(
        isinstance(calibration, str) for calibration in calibrations
    ):
        raise ValueError(
            f"hardware.calibrations is a list of calibration directories, not {calibrations!r}"
        )
    profile = declared.get("machine_profile")
    return Hardware(
        gpus=declared["gpus"],
        machine_profile=None if profile is None else Path(profile),
        calibrations=tuple(Path(calibration) for calibration in calibrations),
    )


def trace_hardware_from_dict(declared) -> Hardware:
    declared = checked("hardware", declared, required=("machine",), optional=("network",))
    if not isinstance(declared["machine"], dict):
        raise ValueError(f"hardware.machine is a mapping, not {declared['machine']!r}")
    try:
        check_accelerators_form(declared["machine"])
    except ValueError as error:
        raise ValueError(f"hardware.{error}") from error
    network = checked(
        "hardware.network", declared.get("network") or {}, required=(), optional=network_keys()
    )
    return Hardware(machine=declared["machine"], network=dict(network))


def chakra_et_from_dict(declared) -> ChakraEt:
    declared = checked("chakra_et", declared, required=("prefix",), optional=())
    prefix = declared["prefix"]
    if not isinstance(prefix, str) or not prefix:
        raise ValueError(
            f"chakra_et.prefix is the path of the trace files up to .<r>.et, not {prefix!r}"
        )
    return ChakraEt(prefix)


def simai_from_dict(declared) -> Simai:
    declared = checked("simai", declared, required=("workload",), optional=())
    workload = declared["workload"]
    if not isinstance(workload, str) or not workload:
        raise ValueError(f"simai.workload is the path of a SimAI workload file, not {workload!r}")
    return Simai(Path(workload))


def workload_to_dict(workload: Workload) -> dict:
    declared = {"file": str(workload.file)}
    if workload.sampling:
        declared["sampling"] = workload.sampling
    if workload.clients is not None:
        declared["clients"] = workload.clients
    return declared


def serving_to_dict(serving: Serving) -> dict:
    instances = []
    for instance in serving.instances:
        item = {"role": instance.role, "gpus": list(instance.gpus)}
        if instance.options:
            item["options"] = instance.options
        instances.append(item)
    declared = {"engine": serving.engine}
    if serving.options:
        declared["options"] = serving.options
    declared["instances"] = instances
    if serving.kv_transfer_bytes_per_s is not None:
        declared["kv_transfer_bytes_per_s"] = serving.kv_transfer_bytes_per_s
    if serving.routing_draw is not None:
        declared["routing_draw"] = serving.routing_draw
    if serving.expert_routing != "uniform":
        declared["expert_routing"] = serving.expert_routing
    if serving.enable_symbolic_tracing:
        declared["enable_symbolic_tracing"] = True
    return declared


def training_to_dict(training: Training) -> dict:
    declared = {"engine": training.engine}
    if training.options:
        declared["options"] = training.options
    declared["gpus"] = list(training.gpus)
    return declared


def serving_from_dict(declared: dict) -> Serving:
    from ultrasim.frontend.serving.vllm.engine import vllm_options

    declared = checked(
        "serving",
        declared,
        required=("engine", "instances"),
        optional=(
            "options",
            "kv_transfer_bytes_per_s",
            "routing_draw",
            "expert_routing",
            "enable_symbolic_tracing",
        ),
    )
    options = typed("serving.options", declared.get("options"), vllm_options)
    routing_draw = declared.get("routing_draw")
    if routing_draw not in (None, *routing_draws):
        raise ValueError(
            f"serving.routing_draw {routing_draw!r}: the simulation prices {routing_draws}"
        )
    expert_routing = declared.get("expert_routing", "uniform")
    if expert_routing not in expert_routings:
        raise ValueError(f"serving.expert_routing {expert_routing!r}: one of {expert_routings}")
    enable_symbolic_tracing = declared.get("enable_symbolic_tracing", False)
    if type(enable_symbolic_tracing) is not bool:
        raise ValueError(
            f"serving.enable_symbolic_tracing {enable_symbolic_tracing!r}: true or false"
        )
    instances = []
    for item in declared["instances"]:
        item = checked("serving instance", item, required=("role", "gpus"), optional=("options",))
        where = f"serving.instances[{len(instances)}].options"
        own = typed(where, item.get("options"), vllm_options)
        instances.append(Instance(item["role"], tuple(item["gpus"]), own))
    resolved = [{**options, **instance.options} for instance in instances]
    if any(item != resolved[0] for item in resolved):
        raise ValueError(
            f"the instances declare different engine options {resolved}; the loop runs one "
            f"{declared['engine']} engine for all of them"
        )
    return Serving(
        declared["engine"],
        options,
        tuple(instances),
        declared.get("kv_transfer_bytes_per_s"),
        routing_draw,
        expert_routing,
        enable_symbolic_tracing,
    )


def training_from_dict(declared: dict) -> Training:
    from ultrasim.frontend.training.megatron.engine import megatron_options
    from ultrasim.frontend.training.torchtitan.options import TORCHTITAN_OPTIONS

    declared = checked("training", declared, required=("engine", "gpus"), optional=("options",))
    # Another engine's options are read as Megatron's; the simulation refuses the engine.
    table = TORCHTITAN_OPTIONS if declared["engine"] == "torchtitan" else megatron_options
    options = typed("training.options", declared.get("options"), table)
    return Training(declared["engine"], options, tuple(declared["gpus"]))


def typed(where: str, declared, table: dict[str, type]) -> dict:
    """`declared` (None: empty) as a mapping whose every key is a row of `table` (name to type) and
    whose every value is of its row's type: a `float` row takes an int, a `T | None` row takes
    null."""
    if declared is None:
        return {}
    if not isinstance(declared, dict):
        raise ValueError(f"{where} is a mapping, not {type(declared).__name__}")
    unknown = sorted(set(declared) - set(table))
    if unknown:
        raise ValueError(f"{where} has no options {unknown}; add a row to its table to set one")
    for name, value in declared.items():
        kind = table[name]
        if not does_fit(value, kind):
            raise ValueError(f"{where}.{name} is {value!r}, not {getattr(kind, '__name__', kind)}")
    return dict(declared)


def does_fit(value, kind) -> bool:
    if isinstance(kind, types.UnionType):
        return any(does_fit(value, member) for member in kind.__args__)
    if kind is float:
        return type(value) in (int, float)
    return type(value) is kind


def checked(where: str, declared, required: tuple, optional: tuple) -> dict:
    if not isinstance(declared, dict):
        raise ValueError(f"{where} is a mapping, not {declared!r}")
    unknown = sorted(set(declared) - set(required) - set(optional))
    if unknown:
        raise ValueError(
            f"{where} has no fields {unknown}; its fields are {[*required, *optional]}"
        )
    missing = [name for name in required if declared.get(name) is None]
    if missing:
        raise ValueError(f"{where} leaves {missing} unset")
    return declared


def apply_override(declared: dict, override: str) -> None:
    """`a.b.c=value` sets `declared["a"]["b"]["c"]`, the value read as YAML."""
    key, separator, value = override.partition("=")
    if not separator or not key:
        raise ValueError(f"an override is key=value, not {override!r}")
    *parents, name = key.split(".")
    node = declared
    for parent in parents:
        node = node.setdefault(parent, {})
        if not isinstance(node, dict):
            raise ValueError(f"override {override!r}: {parent} is not a section")
    node[name] = yaml.safe_load(value)
