# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""What stands where a dependency would be: a fake passed as a parameter, or put at the edge of the
system (`subprocess`, `sys.modules` and `importlib.util.find_spec`, the data directory).

A fake holds data and returns what the test gave it. It has no logic of its own and no copy of a
product computation, records no call count, and offers exactly the attributes the product calls on
the dependency it stands for, so a changed product interface fails the test that uses it. Each
fake's docstring names the call sites its attributes were read from. A fake imports no framework,
so a `cpu_only` module imports this one in the base install."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import os
import stat
import sys
import types
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path

from ultrasim.engine.lowering import CollectiveKind

# ---------------------------------------------------------------------------------------------
# Fakes passed as a parameter


class FakeLauncher:
    """A launcher (`ultrasim.frontend.task.issue_launch`): `submit(workload, sim_config,
    figures=None, trace_s=0.0)`, the product launchers' signature, fills `figures` (when given)
    with the given `lower_s` and `launch_s` and returns a done `Future` holding `timeline`, or
    `error` when one is given. Attributes: `submit`."""

    def __init__(
        self,
        *,
        timeline=None,
        lower_s: float = 0.0,
        launch_s: float = 0.0,
        error: BaseException | None = None,
    ) -> None:
        self._timeline = timeline
        self._figures = {"lower_s": lower_s, "launch_s": launch_s}
        self._error = error

    def submit(self, workload, config, figures: dict | None = None, trace_s: float = 0.0) -> Future:
        if figures is not None:
            figures.update(self._figures)
        done = Future()
        if self._error is not None:
            done.set_exception(self._error)
        else:
            done.set_result(self._timeline)
        return done


class FakeTimeline:
    """A launch's timeline as `ultrasim.frontend.task.SimCall.read` and
    `ultrasim.engine.simulation.report.SimReport.from_timeline` read it: `program_finish_ns`,
    `collective_times` ({(rank, position): (start ns, finish ns)}), `kernel_device_time_ns`,
    `rank_finish_ns` and `counters`, held as given. Attributes: `program_finish_ns`,
    `collective_times`, `compute_times`, `kernel_device_time_ns`, `rank_finish_ns`, `counters`."""

    def __init__(
        self,
        program_finish_ns: int,
        *,
        collective_times: Mapping[tuple[int, int], tuple[int, int]] | None = None,
        compute_times: Mapping[tuple[int, int], tuple[int, int]] | None = None,
        kernel_device_time_ns: int = 0,
        rank_finish_ns: Sequence[int] = (),
        counters: Mapping[str, int] | None = None,
    ) -> None:
        self.program_finish_ns = program_finish_ns
        self.rank_finish_ns = tuple(rank_finish_ns)
        self.counters = dict(counters or {})
        self.collective_times = dict(collective_times or {})
        self.compute_times = dict(compute_times or {})
        self.kernel_device_time_ns = kernel_device_time_ns


class FakeSlot:
    """A launch slot (`ultrasim.engine.simulation.launch_scheduler.LaunchScheduler`): the GPU's
    `gpu_uuid` and `visible_device`, its `slot_index`, `multiprocessors` and sim image
    `budget_bytes`; `simulate(workload, config, figures)` returns `script(workload)`, the test's own
    answer to each program (a timeline, or an error it raises). Attributes: `gpu_uuid`,
    `slot_index`, `multiprocessors`, `budget_bytes`, `visible_device`, `simulate`."""

    def __init__(
        self,
        slot_index: int,
        budget_bytes: int,
        script: Callable[[object], object],
        *,
        gpu_uuid: str = "GPU-fake",
        multiprocessors: int = 1,
        visible_device: str = "0",
    ) -> None:
        self.slot_index = slot_index
        self.budget_bytes = budget_bytes
        self.gpu_uuid = gpu_uuid
        self.multiprocessors = multiprocessors
        self.visible_device = visible_device
        self._script = script

    def simulate(self, workload, config, figures: dict | None = None):
        return self._script(workload)


class FakeScheduler:
    """A serving scheduler (the `Scheduler` protocol of `ultrasim.frontend.serving.loop`, as
    `Instance` and `ServingSession.pause` call it): `schedule(now_ns)` hands out `batches` one a
    call in their order, an empty batch once they run out; `counts()` returns `counts`;
    `cached_tokens(prompt)` returns `prompt_id_to_cached_tokens[prompt.id]`; `add` and
    `add_prefilled` keep the prompts they are given in `added` and `added_prefilled`; `update` and
    `abort` change nothing. Attributes: `add`, `add_prefilled`, `schedule`, `counts`, `update`,
    `abort`, `cached_tokens`."""

    def __init__(
        self,
        *,
        batches: Sequence[tuple] = (),
        counts: Mapping[str, int] | None = None,
        prompt_id_to_cached_tokens: Mapping[int, int] | None = None,
    ) -> None:
        self._batches = iter(batches)
        self._counts = dict(counts or {"visited_requests": 0})
        self._prompt_id_to_cached_tokens = dict(prompt_id_to_cached_tokens or {})
        self.added: list = []
        """The prompts `add` was given, in order."""
        self.added_prefilled: list = []
        """The prompts `add_prefilled` was given, in order."""

    def add(self, prompt, now_ns: int) -> None:
        self.added.append(prompt)

    def add_prefilled(self, prompt, kv_tokens: int, now_ns: int) -> None:
        self.added_prefilled.append(prompt)

    def schedule(self, now_ns: int) -> tuple:
        return next(self._batches, ())

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def update(self, batch, now_ns: int) -> None:
        pass

    def abort(self, prompt_ids: list[int]) -> None:
        pass

    def cached_tokens(self, prompt) -> int:
        return self._prompt_id_to_cached_tokens[prompt.id]


def _one_step_shape(batch) -> str:
    """Every batch's step shape when the test names none."""
    return "step"


class FakeServingEngine:
    """A serving engine (`VllmEngine`, as `ServingSession`, `Instance` and `leaf_terms` of
    `ultrasim.frontend.serving.loop` call it). It answers with the test's data: `scheduler(role,
    index)` returns `schedulers[index]`; `timing(index, step)` returns `costs[(index, step)]` (a
    `StepTiming`, `builders.step_timing`); `step_shape(batch)` returns `step_shape(batch)`, the
    test's own rule (every batch one shape when None); `predict_attention_cost`, `moe_excess_ns`
    and `routing_draw_ns` return `attention_ns`, `moe_excess_ns` and `routing_draw_ns`, each
    adding its ns as ms to the step's `label_to_ms` at the label `attention`, `moe_excess` or
    `routing_draw` when it is not 0;
    `kv_bytes(tokens)` returns `token_count_to_kv_bytes[tokens]`; `read_start()` and
    `output_read(has_connector)` return `read_start` and `output_read`; `route_loads` changes
    nothing. `host_profile` is a real `HostProfile` (`builders.host_tables`). A `step_pricer` of
    None is one that has priced nothing. Attributes: `name`, `gpu_model`, `parallelism`,
    `config_path`, `work`, `host_profile`, `step_pricer`, `async_scheduling`, `block_tokens`,
    `graph_kernel_gap_ns`, `costs`, `scheduler`, `route_loads`, `read_start`, `output_read`,
    `step_shape`, `timing`, `predict_attention_cost`, `moe_excess_ns`, `routing_draw_ns`,
    `kv_bytes`."""

    def __init__(
        self,
        config_path: Path,
        work_directory: Path,
        schedulers: Sequence[FakeScheduler],
        costs: Mapping[tuple[int, Hashable], object],
        host_profile,
        *,
        parallelism=None,
        name: str = "fake",
        step_shape: Callable[[tuple], Hashable] | None = None,
        async_scheduling: bool = False,
        block_tokens: int = 16,
        graph_kernel_gap_ns: float = 0.0,
        attention_ns: float = 0.0,
        moe_excess_ns: int = 0,
        routing_draw_ns: int = 0,
        token_count_to_kv_bytes: Mapping[int, int] | None = None,
        read_start=None,
        output_read=None,
        step_pricer=None,
    ) -> None:
        from ultrasim.frontend.serving.loop import Parallelism

        self.name = name
        self.parallelism = parallelism or Parallelism(1, 1, 1)
        self.config_path = Path(config_path)
        self.work = types.SimpleNamespace(name=str(work_directory))
        self.host_profile = host_profile
        self.gpu_model = "H20"
        op_call_pricer = types.SimpleNamespace(unmeasured_points=set())
        self.step_pricer = step_pricer or types.SimpleNamespace(op_call_pricer=op_call_pricer)
        self.async_scheduling = async_scheduling
        self.block_tokens = block_tokens
        self.graph_kernel_gap_ns = graph_kernel_gap_ns
        self.costs = dict(costs)
        self._schedulers = list(schedulers)
        self._step_shape = step_shape or _one_step_shape
        self._attention_ns = attention_ns
        self._moe_excess_ns = moe_excess_ns
        self._routing_draw_ns = routing_draw_ns
        self._token_count_to_kv_bytes = dict(token_count_to_kv_bytes or {})
        self._read_start = read_start
        self._output_read = output_read

    def scheduler(self, role: str, index: int) -> FakeScheduler:
        return self._schedulers[index]

    def route_loads(self, moe_loads) -> None:
        pass

    def read_start(self):
        return self._read_start

    def output_read(self, has_connector: bool):
        return self._output_read

    def step_shape(self, batch) -> Hashable:
        return self._step_shape(batch)

    def timing(self, instance: int, step):
        return self.costs[(instance, step)]

    def predict_attention_cost(self, calls, batch, label_to_ms) -> float:
        return _add_at_label(self._attention_ns, "attention", label_to_ms)

    def moe_excess_ns(self, batch, step, timing, label_to_ms) -> int:
        return _add_at_label(self._moe_excess_ns, "moe_excess", label_to_ms)

    def routing_draw_ns(self, step, timing, label_to_ms) -> int:
        return _add_at_label(self._routing_draw_ns, "routing_draw", label_to_ms)

    def kv_bytes(self, tokens: int) -> int:
        return self._token_count_to_kv_bytes[tokens]


def _add_at_label(ns: float, label: str, label_to_ms) -> float:
    """`ns`, added to `label_to_ms` as ms at `label` when it is not 0."""
    if ns:
        label_to_ms[label] += ns / 1e6
    return ns


# ---------------------------------------------------------------------------------------------
# Fakes at the edge of the system

# A ptxas report `ultrasim.engine.kernel.compile.parse_build_line` reads one build line off.
default_build_report = (
    "ptxas info    : Function properties for simulation_kernel\n"
    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    "ptxas info    : Used 32 registers, 1024 bytes smem, 0 bytes cumulative stack size\n"
)
# A cuobjdump symbol dump that exports one entry, `simulation_kernel`.
default_symbol_dump = (
    "symbols:\nSTT_FUNC         STB_GLOBAL STO_ENTRY      _Z17simulation_kernelv\n"
)


def fake_nvcc(
    monkeypatch,
    tmp_path: Path,
    *,
    version_text: str = "nvcc: fake 12.9\n",
    build_report: str = default_build_report,
    symbol_dump: str = default_symbol_dump,
    cubin_bytes: bytes = b"fake cubin",
    target_sm: str = "sm_90a",
) -> Path:
    """`nvcc` and `cuobjdump` as executables in `tmp_path`/bin, first on `PATH`, so the product's
    `subprocess` calls and `shutil.which` reach them (`ultrasim.engine.kernel.compile`): `nvcc
    --version` prints `version_text`; any other `nvcc` call writes `cubin_bytes` to the path after
    `-o` and prints `build_report`; `cuobjdump` prints `symbol_dump`. It also sets
    `ULTRASIM_CACHE_DIR` to `tmp_path`/cache, so a fake cubin never enters the real kernel cache,
    and `ULTRASIM_TARGET_SM` to `target_sm`, so the target never comes from the host's GPU.
    Returns the bin directory."""
    directory = Path(tmp_path) / "bin"
    directory.mkdir(parents=True, exist_ok=True)
    data = directory / "fake_tool_data.json"
    data.write_text(
        json.dumps(
            {
                "version_text": version_text,
                "build_report": build_report,
                "symbol_dump": symbol_dump,
                "cubin_text": cubin_bytes.decode("latin-1"),
            }
        ),
        encoding="utf-8",
    )
    nvcc = f"""#!{sys.executable}
import json, sys
data = json.loads(open({str(data)!r}, encoding="utf-8").read())
if sys.argv[1:] == ["--version"]:
    sys.stdout.write(data["version_text"])
    sys.exit(0)
with open(sys.argv[sys.argv.index("-o") + 1], "wb") as cubin:
    cubin.write(data["cubin_text"].encode("latin-1"))
sys.stdout.write(data["build_report"])
"""
    cuobjdump = f"""#!{sys.executable}
import json, sys
sys.stdout.write(json.loads(open({str(data)!r}, encoding="utf-8").read())["symbol_dump"])
"""
    for name, text in (("nvcc", nvcc), ("cuobjdump", cuobjdump)):
        path = directory / name
        path.write_text(text, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ULTRASIM_CACHE_DIR", str(Path(tmp_path) / "cache"))
    monkeypatch.setenv("ULTRASIM_TARGET_SM", target_sm)
    return directory


def fake_modules(
    monkeypatch, names: Sequence[str], *, absent_names: Sequence[str] = ()
) -> dict[str, types.ModuleType]:
    """Each of `names` installed as an empty module: put in `sys.modules`, and found by
    `importlib.util.find_spec`; each of `absent_names` not installed: `find_spec` finds none and an
    import of it raises `ImportError`. Any other name is found as before. Returns the fake modules
    by name, for the test to give them the attributes the product reads."""
    modules = {name: types.ModuleType(name) for name in names}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in absent_names:
        monkeypatch.setitem(sys.modules, name, None)
    real_find_spec = importlib.util.find_spec
    absent = frozenset(absent_names)

    def find_spec(name, package=None):
        if name in modules:
            return importlib.machinery.ModuleSpec(name, None)
        if name in absent:
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    return modules


# The product modules that import `data_dir` by name at their top and import no framework: imported
# before the replacement, so each holds the real function to replace, and none binds the fake for
# good by its first import inside a test.
_data_directory_readers = ("ultrasim.machine_profile", "ultrasim.engine.lowering.program")


def fake_data_dir(monkeypatch, tmp_path: Path) -> Path:
    """`tmp_path`/data as the package's data directory: `data_dir` replaced in `ultrasim.paths` and
    in each product module that imported that name, and nothing else. A value a module computed
    from `data_dir` at its import (`program._COLLECTIVE_TABLE_DIRECTORY`) keeps the real directory.
    Returns the fake directory, empty, for the test to fill."""
    import ultrasim.paths

    for name in _data_directory_readers:
        importlib.import_module(name)
    real_data_dir = ultrasim.paths.data_dir
    directory = Path(tmp_path) / "data"
    directory.mkdir(parents=True, exist_ok=True)

    def data_dir() -> Path:
        return directory

    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "ultrasim" and getattr(module, "data_dir", None) is real_data_dir:
            monkeypatch.setattr(module, "data_dir", data_dir)
    return directory


# ---------------------------------------------------------------------------------------------
# Compute pricing


class FakeHostProfile:
    """A host profile (`ultrasim.frontend.host_cost.HostProfile`, as
    `ultrasim.frontend.compute_modeling.pricing.build_pricing_report` reads it): `profile` names
    its calibration's table, and `unmeasured` holds the rows no calibration measured, as given.
    Attributes: `profile`, `unmeasured`."""

    def __init__(self, profile: str, unmeasured: Sequence[str]) -> None:
        self.profile = Path(profile)
        self.unmeasured = set(unmeasured)


class FakeOperation:
    """One recorded operation (`ultrasim.frontend.tracing.Operation`, as
    `ultrasim.frontend.operator_cost` and the Inductor grouping of its compiled regions read it):
    every attribute is held as given. Attributes: `name`, `features` (pairs), `shapes`, `flops`,
    `bytes`, `collective`, `launch`, `host_sync`, `op_name`, `fused`, `backward`, `recomputed`,
    `module`, `reads`, `writes`."""

    def __init__(
        self,
        name: str,
        *,
        flops: float = 0.0,
        moved_bytes: float = 0.0,
        shapes: Sequence = (),
        features: Sequence = (),
        collective=None,
        launch_id=None,
        waited_launch_id=None,
        host_sync: bool = False,
        op_name: str = "",
        fused=None,
        backward: bool = False,
        recomputed: bool = False,
        module: str = "",
        reads: Sequence = (),
        writes: Sequence = (),
    ) -> None:
        self.name = name
        self.flops = flops
        self.bytes = moved_bytes
        self.shapes = shapes
        self.features = features
        self.collective = collective
        self.launch_id = launch_id
        self.waited_launch_id = waited_launch_id
        self.host_sync = host_sync
        self.op_name = op_name
        self.fused = fused
        self.backward = backward
        self.recomputed = recomputed
        self.module = module
        self.reads = reads
        self.writes = writes


# Calibration terms


class FakeCalibration:
    """A host-span calibration (`ultrasim.calibrate.closure_units`): `terms`, the mapping `(engine,
    mechanism, role)` to the leaf's `closure.Terms` that the test gave it. Attributes: `terms`."""

    def __init__(self, *, terms: Mapping[tuple[str, str, str], object]) -> None:
        self.terms = dict(terms)


class FakeVllmConfig:
    """A vLLM config (`VllmConfig`, as `ultrasim.frontend.serving.vllm.step.capture_sizes` reads
    it): `compilation_config.cudagraph_capture_sizes` is `capture_sizes`, and `speculative_config`
    is None, or with `speculative_tokens` a config whose `num_speculative_tokens` it is.
    Attributes: `compilation_config`, `speculative_config`."""

    def __init__(self, capture_sizes: Sequence[int], *, speculative_tokens: int | None = None):
        self.compilation_config = types.SimpleNamespace(cudagraph_capture_sizes=list(capture_sizes))
        self.speculative_config = (
            None
            if speculative_tokens is None
            else types.SimpleNamespace(num_speculative_tokens=speculative_tokens)
        )


# ---------------------------------------------------------------------------------------------
# Fakes of the traced Megatron firing


class FakeTracedOperation:
    """One operation of a traced Megatron firing as `ultrasim.frontend.training.megatron.routing`
    reads it: `collective`, `group_ranks`, `module`, `backward`, `bytes`, `op_name` (the
    qualified name of an op outside aten, else empty) and `arguments` (the call as recorded,
    (positional, keywords)). Attributes: those seven."""

    def __init__(
        self,
        *,
        module: str,
        backward: bool,
        collective: CollectiveKind | None = None,
        group_ranks: Sequence[int] = (),
        bytes: int = 0,
        op_name: str = "",
        arguments: tuple = ((), {}),
    ) -> None:
        self.collective = collective
        self.group_ranks = tuple(group_ranks)
        self.module = module
        self.backward = backward
        self.bytes = bytes
        self.op_name = op_name
        self.arguments = arguments


# ---------------------------------------------------------------------------------------------
# A vLLM config's parallel sizes, for the memory formulas


class FakeVllmParallelConfig:
    """A vLLM config as `ultrasim.frontend.memory.formulas.runtime_non_torch_bytes` reads it:
    `parallel_config` of the three parallel sizes and `enable_expert_parallel`, `model_config` of
    `is_moe`, held as given. Attributes: `parallel_config`, `model_config`."""

    def __init__(
        self,
        *,
        tensor_parallel: int = 1,
        pipeline_parallel: int = 1,
        data_parallel: int = 1,
        enable_expert_parallel: bool = False,
        is_moe: bool = False,
    ) -> None:
        self.parallel_config = types.SimpleNamespace(
            tensor_parallel_size=tensor_parallel,
            pipeline_parallel_size=pipeline_parallel,
            data_parallel_size=data_parallel,
            enable_expert_parallel=enable_expert_parallel,
        )
        self.model_config = types.SimpleNamespace(is_moe=is_moe)
