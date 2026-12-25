# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The one build of the Mega simulation kernel, run out of band or on first use."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TypedDict

from ultrasim.engine.kernel import kernelgen


# The kernel's headers; the translation unit nvcc reads is a spec's instance, which `kernelgen`
# renders from its device modules and the build writes beside the cubin.
kernel_directory = Path(__file__).parent

# One entry an architecture: the target's name, its gencode, and the compute capabilities whose GPUs
# load its cubin. A new architecture is one entry here; the kernel's device code names none.
# sm_80 serves a GPU without Hopper: an A100, and every later GPU of compute capability 8.
_targets = (
    ("sm_120", "arch=compute_120,code=sm_120", ((12, 0),)),
    ("sm_100", "arch=compute_100,code=sm_100", ((10, 0),)),
    ("sm_90a", "arch=compute_90a,code=sm_90a", ((9, 0),)),
    ("sm_80", "arch=compute_80,code=sm_80", ((8, 0), (8, 6), (8, 7), (8, 9))),
)
target_gencodes = {name: gencode for name, gencode, _ in _targets}
_capability_to_targets = {
    capability: name for name, _, capabilities in _targets for capability in capabilities
}


@functools.cache
def read_physical_capability() -> tuple[int, int] | None:
    """The compute capability of this machine's first GPU, read from the driver, or nothing where
    there is no driver or no GPU."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    major, minor = ctypes.c_int(), ctypes.c_int()
    if (driver.cuInit(0) or driver.cuDeviceGetAttribute(ctypes.byref(major), 75, 0)
            or driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, 0)):
        return None
    return major.value, minor.value


def target_sm() -> str:
    """The architecture the cubin targets: `ULTRASIM_TARGET_SM`, else this machine's GPU's, else
    sm_90a, which a build machine without the gpu it serves compiles for. A GPU whose compute
    capability has no target is refused: another architecture's cubin does not load on it."""
    chosen = os.environ.get("ULTRASIM_TARGET_SM")
    if chosen:
        if chosen not in target_gencodes:
            raise ValueError(
                f"ULTRASIM_TARGET_SM is one of {sorted(target_gencodes)}, not {chosen!r}"
            )
        return chosen
    capability = read_physical_capability()
    if capability is None:
        return "sm_90a"
    if capability not in _capability_to_targets:
        from ultrasim.engine.simulation.launch import KernelUnavailableError

        raise KernelUnavailableError(
            f"this machine's GPU has compute capability {capability[0]}.{capability[1]}, which "
            f"no target serves; the targets are {sorted(target_gencodes)}"
        )
    return _capability_to_targets[capability]


class KernelSpec(TypedDict):
    """What a cubin is built for: the header fields the kernel divides, multiplies or
    indexes by that the topology, the config and the simulation fix -- never a workload's own, so one
    cubin runs any workload on one network setup -- each a -D constant, and the GPUs the simulation
    spans. `simulation_kernel_spec` in the library derives it; a sim image's header carries the same."""

    quantum_ns: int
    num_workloads: int
    epoch_quanta: int
    payload_mtu_bytes: int
    header_bytes: int
    ack_wire_bytes: int
    reserve_bytes: int
    resume_offset_bytes: int
    num_gpus: int
    # The device modules the kernel is composed of, in fold order.
    modules: list[str]
    # Each module's class, `nic` or `switch`, as the config declares it.
    module_classes: list[str]
    # The machine's custom device directory, absent where it declares none; nvcc includes its parent,
    # so its headers' content is in the cache key.
    device_directory: str


# The spec's header fields; `num_gpus`, `modules`, `module_classes` and `device_directory` are keys beside them.
spec_fields = tuple(name for name in KernelSpec.__annotations__
                    if name not in ("num_gpus", "modules", "module_classes", "device_directory"))


def spec_num_gpus(spec: KernelSpec) -> int:
    """The GPUs a cubin is built to span; a spec that names none is one GPU's."""
    return spec.get("num_gpus", 1)
# What the one entry's name must say. The name itself is the mangled one, read off the
# cubin and handed to the engine, never written down here.
entry_kernel = "simulation_kernel"

# A build's line -- registers, shared bytes, stack bytes and blocks a SM -- is a record, never a
# guard: it changes with the nvcc version and with any kernel change. The compile records the first
# three off ptxas beside its cubin and a launch adds the fourth off the driver; a comparison that
# needs the line unchanged compares two cubins' records. The kernel keeps no dynamic shared memory,
# so ptxas's static figure is the whole of it.


class SpecDiffers(RuntimeError):
    """A launch whose header's spec is not the one its cubin was built for."""


def refuse_spec_that_differs(built: KernelSpec | None, header: KernelSpec,
                               where: str) -> None:
    """The cubin reads its spec as constants, so a header that says otherwise is refused
    before the launch, every field that differs named with both values."""
    if built is None:
        raise SpecDiffers(f"{where}: the cubin has no recorded spec; build it through compile_cubin")
    if built.get("modules") != header.get("modules"):
        raise SpecDiffers(f"{where}: the header's device modules are {header.get('modules')} and "
                          f"the cubin was built for {built.get('modules')}")
    differs = [name for name in spec_fields if built.get(name) != header[name]]
    if spec_num_gpus(built) != spec_num_gpus(header):
        differs.append("num_gpus")
        built = dict(built, num_gpus=spec_num_gpus(built))
        header = dict(header, num_gpus=spec_num_gpus(header))
    if differs:
        raise SpecDiffers(
            f"{where}: the header says "
            + ", ".join(f"{name} {header[name]:,}" for name in differs)
            + " and the cubin was built for "
            + ", ".join(f"{name} {built.get(name)}" for name in differs)
        )


def parse_build_line(usage: str) -> dict[str, int] | None:
    """The three terms ptxas states, off `--resource-usage`, or nothing where its report states
    no one line to read.

    Two renderings of the same facts are in the field -- registers, stack and smem on one
    line, or the stack in a `Function properties` block above it -- so each term is read
    where it stands rather than by the shape of the block.
    """
    # A kernel whose shared memory is all dynamic states no smem at all.
    line = [one for one in usage.splitlines()
            if "bytes smem" in one or re.search(r"Used \d+ registers", one)]
    if len(line) != 1:
        return None
    registers = re.search(r"(\d+) registers", line[0])
    shared = re.search(r"(\d+) bytes smem", line[0])
    stack = re.findall(r"(\d+) bytes (?:cumulative stack size|stack frame)", usage)
    if not registers or not stack:
        return None
    return {
        "registers": int(registers.group(1)),
        "shared_bytes": int(shared.group(1)) if shared else 0,
        "stack_bytes": max(int(one) for one in stack),
    }


def _entry_symbols(symbols: str) -> list[str]:
    """The names cuobjdump marks `STO_ENTRY`, wherever in its dump they sit."""
    return re.findall(r"STO_ENTRY[^\n]*\b([A-Za-z_][A-Za-z0-9_]*)[ \t]*$", symbols, re.M)


def cache_directory() -> Path:
    """The kernel cache, `kernels/` under the cache root (`paths.cache_dir`)."""
    from ultrasim.paths import cache_dir

    return cache_dir() / "kernels"


def instance_text(spec: KernelSpec) -> str:
    """The spec's translation unit: the kernel body over its device modules, as `kernelgen`
    renders it."""
    return kernelgen.instance_text(spec["modules"], spec["module_classes"])


def cache_key(spec: KernelSpec, profile: bool = False) -> str:
    """The key a cubin is cached under: every input its nvcc command reads."""
    command = _command(Path(entry_kernel + ".cubin"), Path("instance.cu"), profile=profile, spec=spec)
    return _build_key(command, instance_text(spec))


def _command(output: Path, source: Path, *, profile: bool, spec: KernelSpec) -> list[str]:
    """The one nvcc command, whichever way the build is reached."""
    from . import include_directories

    return [
        "nvcc",
        "--std=c++20",
        "--cubin",
        # The target the cubin gate reads; `-arch` alone was not honoured.
        "-gencode",
        target_gencodes[target_sm()],
        "--resource-usage",
        "-Xptxas=-v",
        "-O3",
        *(f"-I{root}" for root in include_directories(spec.get("device_directory"))),
        *(["-Dultrasim_profile"] if profile else []),
        *(f"-Dultrasim_spec_{name}={spec[name]}" for name in spec_fields),
        f"-Dultrasim_spec_num_gpus={spec_num_gpus(spec)}",
        str(source),
        "-o",
        str(output),
    ]


def _compile_inputs(command: list[str]) -> list[Path]:
    """Every header nvcc can reach through its own -I path, `devices/` among them."""
    files = []
    for argument in command:
        if argument.startswith("-I"):
            files += sorted(path for path in Path(argument[2:]).rglob("*")
                            if path.is_file() and path.suffix in (".cuh", ".h"))
    return files


def _build_key(command: list[str], instance: str) -> str:
    """Every input this build reads: the command, the instance's text and the headers it opens,
    `layout.h` among them.

    Absolute directories drop out of the command because a cubin does not depend on where
    its tree sits, and a fresh tree is the normal case on a cluster node. The toolchain's
    version is a field of the record instead, because a hit must not have to run nvcc to find
    out it is a hit.
    """
    parts = [re.sub(r"/\S+/", "", argument) for argument in command]
    parts.append(f"instance.cu:{hashlib.sha256(instance.encode()).hexdigest()}")
    parts += [f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
              for path in _compile_inputs(command)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _nvcc_version() -> str | None:
    """What nvcc on this PATH says it is, or nothing where there is no nvcc."""
    if shutil.which("nvcc") is None:
        return None
    return subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout


def _record_path(cubin: Path) -> Path:
    return cubin.with_name(cubin.name + ".key")


def _write_record(cubin: Path, key: str, entry: str, nvcc: str | None = None,
                  spec: KernelSpec | None = None, line: dict[str, int] | None = None) -> None:
    """Beside the cubin, atomically: a simulation must never read a half-written record."""
    payload = json.dumps({"key": key, "entry": entry, "nvcc": nvcc, "spec": spec,
                          "line": line}) + "\n"
    handle, temporary = tempfile.mkstemp(dir=str(cubin.parent))
    with os.fdopen(handle, "w") as sink:
        sink.write(payload)
    os.replace(temporary, _record_path(cubin))


def _gated_entry(cubin: Path) -> str:
    """The one entry the cubin exports, read off the binary rather than written down."""
    symbols = subprocess.run(
        ["cuobjdump", "--dump-elf-symbols", str(cubin)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    entries = _entry_symbols(symbols)
    named = [entry for entry in entries if entry_kernel in entry]
    if entries != named or len(entries) != 1:
        raise RuntimeError(f"the cubin must export one {entry_kernel}; found {entries!r}")
    return entries[0]


def cubin_record(cubin: Path) -> dict:
    """What the build left beside the cubin, or nothing where no build did."""
    record = _record_path(cubin)
    return json.loads(record.read_text()) if record.is_file() else {}


def cubin_entry_name(cubin: Path) -> str:
    """The entry name a build left beside its cubin, or the cubin's own if it did not."""
    record = _record_path(cubin)
    if record.is_file():
        return json.loads(record.read_text())["entry"]
    return _gated_entry(cubin)


def _refuse_build_this_machine_cannot_run(output: Path) -> None:
    """A hit needs neither the toolkit nor a writable tree; a compile needs both, and a
    machine that is short of either is told to build it out of band where it is not."""
    from ultrasim.engine.simulation.launch import KernelUnavailableError

    missing = [tool for tool in ("nvcc", "cuobjdump") if shutil.which(tool) is None]
    if not os.access(output.parent, os.W_OK):
        missing.append(f"write access to {output.parent}")
    if missing:
        raise KernelUnavailableError(
            f"{output.name} must be compiled here and this machine has no "
            f"{' and no '.join(missing)}; build it where it has both with "
            f"`python -m ultrasim.build --config <file>`"
        )


def compile_cubin(spec: KernelSpec, *, profile: bool = False, use_cache: bool = True) -> Path:
    """The cubin of one spec, compiled here if nothing built it: the one nvcc call.

    Every way to a cubin -- a simulation on first use and `python -m ultrasim.build --config` ahead of
    one -- comes here. The key is every input the nvcc command reads, so an edited
    kernel misses and a simulation is never served a stale cubin, and the compile is reported as what
    it is -- host time, outside every device time. The spec is one of those inputs, so each has
    its own cubin and its own record, `<key>.cubin` in the kernel cache. A hit reads the record
    and writes nothing, so a node with no toolkit and a read-only cache runs what a build left
    there. `use_cache=False` compiles fresh into a temporary directory of its own, reading and
    writing nothing in the cache: a one-off build, or one past a suspected stale entry. The congestion rule is a header word the kernel reads rather than a compile-time
    shape, so beside the spec the only thing a second binary specializes is the profile facility:
    the same source with the invariant checks and the trace in it.
    """
    key = cache_key(spec, profile)
    directory = cache_directory() if use_cache else Path(tempfile.mkdtemp(prefix="ultrasim-kernel-"))
    output = directory / f"{key}.cubin"
    record = _record_path(output)
    if use_cache and output.is_file() and record.is_file():
        cached = json.loads(record.read_text())
        version = _nvcc_version()
        if cached.get("key") == key and version in (None, cached.get("nvcc")):
            return output
    with contextlib.suppress(OSError):
        output.parent.mkdir(parents=True, exist_ok=True)
    _refuse_build_this_machine_cannot_run(output)
    started = time.perf_counter()
    # Written atomically like the record: two misses on one key must never hand nvcc a torn file.
    source = output.with_suffix(".cu")
    handle, temporary = tempfile.mkstemp(dir=str(output.parent), suffix=".cu")
    with os.fdopen(handle, "w") as sink:
        sink.write(instance_text(spec))
    os.replace(temporary, source)
    # nvcc writes beside the output under its own name and the image is renamed onto the
    # output only once the entry gate passes, so nothing ever opens a torn or ungated cubin.
    staging = Path(tempfile.mkdtemp(dir=str(output.parent)))
    try:
        staged = staging / output.name
        command = _command(staged, source, profile=profile, spec=spec)
        compiled = subprocess.run(command, text=True, capture_output=True)
        # A simulation's stdout is its caller's (the command line prints its report there), so the
        # compile reports on stderr; its log is printed only when it fails.
        if compiled.returncode != 0:
            print(compiled.stdout + compiled.stderr, end="", file=sys.stderr)
            from ultrasim.engine.simulation.launch import KernelUnavailableError

            raise KernelUnavailableError(
                f"nvcc exited {compiled.returncode} compiling {source.name}; its log is above"
            )
        line = parse_build_line(compiled.stdout + compiled.stderr)
        entry = _gated_entry(staged)
        os.replace(staged, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _write_record(output, key, entry, _nvcc_version(), spec, line)
    print(f"compiled kernel for {target_sm()} in {time.perf_counter() - started:.1f} s", file=sys.stderr)
    return output
