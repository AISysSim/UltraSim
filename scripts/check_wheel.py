# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Check each built engine wheel against the checkout it came from: its tag, the kernel's sources,
`libmsk.so`, the `_pybind_bindings` extension for the tag's Python, the data list, and that it
carries no cubin. It fails when any wheel does. It needs no GPU and no package outside the
standard library.

    python -m scripts.check_wheel <wheel> [<wheel> ...] [--root <checkout>]
"""

import argparse
import ast
import re
import sys
import zipfile
from pathlib import Path

TAG_PATTERN = re.compile(r"(cp3\d+)-\1-manylinux_\d+_\d+_x86_64(\.manylinux_\d+_\d+_x86_64)*")
SOURCE_DIRECTORIES = ("ultrasim/engine/kernel", "ultrasim/engine/lowering")
SOURCE_SUFFIXES = (".cuh", ".h", ".cc", ".proto")
KERNEL_DEVICE_DIRECTORY = "ultrasim/engine/kernel/devices"
LIBRARY = "ultrasim/engine/lowering/libmsk.so"


def extension_member(python_tag: str) -> str:
    """The pybind11 extension for CPython `python_tag` (`cp312`), as a wheel member name."""
    return f"ultrasim/_pybind_bindings.cpython-{python_tag[2:]}-x86_64-linux-gnu.so"


def kernel_sources(root: Path) -> list[str]:
    """The kernel's and lowering's source files in the checkout, as wheel member names."""
    found = []
    for directory in SOURCE_DIRECTORIES:
        for path in sorted((root / directory).rglob("*")):
            name = path.relative_to(root).as_posix()
            if "__pycache__" in path.parts or not path.is_file():
                continue
            if name.endswith(SOURCE_SUFFIXES) or (
                name.startswith(KERNEL_DEVICE_DIRECTORY + "/") and name.endswith(".py")
            ):
                found.append(name)
    return found


def package_data(root: Path) -> tuple[str, ...]:
    """`PACKAGE_DATA` of `setup.py`, read without running it."""
    for node in ast.walk(ast.parse((root / "setup.py").read_text("utf-8"))):
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", None) == "PACKAGE_DATA" for target in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise ValueError("setup.py has no PACKAGE_DATA")


def data_members(root: Path, name: str) -> set[str]:
    source = root / "data" / name
    files = [source] if source.is_file() else [p for p in source.rglob("*") if p.is_file()]
    return {f"ultrasim/data/{p.relative_to(root / 'data').as_posix()}" for p in files}


def wheel_problems(wheel: Path, root: Path) -> list[str]:
    """Every way `wheel` differs from what the checkout at `root` says it holds."""
    problems = []
    tag = wheel.name[: -len(".whl")].split("-", 2)[2] if wheel.name.count("-") >= 4 else ""
    matched = TAG_PATTERN.fullmatch(tag)
    if not matched:
        problems.append(f"tag {tag!r} is not cp3X-cp3X-manylinux_*_x86_64")
    with zipfile.ZipFile(wheel) as archive:
        members = set(archive.namelist())
    sources = kernel_sources(root)
    if not sources:
        problems.append("the checkout holds no kernel source")
    absent = [name for name in sources if name not in members]
    if absent:
        problems.append(f"kernel sources absent from the wheel: {absent}")
    if LIBRARY not in members:
        problems.append(f"{LIBRARY} absent from the wheel")
    if matched and extension_member(matched.group(1)) not in members:
        problems.append(f"{extension_member(matched.group(1))} absent from the wheel")
    cubins = sorted(m for m in members if m.endswith((".cubin", ".cubin.key")))
    if cubins:
        problems.append(f"the wheel carries a cubin: {cubins}")
    for name in package_data(root):
        expected = data_members(root, name)
        absent = sorted(expected - members)
        if not expected or absent:
            problems.append(f"data {name} absent from the wheel: {absent[:5] or 'no source file'}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("wheels", type=Path, nargs="+", metavar="wheel")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    arguments = parser.parse_args(argv)
    failed = False
    for wheel in arguments.wheels:
        problems = wheel_problems(wheel, arguments.root)
        for problem in problems:
            print(f"FAIL {wheel.name}: {problem}")
        print(f"{wheel.name}: {'FAIL' if problems else 'PASS'}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
