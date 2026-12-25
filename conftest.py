# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The session hooks of `tests/` and `artifacts/tests/`: a `cpu_only` session does not import a test
module that marks none, and only a `cpu_only` session runs under pytest-xdist."""

import ast
import sys

import pytest

CPU_ONLY = "cpu_only"


def _is_cpu_only_mark(node: ast.expr) -> bool:
    """Whether `node` is `pytest.mark.cpu_only`, or a list or tuple holding it."""
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_is_cpu_only_mark(element) for element in node.elts)
    return (
        isinstance(node, ast.Attribute)
        and node.attr == CPU_ONLY
        and ast.unparse(node.value) == "pytest.mark"
    )


def does_mark_cpu_only(source: str) -> bool:
    """Whether a test module's source marks the module `cpu_only`: its top-level `pytestmark` is the
    mark, or a list or tuple holding it. A mark on a single test, a comment or a string naming it
    is none."""
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
        else:
            continue
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if "pytestmark" in names and _is_cpu_only_mark(statement.value):
            return True
    return False


def pytest_configure(config):
    """A session that launches kernels runs one test at a time. A simulation takes the free memory
    of every GPU it sees, so a second pytest-xdist worker's graph gets no budget and its test fails
    on memory. A `cpu_only` session launches no kernel and may run in parallel."""
    workers = getattr(config.option, "numprocesses", None)
    if workers and config.option.markexpr != CPU_ONLY:
        raise pytest.UsageError(
            "the GPU tests run one at a time, because a simulation takes the free memory of each "
            "GPU: run them without -n (only `-m cpu_only` may run with -n)"
        )


def pytest_ignore_collect(collection_path, config):
    """A session of the `cpu_only` tests alone does not import a test module that marks none, since
    such a module may import a framework the base install lacks."""
    if config.option.markexpr != CPU_ONLY or not collection_path.is_file():
        return None
    if not collection_path.name.startswith("test_") or collection_path.suffix != ".py":
        return None
    return None if does_mark_cpu_only(collection_path.read_text("utf-8")) else True


@pytest.fixture(autouse=True)
def _restore_host_compute_capability():
    """Each test starts at the host's compute capability: a test that traces at a machine's sets
    it for the process, and a later test that executes kernels needs the host's."""
    yield
    module = sys.modules.get("ultrasim.frontend.compute_capability")
    if module is not None:
        module.restore_host_readers()
