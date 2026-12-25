# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The test rules a machine checks: a `cpu_only` module under `tests/unit/` imports no torch and no
framework itself, so the public CPU job, which has neither, collects it."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

# The root conftest's rule, which decides the modules a `cpu_only` session collects.
from conftest import does_mark_cpu_only, pytest_configure

pytestmark = pytest.mark.cpu_only

unit_directory = Path(__file__).resolve().parent
# The top-level modules the base install lacks: torch and the frameworks of the extras.
framework_modules = frozenset(
    (
        "torch",
        "vllm",
        "megatron",
        "transformer_engine",
        "flash_attn",
        "transformers",
        "huggingface_hub",
        "xgboost",
        "pandas",
    )
)


def list_framework_imports(tree: ast.Module) -> list[str]:
    """Every module name the source imports, anywhere in it, whose top level is a framework."""
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return [name for name in names if name.split(".")[0] in framework_modules]


def test_cpu_only_modules_import_no_framework():
    offending = {}
    for path in sorted(unit_directory.rglob("test_*.py")):
        source = path.read_text(encoding="utf-8")
        if does_mark_cpu_only(source):
            imported = list_framework_imports(ast.parse(source))
            if imported:
                offending[str(path.relative_to(unit_directory))] = imported
    assert offending == {}


@pytest.mark.parametrize(
    ("workers", "markexpr", "is_refused"),
    [(4, "", True), (4, "cpu_only", False), (None, "", False), (0, "", False)],
)
def test_gpu_session_refuses_parallel_workers(workers, markexpr, is_refused):
    config = SimpleNamespace(option=SimpleNamespace(numprocesses=workers, markexpr=markexpr))

    if is_refused:
        with pytest.raises(pytest.UsageError, match="without -n"):
            pytest_configure(config)
    else:
        pytest_configure(config)
