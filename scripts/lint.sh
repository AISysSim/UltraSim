#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

# Lints the staged files, or every checked file with --all, with standard tools and
# scripts/lint_headers.py and scripts/lint_rules.py; --install builds the tool venv from the `lint` group pins. Every tool runs
# and prints its output; any failure exits 1.
# Usage: scripts/lint.sh [--all|--install]
venv="${LINT_VENV:-$HOME/.venvs/ultrasim-lint}"
root=$(git rev-parse --show-toplevel)
cd "$root" || exit 1

if [ "$1" = "--install" ]; then
  uv venv --python 3.13 "$venv" || exit 1
  uv pip install --python "$venv/bin/python" --group lint || exit 1
  exit 0
fi

unchecked_dirs='^(\.[^/]+|artifacts/benchmarks|artifacts/third_party|ultrasim/engine/kernel)/'
cpp_files='^ultrasim/engine/lowering/[^/]*\.(cc|h)$'
if [ "$1" = "--all" ]; then
  files=$(git ls-files)
else
  files=$(git diff --cached --name-only --diff-filter=ACMR)
fi
# a generated protobuf module is rewritten whole by protoc
python_files=$(printf '%s\n' "$files" | grep -E '\.py$' | grep -vE "$unchecked_dirs" | grep -v '_pb2\.py$')
cpp_sources=$(printf '%s\n' "$files" | grep -E "$cpp_files")
if [ -n "$python_files$cpp_sources" ] && [ ! -x "$venv/bin/ruff" ]; then
  echo "lint: no tools in $venv; run scripts/lint.sh --install" >&2
  exit 1
fi

status=0
run() {
  "$@" || status=1
}

run python3 scripts/lint_headers.py
run python3 scripts/lint_rules.py
if [ -n "$python_files" ]; then
  run "$venv/bin/black" --check $python_files
  run "$venv/bin/isort" --check-only $python_files
  run "$venv/bin/pylint" --rcfile=pyproject.toml --score=n $python_files
  run "$venv/bin/ruff" check --no-fix --quiet $python_files
fi
if [ -n "$cpp_sources" ]; then
  run "$venv/bin/clang-format" --dry-run --Werror $cpp_sources
fi
exit "$status"
