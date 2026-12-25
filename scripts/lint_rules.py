# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The repository rules a machine checks, on every tracked file: test classes, framework imports,
and the links and lengths of the agent documents. Prints each finding as
`path:line: rule: message` and exits 1 on any."""

import ast
import re
import subprocess
import sys
from pathlib import Path

root = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
    ).stdout.strip()
)

unchecked_prefixes = (
    ".agents/skills/KernelWiki/",
    ".agents/skills/ncu-report-skill/",
    "artifacts/third_party/",
)
unchecked_names = ("LICENSE", "NOTICE", "GPL-2.0.txt", "lint_rules.py", "uv.lock")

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
document_most_lines = {"AGENTS.md": 200}
linked_documents = (
    "AGENTS.md",
    "CONTRIBUTING.md",
    ".agents/docs/",
    ".agents/skills/ultrasim-review/",
    "ultrasim/",
)
link = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def list_imported_modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module]
    return []


def check_test(node: ast.AST) -> list[tuple[int, str, str]]:
    line = getattr(node, "lineno", 1)
    if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
        return [(line, "test-class", f"`{node.name}`: a test is a plain function")]
    return []


def check_imports(node: ast.AST) -> list[tuple[int, str, str]]:
    line = getattr(node, "lineno", 1)
    return [
        (
            line,
            "framework-import",
            f"`{module}` is imported outside `ultrasim.frontend`; the base install lacks it",
        )
        for module in list_imported_modules(node)
        if module.split(".")[0] in framework_modules
    ]


def check_python(path: str, source: str) -> list[tuple[int, str, str]]:
    findings = []
    is_test_file = Path(path).name.startswith("test_")
    is_engine_side = path.startswith("ultrasim/") and not path.startswith("ultrasim/frontend/")
    for node in ast.walk(ast.parse(source)):
        if is_test_file:
            findings += check_test(node)
        if is_engine_side:
            findings += check_imports(node)
    return findings


def check_document(path: str, text: str) -> list[tuple[int, str, str]]:
    findings = []
    most_lines = document_most_lines.get(Path(path).name)
    if most_lines and text.count("\n") > most_lines:
        findings.append(
            (1, "length", f"over {most_lines} lines; move a rule to a document it links")
        )
    for number, line in enumerate(text.splitlines(), start=1):
        for target in link.findall(line):
            if "://" not in target and not (root / path).parent.joinpath(target).exists():
                findings.append((number, "link", f"`{target}` does not exist"))
    return findings


def check_skill_links() -> list[str]:
    """Each skill of `.agents/skills/` has a directory symlink `.claude/skills/<name>`."""
    findings = []
    for skill in sorted((root / ".agents/skills").glob("*/SKILL.md")):
        name = skill.parent.name
        variant = root / ".claude/skills" / name
        if not variant.is_symlink() or variant.resolve() != skill.parent.resolve():
            findings.append(
                f".claude/skills/{name}:1: skill-link: make it a directory symlink to "
                f"../../.agents/skills/{name}"
            )
    return findings


def main() -> int:
    paths = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
        cwd=root,
    ).stdout.split("\n")
    count = 0
    for finding in check_skill_links():
        print(finding)
        count += 1
    for path in filter(None, paths):
        if path.startswith(unchecked_prefixes) or Path(path).name in unchecked_names:
            continue
        file = root / path
        if file.is_symlink() or not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings = []
        if path.endswith(".py"):
            findings += check_python(path, text)
        if path.endswith(".md") and path.startswith(linked_documents):
            findings += check_document(path, text)
        for line, rule, message in findings:
            print(f"{path}:{line}: {rule}: {message}")
        count += len(findings)
    return 1 if count else 0


if __name__ == "__main__":
    sys.exit(main())
