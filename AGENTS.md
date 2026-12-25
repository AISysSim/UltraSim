# AGENTS.md

UltraSim simulates the network traffic of distributed training and inference, and its overlap with
compute, on the GPU: it converts a workload from any source (a recorded trace, Chakra traces, a SimAI
workload) to an `OpGraph`, lowers that to a program, builds a sim image and runs it in one CUDA kernel, judged
against ns-3 and real executions.

## Commands

```bash
uv sync --locked                                          # the engine
git config core.hooksPath .githooks                       # once a checkout: lints each commit
python -m pytest -m cpu_only tests/unit -q                # the tests that need no GPU
python -m pytest tests/unit tests/e2e -q                  # the whole suite, on a GPU
scripts/lint.sh --install && scripts/lint.sh --all
```

## Invariants

- The engine is a C++ host library and one CUDA translation unit; Python marshals arguments and
  calls the binding, and every computation and loop over elements lives in C++/CUDA.
- Every simulation runs on the GPU; there is no CPU oracle. A simulation needs `nvcc`, `cuobjdump`
  and a real driver, since the launch calls the CUDA driver directly.
- Every input enters through one entry, `ultrasim simulate` and `ultrasim.simulate`, never a command of
  its own.

## Testing and Validation

- Every test that exercises the changed code ran and passed. A test that did not run (no GPU,
  skipped, deselected) is reported as unverified, by name.
- A kernel change states its kernel resource usage beside the base's ([CONTRIBUTING.md](CONTRIBUTING.md#kernel-changes)).

## Read before you change

| Before you | Read |
| --- | --- |
| make a design decision, or add a model term, an input, flag, entry or adapter | [design rules](.agents/docs/design-rules.md) |
| change the CLI, the Experiment YAML, the public API or a fallback | [user surface](.agents/docs/user-surface.md) |
| move data between layers, or add a field to a form | [architecture](docs/architecture.md) |
| use or add a project term | [glossary](.agents/docs/glossary.md) |
| name anything | [naming conventions](.agents/docs/naming-conventions.md) |
| write code, a comment or a doc | [code standards](.agents/docs/code-standards.md) |
| write a test | [testing](.agents/docs/testing.md) |
| make a fidelity or performance claim, or find a number that is off | [fidelity and performance](.agents/docs/fidelity-and-performance.md) |
| edit this file or a file it links | [editing agent instructions](.agents/docs/editing-agent-instructions.md) |
| build, update a framework version or send a change | [CONTRIBUTING.md](CONTRIBUTING.md) |

A review of a change against these documents is the `ultrasim-review` skill's.
