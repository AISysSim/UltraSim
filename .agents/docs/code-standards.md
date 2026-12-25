# Code standards

These conventions apply to the Python, C++ and CUDA code of UltraSim, its tests and its tools. Names
are in [the naming conventions](naming-conventions.md), the one naming rule set; tests are in
[testing](testing.md); what a design may add is in the [design rules](design-rules.md).
[AGENTS.md](../../AGENTS.md) holds the invariants and the checks a change passes.

## Consistency

- Follow the conventions of the module you change. Change a convention deliberately and in a clear
  scope.
- Use each project term as the [glossary](glossary.md) defines it.

## Inputs and errors

- Declare every input. An unbound value raises; it never takes a default or becomes zero.
  A field that a trace format itself makes optional is read by that format's own rule, stated
  where the field is read: it is declared by the format, not defaulted.
- Refuse a bad input where it first becomes known, before any file is written. The message names
  the field or value and what the caller must supply.

Read a declared field directly, so a document that lacks it is refused:

```python
peak_tflops = accelerator["peak_tflops_mm"]
```

`accelerator.get("peak_tflops_mm", 0.0)` turns a missing declaration into a wrong simulation.

## Comments and documentation

- State the contract and the non-obvious reason. The code is the record of the implementation, so
  a docstring that narrates it goes stale silently.
- Put measurements, history, refuted hypotheses and rejected options in the issue or the pull
  request.
- Record constraints, which code cannot express. Shapes (APIs, defaults, field lists, file layout,
  current subsystem status) stay in the code: a prose copy of the tree drifts the first time the
  code moves.

A comment gives the reason a reader cannot see in the code:

```python
# reset here: the slot is released below, and a later step reads this count
token_count = 0
```

Do not restate the statement (`# set token_count to 0`), and do not describe the change that added it.

## External projects

- Name the frameworks UltraSim depends on, Megatron and vLLM, freely: they are dependencies and
  already name modules in the tree.
- Keep prior art and competitor systems out of identifiers, docstrings, comments and commit
  messages.

## Tooling

- `scripts/lint.sh` checks the mechanical parts of these conventions. Each finding names its
  replacement.
