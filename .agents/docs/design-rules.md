# Design rules

These are rules for making design decisions; what UltraSim is today is the code.
UltraSim keeps changing; a rule here must hold across those changes, so no rule names an internal
file, class, number or mechanism. The public surface — entries, flags, public API names — is a
contract the user relies on, and a rule may name it: a rule that could not name it could not keep
it stable. When a rule and the code disagree, the rule decides unless the rule is changed first.

## Engine and kernel

The engine and the kernel are two different layers, and every decision, record and report keeps
them apart.

- The **kernel** and the **engine** are as the [glossary](glossary.md) defines them. The kernel's
  code is its CUDA source, and nothing else.
- A change to the engine is never a kernel change. A change to the lowering, a tuner, the sim image
  build, the launch or the result fold is an engine change; a machine profile or a calibration is an
  input the engine reads. A kernel change is a change to the kernel's CUDA code.
- A change states which of the two it changes.
- A kernel change's checks (rule 9) run before anything uses it: before it lands, and before any
  simulation number it produces is reported, compared or used to choose a fix.
- An engine change moves the end-to-end time through its host work, and can move the kernel device time
  too, because it changes the sim image the kernel executes ([a performance gap](fidelity-and-performance.md#a-performance-gap), step 3).

## Changing these rules

The rules may change, and only with absolute necessity: a case where following the rule would
produce a wrong simulation, an unmeasurable claim, or work that no decision needs. A change
states that case in one sentence, replaces the rule rather than adding an exception beside it,
and is made before the code that relies on it. A rule that is merely inconvenient stays.

## The nine rules

1. **Each layer does one thing, and a gap is fixed in its own layer.** The engine and the kernel it
   invokes simulate the network and the overlap of communication with compute; profiling tables give
   a single GPU's op call times; named host mechanisms with counts give the host's time; an event
   loop or a graph joins them in the structure the real system has. A gap is first attributed to a
   layer, then fixed there. Compensating in another layer hides the defect and breaks the next
   workload. A value belongs to the form of the workload whose question it answers, and the
   [architecture](../../docs/architecture.md) says which form that is.

2. **A model term enters only when what exists cannot carry the gap.** Before adding a model term,
   row, unit cost or input, charge the gap to what exists: the existing model terms, the engine's and the kernel's
   structure (where it admits work, when it drains a queue, at which boundary it schedules), the
   graph's and the agent loop's structure, and the reference execution's own harness. A wait or a
   hold is structure, never a model term. A host category's value enters on a measured span and its
   category's count, and stays only if it holds on a second configuration. A model term the measurement
   refutes is not added, whatever its size.

3. **What correctness needs is unconditional.** Whatever a simulation needs to be correct or to finish is
   in the one kernel for every workload: no build flag, no runtime gate, no variant a benchmark
   gets and a workload does not. Only a true optimisation may be selectable, with a stated
   reason, and each one is approved.

4. **Nothing for a need nobody has shown.** No provenance fields, version guards, defensive checks,
   or configuration for a value that never changes. A record of where a number came from is a
   comment or the issue, never a field the code carries.

5. **A model takes machine facts, measured unit costs and host categories.** Link rates,
   latencies, channel counts, an op call's measured time, a mechanism's measured unit cost: yes.
   A host cost is priced in one host category of a fixed set in code, each with its own count unit
   (a step, a request, a sample, a byte, a tensor, a transition, a rank, an op call) read
   from the graph, never a library's object or an implementation method; the framework is a key
   field of the category, never a category of its own. The CUDA platform is the one exception: a
   cost of the CUDA runtime or driver, or of an NVIDIA library every GPU framework calls (a launch,
   a sync, a copy, an IPC export, a communicator), is a model term of the machine, measured by a microbenchmark;
   any other library's cost is in its framework's category value. A category's value is
   measured on one reference execution, checked on a second configuration, pooled over both only after it
   holds there, and listed by category in the simulation's output. A framework phase outside the set is
   priced `other`, labelled `estimated` and listed. The set changes only on the user's approval. A
   residual per framework phase is no category. A number scaled by a
   quantity the graph does not count, or chosen so the output matches a target metric: no — it
   carries every unmodelled effect of the execution it was fitted on and cannot move to another workload.

6. **A number has a baseline and a spread before it has an error.** Read the reference's own
   spread across repeated executions first; a difference inside it is agreement. A number is read once and then
   cited. The harness that produced a reference is part of what is measured: a cold connection, a
   stray process or a setting that differs from the simulation's is a measurement defect, never a
   model term.

7. **One entry per setting or action.** No two public paths set the same thing. Two paths to one
   setting drift apart, and the user cannot tell which one the simulation obeyed.

8. **Every user path works for a user who never calibrates.** Each measured input has a fallback —
   a stand-in or an estimate — that errs slow and is counted as an unmeasured point; a simulation
   whose GPU no calibration run holds says so on its first line. A path that needs a calibration the user has
   not run is a path that does not work: missing measured data is estimated, never refused.

9. **The kernel changes last.** A gap is charged first to the inputs, the lowering and the
   structure the kernel already runs; the kernel changes only when none of them can carry the
   gap, and the change names what it tried there and why that failed. The change is minimal, to
   keep its blast radius small. It is checked against its parent commit for fidelity and for
   performance on every cell it can move, and a regression is reported and weighed against the
   gain before the change is kept.

## Where the layer rules are

A layer's rules are in the `AGENTS.md` of its directory, with the reason behind each one; a
`CLAUDE.md` beside it is a symlink to it. Read it before a change in that directory.

| Layer | File | Read it when |
| --- | --- | --- |
| Compute modelling | [`ultrasim/frontend/compute_modeling/AGENTS.md`](../../ultrasim/frontend/compute_modeling/AGENTS.md) | profiling tables, the profiler, attention or MoE pricing, an efficiency model |
| Kernel and lowering | [`ultrasim/engine/AGENTS.md`](../../ultrasim/engine/AGENTS.md) | the kernel, the engine's lowering, collectives, identity, a kernel device time |
| Serving | [`ultrasim/frontend/serving/AGENTS.md`](../../ultrasim/frontend/serving/AGENTS.md) | the serving loop, an engine adapter, instances, host cost, disaggregation |
| Training | [`ultrasim/frontend/training/AGENTS.md`](../../ultrasim/frontend/training/AGENTS.md) | a framework adapter, a traced micro-batch, measured rows of a training step |
| UltraSim-RL | the `AGENTS.md` of the UltraSim-RL repository | UltraSim-RL, its own repository: its graph, tasks and edges, framework configs, weight sync |
| User surface | [`user-surface.md`](user-surface.md) | CLI, Experiment YAML, public API, fallbacks, docs |
| Reference executions | [fidelity and performance](fidelity-and-performance.md#a-reference-execution) | taking or judging any real execution a number is read against |
