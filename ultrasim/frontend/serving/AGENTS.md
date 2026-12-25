# Serving rules

The serving loop simulates a serving engine serving requests. It owns the clock and the
structure; the serving engine's own scheduler decides the batches; the tables, the engine and the host
mechanisms give the times.

- **Run the serving engine's own scheduler, never a rewrite of it.** Batch composition is the
  serving engine's decision and the largest source of error when imitated. The loop drives the real scheduler
  with simulated time and reads its batches.

- **One serving engine, one adapter; the loop knows no serving engine.** Everything specific to
  a serving engine — the scheduler, the traced model, fused ops, the host profile — sits behind one adapter
  interface. A new serving engine is a new adapter, never a branch in the loop; disaggregation is two
  instances of one loop, never a mode of the serving engine.

- **A step's time is composed the way the serving engine composes it.** The GPU part (profiling tables
  plus the engine's collectives, the launch gaps, the attention beyond its shape) and the host
  part (named mechanisms times the step's counts) combine by the serving engine's own overlap
  rule — the larger when the serving engine schedules asynchronously, the sum when it does not. No third model term
  exists to make them agree.

- **Requests enter and leave at the serving engine's boundaries.** Where the serving engine admits
  work, when it drains its input queue and at which step boundary it schedules are structure, not cost; so is
  a session's turns: a later turn is sent at the turn before's end plus its tool call, continuing
  its session's tokens, and a first turn at the workload's arrival (open loop) or a session's end
  (closed loop). The loop reproduces the structure, and a latency that is really a boundary wait
  or a turn's sequence is never added as a constant.

- **A transfer between instances is bytes over a measured rate plus the serving engine's structure.** The
  request is admitted on the receiver at its boundary, the bytes take their time, and the
  request is schedulable at the boundary after. No per-request constant stands in for that
  sequence.

- **The host is named mechanisms and host categories (rule 5).** Each mechanism has a unit, a
  count the step carries, and a unit cost measured by the serving engine's own timers and validated on
  held-out steps. A host time fitted to
  batch size is refused: it carries every unmodelled effect of the execution it was fitted on.

- **A step shape is computed once.** The same batch composition has the same time; recomputing
  it is waste.

- **Each number is reported beside its reference,** with its signed error; a miss names the
  metric and the step buckets that carry it.

- **A speculative step's acceptance is a per-request input.** A step under a speculative config
  without the input is refused, never defaulted: a default would stand in for a real execution's own
  acceptance.

- **A host or copy cost is a mechanism's unit, never an example's row.** A literal row in one
  example double-counts what a mechanism already prices and hides what nothing prices.

- **A count constant within one execution cannot price a unit.** Its fit has no slope to read.
