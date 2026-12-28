# Compute modelling rules

Profiling tables and the profiler that builds them give a single GPU's op call times. The engine
never times compute, and the tables never time communication.

- **A profiling table is keyed by the op call's recorded signature at the per-rank shape.** The
  key is the call's overload and its arguments as the trace recorded them, less its token count
  and its layer's name. A parallelism changes the shape each rank sees and nothing else, so one
  table serves every workload and every parallelism of a model. A key that names a workload, a
  cell or a layer would multiply the profiling and hide shape errors inside names.

- **Calibrate profiles the op calls a simulation reads.** `ultrasim calibrate --type gpu` prices
  the experiment as a simulation does. It replays each token-level op call the table lacks, and a
  sample of each attention op's batches, in each mode the simulation reads them in. A grid of
  guessed shapes profiles calls no simulation reads and misses the ones it does. An efficiency
  model reads the edge of its learned points outside them, and that estimate looks like a reading.
  Before you trust a time for a new batch composition (many short sequences filling one budget, a
  long context behind a short chunk, a mixed batch), check that its label is `measured`. If it is
  not, calibrate the experiment that reaches it.

- **A GPU's profiling table is every run measured on it, and a run is never changed.** A calibrate
  writes one new run, `operators/<gpu>/<run id>/<op directory>/points.csv`, whole or not at all
  (a temporary directory renamed at the end), and no later run or merge rewrites an earlier one.
  A simulation's table merges every run of every calibration it names and the default
  calibration's, so a calibration only adds points: where several runs hold a key at a step in a
  mode, the calibration listed first wins, and within it the newest run. A token line is fitted
  from one run's points, and a call reads the first run's line that covers its step: a line hides
  another run's only where it covers it. The fallback and every efficiency model learn from the
  merged table, never from the first calibration that holds the GPU, so the order a YAML lists
  calibrations hides no points. A polluted run is removed by deleting its directory, never by a list that
  excludes it. A row's flops and bytes are derived, never measured: an aten row's, and any
  other op's whose key holds its count (`Op.calculate_counts_at_key`), are counted from its key by the
  trace's own rule when the table is read, so a corrected count reaches every run without changing
  one.

- **Price in the unit the framework launches.** If the framework issues one GPU kernel call for
  the whole batch, one op call is keyed and priced from the batch's features. If it issues one per
  sequence, each sequence is an op call and the step sums them. A per-sequence point profiled
  alone carries the call's fixed floor, so a sum of such points over a batch counts the floor once
  per sequence and over-prices. A batch-level point profiled on one composition does not carry to
  another without points at that composition. Match the framework, then profile the compositions
  the simulation reads.

- **An op gets an op class only for what its recorded call cannot give.** An op class is
  registered once in `op_registry`, and only for the op's flops, an efficiency model other than
  the fallback, or the fake of a call that is no torch op. An op with no class reads `Op`: no
  flops, the fallback, and torch's own fake. A class never exists to split an op's points or to
  name a family of GPU kernels. The fallback learns from every op's points over the call's
  roofline and reads no op name, so an op whose GPU kernels run at another efficiency is priced
  from evidence pooled over every op, not from the few points a class of its own would hold.

- **The op calls follow the framework's real GPU kernels.** An op the framework fuses away is not
  priced separately. An op the framework runs that the trace does not show is added. Read the
  framework's GPU kernel list on a real step when in doubt. A profile of an op the framework never
  launches is a cost the simulation pays and the real system does not.

- **The priced time matches how the framework launches, and a point times the device alone.** A
  call is read in the mode it launches in (`PROFILING_MODES`): kernel-only for a call launched
  outside a CUDA graph, graph-replay for one inside it. No point times the host's issue. A call
  launched outside a graph waits for its issue by the host-issue law, so a point that held the
  issue would charge it twice, and a point timed back to back hides it behind the device.

- **An efficiency model is judged on held-out points, and its error is read.** A change to an
  efficiency model, its features or its slow factor is judged on points it did not learn from,
  with one op's table left out at a time. An error on its own learned points says nothing about
  the calls it prices. An error is weighed in time, not in percent. A large percentage on an op
  call a few microseconds long moves no step, so fidelity is pursued only where the absolute time
  it moves matters: the error times the call's count in a step.

- **A measured row is a mechanism's unit cost times its count, never a difference of two runs.**
  Phases the engine does not simulate (a copy, an optimizer step, an export) enter as bytes over
  a measured rate or a named count times a measured unit cost. A difference of two measured
  times carries every unmodelled effect of both runs and cannot scale to another workload.

- **Every trace replaces the kernels fake tensors cannot run with fakes (`frontend/fakification.py`).** A
  library function's outputs come from its op class, registered at its entry point; a Triton
  kernel needs no op class to be traced. The registry is the one list of these ops: no trace or
  adapter keeps its own. The trace follows the framework's own code path. A stand-in or a stripped
  config makes the recorded stream diverge from the real execution's GPU kernels.

- **A serving engine is traced on its eager path at its served custom ops, with its shipped
  fakes.** An enabled custom op is its GPU kernel's dispatcher call, and a disabled one
  is its aten ops. A compiler's graph is never the count source: its fusions differ from the GPU
  kernels the framework launches.

- **A recorded step follows a warm-up and holds only device op calls.** Work done once a process
  never lands in a step's count, and a host-side fill launches no GPU kernel.

- **One op call is one traced dispatcher call.** Every op call the trace records is priced alone,
  by its own key. An op class is registered under one op name (a dispatcher op, a library entry
  point, or a Triton kernel), never under a module type. A module's call or a
  group of aten ops is never one op call: the group hides the GPU kernels the framework launches.
  One compiled fused group is one op call, because it is one GPU kernel the compiled framework
  launches.

- **Compiled code is charged by the compiler's own fusion rule.** A fused group of ops is one GPU
  kernel, keyed and priced by its boundary bytes alone. A charge for each member as a GPU kernel
  overcounts. The group is profiled as a copy of its boundary bytes, never as its generated GPU
  kernel: that would take a compile for every group, shape, model and compiler version, and
  calibration would never end.

- **The built-in GPU pricing prices a call by lookup, then on its token line, else by its op's
  efficiency model.** A machine profile takes a `Pricer` of a device in place of the built-in GPU
  pricing of an `ultrasim.trace` (search for `class Pricer`). A token-level op call's shape is
  fixed by the experiment up to its step's token count (the sampler's request count): its key
  writes each such size as an expression of that count, and its points are one line over it. A
  call between two points of its line reads
  the time linear between them, labelled `interpolated`: no point measured it and no efficiency
  model estimated it, so it is neither `measured` nor an unmeasured point. An attention call's
  time depends on each request's (query, KV) lengths, which no finite table holds. Its op's own
  efficiency model, learned from a sample of the op's points, prices every batch the table does
  not hold. Any other call the table lacks, off its line or on no line, is priced by the fallback.

- **A call that differs from a profiled call only in its work keeps that call's efficiency.** An
  excess of one call over another on the same GPU kernels, such as a hot expert-parallel rank's
  fused MoE call over the traced call, is their difference when the table holds both, kept even
  below 0, since it is data. When the table holds one, the other is that call's table time
  with its GPU kernels' floor unscaled and the rest scaled by the ratio of their roofline work, so
  the excess is never below 0 and is labelled an estimate (`measured_efficiency`). When it holds
  neither, or holds one of no work, which has no efficiency to keep, it is the difference of the
  two efficiency-model estimates (`OpCallPricer.price_excess`). An estimate less a table time holds the model's error on the
  call, and two estimates of a piecewise forest jump between nearby calls, so either difference
  would be mostly that error.

- **One roofline model prices every call the table lacks, with one kind of efficiency model.** A
  call's time is its GPU kernels times the GPU's floor plus its roofline work over an efficiency.
  Every efficiency model is a random forest on the log efficiency of its points, and none reads an
  op name or a string feature. The fallback (`FallbackEfficiency`) learns from every op's points
  over the call's intensity and size, and its slow factor makes it err slow. An op has an
  efficiency model of its own only when its time depends on a distribution its shape holds, such
  as an attention batch's lengths, and that model learns from the op's own points. A second model
  kind, or a model of its own for an op that a token line or the fallback prices, is a second way
  to price a call: the two drift apart, and the op's own model learns from fewer points.

- **The profiler can replay every op call a simulation prices.** The trace keeps each call's
  arguments (each tensor's dtype, shape and strides, each other argument's value), and calibrate
  replays the call with seeded values and in-range indices. An op whose recorded arguments cannot
  rebuild its inputs (an attention batch's paged KV cache, a fused group) has a replay of its own
  in the profiler. A call that no replay can launch never gets a profiled point, and nothing ever
  checks its estimate.

- **No profiled point exceeds efficiency 1.** Efficiency is achieved work over the device's peak,
  so a point above 1 has a wrong work count (the elements a call reads at the elements it writes,
  a scheduler's real critical path) or was profiled on a warm cache. Fix the count or the
  measurement. Never clamp the point, drop it or learn around it. Calibrate prints each point it
  writes above 1 that an efficiency model learns from (`ABOVE_ONE`), and a test holds the default
  calibration to the rule. A point under `FLOOR_MULTIPLE` times its GPU kernels' floor teaches no
  efficiency: its time is the floor's, so its efficiency measures no rate.

- **A measurement finds the cache as the step finds it.** A replay that repeats one call on the
  same buffers reads a warm L2 and times the call faster than the step runs it. Each repetition
  takes fresh inputs and keeps its outputs.

- **A graph step's op calls are priced from points profiled under graph replay.** A captured
  graph runs GPU kernels back to back with a cache state that a kernel-only point does not
  reproduce. An efficiency model learns one forest for each mode for the same reason.

- **A GPU kernel starts at the later of its host issue and its device predecessor.** A host-bound
  stretch then shows as device idle, neither added on top nor hidden.

- **A record is a reading independent of the table it judges.** A value derived from the table's
  own efficiency model passes by construction, and a later change can never fail it.

- **The built-in GPU pricing estimates, counts and labels a call the table lacks, and never
  refuses it.** An op call that an efficiency model prices counts as an unmeasured point
  (`metrics.json["unmeasured_points"]`), and the simulation reports the share of its device time at
  each label (`label_to_time_fraction`). A user who never calibrates still gets a simulation, and
  its first lines name each GPU model that is uncalibrated.
  A GPU with no table of its own is priced on the default calibration's GPU table: it reads none of that
  table's times, because another GPU's times do not carry, and its efficiency models learn at the
  shipped GPU's peaks.
