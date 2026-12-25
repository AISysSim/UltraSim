# Kernel and lowering rules

The kernel and the engine are two layers. The kernel is the GPU simulation kernel, the one CUDA
kernel that executes the simulation; the engine is the host side that lowers the input, builds the
sim image the kernel reads and invokes the kernel. Together they simulate the network and the overlap
of communication with compute. Everything above them sees one seam — a workload as an `OpGraph`
and a config in, a timeline out. The lowering reads an `OpGraph` and nothing else: every source
(pricing, a Chakra trace, a SimAI workload) is converted to one first, and what each form holds is in [architecture](../../docs/architecture.md).
Correctness is the [design rules](../../.agents/docs/design-rules.md)' own rule, and
reading a kernel device time is [a performance gap](../../.agents/docs/fidelity-and-performance.md#a-performance-gap)'s steps. Python's role is
[AGENTS.md](../../AGENTS.md)'s; identity, fidelity and performance are
[fidelity and performance](../../.agents/docs/fidelity-and-performance.md)'s.

- **One kernel, one seam, one build.** Every workload runs the same kernel through the same seam;
  a benchmark, a test and a special case take that path too. The kernel compiles once a spec — on
  first use or ahead of time under the same key — and the spec is a function of the config and
  the launch shape only, so one build serves every workload on a setup. A second toolchain for
  the same kernel diverges from the first.

- **Every simulation is lossless.** A bounded queue's overflow is a named failure and the simulation stops, so no
  result hides a drop.

- **A device decision is a line-by-line port of the device's own reference.** The module names
  the reference function it ports; a fidelity gap is closed by porting that function. A rule of
  UltraSim's own drifts from the behaviour it stands in for.

- **The kernel is composed from device modules the config names.** A module contributes code
  only when declared; its config preconditions are refused where it is declared;
  draining the operation graph is the fabric's, deciding when a flow finishes is the module's. A
  device kind branched at runtime costs every port, and per-device lines in the kernel make each
  new device an edit of it.

- **Collectives are chosen from machine facts and priced from a published table.** The lowering
  picks each collective's algorithm and protocol the way the real communication library does,
  from the machine's declared facts (link rates, latencies, channel count). A declared collective
  takes its time from the published table the machine document names; outside the table it
  keeps the fixed latency every call pays. A collective efficiency measured by this project or a
  tuned constant is refused: a fitted collective time cannot move with the workload.

- **The kernel resource usage is a record of a compile, never a guard.** Registers, shared memory
  and stack decide residency, so a kernel change that moves them changed the kernel's performance
  whatever the source diff says: a timed kernel change compares the kernel resource usage its two
  cubins' records hold and explains a move. It also moves with the nvcc version, so no compile or
  launch is refused for it.
