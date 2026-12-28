# Architecture

UltraSim has three parts. The frontend turns a workload into a description that no longer mentions
PyTorch, Megatron or vLLM. The lowering places that description on the machine of the experiment.
The kernel simulates the result on a GPU.

```text
                  Frontend                         Lowering                Kernel
Megatron, torchtitan ─┐
vLLM ─────────────────┤
your PyTorch code ────┼──▶ operation graph ──▶ program ──▶ sim image ──▶ timeline
Chakra traces ────────┤
SimAI workload ───────┘
```

## Frontend

The frontend answers one question: what does each rank execute, and how long does each operation
take? Its output is an operation graph (`OpGraph`): the operations of every rank with their
durations, the collectives and the messages between ranks, and what must finish before what.

It gets there in one of two ways.

**From a framework or your own code.** UltraSim runs the code of the framework without the
computation: no weights are loaded and no tensor is computed. It records the operations and the
collectives that each rank calls. It then gives every GPU operation a duration from the
[calibration](calibration.md) of the GPU you chose, and adds the time the host spends between
them. The machine profile names the [GPU model](experiment-yaml.md#gpu-models) of each GPU. The
recording is timed once for each GPU model, and each rank takes the times of its own. The
operation graph holds only the durations. It has no field for the GPU model. For your own PyTorch
code, the durations of the operations and the host time to issue them can instead come from a
[pricer](python.md#use-your-own-pricer) that you give to the machine profile. The frontend also follows the structure of
the framework itself, such as the training step of Megatron or the scheduler of vLLM, so that a
serving experiment batches and schedules its requests the way vLLM does. The memory that the
model holds is estimated here too.

**From a file.** Chakra traces and SimAI workload files already hold operations with durations.
The frontend converts them directly, and reads each the way its own simulator, ASTRA-sim or SimAI,
reads it.

| Source | Experiment section |
| --- | --- |
| Megatron, torchtitan | `training` |
| vLLM | `serving` |
| Your own PyTorch code | `ultrasim.trace` ([Python API](python.md)) |
| Chakra traces | `chakra_et` |
| A SimAI workload file | `simai` |

Whatever the source, the operation graph is the only thing the rest of UltraSim reads. It says
what the workload asks for, for example an all-reduce of 64 MiB over eight ranks, and nothing about
how a machine carries that out.

## Lowering

The lowering takes the operation graph and the machine: its topology and its
[network settings](network.md). It decides everything that depends on the machine:

- the algorithm and the protocol of each collective, as the communication library would choose
  them on this machine;
- the flows that each collective and each message becomes;
- the route of each flow through the topology.

The result is a program, in which no collective is left as a single call: there are only
operations, flows and routes. UltraSim then lays the program out in memory as a sim image, the
form the kernel reads. The size of the sim image decides whether an experiment fits the GPU that
runs the simulation, which is what `--dry-run` reports ([CLI](cli.md)).

## Kernel

The kernel is one CUDA program that runs the whole simulation on the GPU. It simulates the network
packet by packet, with the queues, the congestion control and the flow control of the experiment,
and it simulates the compute of each rank beside it. A collective can therefore overlap with
compute, wait for it, or compete with another collective for a link, as it does on a real
machine.

The kernel returns a timeline: when each operation and each flow finished.
[Output](output.md) describes the report and the files that UltraSim writes from it.

## What this means for an experiment

- A change of the topology or the network settings changes only what the lowering and the kernel
  do. The operation graph is the same.
- A change of the GPU model changes the durations in the operation graph, and with them everything
  after.
- Workloads from different sources are comparable: once each is an operation graph, the same
  lowering and the same kernel simulate it.
