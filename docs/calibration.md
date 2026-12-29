# Calibration

UltraSim does not run the computation of the model. It predicts the time of each GPU operation from times that were
measured on a real GPU. A calibration is a directory of such measurements, which
[`ultrasim calibrate`](cli.md#ultrasim-calibrate) writes.

## When to calibrate

UltraSim comes with a calibration of an H20 machine, `data/calibrations/h20-node`. The shipped experiments use it and
need no other calibration.

A simulation with another model, another parallelism or another GPU model still runs. It estimates the times that
were not measured. [`label_to_time_fraction`](output.md#how-much-was-measured) in `metrics.json` gives the measured
share and the estimated share. Calibrate when the estimated share is too large for your purpose.

## Requirements

- A server with the [GPU model](experiment-yaml.md#gpu-models) that you measure. One GPU of the model is enough for
  `gpu`.
- For `gpu` with `optimizer_cpu_offload`, 70 GiB of free host memory for each GPU that it measures, up to 8 GPUs. See
  [the fixed costs of CUDA](#the-fixed-costs-of-cuda).
- The [full installation](../README.md#installation).
- A training or a serving experiment that sets `hardware.machine_profile`.
- For `gpu`, a `server` and a `local_index` for each GPU in the [topology](network.md#the-topology) of the machine
  profile.

## Run a calibration

```bash
ultrasim calibrate --input my_experiment.yaml --out calibrations/my-machine
```

| `--type` | What it measures | Run it |
| --- | --- | --- |
| `gpu` | The time of each GPU operation of the experiment that has no measurement, and the [fixed costs of CUDA](#the-fixed-costs-of-cuda) that its simulation reads. | Once for each GPU model |
| `cpu` | The time that the framework spends on the CPU. | Once for each machine |

`gpu` matters most. Without `--type`, the command measures `gpu`, then `cpu`. For torchtitan, which has no `cpu`
calibration, it measures `gpu` alone and says so.

`cpu` runs the framework itself, on the first GPUs that the command can see. It needs one GPU for each process that it
starts:

| Experiment | GPUs that `cpu` needs |
| --- | --- |
| Megatron | One for each GPU in `training.gpus` |
| vLLM | `tensor_parallel_size`. It runs one instance, whatever the count of instances. |
| vLLM with `prefill` and `decode` instances | 2 × `tensor_parallel_size`. It runs one instance of each role. |

All of these GPUs must be in the server that runs the command, also when the experiment has several servers. On a
smaller server, give `--type gpu`.

For `prefill` and `decode` instances, `cpu` also needs NVIDIA's NIXL. The `full` image holds it, built against the UCX
of the image. The `nixl` wheel of PyPI does not work in the `full` image: it holds a second UCX.

For Megatron, `cpu` measures two things. It does not support `overlap_grad_reduce`.

- The time the CPU needs to start each GPU operation of a training step, and the time the framework spends between
  them. It measures them for an experiment without pipeline parallelism and without activation recomputation, and it needs
  `hardware.machine_profile`.
- The optimizer step on the CPU, for an experiment with `optimizer_cpu_offload`.

`cpu` prints a `LEFT OUT` line for each value that it could not measure. It leaves out the time between the GPU
operations when the model waits for the GPU inside its forward or backward pass. Measure that time with a model that
does not, on the same machine: a simulation of another model reads it too.

`cpu` ends with `WROTE <file> rows <n>`, or with `WROTE no row` when the experiment runs nothing that it measures.

`gpu` prints one of these lines for the GPU operations:

| Line | Meaning |
| --- | --- |
| `COVERED` | Every GPU operation of the experiment has a measurement. |
| `UNCOVERED <operation> <n> calls` | The command could not measure these operations. A simulation estimates them. |

## The fixed costs of CUDA

`gpu` also measures times of CUDA itself, such as the time to wait for the GPU. Each is a *CUDA term*. The command
measures only the terms that a simulation of the experiment reads:

| Experiment | CUDA terms |
| --- | --- |
| vLLM | None |
| Megatron, torchtitan | `sync`, `nccl_enqueue` |
| Megatron with `optimizer_cpu_offload` and an `optimizer_offload_fraction` above 0 | Also `offloaded_step`, and `concurrent_copy`, or `copy` with one GPU in each server |

The terms are in `operators/<GPU model>/cuda_terms.csv` of the `--out` calibration. The command adds the terms that
this file does not hold, also when another calibration of the experiment holds them. It does not change the rows that
the file holds. To measure a term again, delete its rows, and run the
command again. The command prints one of these lines for each group of terms:

| Line | Meaning |
| --- | --- |
| `MEASURED CUDA terms` | The command measured these terms, and added them to the file. |
| `KEPT CUDA terms` | The file holds these terms already. |
| `LEFT OUT CUDA terms` | The file does not hold these terms, and a simulation of the experiment does not read them. |

A simulation that reads a term that no calibration of the experiment holds uses the shipped measurement, and counts it in
[`unmeasured_points`](output.md#how-much-was-measured).

For a simulation with `optimizer_cpu_offload`, the command also measures `numa_capacity`. This is the free memory of
the NUMA node that has the least free memory, at the time of the command. Run the command when the host is as idle as
it is for the real training.

`offloaded_step` runs an optimizer step on the CPU, with one process for each GPU that the command measures, up to 8.
Each process holds 16 bytes for each of 17 × 2²⁸ parameters, which is 68 GiB of host memory. Keep 70 GiB free for each
GPU. To use less memory, give the command fewer GPUs with [`CUDA_VISIBLE_DEVICES`](#choose-the-gpus). The command then
estimates the times for more GPUs from those that it measured.

## Choose the GPUs

`--rank` names a rank of the experiment. `gpu` measures the GPU model of that rank. For a serving experiment, rank *N*
is the *N*-th GPU that the experiment uses. The default is rank 0.

The machine profile gives the `local_index` of each GPU of that model in the rank's server, which is its index in
`nvidia-smi`. The command measures on those that your server has, so a server with fewer GPUs than the machine profile
can calibrate. It refuses to run when your server has none of them. It selects the GPUs itself, and prints the GPU
model with the index and the name of each GPU:

```text
GPU MODEL <GPU model> on card <index> <name>, card <index> <name>
```

Compare the names with the GPU model. The command does not compare them. It stops only when it has GPU operations to
measure and the `compute_capability` of a GPU differs from that of the GPU model in the machine profile.

You do not need to set `CUDA_VISIBLE_DEVICES`. If you set it, the command skips each GPU that the variable does not
name.

## A machine with several GPU models

The ranks of a training experiment can be on [several GPU models](experiment-yaml.md#gpu-models). Run the command once
for each GPU model, with a rank on it in `--rank`, and give the same `--out`. In this example, rank 0 is on an H100
and rank 1 is on an H20:

```bash
ultrasim calibrate --type gpu --input training.yaml --rank 0 --out calibrations/my-machine
ultrasim calibrate --type gpu --input training.yaml --rank 1 --out calibrations/my-machine
```

Each command measures the same operations: those that the experiment records for the GPU model of rank 0. After a
change of the GPU model of rank 0, run the commands again. They measure only what is missing.

A serving experiment is on one GPU model. Run the command with one experiment for each GPU model.

The calibration holds a directory for each GPU model, with the name in lower case:

```text
calibrations/my-machine/
  operators/
    h20/
      cuda_terms.csv      the fixed costs of CUDA
      <run>/              the times of the GPU operations
    h100/
      cuda_terms.csv
      <run>/
  host_costs.csv          the time of the framework on the CPU
```

When the GPU models are in different servers, run the command on each server. If the servers do not share a file
system, list the calibration of each server in `hardware.calibrations`.

## Use a calibration

Add the directory to the experiment:

```yaml
hardware:
  calibrations: [calibrations/my-machine]
```

The simulation uses your measurements together with the shipped measurements. Where both have a measurement, it
uses yours. With several calibrations, it reads each row of `cuda_terms.csv` and of `host_costs.csv` from the first
calibration in the list that holds that row.

A GPU model with no measurement of its own is estimated from the shipped measurements.

A calibration with `cuda_terms.csv` at its top level is refused. Move the file to `operators/<GPU model>/`.
