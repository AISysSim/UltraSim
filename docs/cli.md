# Commands

Run every command from the repository root. `--help` lists the flags of a command.

## `ultrasim simulate`

Run one or more [experiments](experiment-yaml.md), and write [the output](output.md).

```bash
ultrasim simulate --input <experiment.yaml> [<experiment.yaml> ...] [--out <directory>]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--input` | One or more experiment files. | Required |
| `--out` | The output directory. | `runs/<name of the input file>` |
| `--dry-run` | Do not simulate. Print if the experiment fits the memory of the GPU that runs the simulation. | Off |
| `--flows` | For a chakra_et or a simai experiment, also write `flows.csv` and `links.csv`. | Off |
| `--max-processes` | The most simulations that run at the same time. | No limit |
| `--slots-per-gpu` | The count of simulations that share one GPU. | Automatic |
| `--summary-only` | Write `summary.md` of a finished sweep again, without a simulation. | Off |

```bash
ultrasim simulate --input examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml
ultrasim simulate --input a.yaml b.yaml --out runs/both
```

Several input files, and the simulations of a [`sweep`](experiment-yaml.md#sweep), run in parallel on all visible
GPUs.

The largest experiment that a GPU can simulate depends on the memory of that GPU. `--dry-run`
gives the answer for one experiment on your GPU without a simulation:

```bash
ultrasim simulate --input my_experiment.yaml --dry-run
```

The command prints `DRY-RUN fits` and the part of the GPU memory that the experiment takes, or
`DRY-RUN does not fit` and the cause. The exit code is 0 when the experiment fits. A serving or
training experiment is judged by the first step that it simulates. `--dry-run` takes one
experiment without a `sweep`.

One chakra_et or simai experiment takes the whole GPU. For a serving or training experiment, add
`--slots-per-gpu 1` to give the whole GPU to the experiment, in a dry run and in a simulation.

## `ultrasim calibrate`

Measure the server that the command runs on, and write a [calibration](calibration.md).

```bash
ultrasim calibrate --input <experiment.yaml> [--rank <rank>] [--type gpu|cpu] [--out <directory>]
```

| Flag | Description | Default |
| --- | --- | --- |
| `--input` | The experiment to measure for. | Required |
| `--rank` | For `gpu`, the rank whose GPU model to measure. It also [chooses the GPUs](calibration.md#choose-the-gpus). | `0` |
| `--type` | What to measure: `gpu` or `cpu`. | `gpu`, then `cpu` if the framework has a `cpu` calibration |
| `--out` | The calibration directory. | The first directory of `hardware.calibrations` |

```bash
ultrasim calibrate --input my_experiment.yaml --out calibrations/my-machine
ultrasim calibrate --type gpu --rank 8 --input my_experiment.yaml --out calibrations/my-machine
```

`gpu` measures only what a simulation of the experiment reads and the calibration does not hold. For Megatron with
`optimizer_cpu_offload`, it needs [70 GiB of free host memory for each GPU](calibration.md#the-fixed-costs-of-cuda).

The exit code is 0 when each type measured everything that it had to.

## `python -m tools.workload_generator`

Generate a [`workload.json`](experiment-yaml.md#workloadjson) from a spec file.

```bash
python -m tools.workload_generator --spec <spec.yaml> --out <workload.json>
```

A spec of 16 requests that all arrive at time 0:

```yaml
sequences: 16
seed: 0
lengths:
  prompt: {distribution: lognormal, median: 512, sigma: 0.8, clip: [16, 2048]}
  output: {distribution: lognormal, median: 128, sigma: 1.0, clip: [16, 2048]}
arrivals: {process: burst}
```

| Key | Description | Default |
| --- | --- | --- |
| `sequences` | The count of requests, or of sequences in one training batch. | Required |
| `steps` | The count of training steps. | `1` |
| `seed` | The random seed. | `0` |
| `lengths.prompt`, `lengths.output` | The length distribution in tokens: `fixed`, `uniform`, `lognormal` or `zipf`. | Required |
| `lengths.trace` | A CSV file of lengths, in place of the two distributions. | – |
| `arrivals` | The arrival process: `burst`, `poisson`, `gamma`, `trace` or `from`. | – |
| `turns` | For multi-turn requests: the turn count, the appended tokens and the tool time. | One turn |

`examples/workloads/` has more specs.

## `python -m tools.topology_generator`

Generate a [topology](network.md#the-topology) from a spec file.

```bash
python -m tools.topology_generator --spec <spec.yaml> --out <topology.yaml>
```

`--out` is a `.yaml` or a `.json` file. A spec of 16 servers with 8 GPUs each:

```yaml
shape: rail_optimized
servers: 16
gpus_per_server: 8
servers_per_leaf: 8
spines: 4
scale_up: {bandwidth: 3600Gbps, latency: 0.0002ms}
gpu_leaf: {bandwidth: 400Gbps, latency: 0.001ms}
leaf_spine: {bandwidth: 400Gbps, latency: 0.001ms}
```

| Key | Description | Default |
| --- | --- | --- |
| `shape` | `leaf_spine`, `rail_optimized` or `fat_tree`. | Required |
| `gpus_per_server` | The count of GPUs in one server. | Required |
| `servers` | The count of servers. | Required for `leaf_spine` and `rail_optimized` |
| `servers_per_leaf` | The count of servers that share one leaf, or one group of leaves. | Required for `leaf_spine` and `rail_optimized` |
| `spines` | The count of spine switches. Each leaf has one link to each spine. | Required for `leaf_spine` and `rail_optimized` |
| `ports` | The count of ports of one switch. The fat tree has `ports`³ / 4 GPUs. | Required for `fat_tree` |
| `gpu_leaf` | The `bandwidth` and the `latency` of a link from a GPU to a leaf. | Required |
| `leaf_spine` | The `bandwidth` and the `latency` of a link between two switches. | Required, except with no spine |
| `scale_up` | The `bandwidth` and the `latency` of a link from a GPU to the NVSwitch of its server. | No NVSwitch |
| `gpu_type` | The [GPU model](experiment-yaml.md#gpu-models), such as `H20`: one for all servers, or a list with one for each server, such as `[H20, H100]`. Set it when the machine has more than one GPU model. | – |

| Shape | The links from the GPUs to the leaves |
| --- | --- |
| `leaf_spine` | All GPUs of a server connect to one leaf. |
| `rail_optimized` | Each group of `servers_per_leaf` servers has `gpus_per_server` leaves. GPU *r* of each server connects to leaf *r* of its group. |
| `fat_tree` | A three-layer fat tree. Each leaf connects to `ports` / 2 GPUs. |

Each GPU gets a `server` and a `local_index`, its index in its server.

`examples/topologies/` has more specs.

## `python -m tools.simai_to_experiment`

Write a [simai experiment](experiment-yaml.md#simai) from a workload file and a topology file of
[SimAI](https://github.com/aliyun/SimAI). The experiment holds the topology, SimAI's network
settings and the path of the workload file, as you give it.

```bash
python -m tools.simai_to_experiment --workload <workload.txt> --topology <topology> --out <directory>
ultrasim simulate --input <directory>/experiment.yaml
```

```bash
python -m tools.simai_to_experiment --workload examples/simai/all_to_all_fattree_16.txt \
    --topology examples/simai/FatTree_k4_16g_1gps_400Gbps_H100 --out my_experiment
```
