# Output

A simulation writes one output directory: `--out` on the command line, or `out=` in Python.
`ultrasim.Result.from_path` reads it back.

## Files

| File | Written for | Content |
| --- | --- | --- |
| `metrics.json` | Every simulation | The [metrics](#metrics). |
| `experiment.resolved.yaml` | Every experiment | The experiment that ran. |
| `breakdown.md` | Training, serving, traced PyTorch code | The [time](#time) and the [memory](#memory), as tables. |
| `timeline.jsonl` | Serving | The timestamps of each request. |
| `flows.csv` | Chakra ET or SimAI, with `--flows` | The source, destination, bytes, start, finish and completion time of each flow. |
| `links.csv` | Chakra ET or SimAI, with `--flows` | The [load](#links) of each link. |
| `collectives.csv` | Chakra ET or SimAI, with [`nccl_channels`](network.md#nccls-tuner) | The algorithm and the protocol of each collective. |
| `summary.md` | A [sweep](#sweep) | One row for each simulation. |

## Metrics

Each name ends with its unit. Every time is simulated time.

### Serving

| Metric | Description |
| --- | --- |
| `requests` | The count of requests. |
| `makespan_s` | The time from the first arrival to the last finished request. |
| `throughput_tokens_per_s` | The output tokens of all requests, divided by `makespan_s`. |
| `ttft_p50_ms`, `ttft_p90_ms`, `ttft_p95_ms`, `ttft_p99_ms` | Time to first token. |
| `tpot_p50_ms`, `tpot_p95_ms`, `tpot_p99_ms` | Time per output token, after the first token. |
| `tbt_p99_ms` | Time between two consecutive tokens. |
| `scheduling_delay_p99_ms` | The time that a request waits in vLLM's queue. |

A row of `timeline.jsonl` has `arrival_ns`, `queued_ns`, `first_scheduled_ns`, `first_token_ns`, `finish_ns`,
`token_finish_ns`, `prompt_tokens` and `output_tokens`.

### Training

| Metric | Description |
| --- | --- |
| `train_step_s` | The time of one training step: every optimizer step of the workload. |
| `model_flops` | The FLOPs of the forward and backward passes on all training GPUs, over every optimizer step of the workload, without the operations that activation recomputation runs again. |
| `hardware_flops` | As `model_flops`, with the operations that activation recomputation runs again. |
| `peak_flops_per_s` | The 16-bit dense matrix-multiply peak of the GPU of rank 0: `peak_tflops_mm` of its [GPU model](experiment-yaml.md#gpu-models) x 1e12. |
| `mfu` | Model FLOPs utilization: `model_flops` / (the sum of the peaks of all training GPUs x `train_step_s`). |
| `hfu` | Hardware FLOPs utilization: `hardware_flops` / (the sum of the peaks of all training GPUs x `train_step_s`). |

Only Megatron training writes `model_flops`, `hardware_flops`, `peak_flops_per_s`, `mfu` and `hfu`. torchtitan,
serving and the other workload sources write none of them.

`mfu` and `hfu` are fractions of the peak. Their names have no unit suffix. They are an exception to the rule that
each name ends with its unit.

The two FLOP totals follow these rules:

- Only an operator with a FLOP formula counts FLOPs: the matrix multiplies, the attention calls and some
  Transformer Engine kernels. Every other operator counts 0.
- The closing parts (gradient sync, optimizer step and gradient zeroing) are in neither total. Their time is in
  `train_step_s`.
- The totals come from the recorded operations. `mfu` therefore differs from an MFU that you compute from a
  closed-form FLOP count of the model.

### Chakra ET, SimAI and traced PyTorch code

| Metric | Description |
| --- | --- |
| `program_finish_ns` | The time at which the last rank finishes. |
| `rank_finish_ns` | The time at which each rank finishes. |
| `counters.ce_marked` | The count of packets that a switch marked for congestion (ECN). |
| `counters.cnp_sent` | The count of congestion notification packets that the receivers sent. |
| `counters.rate_decreases`, `counters.rate_increases` | The count of rate changes that the senders made. |
| `counters.pfc_pauses`, `counters.pfc_resumes` | The count of PFC pause and resume frames. |

The command prints a report of each simulation. This is the report of a simai experiment:

```text
SimReport(
  simulated_ms     = 1.15   # every rank done
    compute_ms     = 0.00   # rank 0, at the accelerator's peaks
    collective_ms  = 1.15   # rank 0, simulated packet by packet
  collectives(
      1 x to_all_0_forward_comm    17.1 MiB, mean 1,145.9 us
  )
  kernel_ms        = 160.10   # the physical GPU's time to simulate it
)
```

### Time

`breakdown.md` splits the time of rank 0:

| Column | Description |
| --- | --- |
| `seconds` | The whole time. |
| `compute_s` | The time in GPU computation. |
| `collective_s` | The time in collectives. |

For Megatron training only, `breakdown.md` also holds a table under the heading `## Operators`. It lists the five
operators with the most device time on the traced rank (rank 0).

| Column | Description |
| --- | --- |
| `operator` | The qualified op name. The operations of a compiled region count under the region's name, except an extern call. |
| `device_s` | The device time of the operator on the traced rank. |
| `share` | `device_s` divided by the compute-kernel time of the traced rank. |

The compute-kernel time covers the forward pass, the backward pass and the closing parts, with the eager kernel
gap. Collectives are not in the operator times or in the compute-kernel time.

### Memory

Training, serving and traced PyTorch code report the GPU memory of one rank, on the GPU model of rank 0.
Training and traced PyTorch code also report the memory of each [GPU model](#gpu-models).

| Metric | Description |
| --- | --- |
| `peak_memory_bytes` | The peak memory that PyTorch uses on the GPU. |
| `holder_to_peak_bytes` | The peak, split into `parameters`, `gradients`, `optimizer_state`, `activations`, `kv_cache`, `kernel_scratch` and `other`. |
| `memory_headroom_bytes` | The GPU memory that is left at the peak. |
| `memory_fit` | `ok`, `at_risk` (the headroom is below 10 % of the peak without the KV cache) or `out_of_memory`. |
| `kv_block_count` | For serving, the count of KV cache blocks. |

### GPU models

Training and traced PyTorch code write `devices` to `metrics.json`. It has one entry for each
[GPU model](experiment-yaml.md#gpu-models) that has a rank, under the name of the GPU model. `breakdown.md` holds
the same values as a table under the heading `## GPU models`.

| Field | Description |
| --- | --- |
| `ranks` | The ranks on this GPU model. |
| `compute_s` | The time in GPU computation of each of those ranks, in the same order. |
| `peak_flops_per_s` | The 16-bit dense matrix-multiply peak of one GPU. |
| `peak_memory_bytes` | The peak memory that PyTorch uses on one GPU. |
| `memory_capacity_bytes` | The memory of one GPU: its `gpu_memory_bytes`. |
| `memory_fit` | As [`memory_fit`](#memory), for this GPU model. |
| `label_to_time_fraction` | As [`label_to_time_fraction`](#how-much-was-measured), for this GPU model. |

The same metrics outside `devices` describe rank 0. For a training experiment, the command prints one more line for
each GPU model whose `memory_fit` is not `ok`.

### How much was measured

UltraSim predicts the time of each GPU operation from a [calibration](calibration.md). It estimates the operations
that the calibration did not measure. For a device with a [pricer](python.md#use-your-own-pricer) of
yours, the pricer gives the operation times in the place of UltraSim.

| Metric | Description |
| --- | --- |
| `calibrated` | `false` when a GPU model that has a rank has no measurement. |
| `unmeasured_points` | The count of values that the simulation estimated. A value of a GPU model counts once for each GPU model that has a rank. A value of the machine, such as a host cost, counts once. |
| `label_to_time_fraction` | The share of the device time of rank 0 from each source below. |

| Source | Description |
| --- | --- |
| `measured` | Measured with the same input sizes. |
| `interpolated` | Between two measurements, with a smaller and a larger token count. |
| `measured_efficiency` | Scaled from a measurement with a different amount of work. |
| `attention_efficiency` | An attention, predicted from the other measurements of the same attention. |
| `fallback_efficiency` | Predicted from the measurements of all operations. |
| `attention_efficiency_uncalibrated_gpu`, `fallback_efficiency_uncalibrated_gpu` | The same two predictions, from the shipped H20 measurements. |
| `custom` | Returned by a [pricer](python.md#use-your-own-pricer) that you gave to the machine profile. |

`measured` and `interpolated` are measurements. `custom` is neither a measurement nor an estimate of UltraSim.
The others are estimates.

With a pricer of yours, `calibrated` still describes the GPU models of the machine profile. `unmeasured_points` counts
nothing that the pricer returned. It counts only the values that UltraSim estimated: the rest of the host time and
the memory of the process beyond its tensors.

## Links

`links.csv` holds one row for each direction of each link:

| Column | Description |
| --- | --- |
| `source`, `destination` | The two nodes of the link. A node below the rank count is a rank. Any other node is a switch. |
| `rate_bps` | The rate of the link. |
| `flow_count` | The count of flows that send their data through the link. |
| `bytes` | The payload bytes of those flows. |
| `utilization_fraction` | `bytes` divided by the bytes that the link can carry in the simulated time. |

A link with a high `utilization_fraction` and a high `flow_count` is a possible bottleneck.

## Sweep

A [sweep](experiment-yaml.md#sweep) writes one directory for each simulation, such as `001-max_num_seqs=16`, and a
`summary.md`:

```markdown
| run | serving.options.max_num_seqs | requests | makespan_s | ttft_p50_ms | throughput_tokens_per_s | memory_fit | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 000-max_num_seqs=4 | 4 | 16 | 5.5578 | 2221.9953 | 458.2735 | ok | ok |
| 001-max_num_seqs=16 | 16 | 16 | 4.4607 | 880.2020 | 570.9808 | ok | ok |
```

A simulation that fails does not stop the sweep. Its directory gets a `log` with the error.
