# Python API

| Name | Description |
| --- | --- |
| `ultrasim.simulate` | Run a simulation and return its `Result`. |
| `ultrasim.Experiment` | An [experiment](experiment-yaml.md). `Experiment.from_yaml` reads a file. |
| `ultrasim.trace` | Record your own PyTorch code. |
| `ultrasim.Traces` | Recorded code that `simulate` accepts. |
| `ultrasim.MachineProfile` | A machine to simulate. `MachineProfile.from_path` reads a directory. |
| `ultrasim.Result` | The [output](output.md) of a simulation. `Result.from_path` reads a directory. |

Call `simulate` under `if __name__ == "__main__":`, because it starts worker processes that import your script.

## Run an experiment

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/tp1_1gpu_1srv")
    print(result.directory, result.metrics["makespan_s"])
```

`result.metrics` is the content of [`metrics.json`](output.md#metrics), and `result.directory` is the output
directory.

To change a field, pass `overrides`:

```python
experiment = ultrasim.Experiment.from_yaml(
    "examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv.yaml",
    overrides=["serving.options.max_num_seqs=4"],
)
```

## Simulate your own PyTorch code

Write what one GPU does in one step as PyTorch code, with `torch.distributed` calls for the communication.
`ultrasim.trace` records the code, and `simulate` runs it on `world_size` simulated GPUs:

```python
import torch
import torch.distributed as dist

import ultrasim

if __name__ == "__main__":
    machine = ultrasim.MachineProfile.from_path(
        "data/machine_profiles/h20-node", calibrations=["data/calibrations/h20-node"]
    )

    with ultrasim.trace(world_size=8, machine=machine, device="cuda") as traces:
        layer = torch.nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
        activations = torch.randn(2048, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        output = layer(activations)
        dist.all_reduce(output)
        output.sum().backward()

    result = ultrasim.simulate(traces, out="runs/custom_model")
    print(result.directory, result.metrics["program_finish_ns"])
```

Inside the block, the tensors and the process group are fake. One real GPU is enough for any `world_size`.

| Parameter of `trace` | Description | Default |
| --- | --- | --- |
| `machine` | The machine to simulate. | Required |
| `world_size` | The count of simulated GPUs. | Required |
| `rank` | The rank that the block records. | `0` |
| `device` | The device of the fake tensors. | `"cpu"` |
| `model` | A model that was built outside the block, on PyTorch's `meta` device. | `None` |

`trace` also works as a decorator. More examples: [`examples/quickstart_trace.py`](../examples/quickstart_trace.py)
and [`examples/custom_model/tp_block.py`](../examples/custom_model/tp_block.py).

## Replay Chakra traces

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/chakra_et_all_reduce/4gpu_1srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/4gpu_1srv", flows=True)
    print(result.metrics["program_finish_ns"])
```

`flows=True` also writes `flows.csv` and `links.csv`.

`dry_run=True` does not simulate. `result.metrics["dry_run"]` holds `does_fit`, which is true when the
experiment fits the memory of the GPU that runs the simulation, and `detail`, which gives the memory that the
experiment takes.

## Simulate a SimAI workload

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/simai_all_to_all/16gpu_16srv.yaml")
    result = ultrasim.simulate(experiment, out="runs/16gpu_16srv", flows=True)
    print(result.metrics["program_finish_ns"])
```

`flows=True` and `dry_run=True` work as they do for [Chakra traces](#replay-chakra-traces).

## Run several simulations

An experiment with a [`sweep`](experiment-yaml.md#sweep) section runs all its simulations in one call:

```python
import ultrasim

if __name__ == "__main__":
    experiment = ultrasim.Experiment.from_yaml("examples/vllm_serve_qwen3_8b/tp1_1gpu_1srv_sweep.yaml")
    result = ultrasim.simulate(experiment, out="runs/sweep")
    for name, run in result.runs.items():
        print(name, run.metrics["makespan_s"])
    for name, log in result.failed.items():
        print(name, log)
```

`result.runs` has the `Result` of each finished simulation, and `result.failed` has the error of each failed one.

A list of experiments and `Traces` works in the same way:

```python
result = ultrasim.simulate([experiment_a, experiment_b, traces], out="runs/list")
```

`max_processes` limits how many simulations run at the same time.

## Read an earlier result

```python
import ultrasim

result = ultrasim.Result.from_path("runs/tp1_1gpu_1srv")
print(result.metrics["makespan_s"])
```

