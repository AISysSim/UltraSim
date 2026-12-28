# Python API

| Name | Description |
| --- | --- |
| `ultrasim.simulate` | Run a simulation and return its `Result`. |
| `ultrasim.Experiment` | An [experiment](experiment-yaml.md). `Experiment.from_yaml` reads a file. |
| `ultrasim.trace` | Record your own PyTorch code. |
| `ultrasim.Traces` | Recorded code that `simulate` accepts. |
| `ultrasim.Pricer` | The protocol of a [pricer](#use-your-own-pricer), which gives the times of one device. |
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

The block is the step that is simulated. `trace` records every operation that the block runs on the device, in a
module or not: a call of a layer, a function such as `torch.nn.functional.softmax`, a collective, and the creation of a
tensor. A layer that is built inside the block also has its initialisation recorded. To leave it out, build the model
outside the block and pass it as `model`.

| Parameter of `trace` | Description | Default |
| --- | --- | --- |
| `machine` | The machine to simulate. | Required |
| `world_size` | The count of simulated GPUs. | Required |
| `rank` | The rank that the block records. | `0` |
| `device` | The device of the fake tensors. | `"cpu"` |
| `model` | A model that was built outside the block, on PyTorch's `meta` device. | `None` |

`trace` also works as a decorator. More examples: [`examples/quickstart_trace.py`](../examples/quickstart_trace.py)
and [`examples/custom_model/tp_block.py`](../examples/custom_model/tp_block.py).

### Use your own pricer

A pricer is what gives the times and the scratch memory of each recorded operation on one device. By default,
`trace` uses UltraSim's GPU pricing, which reads the [calibration](calibration.md). To model another device, give
your own pricer to `MachineProfile.from_path`, in `pricers`. It maps the name of a device in
[`machine.accelerators`](experiment-yaml.md#gpu-models) to an object with three methods:

| Method | Returns | Asked about | What UltraSim still adds |
| --- | --- | --- | --- |
| `price(operation)` | The time on the device, in milliseconds | Each operation that starts a GPU kernel | Nothing |
| `price_host(operation)` | The time of the host to issue the operation, or to wait for the device, in nanoseconds | The same operations, each point at which the host waits for the device, and each copy that needs no kernel | The host time of the framework, the start of the backward pass, and the host time to start a collective |
| `find_scratch_bytes(operation)` | The bytes that the operation holds while it runs, beyond its tensors | The same operations as `price` | The recorded tensors, and the memory of the process beyond its tensors |

All three are required: `from_path` raises a `TypeError` that names each missing method. It raises a `ValueError` for
a name that `machine.accelerators` does not hold. `ultrasim.Pricer` is the protocol of these methods. Your class does
not have to inherit from it.

This pricer times the matrix multiply of a `torch.nn.Linear` with a bias at a fixed rate. It returns 0 for every
other operation and counts them. The host takes a fixed time to issue each operation, and no operation takes scratch
memory:

```python
import torch

import ultrasim


class LinearPricer:
    def __init__(self, flops_per_ms, issue_ns):
        self.flops_per_ms = flops_per_ms
        self.issue_ns = issue_ns
        self.unpriced_count = 0

    def price(self, operation) -> float:
        if operation.name != "addmm.default":
            self.unpriced_count += 1
            return 0.0
        (_, activations, _), _ = operation.arguments
        ((row_count, out_features),) = operation.output_shapes
        in_features = activations.shape[1]
        return 2 * row_count * in_features * out_features / self.flops_per_ms

    def price_host(self, operation) -> float:
        return self.issue_ns

    def find_scratch_bytes(self, operation) -> int:
        return 0


if __name__ == "__main__":
    pricer = LinearPricer(flops_per_ms=1e8, issue_ns=1000)
    machine = ultrasim.MachineProfile.from_path(
        "data/machine_profiles/h20-node",
        calibrations=["data/calibrations/h20-node"],
        pricers={"H20": pricer},
    )

    with ultrasim.trace(world_size=2, machine=machine) as traces:
        layer = torch.nn.Linear(4096, 4096, dtype=torch.bfloat16)
        layer(torch.randn(2048, 4096, dtype=torch.bfloat16))

    result = ultrasim.simulate(traces, out="runs/custom_pricer")
    print(result.metrics["program_finish_ns"], pricer.unpriced_count)
```

Give one pricer for each device that you want to price. A rank takes the times of the device that its GPU names, so the
ranks of one trace can be on several devices. A device without a pricer of yours uses UltraSim's GPU pricing.

After the block ends, `trace` calls each method of the pricer of each device that has a rank. It makes one call for each
operation that the method is asked about, in the order of the recording, also when several ranks are on the device. A
pricer reads the operation and must not change it. It can rely on these fields, and on no others:

| Field | Type | Content |
| --- | --- | --- |
| `name` | `str` | The operator and its overload for an operator that PyTorch dispatches, such as `mm.default` or `add_.Tensor`. For a function of an extension module or a Triton kernel, the same as `op_name`. |
| `op_name` | `str` | Empty for an `aten` operator and for a custom operator that UltraSim does not register. A custom operator that UltraSim registers has its qualified name, such as `namespace::op`. A function of an extension module and a Triton kernel have their import path, such as `module.function`. |
| `arguments` | `tuple` | `(positional, keywords)`. An `aten` operator, a custom operator that UltraSim does not register and a function of an extension module have them as the code passed them. A custom operator that UltraSim registers has every argument as a keyword. A Triton kernel has its arguments and its launch options as keywords. A tensor is a `TensorMetadata` with `dtype`, `shape` and `stride`; `stride` can be `None`. Other values are numbers, strings, `None`, torch dtypes, devices, layouts and memory formats, `ObjectMetadata` for an object of another type, and lists, tuples and dicts of these. |
| `output_shapes` | `tuple[tuple[int, ...], ...]` | The shape of each tensor that the call returns, in order. It is empty for a call that only writes into its arguments and returns nothing. |
| `flops` | `int` | The FLOPs that UltraSim counted for the call. It is 0 when UltraSim has no count for the operator, which does not mean that the call does no work. |
| `bytes` | `int` | The bytes that the call moves. |
| `backward` | `bool` | Whether the call runs in the backward pass. |
| `host_sync` | `bool` | Whether the operation is a point at which the host waits for the device. Only `price_host` is asked about one. Its `name` says which: `item_sync`, `copy_to_host_sync`, `copy_to_device_sync`, `device_synchronize`, `stream_synchronize` or `event_synchronize`. It has no arguments, no output shapes, no FLOPs and no bytes. |
| `module` | `str` | The name of the module that made the call. |

`price` is asked only about an operation that starts a GPU kernel. It is never asked about a copy that needs no
kernel, such as `clone()` of a contiguous tensor, a collective, a wait for a collective, or a point at which the host
waits for the device. Each of these takes 0 ns on the device, and the time of a collective comes from the network
simulation. A view also takes 0 ns, and no method is asked about it. This rule comes from the GPU pricing. It also
applies to a device on which a copy takes time.

At a point at which the host waits, the simulation already waits for the work of the device. `price_host` returns
what the call takes beyond that. Where one call of a library starts several operations, `price_host` is asked only
about the first one, and its time is that of the whole call.

A pricer returns a value for every operation that it is asked about. UltraSim does not put its own value in the
place of it. 0 is valid, for example for an operation that your pricer does not model. A negative, infinite or NaN
value, a value that is not a number, a time of 2^64 ns or more, or scratch bytes that are not an integer raise a
`ValueError` that names the operation.

Everything else comes from the machine profile:

- The memory capacity of the device is that of its entry in `machine.accelerators`.
- The device must still have a complete entry there.
- An [experiment](experiment-yaml.md) takes no pricer.

[Output](output.md#how-much-was-measured) describes what the metrics report with a pricer.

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

