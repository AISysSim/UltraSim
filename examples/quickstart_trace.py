# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The Python API's first snippet (`docs/python.md`) as a script: trace a tensor-parallel MLP step
and simulate it. Run it from the repository root with `python -m examples.quickstart_trace`; it
needs torch and one GPU."""

import torch
import torch.distributed as dist

import ultrasim

machine = ultrasim.MachineProfile.from_path(
    "data/machine_profiles/h20-node", calibrations=["data/calibrations/h20-node"]
)


class TensorParallelMLP(torch.nn.Module):
    def __init__(self, hidden=4096, intermediate=11008, tensor_parallel=8):
        super().__init__()
        self.up = torch.nn.Linear(
            hidden, intermediate // tensor_parallel, device="cuda", dtype=torch.bfloat16
        )
        self.down = torch.nn.Linear(
            intermediate // tensor_parallel, hidden, device="cuda", dtype=torch.bfloat16
        )

    def forward(self, activations):
        output = self.down(torch.nn.functional.silu(self.up(activations)))
        dist.all_reduce(output)
        return output


if __name__ == "__main__":
    with ultrasim.trace(world_size=8, machine=machine, device="cuda") as traces:
        activations = torch.randn(
            2048, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        TensorParallelMLP()(activations).sum().backward()

    result = ultrasim.simulate(traces, out="runs/quickstart")
    print(result.directory, result.metrics["program_finish_ns"])
