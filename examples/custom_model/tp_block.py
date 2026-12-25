# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A custom model through `ultrasim.trace`: one Megatron-style tensor-parallel transformer block (TP
8) on an H20 node, traced once as a `with` block and once as a decorator; both give the same
simulated times.

    uv run python -m examples.custom_model.tp_block [<machine profile>]

The default is the H20 node's profile with its default calibration; an op call the calibration
lacks is estimated at the H20's datasheet peaks. A named profile lists no calibration and reads the
default calibration's: a profile of an H20 is calibrated by it, and a profile of a GPU it holds no
run of is uncalibrated, every op call time an estimate, and the simulation says so on its first
line. Needs torch and a GPU."""

import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

import ultrasim
from ultrasim import MachineProfile

profiles = Path(__file__).resolve().parents[2] / "data/machine_profiles"


class TPBlock(torch.nn.Module):
    """Column-parallel QKV and gate/up, row-parallel output and down projections, an all-reduce
    after each."""

    def __init__(
        self, hidden=4096, heads=32, intermediate=11008, tensor_parallel=8, dtype=torch.bfloat16
    ):
        super().__init__()
        self.local_heads, self.head_dim = heads // tensor_parallel, hidden // heads
        self.norm1 = torch.nn.RMSNorm(hidden, dtype=dtype, device="cuda")
        self.qkv = torch.nn.Linear(
            hidden, 3 * hidden // tensor_parallel, dtype=dtype, device="cuda"
        )
        self.out = torch.nn.Linear(
            hidden // tensor_parallel, hidden, bias=False, dtype=dtype, device="cuda"
        )
        self.norm2 = torch.nn.RMSNorm(hidden, dtype=dtype, device="cuda")
        self.gate_up = torch.nn.Linear(
            hidden, 2 * intermediate // tensor_parallel, bias=False, dtype=dtype, device="cuda"
        )
        self.down = torch.nn.Linear(
            intermediate // tensor_parallel, hidden, bias=False, dtype=dtype, device="cuda"
        )

    def forward(self, activations):
        sequence, batch, _ = activations.shape
        qkv = self.qkv(self.norm1(activations)).view(
            sequence, batch, 3, self.local_heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 1, 3, 0, 4)
        scores = torch.matmul(query, key.transpose(-1, -2)) / self.head_dim**0.5
        context = torch.matmul(torch.softmax(scores, dim=-1), value)
        context = context + torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=True
        )
        attention = self.out(context.permute(2, 0, 1, 3).reshape(sequence, batch, -1))
        dist.all_reduce(attention)
        hidden = activations + attention
        gate, up = self.gate_up(self.norm2(hidden)).chunk(2, dim=-1)
        mlp = self.down(torch.nn.functional.silu(gate) * up)
        dist.all_reduce(mlp)
        return hidden + mlp


def train_step():
    """One forward and backward of the block on 2,048 tokens."""
    activations = torch.randn(
        2048, 1, 4096, dtype=torch.bfloat16, device="cuda", requires_grad=True
    )
    TPBlock()(activations).sum().backward()


def traced_with_block(machine: MachineProfile) -> ultrasim.Traces:
    with ultrasim.trace(world_size=8, machine=machine, device="cuda") as traces:
        train_step()
    return traces


def traced_by_decorator(machine: MachineProfile) -> ultrasim.Traces:
    @ultrasim.trace(world_size=8, machine=machine, device="cuda")
    def step():
        train_step()

    return step()


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    calibration = profiles.parent / "calibrations/h20-node"
    machine = (
        MachineProfile.from_path(argv[0])
        if argv
        else MachineProfile.from_path(profiles / "h20-node", [calibration])
    )
    out = Path(tempfile.mkdtemp(prefix="tp-block-"))
    with_block = ultrasim.simulate(traced_with_block(machine), out=out / "with_block")
    decorated = ultrasim.simulate(traced_by_decorator(machine), out=out / "decorator")
    print(f"calibrated {with_block.metrics['calibrated']}", flush=True)
    for form, result in (("with block", with_block), ("decorator", decorated)):
        print(
            f"{form}: every rank done at {result.metrics['program_finish_ns'] / 1e6:.3f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
