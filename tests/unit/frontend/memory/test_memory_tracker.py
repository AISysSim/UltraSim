# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The memory tracker: against torch's own `MemTracker`, which it was migrated from, and what a
recorded block needs beside it."""

import contextlib

import pytest
import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from torch.distributed._tools.mem_tracker import MemTracker
from torch.distributed._tools.mod_tracker import ModTracker
from torch.utils.checkpoint import checkpoint

from ultrasim.frontend import fake_collectives
from ultrasim.frontend.memory.tracker import MemoryTracker, StorageType

hidden_size = 256
mib = 2**20


class CheckpointedBlocks(torch.nn.Module):
    """Two transformer layers, each run again in the backward, and a buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.TransformerEncoderLayer(hidden_size, 4, 512, batch_first=True, dropout=0.0)
            for _ in range(2)
        )
        self.register_buffer("scale", torch.ones(hidden_size))

    def forward(self, hidden):
        for layer in self.layers:
            hidden = checkpoint(layer, hidden * self.scale, use_reentrant=False)
        return hidden


def feed_forward():
    return torch.nn.Sequential(
        torch.nn.Linear(hidden_size, 1024), torch.nn.SiLU(), torch.nn.Linear(1024, hidden_size)
    )


def train(model, tokens: torch.Tensor, build_optimizer) -> None:
    optimizer = None if build_optimizer is None else build_optimizer(model.parameters())
    model(tokens).sum().backward()
    if optimizer is not None:
        optimizer.step()


@contextlib.contextmanager
def tracked(*external):
    """A tracker on fake CUDA tensors, the fake mode the caller's when one is active."""
    modules = ModTracker()
    tracker = MemoryTracker(modules, torch.device("cuda"))
    tracker.track_external(*external)
    with modules, tracker:
        yield tracker


def held_bytes(tracker, device: str = "cuda") -> dict[StorageType, int]:
    """What `device` held at its peak, the types that held nothing left out."""
    for found, held in tracker.peak().items():
        if found.type == device:
            return {kind: size for kind, size in held.type_to_bytes.items() if size}
    return {}


@pytest.fixture(name="on_fake_cuda")
def fixture_on_fake_cuda():
    with FakeTensorMode(), torch.device("cuda"):
        yield


def mebibytes(count: int, **keywords) -> torch.Tensor:
    return torch.empty(count * mib // 4, **keywords)


@pytest.mark.parametrize("build_optimizer", [None, torch.optim.AdamW], ids=["backward", "adamw"])
@pytest.mark.parametrize("build_model", [feed_forward, CheckpointedBlocks])
@pytest.mark.usefixtures("on_fake_cuda")
def test_peak_equals_torch_mem_tracker(build_model, build_optimizer):
    torch_tracker = MemTracker()
    with torch_tracker:
        train(build_model(), torch.randn(4, 128, hidden_size), build_optimizer)
    with tracked() as tracker:
        train(build_model(), torch.randn(4, 128, hidden_size), build_optimizer)

    ((_, torch_peak),) = torch_tracker.get_tracker_snapshot("peak").items()
    ((_, peak),) = tracker.peak().items()
    assert peak.total_bytes == torch_peak.pop("Total") > 0
    types = [kind for kind in StorageType if kind is not StorageType.KV_CACHE]
    assert [peak.type_to_bytes[kind] for kind in types] == list(torch_peak.values())


@pytest.mark.usefixtures("on_fake_cuda")
def test_model_that_runs_again_counts_once():
    with tracked() as once:
        model = feed_forward()
        model(torch.randn(4, 128, hidden_size)).sum().backward()
    with tracked() as tracker:
        model = feed_forward()
        for _ in range(3):
            model(torch.randn(4, 128, hidden_size)).sum().backward()
            model.zero_grad()
    assert held_bytes(tracker) == held_bytes(once)


@pytest.mark.usefixtures("on_fake_cuda")
def test_waited_collective_counts_once_until_its_output_is_freed():
    with (
        fake_collectives.fake_process_group(2, 0),
        fake_collectives.deferred_functional_waits(),
        tracked() as tracker,
    ):
        import torch.distributed._functional_collectives as functional_collectives

        launched = functional_collectives.all_gather_tensor(mebibytes(4), 0, dist.group.WORLD)
        # the read waits: 8 MiB gathered from 4, the 4 freed
        gathered = launched + 0
        del launched
        del gathered
        waited = torch.ops._c10d_functional.wait_tensor(mebibytes(16))
        mebibytes(8)
        assert waited.numel() * 4 == 16 * mib
    assert sum(held_bytes(tracker).values()) == 24 * mib


@pytest.mark.usefixtures("on_fake_cuda")
def test_objects_made_before_the_block_are_counted():
    model = feed_forward()
    optimizer = torch.optim.SGD(model.parameters(), momentum=0.9)
    model(torch.randn(1, hidden_size)).sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    unread_tensor = mebibytes(2)
    parameter_bytes = 4 * (2 * hidden_size * 1024 + 1024 + hidden_size)
    with tracked(model, optimizer, unread_tensor) as tracker:
        pass
    assert held_bytes(tracker) == {
        StorageType.PARAMETER: parameter_bytes,
        StorageType.OPTIMIZER_STATE: parameter_bytes,
        StorageType.OTHER: 2 * mib,
    }


@pytest.mark.usefixtures("on_fake_cuda")
def test_tensor_read_from_outside_the_block_is_counted():
    tokens = mebibytes(2)
    with tracked() as tracker:
        tokens + 1
    assert held_bytes(tracker) == {StorageType.ACTIVATION: 2 * mib, StorageType.OTHER: 2 * mib}


@pytest.mark.usefixtures("on_fake_cuda")
def test_master_copy_an_optimizer_steps_is_its_state():
    with tracked() as tracker:
        model = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16)
        model(torch.empty(1, 1024, dtype=torch.bfloat16)).sum().backward()
        master_copy = model.weight.detach().clone().float()
        master_copy.grad = model.weight.grad.float()
        optimizer = torch.optim.AdamW([master_copy], foreach=False)
        optimizer.step()
        # held last, so the peak is here
        mebibytes(64)
    held = held_bytes(tracker)
    assert held[StorageType.PARAMETER] == 2 * mib
    assert held[StorageType.GRADIENT] == (2 + 4) * mib
    # the fp32 copy and its two moments
    assert held[StorageType.OPTIMIZER_STATE] // mib == 3 * 4


@pytest.mark.usefixtures("on_fake_cuda")
def test_peak_counts_a_tensor_as_what_it_is_later_known_to_be():
    with tracked() as tracker:
        master_copy = mebibytes(4)
        master_copy.grad = mebibytes(4)
        # the peak, before the optimizer names what it steps
        freed = mebibytes(64)
        del freed
        torch.optim.SGD([master_copy], foreach=False).step()
    held = held_bytes(tracker)
    assert held[StorageType.GRADIENT] == 4 * mib
    assert held[StorageType.OPTIMIZER_STATE] == 4 * mib
    assert held[StorageType.ACTIVATION] == 64 * mib


@pytest.mark.usefixtures("on_fake_cuda")
def test_tensors_a_caller_names_count_as_it_names_them():
    with tracked() as tracker:
        gradient_buffer = torch.zeros(4 * mib // 4)
        kv_cache = torch.zeros(8 * mib, dtype=torch.int8)
        tracker.track_as(StorageType.GRADIENT, [gradient_buffer[:16], gradient_buffer[16:]])
        tracker.track_as(StorageType.KV_CACHE, {"layer": kv_cache})
        mebibytes(1)
    assert held_bytes(tracker) == {
        StorageType.GRADIENT: 4 * mib,
        StorageType.KV_CACHE: 8 * mib,
        StorageType.ACTIVATION: mib,
    }


@pytest.mark.usefixtures("on_fake_cuda")
def test_host_tensors_are_no_device_memory():
    with tracked() as tracker:
        on_device = mebibytes(2)
        on_host = on_device.cpu()
        torch.empty_like(on_host)
    assert held_bytes(tracker) == {StorageType.ACTIVATION: 2 * mib}
    assert held_bytes(tracker, "cpu") == {StorageType.ACTIVATION: 4 * mib}


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
@pytest.mark.usefixtures("on_fake_cuda")
def test_forward_without_gradients_frees_each_layer(context):
    model = torch.nn.Sequential(*(torch.nn.Linear(1024, 1024, bias=False) for _ in range(4)))
    model.requires_grad_(False)
    with context(), tracked() as tracker:
        model(torch.empty(1024, 1024))
    # the model's input, which its caller holds, and one layer's input and output
    assert held_bytes(tracker) == {
        StorageType.PARAMETER: 16 * mib,
        StorageType.ACTIVATION: 12 * mib,
    }


@pytest.mark.usefixtures("on_fake_cuda")
def test_storage_resized_to_zero_and_back():
    with tracked() as tracker:
        resized = mebibytes(8)
        resized.untyped_storage().resize_(0)
        mebibytes(4)
        assert held_bytes(tracker) == {StorageType.ACTIVATION: 8 * mib}
        resized.untyped_storage().resize_(8 * mib)
        mebibytes(4)
    assert held_bytes(tracker) == {StorageType.ACTIVATION: 12 * mib}


@pytest.mark.usefixtures("on_fake_cuda")
def test_sharding_propagation_makes_no_memory():
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    with fake_collectives.fake_process_group(4, 0):
        with unset_fake_temporarily(), torch.device("cpu"):
            mesh = DeviceMesh("cuda", list(range(4)))
        with tracked() as tracker:
            sharded = DTensor.from_local(mebibytes(4), mesh, [Shard(0)])
            sharded + 1
    # the shard and the sum's, never the 16 MiB of the global shape
    assert held_bytes(tracker) == {StorageType.ACTIVATION: 8 * mib}


@pytest.mark.usefixtures("on_fake_cuda")
def test_part_peak_is_the_most_held_inside_the_part():
    with tracked() as tracker:
        mebibytes(32)
        kept = mebibytes(2)
        with tracker.part_peak() as part:
            mebibytes(4)
        del kept
    assert part().holder_to_bytes == {"activations": 6 * mib}
    assert sum(held_bytes(tracker).values()) == 32 * mib
