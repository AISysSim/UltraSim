# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The counts the span hooks read from Megatron's distributed optimizer, with its main parameters in
the optimizer's fp32 shards and with these held by a precision-aware optimizer."""

from types import SimpleNamespace

import pytest

from ultrasim.frontend.host_spans.targets import main_param_bytes, normed_gradient_bytes

pytestmark = pytest.mark.cpu_only


class FakeTensor:
    """A tensor of `numel` elements of `element_bytes` each; `decoupled_grad` as Megatron sets it on
    a model shard."""

    def __init__(self, numel: int, element_bytes: int, decoupled_grad=None) -> None:
        self.numel = lambda: numel
        self.element_size = lambda: element_bytes
        self.decoupled_grad = decoupled_grad


def _chain_optimizer(main_shards: list) -> SimpleNamespace:
    """A `ChainedOptimizer` of one `DistributedOptimizer` whose one group holds bf16 shards of 10
    and 30 elements with bf16 gradients, and `main_shards` as their main parameters."""
    model_shards = [FakeTensor(numel, 2, FakeTensor(numel, 2)) for numel in (10, 30)]
    optimizer = SimpleNamespace(
        shard_float16_groups=[model_shards], shard_fp32_from_float16_groups=[main_shards]
    )
    return SimpleNamespace(chained_optimizers=[optimizer])


@pytest.mark.parametrize(
    ("main_shards", "main_bytes", "gradient_bytes"),
    [
        # 40 fp32 elements copied, and their fp32 gradients normed
        pytest.param([FakeTensor(10, 4), FakeTensor(30, 4)], 160, 160, id="fp32_shards"),
        # nothing to copy, and the 40 bf16 gradient elements normed
        pytest.param([None, None], 0, 80, id="precision_aware"),
    ],
)
def test_optimizer_counts_follow_main_parameters(main_shards, main_bytes, gradient_bytes):
    chain = _chain_optimizer(main_shards)

    assert main_param_bytes(chain.chained_optimizers[0]) == main_bytes
    assert normed_gradient_bytes(chain) == gradient_bytes
