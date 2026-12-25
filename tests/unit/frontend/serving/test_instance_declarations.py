# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The instances a config declares over its machine's GPUs, and the KV transfer a layout with a
decode instance needs."""

import pytest

from tests import builders
from ultrasim.frontend.serving.loop import Declared, Parallelism, Transfer, declarations, transfer

pytestmark = pytest.mark.cpu_only


def serving_config(**serving):
    return builders.machine_config(builders.nvswitch_machine(8), serving=serving or None)


def test_instances_follow_serving_config(tmp_path):
    engine = builders.serving_engine(tmp_path, [], parallelism=Parallelism(8, 4, 4), name="stub")
    instance = builders.serving_instance

    assert declarations(serving_config(), engine) == (Declared("stub", "both", 4, tuple(range(8))),)

    split = serving_config(
        instances=[
            instance("prefill", [0, 1, 2, 3], engine="stub"),
            instance("decode", [4, 5, 6, 7], engine="stub"),
        ],
        kv_transfer_bytes_per_s=1e9,
    )
    assert declarations(split, engine) == (
        Declared("stub", "prefill", 4, (0, 1, 2, 3)),
        Declared("stub", "decode", 4, (4, 5, 6, 7)),
    )
    assert transfer(split) == Transfer(1e9)

    shared = serving_config(
        instances=[
            instance("prefill", [0, 1, 2, 3], engine="stub"),
            instance("decode", [3, 4, 5, 6], engine="stub"),
        ],
        kv_transfer_bytes_per_s=1e9,
    )
    with pytest.raises(ValueError):
        declarations(shared, engine)
    rate_without_decode = serving_config(
        instances=[instance("both", [0, 1, 2, 3], engine="stub")], kv_transfer_bytes_per_s=1e9
    )
    with pytest.raises(ValueError):
        transfer(rate_without_decode)
