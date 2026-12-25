# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A serving step's op calls: the CUDA-graph mode each is read in, the host's issue of each, and an
attention call keyed at another step's work."""

import pytest

from tests import builders
from ultrasim.frontend.compute_modeling.pricing import OpCall
from ultrasim.frontend.serving.vllm.step import get_attention_call_at, get_op_call_mode

pytestmark = pytest.mark.cpu_only

ATTENTION = "vllm.unified_attention_with_output"


@pytest.mark.parametrize(
    "directory, eager_call, is_decode_only, eager_step, mode",
    [
        ("aten.mm", False, True, False, "graph_replay"),
        ("aten.mm", False, False, False, "graph_replay"),
        (ATTENTION, False, True, False, "graph_replay"),
        (ATTENTION, False, False, False, "kernel_only"),
        ("aten.argmax", True, True, False, "kernel_only"),
        (ATTENTION, False, False, True, "kernel_only"),
    ],
)
def test_call_mode_follows_graph_policy(directory, eager_call, is_decode_only, eager_step, mode):
    call = builders.build_measured_op_call(directory, "layer", is_eager=eager_call)
    assert get_op_call_mode(call, is_decode_only, eager_step) == mode


def test_step_pricer_reads_launch_rows(tmp_path):
    from ultrasim.frontend.host_cost import HostProfile

    def launch_rows(kind_to_ns: dict) -> list[tuple]:
        return [("launch", "vllm", f"{kind} call", ns) for kind, ns in kind_to_ns.items()]

    (tmp_path / "default_host_profile").mkdir()
    default_host_profile = HostProfile(
        *builders.host_tables(
            tmp_path / "default_host_profile", launch_rows({"aten.mm": 90_000, "aten.add": 10_000})
        )
    )
    tables = builders.host_tables(
        tmp_path, launch_rows({"aten.mm": 40_000, "inductor_kernel": 60_000})
    )
    host_profile = HostProfile(*tables, default_host_profile=default_host_profile)
    # a measured call gives the table its floor, so no default calibration table is read
    pricer = builders.build_measured_step_pricer({"aten.mm": 0.01}, host_profile=host_profile)
    fused = OpCall("inductor_fused_kernel", (), 0, 0, "layer", is_compiled=True)

    assert pricer.issue_ms(builders.build_measured_op_call("aten.mm", "layer"), 1) == 0.04
    assert pricer.issue_ms(fused, 3) == pytest.approx(0.18)
    # the default calibration's row, and the highest row of one call (this profile's `aten.mm`)
    assert pricer.issue_ms(builders.build_measured_op_call("aten.add", "layer"), 1) == 0.01
    assert pricer.issue_ms(builders.build_measured_op_call("aten.cat", "layer"), 1) == 0.04
    assert host_profile.unmeasured == {
        "host launch vllm aten.add call",
        "host launch vllm aten.cat call",
    }


def test_attention_call_rekeys_another_batch():
    layer = {"heads": 2, "kv_heads": 1, "head_dim": 4, "kv_dtype": "bfloat16", "window": 0}
    layer["sinks"] = 0
    old_batch = (("max_splits", 0), ("sequences", [[1, 10]]))
    key = ("attention.default", (), (), ("layer", tuple(sorted(layer.items()))))
    call = OpCall(ATTENTION, key + (("attention_batch", old_batch),), 0, 0, "layer.attn")

    new_key, flops, moved = get_attention_call_at(call, [(1, 4)], [(3, 2)])

    assert new_key == key + (
        ("attention_batch", (("max_splits", 0), ("sequences", [[1, 4], [3, 5]]))),
    )
    # causal pairs 4 + (3·5 − 3) = 16, at 4 flops a pair a head a head dim
    assert flops == 4 * 2 * 4 * 16
    # KV 4 + 5 tokens of one KV head, keys and values, and two requests' queries and outputs, bf16
    assert moved == (9 * 1 * 4 * 2 + 2 * 2 * 4 * 2) * 2
