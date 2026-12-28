# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`ultrasim.Pricer`: the pricer a machine profile holds for a device gives each operation of an
`ultrasim.trace` its time on the device, its host time and its scratch bytes and changes nothing
else, and a device with none is priced by the built-in GPU pricing."""

import math

import pytest
import torch
import torch.distributed as dist

import ultrasim
from tests.builders import (
    fake_calibration,
    h20_accelerator,
    host_tables,
    machine_profile_dir,
    toy_layer_model,
)
from tests.common import op_graph_records, rank_operations
from tests.fakes import fake_data_dir, fake_modules
from ultrasim.frontend import tracing
from ultrasim.frontend.host_cost import HostProfile
from ultrasim.frontend.operator_cost import (
    GpuPricer,
    build_operation_op_calls,
    calculate_host_ns,
    cost,
    price_operations,
)
from ultrasim.frontend.tracing import Operation, TensorMetadata
from ultrasim.machine_profile import MachineProfile

HOST_SUFFIX = ":host"


class LabelledOpCalls:
    """A GPU pricing that reads each op call's ms and label by its op directory, in the eager mode
    alone."""

    def price(self, op_call, mode):
        assert mode == "kernel_only"
        return {
            "aten.mm": (0.25, 1, "measured"),
            "aten.silu": (0.0000026, 1, "fallback_efficiency"),
        }[op_call.op_directory]


class CallablePricer:
    """A pricer that returns `calculate_ms`, `calculate_host_ns` and `calculate_scratch_bytes` of
    each operation and keeps the operations each method is asked about."""

    def __init__(
        self,
        calculate_ms=lambda operation: 1.0,
        calculate_host_ns=lambda operation: 0,
        calculate_scratch_bytes=lambda operation: 0,
    ):
        self.calculate_ms = calculate_ms
        self.calculate_host_ns = calculate_host_ns
        self.calculate_scratch_bytes = calculate_scratch_bytes
        self.operations = []
        self.host_operations = []
        self.scratch_operations = []

    def price(self, operation):
        self.operations.append(operation)
        return self.calculate_ms(operation)

    def price_host(self, operation):
        self.host_operations.append(operation)
        return self.calculate_host_ns(operation)

    def find_scratch_bytes(self, operation):
        self.scratch_operations.append(operation)
        return self.calculate_scratch_bytes(operation)


class ReducedLinear(torch.nn.Module):
    """Records `addmm.default`, `max.dim`, `clone.default` of a contiguous tensor, an all-reduce
    and its wait."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 32)

    def forward(self, activations):
        highest = torch.max(self.linear(activations), dim=1).values.clone()
        dist.all_reduce(highest)
        return highest


def scale_rows(activations):
    return activations * 2


class ScaledRows(torch.nn.Module):
    def forward(self, activations):
        return scale_rows(activations)


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A two-GPU H20 machine on a fake default calibration that holds a run of the H20."""
    fake_modules(monkeypatch, ["megatron"])
    fake_calibration(fake_data_dir(monkeypatch, tmp_path))
    return MachineProfile.from_path(machine_profile_dir(tmp_path, gpu_count=2))


@pytest.fixture
def uncalibrated_machine(machine, tmp_path):
    """`machine` with GPUs that no calibration run holds."""
    directory = machine_profile_dir(
        tmp_path / "uncalibrated", gpu_count=2, accelerators={"B200": h20_accelerator}
    )
    return MachineProfile.from_path(directory)


def with_pricer(machine, pricer):
    """`machine` read again with `pricer` for its one GPU model."""
    (gpu_model,) = machine.declared["machine"]["accelerators"]
    return MachineProfile.from_path(machine.path, pricers={gpu_model: pricer})


def trace_reduced_linear(machine, pricer=None):
    if pricer is not None:
        machine = with_pricer(machine, pricer)
    with torch.device("meta"):
        model = ReducedLinear()
    with ultrasim.trace(machine=machine, world_size=2, model=model) as traces:
        model(torch.randn(16, 64))
    return traces


def read_compute_ns(traces) -> dict[str, int]:
    """Rank 0's compute operations, a host operation's name ending in `HOST_SUFFIX`, to their ns."""
    return {
        operation.name: operation.compute.duration_ns
        for operation in rank_operations(op_graph_records(traces.workload), 0)
        if operation.WhichOneof("action") == "compute"
    }


def read_device_ns(traces) -> dict[str, int]:
    name_to_ns = read_compute_ns(traces)
    return {name: ns for name, ns in name_to_ns.items() if not name.endswith(HOST_SUFFIX)}


def read_host_ns(traces) -> dict[str, int]:
    name_to_ns = read_compute_ns(traces)
    return {name: ns for name, ns in name_to_ns.items() if name.endswith(HOST_SUFFIX)}


def test_gpu_pricer_matches_cost(tmp_path):
    matrix = TensorMetadata((64, 64), torch.bfloat16, None, (64, 1))
    operations = [
        Operation("mm.default", arguments=((matrix, matrix), {})),
        Operation(
            "clone.default",
            arguments=((matrix,), {}),
            features=(("contiguous", 1), ("strided", 0)),
        ),
        Operation("silu.default", arguments=((matrix,), {})),
        Operation("mm.default", arguments=((matrix, matrix), {})),
        Operation("item_sync", host_sync=True),
    ]
    # rows that a pass through milliseconds would not keep apart from their rounding
    rows = [
        ("launch", "megatron", "aten.mm call", 1_000.4),
        ("launch", "megatron", "aten.clone call", 2_000.5),
        ("launch", "megatron", "elementwise call", 3_001.5),
    ]
    tables = host_tables(tmp_path, rows, cuda_rows=[("sync", "item", "call", 7_000.6, "measured")])
    host = HostProfile(*tables)
    gpu_pricer = GpuPricer(LabelledOpCalls(), host)
    calls = build_operation_op_calls(operations)

    device_ns, total_ms = price_operations(operations, calls, gpu_pricer)
    host_ns = calculate_host_ns(operations, calls, host, gpu_pricer.price_host)
    charged = cost(operations, LabelledOpCalls(), host, "kernel_only")

    assert device_ns == list(charged.device_ns) == [250_000, 0, 3, 250_000, 0]
    # a half rounds to the even ns
    assert host_ns == list(charged.host_ns) == [1_000, 2_000, 3_002, 1_000, 7_001]
    assert gpu_pricer.label_to_ms == charged.label_to_ms
    assert charged.label_to_ms == {"measured": 0.5, "fallback_efficiency": 0.0000026}
    assert total_ms == pytest.approx(0.5000026, rel=1e-12)


def test_pricer_sets_device_time(machine):
    traces = trace_reduced_linear(machine, CallablePricer(lambda operation: 2.5))

    assert read_device_ns(traces) == {
        "0_randn.default": 2_500_000,
        "1_addmm.default": 2_500_000,
        "2_max.dim": 2_500_000,
        "3_clone.default": 0,
    }
    assert traces.pricing["label_to_time_fraction"] == {"custom": 1.0}


def test_pricer_receives_each_priced_operation(machine):
    pricer = CallablePricer(lambda operation: 1.0)

    trace_reduced_linear(machine, pricer)

    assert [operation.name for operation in pricer.operations] == [
        "randn.default",
        "addmm.default",
        "max.dim",
    ]


def test_pricer_reads_output_shapes(machine):
    elements_per_ms = 1_000
    pricer = CallablePricer(
        lambda operation: math.prod(operation.output_shapes[0]) / elements_per_ms
    )

    device_ns = read_device_ns(trace_reduced_linear(machine, pricer))

    # 16 x 32 elements, then 16
    assert device_ns["1_addmm.default"] == 512_000
    assert device_ns["2_max.dim"] == 16_000


def test_pricer_receives_documented_fields(machine):
    pricer = CallablePricer(lambda operation: 1.0)

    trace_reduced_linear(machine, pricer)

    product = pricer.operations[1]
    positional, keywords = product.arguments
    assert product.name == "addmm.default"
    assert product.op_name == ""
    assert [(tensor.dtype, tensor.shape, tensor.stride) for tensor in positional] == [
        (torch.float32, (32,), (1,)),
        (torch.float32, (16, 64), (64, 1)),
        # the weight, (32, 64), transposed
        (torch.float32, (64, 32), (1, 64)),
    ]
    assert keywords == {}
    assert product.output_shapes == ((16, 32),)
    # a multiply and an add for each of 16 x 64 x 32
    assert product.flops == 65_536
    # 4 bytes for each of 32 + 1024 + 2048 read and 512 written
    assert product.bytes == 14_464
    assert product.backward is False
    assert product.module == "ReducedLinear.linear"


def test_pricer_sets_host_time(machine):
    pricer = CallablePricer(calculate_host_ns=lambda operation: 700.5)
    default = trace_reduced_linear(machine)

    priced = trace_reduced_linear(machine, pricer)

    # a contiguous copy launches no kernel, and the host issues it all the same
    assert [operation.name for operation in pricer.host_operations] == [
        "randn.default",
        "addmm.default",
        "max.dim",
        "clone.default",
    ]
    assert read_host_ns(priced) == {
        "0_randn.default:host": 700,
        "1_addmm.default:host": 700,
        "2_max.dim:host": 700,
        "3_clone.default:host": 700,
        # the all-reduce row of the fake calibration
        "4_allreduce_:host": 5_000,
    }
    # its one launch row
    assert set(read_host_ns(default).values()) == {1_000, 5_000}


def test_zero_host_time_keeps_framework_rows(machine):
    with torch.device("meta"):
        model = torch.nn.Linear(64, 32)
    pricer = CallablePricer(calculate_host_ns=lambda operation: 0)

    with ultrasim.trace(machine=with_pricer(machine, pricer), world_size=1, model=model) as traces:
        model(torch.randn(16, 64)).sum().backward()

    first_backward = next(
        index for index, operation in enumerate(pricer.host_operations) if operation.backward
    )
    ((name, ns),) = read_host_ns(traces).items()
    # the start of autograd, whose missing row reads the one launch row, on the first backward
    # operation alone
    assert name.split("_", 1)[1] == f"{pricer.host_operations[first_backward].name}{HOST_SUFFIX}"
    assert ns == 1_000


def test_framework_calls_take_no_pricer_time(tmp_path):
    matrix = TensorMetadata((64, 64), torch.bfloat16, None, (64, 1))
    framework_call = {"host_call": "microbatch_preparation_call", "host_engine": "megatron"}
    operations = [
        Operation("mm.default", arguments=((matrix, matrix), {}), **framework_call),
        Operation("mm.default", arguments=((matrix, matrix), {})),
    ]
    rows = [("prepare_inputs", "megatron", "micro-batch", 600)]
    host = HostProfile(*host_tables(tmp_path, rows))
    pricer = CallablePricer(calculate_host_ns=lambda operation: 30)

    host_ns = calculate_host_ns(
        operations, build_operation_op_calls(operations), host, pricer.price_host
    )

    assert host_ns == [600, 30]
    assert pricer.host_operations == operations[1:]


def test_pricer_sets_host_sync_time(machine):
    pricer = CallablePricer(calculate_host_ns=lambda operation: 40 if operation.host_sync else 0)

    with ultrasim.trace(machine=with_pricer(machine, pricer), world_size=1) as traces:
        torch.randn(16, 64)
        torch.cuda.synchronize()

    assert [operation.name for operation in pricer.host_operations] == [
        "randn.default",
        "device_synchronize",
    ]
    assert [operation.name for operation in pricer.operations] == ["randn.default"]
    assert [ns for ns in read_compute_ns(traces).values() if ns] == [1_000_000, 40]


def test_pricer_sets_scratch_bytes(machine):
    without_scratch = trace_reduced_linear(machine, CallablePricer())
    pricer = CallablePricer(calculate_scratch_bytes=lambda operation: 1_024)

    with_scratch = trace_reduced_linear(machine, pricer)

    assert pricer.scratch_operations == pricer.operations
    assert (
        with_scratch.memory["peak_memory_bytes"]
        == without_scratch.memory["peak_memory_bytes"] + 1_024
    )
    assert with_scratch.memory["holder_to_peak_bytes"]["kernel_scratch"] == 1_024
    assert "kernel_scratch" not in without_scratch.memory["holder_to_peak_bytes"]


def test_pricer_keeps_machine_values(machine):
    priced = trace_reduced_linear(machine, CallablePricer())
    default = trace_reduced_linear(machine)

    # the fake calibration measures no scratch, which counts 0
    assert priced.memory == default.memory
    assert priced.memory_section == default.memory_section
    assert priced.pricing["calibrated"] is default.pricing["calibrated"] is True
    assert default.pricing["label_to_time_fraction"] == {"fallback_efficiency": 1.0}
    # no calibration is listed, so what is still read from the machine is unmeasured: the row of the
    # all-reduce, the bytes of a math library's workspaces and the memory units
    assert priced.pricing["unmeasured_points"] == 3
    # and the times and the scratch bytes of three op calls and the launch rows of four
    assert default.pricing["unmeasured_points"] == 3 + 3 + 3 + 4


def test_recordings_share_no_built_in_pricer(machine):
    def trace_toy_layer(profile):
        with torch.device("meta"):
            model = toy_layer_model(64, has_all_reduce=True)
        with ultrasim.trace(machine=profile, world_size=2, model=model) as traces:
            model(torch.randn(32, 64))
        return traces.pricing

    alone = trace_toy_layer(MachineProfile.from_path(machine.path))
    trace_reduced_linear(machine)

    assert trace_toy_layer(machine) == alone


def test_machine_rejects_incomplete_pricer(machine):
    class DeviceTimePricer:
        def price(self, operation):
            return 1.0

    with pytest.raises(TypeError, match="'H20'.*no method price_host, find_scratch_bytes:"):
        with_pricer(machine, DeviceTimePricer())


def test_machine_rejects_unknown_pricer_name(machine):
    with pytest.raises(ValueError, match=r"pricers names \['H100'\].*holds \['H20'\]"):
        MachineProfile.from_path(machine.path, pricers={"H100": CallablePricer()})


def test_pricer_returns_zero(machine):
    traces = trace_reduced_linear(machine, CallablePricer(lambda operation: 0))

    assert set(read_device_ns(traces).values()) == {0}
    assert traces.pricing["label_to_time_fraction"] == {}


def read_trace_refusal(machine, pricer) -> str:
    """The message a trace of `ReducedLinear` under `pricer` is refused with; it leaves no
    workload."""
    with torch.device("meta"):
        model = ReducedLinear()
    with pytest.raises(ValueError) as refusal:
        with ultrasim.trace(
            machine=with_pricer(machine, pricer), world_size=2, model=model
        ) as traces:
            model(torch.randn(16, 64))
    assert traces.raised
    assert traces.workload is None
    return str(refusal.value)


@pytest.mark.parametrize(
    "returned, text",
    [
        # rounds to 0 ns
        (-1e-9, "-1e-09"),
        (math.nan, "nan"),
        (math.inf, "inf"),
        ("1.0", "'1.0'"),
        (None, "None"),
        # no float holds it
        (10**400, "1" + "0" * 400),
        # 1e309 ns, a float product that is infinite
        (1e303, "1e+303"),
        # 1e20 ns, above the uint64 the `OpGraph` holds
        (1e14, "100000000000000.0"),
    ],
    ids=[
        "negative",
        "nan",
        "infinity",
        "string",
        "none",
        "beyond_float",
        "infinite_ns",
        "beyond_uint64",
    ],
)
def test_trace_rejects_wrong_time(machine, returned, text):
    pricer = CallablePricer(lambda operation: returned if operation.name == "max.dim" else 1.0)

    message = read_trace_refusal(machine, pricer)

    assert f"returned {text} for operation 2 (max.dim)" in message


@pytest.mark.parametrize("returned", [-1, math.nan, math.inf, "1", None, 2**64])
def test_trace_rejects_wrong_host_time(machine, returned):
    pricer = CallablePricer(
        calculate_host_ns=lambda operation: returned if operation.name == "max.dim" else 0
    )

    message = read_trace_refusal(machine, pricer)

    assert f"returned {returned!r} for the host time of operation 2 (max.dim)" in message


@pytest.mark.parametrize("returned", [-1, 1.5, math.nan, "1", None])
def test_trace_rejects_wrong_scratch_bytes(machine, returned):
    pricer = CallablePricer(
        calculate_scratch_bytes=lambda operation: returned if operation.name == "max.dim" else 0
    )

    message = read_trace_refusal(machine, pricer)

    assert f"returned {returned!r} for the scratch bytes of operation 2 (max.dim)" in message


def test_trace_warns_by_time_source(machine, uncalibrated_machine, capsys):
    priced_machine = with_pricer(uncalibrated_machine, CallablePricer())

    ultrasim.trace(machine=uncalibrated_machine, world_size=1)
    default_warning = capsys.readouterr().out
    ultrasim.trace(machine=priced_machine, world_size=1)
    pricer_warning = capsys.readouterr().out

    assert default_warning.startswith("WARNING this simulation is uncalibrated: ")
    assert "every op call time of its ranks is a datasheet estimate" in default_warning
    assert pricer_warning == (
        "WARNING this simulation is uncalibrated: no calibration holds a run of B200. The "
        "operation times of its ranks, the host's time to issue each operation and to wait for the "
        "device, and its scratch bytes come from the pricer given in pricers of "
        "MachineProfile.from_path\n"
    )


def test_trace_calibrated_prints_nothing(machine, capsys):
    ultrasim.trace(machine=machine, world_size=1)
    ultrasim.trace(machine=with_pricer(machine, CallablePricer()), world_size=1)

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("has_pricer", [True, False])
def test_trace_rejects_compiled_region(machine, has_pricer):
    pricer = CallablePricer()
    if has_pricer:
        machine = with_pricer(machine, pricer)
    model = ScaledRows()

    with pytest.raises(NotImplementedError) as refusal:
        with ultrasim.trace(machine=machine, world_size=1, model=model):
            with tracing.compiled_regions((f"{__name__}.scale_rows",)):
                model(torch.randn(16, 64))

    assert "operation 1 (mul.Tensor)" in str(refusal.value)
    assert "compiled region scale_rows" in str(refusal.value)
    assert pricer.operations == []
