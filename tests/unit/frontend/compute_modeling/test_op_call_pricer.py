# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A call's price: its profiled time, else its roofline over an efficiency model learned from every
calibration's points. An efficiency model is an XGBoost forest, so the module is no `cpu_only` one.
"""

import json

import pytest

from tests import fakes
from tests.builders import calibration_directory, machine_profile_dir, write_profiling_run
from ultrasim.frontend.compute_modeling.pricing import (
    OpCallPricer,
    ProfiledOpCall,
    ProfilingTable,
    list_calibration_runs,
)
from ultrasim.machine_profile import MachineProfile

# 1e9 flops and 1e6 bytes a millisecond
_ACCELERATOR = {"peak_tflops_mm": 1, "peak_memory_bandwidth_GBps": 1, "multiprocessor_count": 4}
_FLOOR_MS = 0.005
_EFFICIENCY = 0.5
_ATTENTION = "vllm.unified_attention_with_output"
# an attention call of one request's query token over 10 KV tokens
_ATTENTION_KEY = (
    '["attention.default",[],[],'
    '["layer",[["heads",2],["kv_heads",1],["head_dim",4],["window",0],["sinks",0]]],'
    '["attention_batch",[["max_splits",0],["sequences",[[1,10]]]]]]'
)


_TRAINING_ATTENTION = "flash_attn._flash_attn_varlen_forward"


def _format_training_attention_key(sequences: list[list[int]]) -> str:
    """A training attention call's key over packed rows of (query, KV) `sequences`."""
    return (
        '["_flash_attn_varlen_forward.default",[],[],'
        '["layer",[["head_dim",4],["heads",2],["kv_heads",1],["sinks",0],["window",0]]],'
        f'["attention_batch",[["max_splits",0],["sequences",{json.dumps(sequences)}]]]]'
    )


def _copy_template(width: int) -> str:
    return f'["copy_.default",[["tensor","bfloat16",["$T",{width}],[{width},1]]],[]]'


def _build_copies(
    mode: str, kernel_count: int, floor_ms: float, efficiency: float
) -> list[ProfiledOpCall]:
    """Memory-bound copies of 0.1 to 3.2 ms of work in `mode`, each of `kernels` kernels at
    `floor_ms` a kernel plus its work at `efficiency` of the peak."""
    return [
        ProfiledOpCall(
            _copy_template(1000 + index),
            1,
            1,
            0,
            int(index / 10 * 1e6),
            {mode: (kernel_count * floor_ms + index / 10 / efficiency, kernel_count)},
        )
        for index in range(1, 33)
    ]


def _build_pricer(default_accelerator=None, op_directory_to_calls=None) -> OpCallPricer:
    """The copies (`_build_copies`) at half the peak, one call at the floor, and
    `op_directory_to_calls`."""
    calls = [ProfiledOpCall(_copy_template(1), 1, 1, 0, 100, {"kernel_only": (_FLOOR_MS, 1)})]
    calls += _build_copies("kernel_only", 1, _FLOOR_MS, _EFFICIENCY)
    table = ProfilingTable({"aten.copy_": calls, **(op_directory_to_calls or {})})
    return OpCallPricer(table, _ACCELERATOR, default_accelerator)


def test_pricer_reads_profiled_time():
    key = _copy_template(1010).replace('"$T"', "1")
    ms, kernels, label = _build_pricer().price("aten.copy_", key, 1, 1, 0, 10**6, "kernel_only")
    assert (ms, kernels, label) == (pytest.approx(_FLOOR_MS + 1.0 / _EFFICIENCY), 1, "measured")


def test_pricer_prices_unprofiled_call_slow():
    key = _copy_template(7).replace('"$T"', "1")
    ms, kernels, label = _build_pricer().price("aten.copy_", key, 1, 1, 0, 1.5e6, "kernel_only")
    # the floor, plus 1.5 ms of work at the learned efficiency 0.5 slowed by 1.25
    assert ms == pytest.approx(_FLOOR_MS + 1.5 * 1.25 / _EFFICIENCY, rel=1e-3)
    assert (kernels, label) == (1, "fallback_efficiency")


def _build_copy_call(width: int, moved_bytes: float) -> tuple[str, int, int, float, float]:
    """A copy call at one token of `width` columns moving `moved_bytes`."""
    return (_copy_template(width).replace('"$T"', "1"), 1, 1, 0, moved_bytes)


def test_excess_of_two_profiled_calls_is_their_difference():
    # 2 ms of work at efficiency 0.5 reads 0.005 + 4 ms, 1 ms reads 0.005 + 2 ms
    smaller = _build_copy_call(1010, 10**6)
    larger = _build_copy_call(1020, 2 * 10**6)
    pricer = _build_pricer()
    assert pricer.price_excess("aten.copy_", "kernel_only", larger, smaller) == (
        pytest.approx(2.0),
        "measured",
    )
    # a measured call shorter than its base is kept, never raised to 0
    assert pricer.price_excess("aten.copy_", "kernel_only", smaller, larger) == (
        pytest.approx(-2.0),
        "measured",
    )


def test_excess_with_one_profiled_call_keeps_its_efficiency():
    # the base measures 2.005 ms: 1 GPU kernel at the 0.005 ms floor plus 2 ms for 1 ms of work.
    # The unprofiled call does 1.5 ms of work on the same GPU kernels, so it reads 0.005 + 2 * 1.5
    # ms, 1 ms more; the fallback would read 0.5 ms more work at 0.5 slowed by 1.25, 1.25 ms
    base = _build_copy_call(1010, 10**6)
    unprofiled = _build_copy_call(7, 1.5e6)
    pricer = _build_pricer()
    ms, label = pricer.price_excess("aten.copy_", "kernel_only", unprofiled, base)
    assert (ms, label) == (pytest.approx(1.0), "measured_efficiency")
    # the unprofiled call is an estimate, so it counts as an unmeasured point
    assert pricer.unmeasured_points == {("aten.copy_", unprofiled[0], "kernel_only")}
    # less work than the base is no excess
    less = _build_copy_call(7, 0.5e6)
    assert pricer.price_excess("aten.copy_", "kernel_only", less, base) == (
        0.0,
        "measured_efficiency",
    )
    # a profiled call over an unprofiled base of half its work: the base reads 0.005 + 2 * 0.5 ms
    assert pricer.price_excess("aten.copy_", "kernel_only", base, less) == (
        pytest.approx(1.0),
        "measured_efficiency",
    )


def test_excess_over_profiled_call_of_no_work_is_estimated():
    # the base is profiled at the floor with no work, so it holds no efficiency to keep: both calls
    # are estimated, the call's 1.5 ms of work at the fallback's 0.5 slowed by 1.25
    base = _build_copy_call(2, 0)
    calls = [ProfiledOpCall(base[0], 1, 1, 0, 0, {"kernel_only": (_FLOOR_MS, 1)})]
    calls += _build_copies("kernel_only", 1, _FLOOR_MS, _EFFICIENCY)
    pricer = OpCallPricer(ProfilingTable({"aten.copy_": calls}), _ACCELERATOR)
    call = _build_copy_call(7, 1.5e6)
    ms, label = pricer.price_excess("aten.copy_", "kernel_only", call, base)
    assert (ms, label) == (pytest.approx(1.5 * 1.25 / _EFFICIENCY, rel=1e-3), "fallback_efficiency")


def test_excess_of_two_unprofiled_calls_is_estimated():
    # both estimated by the fallback: 0.5 ms more work at 0.5 slowed by 1.25
    call = _build_copy_call(7, 1.5e6)
    base = _build_copy_call(8, 10**6)
    ms, label = _build_pricer().price_excess("aten.copy_", "kernel_only", call, base)
    assert (ms, label) == (pytest.approx(0.5 * 1.25 / _EFFICIENCY, rel=1e-3), "fallback_efficiency")


def test_pricer_uncalibrated_reads_no_time():
    # the table was profiled on a GPU of half this one's bandwidth, where each copy ran at its
    # roofline (efficiency 1): this GPU's 1 ms of work is not read, but priced at efficiency 1
    # slowed by 1.25
    default_accelerator = {**_ACCELERATOR, "peak_memory_bandwidth_GBps": 0.5}
    key = _copy_template(1010).replace('"$T"', "1")
    ms, kernels, label = _build_pricer(default_accelerator).price(
        "aten.copy_", key, 1, 1, 0, 10**6, "kernel_only"
    )
    assert ms == pytest.approx(0.005 + 1.25, rel=1e-3)
    assert (kernels, label) == (1, "fallback_efficiency_uncalibrated_gpu")


def test_few_attention_points_use_fallback():
    # one profiled attention call, at half the peak as the copies: too few for the attention
    # efficiency model, so the call is priced by the fallback, learned from every op's points
    attention_ms = _FLOOR_MS + 1.0 / _EFFICIENCY
    attention = ProfiledOpCall(_ATTENTION_KEY, 1, 1, 0, 10**6, {"kernel_only": (attention_ms, 1)})
    pricer = _build_pricer(op_directory_to_calls={_ATTENTION: [attention]})
    ms, kernels, label = pricer.price(_ATTENTION, '["other"]', 1, 1, 0, 1.5e6, "kernel_only")
    assert ms == pytest.approx(_FLOOR_MS + 1.5 * 1.25 / _EFFICIENCY, rel=1e-3)
    assert (kernels, label) == (1, "fallback_efficiency")


def _build_training_attention_point(
    sequences: list[list[int]], efficiency: float
) -> ProfiledOpCall:
    """A profiled training attention call of 0.4 ms of work (4e8 flops, 1e5 bytes) at
    `efficiency` of the peak."""
    return ProfiledOpCall(
        _format_training_attention_key(sequences),
        0,
        0,
        4 * 10**8,
        10**5,
        {"kernel_only": (_FLOOR_MS + 0.4 / efficiency, 1)},
    )


def test_pricer_prices_packed_rows():
    # of one work, packed rows of 256 tokens run at 0.8 of the peak, and one long row among short
    # ones at 0.2: an unprofiled batch of either shape is priced at its shape's efficiency
    points = [_build_training_attention_point([[n, n]] * 4, 0.8) for n in (250, 254, 258)]
    points += [
        _build_training_attention_point([[n, n], *[[8, 8]] * 3], 0.2) for n in (1100, 1104, 1108)
    ]
    pricer = _build_pricer(op_directory_to_calls={_TRAINING_ATTENTION: points})

    def price(sequences):
        key = _format_training_attention_key(sequences)
        return pricer.price(_TRAINING_ATTENTION, key, 0, 0, 4 * 10**8, 10**5, "kernel_only")

    even_ms, _, even_label = price([[255, 255]] * 4)
    skewed_ms, _, skewed_label = price([[1105, 1105], *[[8, 8]] * 3])
    assert (even_label, skewed_label) == ("attention_efficiency", "attention_efficiency")
    assert even_ms == pytest.approx(_FLOOR_MS + 0.4 / 0.8, rel=0.1)
    assert skewed_ms == pytest.approx(_FLOOR_MS + 0.4 / 0.2, rel=0.1)


_MLA = "vllm.unified_mla_attention_with_output"
_MLA_LAYER = (
    '["layer",[["heads",16],["kv_dtype","bfloat16"],["kv_lora_rank",512],'
    '["qk_nope_head_dim",128],["qk_rope_head_dim",64],["v_head_dim",128]]]'
)


def _format_mla_key(batch: dict) -> str:
    """An MLA call's key over the sums of `batch`."""
    sums = json.dumps(sorted(batch.items()), separators=(",", ":"))
    overload = '"unified_mla_attention_with_output.default",[],[]'
    return f'[{overload},{_MLA_LAYER},["attention_batch",{sums}]]'


def _build_decode_batch(request_count: int) -> dict:
    """A decode-only batch of `request_count` decodes of one query token over 1000 KV tokens."""
    return {
        "is_decode_only": True,
        "decode_query_tokens": 1,
        "s1c": 1000 * request_count,
        "kv_sum": 1000 * request_count,
        "requests": request_count,
    }


def _build_mixed_batch(decode_count: int) -> dict:
    """One prefill chunk of 512 tokens after 512 context tokens beside `decode_count` decodes of one
    query token over 1000 KV tokens."""
    return {
        "is_decode_only": False,
        "decode_query_tokens": 1,
        "s1c": 512 * (512 + 512 // 2),
        "kv_sum": 1024,
        "requests": 1,
        "decodes": decode_count,
        "decode_kv_sum": 1000 * decode_count,
    }


def test_mla_pricer_reads_decode_only_flag():
    # of one work, decode-only batches run at 0.8 of the peak and mixed batches at 0.2: an
    # unprofiled batch of either form is priced at its form's efficiency
    def point(batch: dict, efficiency: float) -> ProfiledOpCall:
        times = {"kernel_only": (_FLOOR_MS + 0.4 / efficiency, 1)}
        return ProfiledOpCall(_format_mla_key(batch), 0, 0, 4 * 10**8, 10**5, times)

    points = [point(_build_decode_batch(n), 0.8) for n in (60, 64, 68)]
    points += [point(_build_mixed_batch(n), 0.2) for n in (60, 64, 68)]
    pricer = _build_pricer(op_directory_to_calls={_MLA: points})

    def price(batch: dict) -> float:
        key = _format_mla_key(batch)
        return pricer.price(_MLA, key, 0, 0, 4 * 10**8, 10**5, "kernel_only")[0]

    assert price(_build_decode_batch(62)) == pytest.approx(_FLOOR_MS + 0.4 / 0.8, rel=0.1)
    assert price(_build_mixed_batch(62)) == pytest.approx(_FLOOR_MS + 0.4 / 0.2, rel=0.1)


def test_forest_ignores_point_order():
    # one set of points, its key texts sorting it in opposite orders: the forest, which learns from
    # a subsample of its rows, is the same, so a key format change moves no estimate
    def build_pricer(format_key) -> OpCallPricer:
        calls = [ProfiledOpCall('["floor"]', 1, 1, 0, 100, {"kernel_only": (_FLOOR_MS, 1)})]
        for index in range(1, 33):
            efficiency = 0.2 + index % 5 / 10
            times = {"kernel_only": (_FLOOR_MS + index / 10 / efficiency, 1)}
            calls.append(ProfiledOpCall(format_key(index), 1, 1, 0, int(index / 10 * 1e6), times))
        return OpCallPricer(ProfilingTable({"aten.copy_": calls}), _ACCELERATOR)

    ascending = build_pricer(lambda index: f'["{index:03d}"]')
    descending = build_pricer(lambda index: f'["{999 - index:03d}"]')
    probes = [('["probe"]', 1, 1, 0, moved_bytes) for moved_bytes in (2.5e5, 1.25e6, 2.75e6)]

    assert ascending.price_calls("aten.copy_", "kernel_only", probes) == descending.price_calls(
        "aten.copy_", "kernel_only", probes
    )


def test_price_calls_matches_price():
    # a measured copy, unprofiled copies of the fallback (one of no work, one priced twice) and
    # unprofiled attention batches of the attention model, priced together and one at a time
    points = [_build_training_attention_point([[n, n]] * 4, 0.8) for n in (250, 254, 258)]
    points += [
        _build_training_attention_point([[n, n], *[[8, 8]] * 3], 0.2) for n in (1100, 1104, 1108)
    ]
    copies = [
        (_copy_template(1010).replace('"$T"', "1"), 1, 1, 0, 10**6),
        ('["a"]', 1, 1, 0, 1.5e6),
        ('["b"]', 1, 1, 0, 0),
        ('["c"]', 1, 1, 0, 4e5),
        ('["a"]', 1, 1, 0, 1.5e6),
    ]
    attention = [
        (_format_training_attention_key(sequences), 0, 0, 4 * 10**8, 10**5)
        for sequences in ([[255, 255]] * 4, [[1105, 1105], *[[8, 8]] * 3], [[600, 600]] * 2)
    ]
    together = _build_pricer(op_directory_to_calls={_TRAINING_ATTENTION: points})
    alone = _build_pricer(op_directory_to_calls={_TRAINING_ATTENTION: points})

    many = together.price_calls("aten.copy_", "kernel_only", copies)
    many += together.price_calls(_TRAINING_ATTENTION, "kernel_only", attention)
    single_prices = [alone.price("aten.copy_", *call, "kernel_only") for call in copies]
    single_prices += [alone.price(_TRAINING_ATTENTION, *call, "kernel_only") for call in attention]

    assert many == single_prices
    assert [label for _, _, label in many] == ["measured"] + ["fallback_efficiency"] * 4 + [
        "attention_efficiency"
    ] * 3
    assert len(together.unmeasured_points) == len(alone.unmeasured_points) == 6


def test_pricer_takes_other_mode_floor():
    # graph-replay copies of two kernels each, at the kernel-only floor: no one-kernel call
    # gives the graph-replay floor, so it is the kernel-only one
    graph_copies = [
        ProfiledOpCall(
            f'["graph", {index}]', 1, 1, 0, call.moved_bytes, call.mode_to_ms_and_kernel_count
        )
        for index, call in enumerate(_build_copies("graph_replay", 2, _FLOOR_MS, _EFFICIENCY))
    ]
    pricer = _build_pricer(op_directory_to_calls={"aten.add": graph_copies})
    ms, kernels, label = pricer.price("aten.add", '["other"]', 1, 1, 0, 1.5e6, "graph_replay")
    assert ms == pytest.approx(2 * _FLOOR_MS + 1.5 * 1.25 / _EFFICIENCY, rel=1e-3)
    assert (kernels, label) == (2, "fallback_efficiency")


def test_pricer_uses_default_table_mode(monkeypatch, tmp_path):
    # this GPU's table profiles no call in graph-replay mode; the shipped table, profiled on a
    # GPU of half its bandwidth, holds copies there at its roofline (efficiency 1) and a floor of
    # 0.01 ms: this GPU's 1 ms of work is priced at efficiency 1 slowed by 1.25
    data = fakes.fake_data_dir(monkeypatch, tmp_path)
    calibration = data / "calibrations" / "h20-node"
    default_calls = [ProfiledOpCall('["floor"]', 1, 1, 0, 1, {"graph_replay": (0.01, 1)})]
    # half the peak of this GPU's bandwidth, the default calibration's whole
    default_calls += _build_copies("graph_replay", 1, 0.01, 0.5)
    write_profiling_run(
        calibration, "h20", "20260101T000000Z-converted", {"aten.copy_": default_calls}
    )
    machine = data / "machine_profiles" / "h20-node" / "machine.json"
    machine.parent.mkdir(parents=True)
    default_accelerator = {**_ACCELERATOR, "peak_memory_bandwidth_GBps": 0.5}
    machine.write_text(
        json.dumps({"machine": {"accelerators": {"H20": default_accelerator}}}), encoding="utf-8"
    )

    ms, kernels, label = _build_pricer().price(
        "aten.copy_", '["other"]', 1, 1, 0, 1e6, "graph_replay"
    )

    assert ms == pytest.approx(0.01 + 1.25, rel=1e-3)
    assert (kernels, label) == (1, "fallback_efficiency_uncalibrated_gpu")


_OLD = "20260101T000000Z-aaaaaa"
_LATER = "20260301T000000Z-cccccc"


def _build_gemm_key(width: int) -> str:
    return f'["mm.default",[["tensor","bfloat16",[1,{width}],[{width},1]]],[]]'


def _build_calibration_table(tmp_path, calibrations) -> ProfilingTable:
    profile = MachineProfile.from_path(machine_profile_dir(tmp_path / "machine"), calibrations)
    return ProfilingTable.from_run_directories(profile.list_profiling_runs("h20"))


def _calculate_fallback_ms(table: ProfilingTable) -> float:
    """The fallback's price, in ms, of a call of an op no table holds."""
    pricer = OpCallPricer(table, _ACCELERATOR)
    return pricer.price("aten.mul", '["other"]', 1, 1, 0, 1.5e6, "kernel_only")[0]


def _build_calibration_copies(op_efficiency: float, first_width: int) -> list[ProfiledOpCall]:
    """Memory-bound copies of 0.1 to 3.2 ms of work at `op_efficiency` of the peak, one kernel
    each, and one call at the floor."""
    calls = [ProfiledOpCall('["floor"]', 0, 0, 0, 100, {"kernel_only": (_FLOOR_MS, 1)})]
    for index in range(1, 33):
        work_ms = index / 10
        calls.append(
            ProfiledOpCall(
                _build_gemm_key(first_width + index),
                0,
                0,
                0,
                int(work_ms * 1e6),
                {"kernel_only": (_FLOOR_MS + work_ms / op_efficiency, 1)},
            )
        )
    return calls


@pytest.fixture(name="default")
def fixture_default(monkeypatch, tmp_path):
    """The default calibration of a fake data directory, holding one run of copies at half the
    peak."""
    default = fakes.fake_data_dir(monkeypatch, tmp_path) / "calibrations" / "h20-node"
    write_profiling_run(
        default, "h20", _LATER, {"aten.copy_": _build_calibration_copies(0.5, 1000)}
    )
    return default


def test_fallback_ignores_calibration_order(tmp_path, default):
    small = calibration_directory(tmp_path, "small", {})
    write_profiling_run(small, "h20", _OLD, {"aten.add": _build_calibration_copies(0.25, 2000)})

    small_only = _calculate_fallback_ms(
        ProfilingTable.from_run_directories(list_calibration_runs(small / "operators" / "h20"))
    )
    default_only = _calculate_fallback_ms(
        ProfilingTable.from_run_directories(list_calibration_runs(default / "operators" / "h20"))
    )
    small_listed = _calculate_fallback_ms(_build_calibration_table(tmp_path, [small]))
    small_first = _calculate_fallback_ms(_build_calibration_table(tmp_path, [small, default]))
    default_first = _calculate_fallback_ms(_build_calibration_table(tmp_path, [default, small]))

    assert small_listed == small_first == default_first
    # the points of both calibrations are learned: the price lies between the price of the small
    # calibration's points alone (efficiency 0.25) and of the default's alone (efficiency 0.5)
    assert default_only < small_listed < small_only


def test_fallback_learns_from_later_calibration(tmp_path, default):
    other = calibration_directory(tmp_path, "other", {})
    write_profiling_run(other, "h20", _OLD, {"aten.add": _build_calibration_copies(0.5, 2000)})

    alone = _calculate_fallback_ms(_build_calibration_table(tmp_path, [default]))
    with_other = _calculate_fallback_ms(_build_calibration_table(tmp_path, [default, other]))

    # the other op's points lie on the same efficiency, so the prediction does not move
    assert with_other == pytest.approx(alone, rel=1e-3)
    table = _build_calibration_table(tmp_path, [default, other])
    assert set(table.op_directory_to_calls) == {"aten.copy_", "aten.add"}
