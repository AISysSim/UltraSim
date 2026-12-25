# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A call's time read from the profiling table: its profiled point (`measured`), or its line between
two (`interpolated`)."""

import pytest

from ultrasim.frontend.compute_modeling.pricing import (
    OpCallPricer,
    ProfiledOpCall,
    ProfilingTable,
    read_profiled_op_calls,
    write_profiled_op_calls,
)

pytestmark = pytest.mark.cpu_only

# mm of a [T, 64] activation by a [64, 32] weight
_MM_TEMPLATE = (
    '["mm.default",[["tensor","bfloat16",["$T",64],[64,1]],'
    '["tensor","bfloat16",[64,32],[1,64]]],[]]'
)
# a sampler call over its R requests
_ARGMAX_TEMPLATE = '["argmax.default",[["tensor","float32",["$R",1000],[1000,1]],-1],[]]'
# the logits' rows of the R sampled requests out of the T tokens
_GATHER_TEMPLATE = (
    '["index_select.default",[["tensor","bfloat16",["$T",64],[64,1]],0,'
    '["tensor","int64",["$R"],[1]]],[]]'
)


def _build_key(key_template: str, symbol: str, value: int) -> str:
    return key_template.replace(f'"${symbol}"', str(value))


def _build_profiling_table() -> ProfilingTable:
    return ProfilingTable(
        {
            "aten.mm": [
                ProfiledOpCall(_MM_TEMPLATE, 8, 1, 0, 0, {"kernel_only": (0.010, 1)}),
                ProfiledOpCall(_MM_TEMPLATE, 16, 1, 0, 0, {"kernel_only": (0.030, 2)}),
            ],
            "aten.argmax": [
                ProfiledOpCall(_ARGMAX_TEMPLATE, 64, 4, 0, 0, {"kernel_only": (0.004, 1)}),
                ProfiledOpCall(_ARGMAX_TEMPLATE, 64, 8, 0, 0, {"kernel_only": (0.006, 1)}),
            ],
            "aten.index_select": [
                ProfiledOpCall(_GATHER_TEMPLATE, 64, 4, 0, 0, {"kernel_only": (0.002, 1)}),
                ProfiledOpCall(_GATHER_TEMPLATE, 64, 8, 0, 0, {"kernel_only": (0.003, 1)}),
            ],
        }
    )


def test_pricer_labels_line_time_interpolated():
    pricer = OpCallPricer(
        _build_profiling_table(),
        {"peak_tflops_mm": 1, "peak_memory_bandwidth_GBps": 1, "multiprocessor_count": 4},
    )
    between = _build_key(_MM_TEMPLATE, "T", 12)
    at_point = _build_key(_MM_TEMPLATE, "T", 16)

    # halfway between 0.010 ms at T = 8 and 0.030 ms at T = 16
    assert pricer.price("aten.mm", between, 12, 1, 0, 0, "kernel_only") == (
        pytest.approx(0.020),
        2,
        "interpolated",
    )
    assert pricer.price("aten.mm", at_point, 16, 1, 0, 0, "kernel_only") == (0.030, 2, "measured")
    # an excess over a line's time is a difference of two table times, labelled by the line's
    excess = pricer.price_excess(
        "aten.mm", "kernel_only", (at_point, 16, 1, 0, 0), (between, 12, 1, 0, 0)
    )
    assert excess == (pytest.approx(0.010), "interpolated")
    # a time read on a line is no estimate
    assert pricer.unmeasured_points == set()


def test_profiling_table_reads_profiled_point():
    key = _build_key(_MM_TEMPLATE, "T", 16)
    assert _build_profiling_table().find_price("aten.mm", key, 16, 1, "kernel_only") == (
        0.030,
        2,
        "measured",
    )


def test_profiling_table_interpolates_along_tokens():
    key = _build_key(_MM_TEMPLATE, "T", 12)
    ms, kernels, label = _build_profiling_table().find_price("aten.mm", key, 12, 3, "kernel_only")
    assert ms == pytest.approx(0.020)
    assert (kernels, label) == (2, "interpolated")


def test_profiling_table_interpolates_along_requests():
    key = _build_key(_ARGMAX_TEMPLATE, "R", 6)
    ms, _, label = _build_profiling_table().find_price("aten.argmax", key, 512, 6, "kernel_only")
    assert (ms, label) == (pytest.approx(0.005), "interpolated")


def test_profiling_table_reads_two_symbols():
    table = _build_profiling_table()
    profiled = _build_key(_build_key(_GATHER_TEMPLATE, "T", 64), "R", 8)
    between = _build_key(_build_key(_GATHER_TEMPLATE, "T", 64), "R", 6)
    assert table.find_price("aten.index_select", profiled, 64, 8, "kernel_only") == (
        0.003,
        1,
        "measured",
    )
    assert table.find_price("aten.index_select", between, 64, 6, "kernel_only") is None


def test_profiling_table_reads_arithmetic_size():
    # a [2T + 8, 64] activation, profiled at T = 4 and 8: 16 and 24 rows
    template = _MM_TEMPLATE.replace('"$T"', '"$(2 * T + 8)"')
    table = ProfilingTable(
        {
            "aten.mm": [
                ProfiledOpCall(template, 4, 1, 0, 0, {"kernel_only": (0.010, 1)}),
                ProfiledOpCall(template, 8, 1, 0, 0, {"kernel_only": (0.030, 1)}),
            ]
        }
    )
    key = _MM_TEMPLATE.replace('"$T"', "20")
    ms, _, label = table.find_price("aten.mm", key, 6, 1, "kernel_only")
    assert (ms, label) == (pytest.approx(0.020), "interpolated")


@pytest.mark.parametrize(
    "size", ["$__import__('os').getpid()", "$T ** 2", "$T.bit_length()", "$abs(T)", "$True + T"]
)
def test_profiling_table_rejects_nonarithmetic_size(size):
    template = _MM_TEMPLATE.replace('"$T"', f'"{size}"')
    with pytest.raises(ValueError, match="size expression"):
        ProfilingTable({"aten.mm": [ProfiledOpCall(template, 4, 1, 0, 0, {})]})


def test_profiling_table_tells_lines_of_one_text_apart():
    # two templates of the same text: the size a step sets is the row count in one, the column count
    # in the other, and each has a twin at another width
    rows, columns = '["f",[["$T",64]]]', '["f",[[64,"$T"]]]'
    wide_rows, wide_columns = '["f",[["$T",128]]]', '["f",[[128,"$T"]]]'
    table = ProfilingTable(
        {
            "f": [
                ProfiledOpCall(template, tokens, 1, 0, 0, {"kernel_only": (ms * tokens, 1)})
                for ms, template in enumerate((rows, columns, wide_rows, wide_columns), start=1)
                for tokens in (8, 32)
            ]
        }
    )

    def find_ms(key):
        found = table.find_price("f", key, 16, 1, "kernel_only")
        return found and found[0]

    assert find_ms('["f",[[16,64]]]') == 16
    assert find_ms('["f",[[64,16]]]') == 32
    assert find_ms('["f",[[16,128]]]') == 48
    assert find_ms('["f",[[128,16]]]') == 64
    assert find_ms('["f",[[17,64]]]') is None
    assert find_ms('["f",[[16,65]]]') is None


def test_profiling_table_misses_outside_line():
    table = _build_profiling_table()
    assert (
        table.find_price("aten.mm", _build_key(_MM_TEMPLATE, "T", 32), 32, 1, "kernel_only") is None
    )
    assert (
        table.find_price("aten.mm", _build_key(_MM_TEMPLATE, "T", 12), 12, 1, "graph_replay")
        is None
    )


def test_profiling_table_misses_other_key():
    other = _build_key(_MM_TEMPLATE, "T", 12).replace("[64,32]", "[64,48]")
    assert _build_profiling_table().find_price("aten.mm", other, 12, 1, "kernel_only") is None


def test_profiling_table_round_trips(tmp_path):
    # an op's rows outside aten: a table read recounts an aten row's flops and bytes through torch
    template = '["generic_gemm",[["tensor","bfloat16",["$T",64],[64,1]]],[]]'
    calls = [
        ProfiledOpCall(
            template,
            8,
            1,
            32768,
            5632,
            {"kernel_only": (0.1234567890123456, 1), "graph_replay": (0.1, 3)},
        ),
        ProfiledOpCall(template, 16, 1, 65536, 7168, {"graph_replay": (0.2, 2)}),
    ]
    path = tmp_path / "transformer_engine_torch.generic_gemm" / "points.csv"
    write_profiled_op_calls(path, calls)
    assert read_profiled_op_calls(path) == calls
    assert ProfilingTable.from_run_directories([tmp_path]).op_directory_to_calls == {
        "transformer_engine_torch.generic_gemm": calls
    }


def test_profiling_table_recounts_declared_row(tmp_path):
    # a KV update of $T tokens of 1 head of 128 bf16 elements a key and a value, stored at the
    # count of an earlier rule (its keys and values once, 1024 bytes at 2 tokens): read and written,
    # 2 · (512 + 512) = 2048 bytes, and an int64 slot a token, 16 bytes
    tensor = '["tensor","bfloat16",["$T",1,128],[128,128,1]]'
    template = (
        f'["unified_kv_cache_update.default",[],[["key",{tensor}],["value",{tensor}]],'
        '["layer",[["kv_dtype","bfloat16"]]]]'
    )
    stored = ProfiledOpCall(template, 2, 1, 0, 1024, {"graph_replay": (0.002, 1)})
    path = tmp_path / "vllm.unified_kv_cache_update" / "points.csv"
    write_profiled_op_calls(path, [stored])

    table = ProfilingTable.from_run_directories([tmp_path])

    (read,) = table.op_directory_to_calls["vllm.unified_kv_cache_update"]
    assert (read.flops, read.moved_bytes) == (0, 2064)
    assert read_profiled_op_calls(path) == [stored]


def test_profiling_table_reads_multitensor_key(tmp_path):
    # a multi-tensor call over 5000 parameters: its key past csv's default 131072-character field
    tensors = ",".join('["tensor","float32",[4096,1024],[1024,1]]' for _ in range(5000))
    key = f'["multi_tensor_adam",[[{tensors}]],[]]'
    call = ProfiledOpCall(key, 0, 0, 0, 0, {"kernel_only": (2.5, 40)})
    path = tmp_path / "transformer_engine_torch.multi_tensor_adam" / "points.csv"
    write_profiled_op_calls(path, [call])

    table = ProfilingTable.from_run_directories([tmp_path])

    assert table.find_price(
        "transformer_engine_torch.multi_tensor_adam", key, 0, 0, "kernel_only"
    ) == (2.5, 40, "measured")
