# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.builders import kernel_spec
from tests.fakes import fake_nvcc
from ultrasim.engine.kernel import compile as kernel_compile

pytestmark = pytest.mark.cpu_only


def test_cubin_cache_reuses_compiled_file(monkeypatch, tmp_path):
    fake_nvcc(monkeypatch, tmp_path)

    first = kernel_compile.compile_cubin(kernel_spec())
    modified_ns = first.stat().st_mtime_ns
    second = kernel_compile.compile_cubin(kernel_spec())

    assert first.read_bytes() == b"fake cubin"
    assert second == first
    assert second.stat().st_mtime_ns == modified_ns
