# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.builders import kernel_spec
from ultrasim.engine.kernel import compile as kernel_compile

pytestmark = pytest.mark.cpu_only


def test_cubin_spec_rejects_changed_field():
    built = kernel_spec()

    kernel_compile.refuse_spec_that_differs(built, kernel_spec(), "launch")
    with pytest.raises(kernel_compile.SpecDiffers):
        kernel_compile.refuse_spec_that_differs(built, kernel_spec(quantum_ns=2_000), "launch")


def test_target_follows_env_override(monkeypatch):
    chosen = []
    for target in ("sm_80", "sm_120"):
        monkeypatch.setenv("ULTRASIM_TARGET_SM", target)
        chosen.append(kernel_compile.target_sm())

    assert chosen == ["sm_80", "sm_120"]
    monkeypatch.setenv("ULTRASIM_TARGET_SM", "sm_70")
    with pytest.raises(ValueError):
        kernel_compile.target_sm()


def test_cubin_key_changes_with_spec(monkeypatch):
    monkeypatch.setenv("ULTRASIM_TARGET_SM", "sm_90a")
    key = kernel_compile.cache_key(kernel_spec())

    assert kernel_compile.cache_key(kernel_spec()) == key
    assert kernel_compile.cache_key(kernel_spec(payload_mtu_bytes=1_000)) != key
    assert kernel_compile.cache_key(kernel_spec(), profile=True) != key
