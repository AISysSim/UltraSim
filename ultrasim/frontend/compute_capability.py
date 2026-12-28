# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The compute capability a trace is at: the experiment's machine's, never the tracing host's.

A framework chooses its operators from the GPU's compute capability (vLLM its attention backend
and its FlashAttention version, its fused-MoE kernels their weight layout, Transformer Engine its
attention backend), read from torch's device properties or from vLLM's platform. A trace of one
experiment is the same on every host only when that capability is the machine document's
(`compute_capability` of the ranks' GPU model in `machine.accelerators`), so the frontend sets it
for the frameworks before it imports them: some read it once, at import. A machine profile refuses a
document that declares none (`MachineProfile.accelerator`), so no experiment is traced at the
host's.

A measurement executes kernels on cards of the host, so it needs their capability to be that of the
GPU model it measures (`check_card_compute_capability`).
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ultrasim.frontend.host_cards import HostCard

_process_compute_capability: tuple[int, int] | None = None
# each reader this module replaced, as (owner, name, the host's reader), for `restore_host_readers`
_host_readers: list[tuple[object, str, object]] = []


def parse_compute_capability(accelerator: dict | None) -> tuple[int, int] | None:
    """`accelerator`'s `compute_capability` (`"9.0"`) as (major, minor); nothing where it
    declares none."""
    if not accelerator or "compute_capability" not in accelerator:
        return None
    major, minor = str(accelerator["compute_capability"]).split(".")
    return int(major), int(minor)


def set_compute_capability(
    capability: tuple[int, int] | None, *, does_trace_vllm: bool = False
) -> None:
    """From here on torch, and vLLM's platform when `does_trace_vllm`, read `capability` (a
    machine's, `parse_compute_capability`) in this process; nothing changes for a machine that
    declares none. Call it before the framework's modules are imported. A process traces one
    capability: a second, different one is refused."""
    global _process_compute_capability  # pylint: disable=global-statement
    if capability is None:
        return
    if _process_compute_capability not in (None, capability):
        held = _process_compute_capability
        raise RuntimeError(
            f"this process traces compute capability {held[0]}.{held[1]}; a trace at "
            f"{capability[0]}.{capability[1]} needs a process of its own"
        )
    if _process_compute_capability is None and importlib.util.find_spec("torch") is not None:
        import torch

        read_host_properties = torch.cuda.get_device_properties
        _host_readers.append((torch.cuda, "get_device_properties", read_host_properties))
        torch.cuda.get_device_properties = lambda device=None: _MachineDeviceProperties(
            read_host_properties(device), capability
        )
    _process_compute_capability = capability
    _forget_transformer_engine_capability()
    if does_trace_vllm:
        _set_vllm_compute_capability(capability)


class _MachineDeviceProperties:
    """A host device's properties at a machine's compute capability: torch's own
    `get_device_capability`, Transformer Engine and Megatron read `major` and `minor` from the
    device's properties, and every other property stays the host's."""

    def __init__(self, host_properties, capability: tuple[int, int]) -> None:
        self._host_properties = host_properties
        self.major, self.minor = capability

    def __getattr__(self, name: str):
        return getattr(self._host_properties, name)


def _forget_transformer_engine_capability() -> None:
    """Transformer Engine keeps the capability it read a device; one imported before the
    capability changed reads it again."""
    utils = sys.modules.get("transformer_engine.pytorch.utils")
    if utils is not None:
        utils._get_device_compute_capability.cache_clear()


def _set_vllm_compute_capability(capability: tuple[int, int]) -> None:
    """vLLM's platform reads NVML, not torch, so it is set apart; each of its capability tests
    (`has_device_capability`, `is_device_capability_family`) reads `get_device_capability`."""
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    held = DeviceCapability(major=capability[0], minor=capability[1])
    platform = type(current_platform)
    if not any(owner is platform for owner, _name, _reader in _host_readers):
        _host_readers.append(
            (platform, "get_device_capability", vars(platform)["get_device_capability"])
        )
    platform.get_device_capability = classmethod(lambda cls, device_id=0: held)


def restore_host_readers() -> None:
    """torch and vLLM's platform read the host's compute capability again, and the process
    traces none: for a process that executes kernels on the host after a trace, as a test session
    does."""
    global _process_compute_capability  # pylint: disable=global-statement
    while _host_readers:
        owner, name, reader = _host_readers.pop()
        setattr(owner, name, reader)
    _process_compute_capability = None
    _forget_transformer_engine_capability()


def check_card_compute_capability(accelerator: dict, cards: list[HostCard]) -> None:
    """Refuses a measurement of the GPU model `accelerator` on `cards` of another compute
    capability: the kernels measured are the cards', and a framework's binary for one architecture
    does not load on another."""
    declared = parse_compute_capability(accelerator)
    for card in cards:
        if card.compute_capability != declared:
            major, minor = card.compute_capability
            raise ValueError(
                f"card {card.index} of this host, {card.name}, has compute capability "
                f"{major}.{minor}, and the machine profile's GPU model has "
                f"{accelerator['compute_capability']}: measure on a host of that GPU model"
            )
