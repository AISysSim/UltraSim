# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""A SimAI topology and workload, converted to a simai experiment.

    # from the repo root
    python -m tools.simai_to_experiment --workload <workload> --topology <topology> --out <dir>

writes `<dir>/experiment.yaml`: the canonical topology as its `hardware.machine`, SimAI's settings
as its `hardware.network` and the workload file's path, as given, as its `simai.workload`, so
`ultrasim simulate --input <dir>/experiment.yaml` simulates it from the directory the path is
relative to. The workload file is read by the simulation (`ultrasim.frontend.simai`), not here; a
repeated inference pass is a file `ultrasim.frontend.simai.write_repeated` wrote.

SimAI's settings -- MTU, ECN curve, acknowledgement priority, switch buffer and DCQCN -- live
here and nowhere else in the tree.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from ultrasim.engine.config.device_protocol import (
    DCQCN_MINIMUM_RATE_BPS,
    SCALE_UP_LINK_KIND,
    DcqcnSettings,
)
from ultrasim.engine.config.physical_topology import (
    ExplicitTopologyBuilder,
    PhysicalLink,
    PhysicalNode,
    PhysicalTopologySpec,
)
from ultrasim.engine.config.sim_config import SimConfig
from ultrasim.experiment import Experiment, Hardware, Simai

# DCQCN's marking curve on SimAI's 400 Gb/s fabrics. `SimAI.conf:51-53` gives KMIN_MAP/KMAX_MAP
# in kilobytes and PMAX_MAP as a probability at each link rate, and `SwitchMmu::ConfigEcn`
# (`switch-mmu.cc:112-113`) scales the two thresholds by 1,000; at 400000000000 bps the row
# reads 800 / 3200 / 0.2. Not taken: ns-3's own 100 KB / 100 KB / 1, which is what
# `SimConfig` still defaults to and what the 100 Gb/s Clos fixtures keep, since SimAI's
# map gives that rate a different row.
SIMAI_400G_ECN_KMIN_BYTES = 800_000
SIMAI_400G_ECN_KMAX_BYTES = 3_200_000
SIMAI_400G_ECN_PMAX = 0.2
# `SimAI.conf:45`'s `ACK_HIGH_PRIO 0`: a switch leaves an acknowledgement on the data queue,
# where it waits behind the data already there instead of passing it on queue zero. ns-3's own
# fixtures set it, which is why every other fixture keeps the attribute on.
SIMAI_ACK_HIGH_PRIORITY = False
# `SimAI.conf:56`'s `BUFFER_SIZE 32` (MiB) with PFC on. `USE_DYNAMIC_PFC_THRESHOLD 1` sets
# `QbbNetDevice::DynamicThreshold`, an attribute nothing in this ns-3 fork reads: `GetPfcThreshold`
# is the dynamic formula either way, so the setting is recorded rather than carried. The reserve,
# the resume offset and the base alpha are `SwitchMmu`'s own constructor values and
# `common.h:845`'s shift, which SimAI leaves alone.
SIMAI_SWITCH_BUFFER_BYTES = 32 * 1024 * 1024
# `SimAI.conf`'s NIC congestion rule: its DCQCN parameters (intervals in microseconds there),
# and `HAS_WIN 1` / `VAR_WIN 1` with the window every queue pair gets (`GLOBAL_T` forced to 1),
# which the lowering reads off the fabric as SimAI's `maxBdp`.
SIMAI_DCQCN = {
    "ewma_gain": 1 / 256,
    "alpha_resume_interval_ns": 1_000,
    "rate_decrease_interval_ns": 4_000,
    "rp_timer_ns": 900_000,
    "fast_recovery_times": 1,
    "rate_ai_bps": 50_000_000,
    "rate_hai_bps": 100_000_000,
    "clamp_target_rate": False,
    "sender_window": True,
}
SIMAI_MTU_BYTES = 4096


def simai_config(topology) -> SimConfig:
    """SimAI's setup on a topology: its MTU, ECN curve, acknowledgement priority and the NIC
    congestion rule `SimAI.conf` runs."""
    settings = DcqcnSettings(
        ecn_kmin_bytes=SIMAI_400G_ECN_KMIN_BYTES,
        ecn_kmax_bytes=SIMAI_400G_ECN_KMAX_BYTES,
        ecn_pmax=SIMAI_400G_ECN_PMAX,
        minimum_rate_bps=DCQCN_MINIMUM_RATE_BPS,
        **SIMAI_DCQCN,
    )
    return SimConfig(
        physical_topology=topology,
        transport_settings=settings,
        payload_mtu_bytes=SIMAI_MTU_BYTES,
        ack_high_priority=SIMAI_ACK_HIGH_PRIORITY,
        switch_buffer_bytes=SIMAI_SWITCH_BUFFER_BYTES,
    )


def _topology_header(line: str) -> tuple[int, int, int, int, int]:
    """The header's node, per-server GPU, NVSwitch, switch and link counts."""
    header = line.split()
    if len(header) < 5:
        raise ValueError("a SimAI topology header declares five counts")
    node_count, gpus_per_server, nvswitch_count, switch_count, link_count = (
        int(field) for field in header[:5]
    )
    gpu_count = node_count - nvswitch_count - switch_count
    if gpus_per_server <= 0 or gpu_count <= 0:
        raise ValueError("a SimAI topology header declares five counts")
    return node_count, gpus_per_server, nvswitch_count, switch_count, link_count


def _topology_links(lines, link_count, gpu_count, nvswitch_count, gpus_per_server):
    """The links after the two header lines, the leaves the GPUs reach and each NVSwitch's
    server."""
    if len(lines) - 2 != link_count:
        raise ValueError(
            f"the header declares {link_count} links and the file carries {len(lines) - 2}"
        )
    links = []
    leaves = set()
    nvswitch_server = {}
    for line in lines[2:]:
        fields = line.split()
        if len(fields) < 5:
            raise ValueError("a SimAI link declares five fields")
        source = int(fields[0])
        destination = int(fields[1])
        if source >= gpu_count:
            kind = "leaf-spine"
        elif destination < gpu_count + nvswitch_count:
            kind = SCALE_UP_LINK_KIND
            nvswitch_server[destination] = source // gpus_per_server
        else:
            kind = "gpu-leaf"
            leaves.add(destination)
        links.append(PhysicalLink(source, destination, kind, fields[2], fields[3]))
    return links, leaves, nvswitch_server


def simai_topology(path: Path | str) -> PhysicalTopologySpec:
    """The text `gen_Topo_Template.py` writes, as the topology it declares.

    The header is node, per-server GPU, NVSwitch, switch and link counts and the GPU type;
    the second line lists the switch ids; every line after it is one link as
    `src dst bandwidth latency error_rate`. Ids run GPUs, then NVSwitches, then the fabric
    switches, and a GPU's server is its id over the per-server count. A switch a GPU reaches
    is a leaf and every other one a spine. The error rate is dropped: UltraSim models no loss.
    """
    text = Path(path).read_text(encoding="utf-8")
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if lines[-1] == "":
        lines.pop()
    if len(lines) < 2:
        raise ValueError("a SimAI topology declares a header and its switch ids")
    node_count, gpus_per_server, nvswitch_count, switch_count, link_count = _topology_header(
        lines[0]
    )
    gpu_count = node_count - nvswitch_count - switch_count
    switch_ids = tuple(int(field) for field in lines[1].split())
    links, leaves, nvswitch_server = _topology_links(
        lines, link_count, gpu_count, nvswitch_count, gpus_per_server
    )
    nodes = [PhysicalNode(gpu, "gpu", gpu // gpus_per_server) for gpu in range(gpu_count)]
    for nvswitch in range(gpu_count, gpu_count + nvswitch_count):
        if nvswitch not in nvswitch_server:
            raise ValueError(f"the topology declares no scale-up link for NVSwitch {nvswitch}")
        nodes.append(PhysicalNode(nvswitch, "nvswitch", nvswitch_server[nvswitch]))
    for switch in range(gpu_count + nvswitch_count, node_count):
        node_type = "leaf_switch" if switch in leaves else "spine_switch"
        nodes.append(PhysicalNode(switch, node_type))
    return ExplicitTopologyBuilder(nodes, switch_ids, links).build()


def convert(workload: Path | str, topology: Path | str, out: Path | str) -> None:
    """`out/experiment.yaml`: the simai experiment of `workload` on `topology`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = dataclasses.asdict(simai_config(None))
    del settings["physical_topology"], settings["serving"]
    experiment = Experiment(
        hardware=Hardware(
            machine=json.loads(simai_topology(topology).text),
            network=json.loads(json.dumps(settings)),
        ),
        simai=Simai(Path(workload)),
    )
    (out / "experiment.yaml").write_text(experiment.to_yaml(), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="simai_to_experiment", description=__doc__)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--topology", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    convert(arguments.workload, arguments.topology, arguments.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
