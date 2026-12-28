# Network

The network of a simulation is a topology and a set of network settings.

| Experiment | The topology | The network settings |
| --- | --- | --- |
| Chakra ET | `hardware.machine.topology` in the [experiment](experiment-yaml.md#hardware-of-a-chakra_et-experiment) | `hardware.network` in the experiment |
| SimAI | `hardware.machine.topology` in the [experiment](experiment-yaml.md#hardware-of-a-chakra_et-experiment) | `hardware.network` in the experiment |
| Training, serving | `machine.topology` in the `machine.json` of the [machine profile](experiment-yaml.md#hardware) | The top-level keys of the same `machine.json` |

To change the network of a training or a serving experiment, copy its machine profile and edit `machine.json`.

## The topology

A topology has `nodes`, `links` and `switch_ids`. This topology has two servers with two GPUs each:

```yaml
hardware:
  machine:
    topology:
      nodes:
      - {id: 0, type: gpu, server: 0}
      - {id: 1, type: gpu, server: 0}
      - {id: 2, type: gpu, server: 1}
      - {id: 3, type: gpu, server: 1}
      - {id: 4, type: nvswitch}
      - {id: 5, type: nvswitch}
      - {id: 6, type: roce_switch}
      switch_ids: [4, 5, 6]
      links:
      - {src: 0, dst: 4, kind: gpu-nvswitch, bandwidth: 3600Gbps, latency: 0.0002ms}
      - {src: 1, dst: 4, kind: gpu-nvswitch, bandwidth: 3600Gbps, latency: 0.0002ms}
      - {src: 2, dst: 5, kind: gpu-nvswitch, bandwidth: 3600Gbps, latency: 0.0002ms}
      - {src: 3, dst: 5, kind: gpu-nvswitch, bandwidth: 3600Gbps, latency: 0.0002ms}
      - {src: 0, dst: 6, kind: gpu-leaf, bandwidth: 400Gbps, latency: 0.001ms}
      - {src: 1, dst: 6, kind: gpu-leaf, bandwidth: 400Gbps, latency: 0.001ms}
      - {src: 2, dst: 6, kind: gpu-leaf, bandwidth: 400Gbps, latency: 0.001ms}
      - {src: 3, dst: 6, kind: gpu-leaf, bandwidth: 400Gbps, latency: 0.001ms}
```

| Field | Type | Description |
| --- | --- | --- |
| `nodes[].id` | integer | The node's id. |
| `nodes[].type` | string | `gpu`, `roce_switch`, `pcie_switch` or `nvswitch`. |
| `nodes[].server` | integer | For a `gpu` node, its server. |
| `nodes[].local_index` | integer | For a `gpu` node, the index of the GPU in `nvidia-smi` on its server. Only [`ultrasim calibrate`](calibration.md#choose-the-gpus) reads it. |
| `nodes[].gpu_type` | string | For a `gpu` node, its [GPU model](experiment-yaml.md#gpu-models), a name in `machine.accelerators`. Required when `machine.accelerators` has more than one. |
| `switch_ids` | list of integers | The ids of all switch nodes. |
| `links[].src`, `links[].dst` | integer | The ids of the two nodes that the link connects. |
| `links[].kind` | string | `gpu-nvswitch` for a scale-up link. Another value is a label only. |
| `links[].bandwidth` | string | The link's rate, in `Kbps`, `Mbps`, `Gbps` or `Tbps`. |
| `links[].latency` | string | The link's delay, in `ns`, `us`, `ms` or `s`. |

| Node type | What it is |
| --- | --- |
| `gpu` | A GPU, which runs one rank. |
| `roce_switch` | A RoCE (Ethernet) switch, a port of ns-3 `SwitchNode`. It marks ECN and sends PFC. |
| `pcie_switch` | A PCIe switch that sends PFC and marks no ECN. It has no reference device and is not measured against a real execution, so UltraSim makes no fidelity claim for it. |
| `nvswitch` | An NVLink switch, a port of ns-3 `NVSwitchNode`. It marks no ECN and sends no PFC. |

A switch's links, not its type, give its position, such as leaf or spine.

On a `pcie_switch`, PFC stands in for the hop-by-hop flow control of PCIe. Its links carry any `kind` except
`gpu-nvswitch`. A profile with PCIe switches must not set `nccl_channels`, because the NCCL tuner models NVLink and
refuses a machine with no scale-up link. The ns-3 export refuses a machine that holds a `pcie_switch`. If PCIe switches
reach each other through the CPU root complex, declare one more `pcie_switch` node for the root complex.

The `gpu` nodes are the ranks, in the order of the list. A switch with several next hops chooses one for each flow
with an ECMP hash.

[`python -m tools.topology_generator`](cli.md#python--m-toolstopology_generator) generates the topology of a
leaf-spine, a rail-optimized or a fat-tree network.
[`python -m tools.simai_to_experiment`](cli.md#python--m-toolssimai_to_experiment) converts a SimAI topology
file. [`examples/simai_all_to_all/16gpu_16srv.yaml`](../examples/simai_all_to_all/16gpu_16srv.yaml) has a k=4 fat tree.

## Network settings


### Packets and switches

| Setting | Description | Default |
| --- | --- | --- |
| `payload_mtu_bytes` | The payload of one data packet. | `1000` |
| `data_header_bytes` | The header of one data packet. | `52` |
| `ack_wire_bytes` | The size of one acknowledgement on the wire. | `60` |
| `interframe_gap_ns` | The gap between two packets on a link. | `0` |
| `ack_high_priority` | Whether a switch sends acknowledgements from its highest-priority queue. | `false` |
| `pfc_enabled` | Whether PFC is on. | `true` |
| `switch_buffer_bytes` | The buffer of one switch. | `33554432` |
| `switch_reserve_bytes` | The reserved bytes of each port of a switch. | `4096` |
| `switch_resume_offset_bytes` | The count of bytes below the pause threshold at which a port sends a PFC resume. | `3072` |
| `pfc_threshold_shift` | The shift that sets the PFC pause threshold of a port from the free buffer. | `3` |

### Congestion control

| Setting | Description | Default |
| --- | --- | --- |
| `transport_profile` | The congestion control. | `dcqcn` |
| `transport_settings` | A mapping of the DCQCN parameters in the next table. | The defaults in the next table |

| `transport_settings` key | Description | Default |
| --- | --- | --- |
| `ecn_kmin_bytes`, `ecn_kmax_bytes` | The queue lengths between which a switch marks ECN. | `100000`, `100000` |
| `ecn_pmax` | The marking probability at `ecn_kmax_bytes`. | `1.0` |
| `minimum_rate_bps` | The lowest rate of a flow. | `1000000000` |
| `ewma_gain` | The gain of the moving average of alpha. | `0.0625` |
| `rate_ai_bps`, `rate_hai_bps` | The rate steps of additive increase and of hyper increase. | `5000000`, `50000000` |
| `rp_timer_ns` | The period of the rate-increase timer. | `1500000` |
| `rate_decrease_interval_ns` | The shortest time between two rate decreases of a flow. | `4000` |
| `alpha_resume_interval_ns` | The period after which alpha decreases when no congestion notification arrives. | `55000` |
| `fast_recovery_times` | The count of fast-recovery stages before additive increase. | `5` |
| `clamp_target_rate` | Whether a rate decrease also lowers the target rate. | `false` |
| `sender_window` | Whether each queue pair has a window that limits its bytes in flight. | `false` |

### Collectives

Each latency setting is a list of three values in nanoseconds, one for each NCCL protocol in the order LL, LL128,
Simple.

| Setting | Description | Default |
| --- | --- | --- |
| `ring_step_same_server_ns`, `ring_step_across_servers_ns` | The latency of one step of a ring collective, between two ranks of one server and between two ranks of different servers. | `[7200, 15900, 11800]`, `[9300, 18000, 22400]` |
| `collective_base_latency_same_server_ns`, `collective_base_latency_across_servers_ns` | The latency that a rank pays once before the first step of a collective. | `[0, 0, 0]` |
| `direct_latency_same_server_ns`, `direct_latency_across_servers_ns` | The latency of one flow of a direct collective, in which every rank sends to every peer at once. | The ring values |
| `launch_latency_floor_ns` | The lowest latency that this table can have. Set it to use a latency below the lowest link latency of the topology. | Not set |
| `launch_latency_lift_to_quantum` | Whether a latency below the lowest link latency is raised to it. | `false` |

### NCCL's tuner

With `nccl_channels`, UltraSim chooses the algorithm and the protocol of each collective as the tuner of NCCL 2.27.3
does, and [`collectives.csv`](output.md#files) records each choice. Without it, each collective runs as a ring.
The tuner reads the `compute_capability` of the [GPU model](experiment-yaml.md#gpu-models) of each rank in the
collective, so those GPU models must declare it. When the values differ, the tuner uses the lowest and does not choose
LL128, as NCCL does. To let it choose LL128, set the protocols of the collective with `NCCL_PROTO` in `nccl_env`.

| Setting | Description | Default |
| --- | --- | --- |
| `nccl_channels` | NCCL's channel count for one server. | Not set |
| `nccl_nvls_enabled` | Whether the tuner can choose NVLS. | `true` |
| `nccl_net_channels` | The channel count across servers, which NCCL logs as `<n> coll channels`. | Not set |
| `nccl_net_graphs` | The ring graph and the tree graph across servers, as NCCL logs them. Each graph is a mapping of `pattern`, `channels`, `bw_intra_gbps`, `bw_inter_gbps`, `same_channels` and `latency_inter_us`. | Not set |
| `nccl_tree_merged_channels` | The count of tree channels across servers that are simulated as one channel. | `1` |
| `nccl_env` | A mapping of `NCCL_ALGO`, `NCCL_PROTO` and `NCCL_IB_QPS_PER_CONNECTION`, in NCCL's own syntax. | Not set |
