# Migration

## From SimAI

UltraSim reads a SimAI workload file directly: a [simai experiment](experiment-yaml.md#simai)
names it. [`tools.simai_to_experiment`](cli.md#python--m-toolssimai_to_experiment) writes the
experiment from a SimAI workload file and a SimAI topology file.

| SimAI | UltraSim |
| --- | --- |
| The workload file | [`simai.workload`](experiment-yaml.md#simai) in the experiment |
| The topology file | [`hardware.machine.topology`](network.md#the-topology) in the experiment |
| The network settings, such as the MTU, the ECN thresholds and DCQCN | [`hardware.network`](network.md#network-settings) in the experiment |

1. Write the experiment:

   ```bash
   python -m tools.simai_to_experiment --workload examples/simai/all_to_all_fattree_16.txt \
       --topology examples/simai/FatTree_k4_16g_1gps_400Gbps_H100 --out my_experiment
   ```

2. Simulate the experiment:

   ```bash
   ultrasim simulate --input my_experiment/experiment.yaml
   ```

   Run the command from the directory that the path of the workload file is relative to.

3. To change the network, edit `hardware` in `my_experiment/experiment.yaml`.
   [`tools.topology_generator`](cli.md#python--m-toolstopology_generator) writes a new topology.

## From ASTRA-sim and other Chakra tools

UltraSim reads [Chakra](https://github.com/mlcommons/chakra) execution traces directly. Use the
trace files of [ASTRA-sim](https://github.com/astra-sim/astra-sim) or of another Chakra tool
without a conversion.

1. Write an experiment that names the trace files and the network. The `prefix` is the path of the
   files without `.<r>.et`, as ASTRA-sim names them. For the files `all_reduce.0.et` to
   `all_reduce.7.et` and a topology of eight GPUs:

   ```yaml
   chakra_et:
     prefix: traces/all_reduce
   hardware:
     machine:
       topology:
         # nodes, switch_ids and links
   ```

   [Network](network.md) describes `hardware`.
   [`examples/chakra_et_all_reduce/4gpu_1srv.yaml`](../examples/chakra_et_all_reduce/4gpu_1srv.yaml) is a
   full chakra_et experiment.

2. Simulate the experiment:

   ```bash
   ultrasim simulate --input experiment.yaml
   ```

[Trace attributes](experiment-yaml.md#trace-attributes) lists the attributes that UltraSim reads
from a trace.
