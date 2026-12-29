# `blackwell-mixed-node`

One server with four NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs and two NVIDIA RTX PRO 6000 Blackwell Max-Q
Workstation Edition GPUs. This file gives the source of the peaks of each
[GPU model](../../../docs/experiment-yaml.md#gpu-models) in `machine.json`.

## Sources of the peaks

| GPU model | Field | Value | Source |
| --- | --- | --- | --- |
| `RTX-PRO-6000-Blackwell-Server` | `peak_memory_bandwidth_GBps` | 1597 | The published `Memory Bandwidth`, 1597 GB/s [1]. |
| `RTX-PRO-6000-Blackwell-Server` | `peak_tflops_mm` | 468 | 2 x the published `TF32 Tensor Core`, 234 TFLOPS [1]. |
| `RTX-PRO-6000-Blackwell-Max-Q` | `peak_memory_bandwidth_GBps` | 1792 | The published `Memory Bandwidth`, 1792 GB/s [2]. |
| `RTX-PRO-6000-Blackwell-Max-Q` | `peak_tflops_mm` | 438.9 | The published `AI TOPS`, 3511 [2], divided by 8. |

1. https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
2. https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/

The pages were read on 2026-12-29.

## The two derived values

NVIDIA publishes no 16-bit dense matrix-multiply peak for these GPUs, so each `peak_tflops_mm` is derived.

- **Server Edition.** A 16-bit dense matrix multiply has twice the rate of a TF32 one. The page also gives
  `FP16 | BF16 Tensor Core` as 1 PFLOP. The profile does not use that value: it is about 4 x the TF32 value, and the page
  does not say that it is a dense rate.
- **Max-Q Workstation Edition.** The page gives no TF32 and no 16-bit value. Its `AI TOPS` is a 4-bit rate with sparsity
  ("Theoretical FP4 TOPS using sparsity", "Peak rates based on GPU Boost Clock"). The divisor 8 is the ratio of that rate
  to the 16-bit dense rate: 2 for sparsity, and 2 for each step from 16 bits to 8 bits and from 8 bits to 4 bits. The
  Server Edition has about the same ratio between its `FP4 Tensor Core`, 4 PFLOPS, and 468 TFLOPS.

No record of the choice of 438.9 exists. The division 3511 / 8 = 438.875 gives the value again, and no other published
value of the GPU does.
