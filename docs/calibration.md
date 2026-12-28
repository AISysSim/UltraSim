# Calibration

UltraSim does not run the computation of the model. It predicts the time of each GPU operation from times that were
measured on a real GPU. A calibration is a directory of such measurements, which
[`ultrasim calibrate`](cli.md#ultrasim-calibrate) writes.

## When to calibrate

UltraSim comes with a calibration of an H20 machine, `data/calibrations/h20-node`. The shipped experiments use it and
need no other calibration.

A simulation with another model, another parallelism or another GPU model still runs. It estimates the times that
were not measured. [`label_to_time_fraction`](output.md#how-much-was-measured) in `metrics.json` gives the measured
share and the estimated share. Calibrate when the estimated share is too large for your purpose.

## Requirements

- A machine with the [GPU model](experiment-yaml.md#gpu-models) that the experiment uses.
- The [full installation](../README.md#installation).
- A training or a serving experiment that sets `hardware.machine_profile`.

## Run a calibration

```bash
ultrasim calibrate --type gpu --input my_experiment.yaml --out calibrations/my-machine
```

| `--type` | What it measures |
| --- | --- |
| `gpu` | The time of each GPU operation of the experiment that has no measurement. |
| `cpu` | The time that the framework spends on the CPU. |
| `cuda` | Fixed costs of CUDA on the machine, such as the time to start one GPU kernel. It needs no `--input`. |

`--type gpu` matters most. To measure everything, run the command once for each type with the same `--out`.

`--type cpu` on an experiment with `prefill` and `decode` instances also needs NVIDIA's NIXL. The `full` image holds it,
built against the UCX of the image. The `nixl` wheel of PyPI does not work in the `full` image: it holds a second UCX.

`--type gpu` ends with one of these lines:

| Line | Meaning |
| --- | --- |
| `COVERED` | Every GPU operation of the experiment has a measurement. |
| `UNCOVERED <operation> <n> calls` | The command could not measure these operations. A simulation estimates them. |

## Use a calibration

Add the directory to the experiment:

```yaml
hardware:
  calibrations: [calibrations/my-machine]
```

The simulation uses your measurements together with the shipped measurements. Where both have a measurement, it
uses yours.
