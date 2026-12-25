## What changed

<!-- What this pull request changes, and why. Link the issue that it fixes, if there is one. -->

## How it was tested

<!--
The commands that you ran, their results, and the GPU that you ran them on.
Example: `python -m pytest tests -q` on one H100.

For a change to the CUDA kernel, also give the two items of CONTRIBUTING.md, "Kernel changes":
the proof that the results did not change, and the resource usage of the kernel before and after.
For a change that makes the simulation faster or slower, give the run time before and after.
-->

## Checklist

- [ ] `python -m pytest tests -q` passes on a GPU.
- [ ] `scripts/lint.sh --install && scripts/lint.sh --all` passes.
- [ ] The documentation is updated where the behaviour changed.
