# Testing

Test names are in [the naming conventions](naming-conventions.md). The commands and the layout of
`tests/` are in [CONTRIBUTING.md](../../CONTRIBUTING.md#tests).

**Test behaviour, not methods. Test what the code guarantees, rather than its internal
implementation.** Add unit tests when introducing or modifying non-trivial behaviour, fixing bugs,
or enforcing correctness-critical invariants. Do not introduce tests for trivial operations,
redundant coverage, or implementation details that are likely to change during refactoring. Every
test should protect against a meaningful failure mode.

- Test contracts, not individual functions: no function needs a test of its own, and one contract
  may take several tests.
- A failure has a clear meaning: a test holds one logical behaviour, or several closely related
  checks of one contract where one test is more convenient.
- A test survives an internal refactoring: it calls a public entry and asserts a returned value or
  a written file, never a call count or a private name.
- The unit under test is real and what it depends on is a fake, put in through a parameter the
  entry already takes or at the edge of the system (`subprocess`, `sys.modules`, the data
  directory, the environment); a test never replaces a function inside the product, and no public
  signature changes to admit a fake. A real framework runs only in a test under
  `tests/e2e/`.
- An expected value is established apart from the code: a literal worked out by hand, a round
  trip, or the equality of two calls. A test never computes it with the product's own function or
  constant.
- [`tests/e2e/test_calibrate_gpu.py`](../../tests/e2e/test_calibrate_gpu.py) runs, on a GPU, for a
  change to `ultrasim calibrate --type gpu` ([`calibrate.py`](../../ultrasim/calibrate.py)) or to
  code it uses: [`compute_modeling/`](../../ultrasim/frontend/compute_modeling),
  [`serving/vllm/`](../../ultrasim/frontend/serving/vllm),
  [`operator_cost.py`](../../ultrasim/frontend/operator_cost.py),
  [`tracing.py`](../../ultrasim/frontend/tracing.py),
  [`symbolic_tracing.py`](../../ultrasim/frontend/symbolic_tracing.py),
  [`compute_capability.py`](../../ultrasim/frontend/compute_capability.py),
  [`host_cards.py`](../../ultrasim/frontend/host_cards.py),
  [`host_cost.py`](../../ultrasim/frontend/host_cost.py),
  [`training/experiment.py`](../../ultrasim/frontend/training/experiment.py),
  [`host_spans/benchmarks.py`](../../ultrasim/frontend/host_spans/benchmarks.py),
  [`machine_profile.py`](../../ultrasim/machine_profile.py) and the
  [default calibration](../../data/calibrations/h20-node).
