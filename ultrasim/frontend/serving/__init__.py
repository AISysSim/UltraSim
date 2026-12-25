# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""The serving loop: an event-driven step loop above the engine.

The loop owns the simulated clock. Every iteration it asks vLLM's scheduler for the batch, traces
vLLM's model at the batch's step shape (`step`), prices each op call from the GPU's profiling table,
builds the step's `OpGraph` (`step.build_op_graph`) and launches; the kernel roots at 0 and the
loop adds the step to its clock. `import ultrasim` never imports this package.
"""
