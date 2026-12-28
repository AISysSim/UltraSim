# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""Op-call durations: each op registered once (`op_registry`), its calls profiled on one GPU
(`profiler`) into a profiling table and priced by lookup, interpolation on the token line, else the
roofline over the op's efficiency model (`pricing`). `pricer` holds `Pricer`, the interface a caller
of `MachineProfile.from_path` replaces this pricing of a device through."""
