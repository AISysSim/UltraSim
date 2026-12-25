# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

"""`python -m ultrasim`: the `ultrasim` command where the package is on the path, not installed."""

import sys

if __name__ == "__main__":
    from ultrasim.cli import main

    sys.exit(main())
