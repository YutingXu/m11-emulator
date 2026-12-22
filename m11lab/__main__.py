# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 m11-emulator contributors
"""``python -m m11lab`` runs the same command line as ``m11lab``."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
