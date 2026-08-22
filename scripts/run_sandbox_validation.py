#!/usr/bin/env python3
"""Convenience wrapper: python scripts/run_sandbox_validation.py --suite"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sandbox.cli import main

if __name__ == "__main__":
    sys.exit(main())
