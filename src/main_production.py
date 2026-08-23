"""Backward-compatible entry point.

Prefer the canonical entry point:

    python -m src.main
"""

import asyncio

from src.main import main

if __name__ == "__main__":
    asyncio.run(main())
