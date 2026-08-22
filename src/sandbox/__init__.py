"""End-to-end sandbox validation for the Kalshi arbitrage bot.

Runs the full trading loop (scan → detect → execute → reconcile) against a
deterministic mock exchange (CI) or optionally the Kalshi demo API.

Usage:
    python -m src.sandbox.cli
    python -m src.sandbox.cli --scenario healthy_arb --cycles 5
"""

from src.sandbox.harness import SandboxValidationHarness
from src.sandbox.metrics import ValidationGate, ValidationReport

__all__ = [
    "SandboxValidationHarness",
    "ValidationGate",
    "ValidationReport",
]
