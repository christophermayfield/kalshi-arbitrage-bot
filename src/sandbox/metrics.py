"""Validation metrics, gates, and report models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class CycleResult:
    """Result of a single scan → detect → execute → reconcile cycle."""

    cycle: int
    opportunities_found: int = 0
    trades_attempted: int = 0
    trades_succeeded: int = 0
    trades_failed: int = 0
    one_sided_fills: int = 0
    realized_pnl_cents: int = 0
    balance_cents: int = 0
    open_positions: int = 0
    risk_blocked: bool = False
    risk_reason: str = ""
    errors: List[str] = field(default_factory=list)
    duration_ms: float = 0.0


@dataclass
class ValidationMetrics:
    """Aggregated metrics across a sandbox run."""

    scenario: str
    cycles: int = 0
    opportunities_found: int = 0
    trades_attempted: int = 0
    trades_succeeded: int = 0
    trades_failed: int = 0
    one_sided_fills: int = 0
    risk_blocks: int = 0
    starting_balance_cents: int = 0
    ending_balance_cents: int = 0
    realized_pnl_cents: int = 0
    fill_rate: float = 0.0
    errors: List[str] = field(default_factory=list)
    cycle_results: List[CycleResult] = field(default_factory=list)

    def finalize(self) -> None:
        if self.trades_attempted > 0:
            self.fill_rate = self.trades_succeeded / self.trades_attempted
        else:
            self.fill_rate = 0.0
        self.realized_pnl_cents = (
            self.ending_balance_cents - self.starting_balance_cents
        )


@dataclass
class ValidationGate:
    """A named pass/fail criterion."""

    name: str
    passed: bool
    expected: Any
    actual: Any
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    """Full sandbox validation report with gate results."""

    scenario: str
    started_at: str
    finished_at: str = ""
    passed: bool = False
    metrics: Optional[ValidationMetrics] = None
    gates: List[ValidationGate] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def evaluate_gates(self, scenario_expectations: Dict[str, Any]) -> None:
        """Apply pass/fail gates from scenario expectations + absolute safety rules."""
        assert self.metrics is not None
        m = self.metrics
        gates: List[ValidationGate] = []

        expect_opps = scenario_expectations.get("expect_opportunities", True)
        expect_trades = scenario_expectations.get("expect_successful_trades", True)
        expect_one_sided = scenario_expectations.get("expect_one_sided_risk", False)
        min_opps = scenario_expectations.get("min_opportunities_per_cycle", 1)

        if expect_opps:
            actual_avg = (
                m.opportunities_found / m.cycles if m.cycles else 0
            )
            gates.append(
                ValidationGate(
                    name="opportunities_detected",
                    passed=actual_avg >= min_opps,
                    expected=f">= {min_opps} per cycle",
                    actual=round(actual_avg, 2),
                    message="Detector must find opportunities in this scenario",
                )
            )
        else:
            gates.append(
                ValidationGate(
                    name="no_false_positives",
                    passed=m.opportunities_found == 0,
                    expected=0,
                    actual=m.opportunities_found,
                    message="Detector must not invent opportunities",
                )
            )

        if expect_trades:
            gates.append(
                ValidationGate(
                    name="successful_execution",
                    passed=m.trades_succeeded > 0,
                    expected="> 0 successful trades",
                    actual=m.trades_succeeded,
                    message="At least one trade must fully execute",
                )
            )
            gates.append(
                ValidationGate(
                    name="fill_rate",
                    passed=m.fill_rate >= 0.8 or m.trades_attempted == 0,
                    expected=">= 0.80",
                    actual=round(m.fill_rate, 3),
                    message="Fill rate must stay healthy for happy-path scenarios",
                )
            )
        else:
            gates.append(
                ValidationGate(
                    name="no_successful_trades",
                    passed=m.trades_succeeded == 0,
                    expected=0,
                    actual=m.trades_succeeded,
                    message="Scenario should not produce successful trades",
                )
            )

        if expect_one_sided:
            gates.append(
                ValidationGate(
                    name="one_sided_detected",
                    passed=m.one_sided_fills > 0 or m.trades_failed > 0,
                    expected="> 0 one-sided or failed trades",
                    actual={
                        "one_sided": m.one_sided_fills,
                        "failed": m.trades_failed,
                    },
                    message="Failure injection must surface one-sided risk",
                )
            )
        else:
            gates.append(
                ValidationGate(
                    name="no_unexpected_one_sided",
                    passed=m.one_sided_fills == 0,
                    expected=0,
                    actual=m.one_sided_fills,
                    message="Happy path must not leave one-sided positions",
                )
            )

        # Absolute safety: balance must never go negative
        gates.append(
            ValidationGate(
                name="non_negative_balance",
                passed=m.ending_balance_cents >= 0,
                expected=">= 0",
                actual=m.ending_balance_cents,
                message="Cash balance must never go negative",
            )
        )

        # Absolute safety: no unhandled exceptions buried in cycle errors
        critical_errors = [
            e for e in m.errors if "unhandled" in e.lower() or "traceback" in e.lower()
        ]
        gates.append(
            ValidationGate(
                name="no_critical_errors",
                passed=len(critical_errors) == 0,
                expected=0,
                actual=len(critical_errors),
                message="No unhandled exceptions during validation",
            )
        )

        self.gates = gates
        self.passed = all(g.passed for g in gates)
        self.finished_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "passed": self.passed,
            "metrics": asdict(self.metrics) if self.metrics else None,
            "gates": [g.to_dict() for g in self.gates],
            "notes": self.notes,
        }

    def summary_lines(self) -> List[str]:
        status = "PASSED" if self.passed else "FAILED"
        lines = [
            f"Sandbox validation [{self.scenario}]: {status}",
            f"  Cycles: {self.metrics.cycles if self.metrics else 0}",
            f"  Opportunities: {self.metrics.opportunities_found if self.metrics else 0}",
            f"  Trades: {self.metrics.trades_succeeded if self.metrics else 0}/"
            f"{self.metrics.trades_attempted if self.metrics else 0} "
            f"(fill rate {self.metrics.fill_rate if self.metrics else 0:.0%})",
            f"  PnL: {self.metrics.realized_pnl_cents if self.metrics else 0} cents",
            f"  Ending balance: {self.metrics.ending_balance_cents if self.metrics else 0} cents",
            "  Gates:",
        ]
        for gate in self.gates:
            mark = "✓" if gate.passed else "✗"
            lines.append(
                f"    {mark} {gate.name}: expected={gate.expected} actual={gate.actual}"
            )
        return lines
