"""End-to-end sandbox validation harness."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.arbitrage import ArbitrageDetector
from src.core.orderbook import OrderBook
from src.core.portfolio import PortfolioManager
from src.sandbox.exchange import SandboxExchange
from src.sandbox.executor import SandboxExecutor
from src.sandbox.metrics import (
    CycleResult,
    ValidationMetrics,
    ValidationReport,
)
from src.sandbox.scenarios import Scenario, get_scenario, list_scenarios
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger("sandbox.harness")


class SandboxValidationHarness:
    """Drive scan → detect → execute → reconcile and evaluate gates."""

    def __init__(
        self,
        scenario: Scenario,
        cycles: int = 3,
        max_trades_per_cycle: int = 3,
        min_profit_cents: int = 10,
        max_daily_loss_cents: int = 7500,
        seed_daily_loss_cents: int = 0,
        report_dir: Optional[Path] = None,
    ):
        self.scenario = scenario
        self.cycles = cycles
        self.max_trades_per_cycle = max_trades_per_cycle
        self.min_profit_cents = min_profit_cents
        self.max_daily_loss_cents = max_daily_loss_cents
        self.seed_daily_loss_cents = seed_daily_loss_cents
        self.report_dir = Path(report_dir) if report_dir else Path("data/sandbox_reports")

        self.exchange = SandboxExchange(scenario)
        self.portfolio = PortfolioManager(
            max_daily_loss=max_daily_loss_cents,
            max_open_positions=10,
            circuit_breaker_threshold=5,
            max_position_contracts=1000,
            max_portfolio_value=max(scenario.initial_balance_cents * 10, 1_000_000),
            initial_balance=scenario.initial_balance_cents,
        )
        if seed_daily_loss_cents:
            self.portfolio.daily_stats["daily_pnl"] = -abs(seed_daily_loss_cents)

        self.detector = ArbitrageDetector(
            min_profit_cents=min_profit_cents,
            fee_rate=0.01,
            min_confidence=0.0,  # sandbox: score on economics, not ML confidence
            enable_predictive_models=False,
            enable_sentiment_analysis=False,
            enable_statistical_arbitrage=False,
            portfolio_manager=self.portfolio,
        )
        self.executor = SandboxExecutor(self.exchange, self.portfolio)

    @classmethod
    def from_scenario_name(cls, name: str, **kwargs: Any) -> "SandboxValidationHarness":
        return cls(scenario=get_scenario(name), **kwargs)

    async def run(self) -> ValidationReport:
        started = datetime.now(timezone.utc).isoformat()
        metrics = ValidationMetrics(
            scenario=self.scenario.name,
            starting_balance_cents=self.scenario.initial_balance_cents,
        )

        logger.info(
            "Starting sandbox validation scenario=%s cycles=%s balance=%s¢",
            self.scenario.name,
            self.cycles,
            self.scenario.initial_balance_cents,
        )

        for cycle_idx in range(1, self.cycles + 1):
            cycle = await self._run_cycle(cycle_idx)
            metrics.cycle_results.append(cycle)
            metrics.cycles += 1
            metrics.opportunities_found += cycle.opportunities_found
            metrics.trades_attempted += cycle.trades_attempted
            metrics.trades_succeeded += cycle.trades_succeeded
            metrics.trades_failed += cycle.trades_failed
            metrics.one_sided_fills += cycle.one_sided_fills
            if cycle.risk_blocked:
                metrics.risk_blocks += 1
            metrics.errors.extend(cycle.errors)

        portfolio_state = await self.exchange.get_portfolio()
        metrics.ending_balance_cents = portfolio_state["balance_cents"]
        metrics.finalize()

        report = ValidationReport(
            scenario=self.scenario.name,
            started_at=started,
            metrics=metrics,
            notes=[
                self.scenario.description,
                f"tags={','.join(self.scenario.tags)}",
            ],
        )
        report.evaluate_gates(
            {
                "expect_opportunities": self.scenario.expect_opportunities,
                "expect_successful_trades": self.scenario.expect_successful_trades,
                "expect_one_sided_risk": self.scenario.expect_one_sided_risk,
                "min_opportunities_per_cycle": self.scenario.min_opportunities_per_cycle,
            }
        )

        self._write_report(report)
        for line in report.summary_lines():
            logger.info(line)
        return report

    async def _run_cycle(self, cycle_idx: int) -> CycleResult:
        t0 = time.perf_counter()
        result = CycleResult(cycle=cycle_idx)

        try:
            orderbooks = await self._load_orderbooks()
            opportunities = await self.detector.scan_for_opportunities(orderbooks)
            # Prefer highest net profit first
            opportunities = sorted(
                opportunities,
                key=lambda o: getattr(o, "net_profit_cents", 0),
                reverse=True,
            )
            result.opportunities_found = len(opportunities)

            allowed, reason = self.portfolio.check_risk_limits()
            if not allowed:
                result.risk_blocked = True
                result.risk_reason = reason
                logger.info("Cycle %s risk-blocked: %s", cycle_idx, reason)
            else:
                for opp in opportunities[: self.max_trades_per_cycle]:
                    result.trades_attempted += 1
                    exec_result = await self.executor.execute(opp)
                    if exec_result.success:
                        result.trades_succeeded += 1
                        result.realized_pnl_cents += exec_result.realized_pnl_cents
                    else:
                        result.trades_failed += 1
                        if exec_result.one_sided:
                            result.one_sided_fills += 1
                        if exec_result.error and "Risk blocked" in exec_result.error:
                            result.risk_blocked = True
                            result.risk_reason = exec_result.error

            portfolio = await self.exchange.get_portfolio()
            result.balance_cents = portfolio["balance_cents"]
            result.open_positions = len(
                [p for p in portfolio["positions"].values() if p != 0]
            )
        except Exception as e:
            logger.exception("Unhandled error in cycle %s", cycle_idx)
            result.errors.append(f"unhandled: {e}")

        result.duration_ms = (time.perf_counter() - t0) * 1000
        return result

    async def _load_orderbooks(self) -> Dict[str, OrderBook]:
        markets = await self.exchange.get_markets(status="open")
        books: Dict[str, OrderBook] = {}
        for market in markets:
            mid = market["market_id"]
            raw = await self.exchange.get_market_orderbook(mid)
            books[mid] = OrderBook.from_api_response(raw)
        return books

    def _write_report(self, report: ValidationReport) -> Path:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.report_dir / f"{report.scenario}_{stamp}.json"
        path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        latest = self.report_dir / f"{report.scenario}_latest.json"
        latest.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        logger.info("Wrote report %s", path)
        return path


async def run_scenario(
    name: str,
    cycles: int = 3,
    seed_daily_loss_cents: int = 0,
    report_dir: Optional[str] = None,
) -> ValidationReport:
    kwargs: Dict[str, Any] = {"cycles": cycles}
    if report_dir:
        kwargs["report_dir"] = Path(report_dir)
    if name == "daily_loss_circuit" and not seed_daily_loss_cents:
        # Auto-seed past the default $75 daily loss limit
        seed_daily_loss_cents = 8000
    if seed_daily_loss_cents:
        kwargs["seed_daily_loss_cents"] = seed_daily_loss_cents

    harness = SandboxValidationHarness.from_scenario_name(name, **kwargs)
    return await harness.run()


async def run_suite(
    scenario_names: Optional[List[str]] = None,
    cycles: int = 3,
    report_dir: Optional[str] = None,
) -> List[ValidationReport]:
    names = scenario_names or [s["name"] for s in list_scenarios()]
    reports: List[ValidationReport] = []
    for name in names:
        report = await run_scenario(name, cycles=cycles, report_dir=report_dir)
        reports.append(report)
    return reports


def configure_logging(level: str = "INFO") -> None:
    setup_logging(level=level)
