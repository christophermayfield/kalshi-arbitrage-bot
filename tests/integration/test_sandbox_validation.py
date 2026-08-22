"""End-to-end sandbox validation integration tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.sandbox.harness import SandboxValidationHarness, run_scenario, run_suite
from src.sandbox.scenarios import get_scenario, list_scenarios


@pytest.mark.asyncio
async def test_healthy_internal_arb_passes(tmp_path: Path):
    report = await run_scenario(
        "healthy_internal_arb",
        cycles=2,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics is not None
    assert report.metrics.opportunities_found >= 1
    assert report.metrics.trades_succeeded >= 1
    assert report.metrics.one_sided_fills == 0
    assert (tmp_path / "healthy_internal_arb_latest.json").exists()


@pytest.mark.asyncio
async def test_healthy_cross_market_arb_passes(tmp_path: Path):
    report = await run_scenario(
        "healthy_cross_market_arb",
        cycles=2,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics.trades_succeeded >= 1


@pytest.mark.asyncio
async def test_no_opportunity_has_no_false_positives(tmp_path: Path):
    report = await run_scenario(
        "no_opportunity",
        cycles=2,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics.opportunities_found == 0
    assert report.metrics.trades_attempted == 0


@pytest.mark.asyncio
async def test_one_sided_fill_failure_detected(tmp_path: Path):
    report = await run_scenario(
        "one_sided_fill_failure",
        cycles=2,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics.trades_succeeded == 0
    assert (
        report.metrics.one_sided_fills > 0 or report.metrics.trades_failed > 0
    )


@pytest.mark.asyncio
async def test_insufficient_balance_blocks_trades(tmp_path: Path):
    report = await run_scenario(
        "insufficient_balance",
        cycles=1,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics.trades_succeeded == 0
    assert report.metrics.opportunities_found >= 1


@pytest.mark.asyncio
async def test_partial_fills_reconcile(tmp_path: Path):
    report = await run_scenario(
        "partial_fills",
        cycles=2,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics.trades_succeeded >= 1
    # Balance should move but stay non-negative
    assert report.metrics.ending_balance_cents >= 0


@pytest.mark.asyncio
async def test_daily_loss_circuit_blocks(tmp_path: Path):
    report = await run_scenario(
        "daily_loss_circuit",
        cycles=1,
        report_dir=str(tmp_path),
    )
    assert report.passed, [g for g in report.gates if not g.passed]
    assert report.metrics.trades_succeeded == 0
    # Either risk_blocks counted or all attempts failed via risk
    assert (
        report.metrics.risk_blocks >= 1
        or report.metrics.trades_attempted == 0
        or report.metrics.trades_failed >= 1
    )


@pytest.mark.asyncio
async def test_suite_all_scenarios(tmp_path: Path):
    reports = await run_suite(cycles=1, report_dir=str(tmp_path))
    assert len(reports) == len(list_scenarios())
    failed = [r.scenario for r in reports if not r.passed]
    assert failed == [], f"Failed scenarios: {failed}"


@pytest.mark.asyncio
async def test_report_json_schema(tmp_path: Path):
    harness = SandboxValidationHarness.from_scenario_name(
        "healthy_internal_arb",
        cycles=1,
        report_dir=tmp_path,
    )
    report = await harness.run()
    payload = report.to_dict()
    assert payload["scenario"] == "healthy_internal_arb"
    assert "gates" in payload
    assert "metrics" in payload
    assert isinstance(payload["passed"], bool)
    # Round-trip JSON
    raw = json.dumps(payload)
    loaded = json.loads(raw)
    assert loaded["metrics"]["cycles"] == 1


def test_unknown_scenario_raises():
    with pytest.raises(KeyError, match="Unknown scenario"):
        get_scenario("does_not_exist")
