"""Deterministic market scenarios for sandbox validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class MarketSeed:
    """Seed data for a mock market and its order book."""

    market_id: str
    title: str
    category: str = "politics"
    status: str = "OPEN"
    bid_price: int = 50
    ask_price: int = 51
    last_price: int = 50
    liquidity: int = 100000
    bid_levels: List[Dict[str, int]] = field(default_factory=list)
    ask_levels: List[Dict[str, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.bid_levels:
            self.bid_levels = [
                {"price": self.bid_price, "count": 100},
                {"price": max(1, self.bid_price - 1), "count": 50},
            ]
        if not self.ask_levels:
            self.ask_levels = [
                {"price": self.ask_price, "count": 100},
                {"price": min(99, self.ask_price + 1), "count": 50},
            ]


@dataclass
class FailureInjection:
    """Controls for adversarial sandbox behavior."""

    fail_sell_leg: bool = False
    fail_buy_leg: bool = False
    partial_fill_ratio: float = 1.0  # 1.0 = full fills
    reject_probability: float = 0.0
    network_error_on_order: bool = False
    force_insufficient_balance: bool = False


@dataclass
class Scenario:
    """Named sandbox scenario with markets and expected outcomes."""

    name: str
    description: str
    markets: List[MarketSeed]
    failure: FailureInjection = field(default_factory=FailureInjection)
    initial_balance_cents: int = 100000  # $1,000
    expect_opportunities: bool = True
    expect_successful_trades: bool = True
    expect_one_sided_risk: bool = False
    min_opportunities_per_cycle: int = 1
    tags: List[str] = field(default_factory=list)


def healthy_internal_arb() -> Scenario:
    """Crossed book where bid > ask — classic internal arbitrage."""
    return Scenario(
        name="healthy_internal_arb",
        description="Internal arb: crossed book (bid 60 / ask 55)",
        markets=[
            MarketSeed(
                market_id="INT-ARB-01",
                title="Internal arb market (crossed)",
                category="politics",
                bid_price=60,
                ask_price=55,
                last_price=57,
                bid_levels=[
                    {"price": 60, "count": 50},
                    {"price": 59, "count": 25},
                ],
                ask_levels=[
                    {"price": 55, "count": 50},
                    {"price": 56, "count": 25},
                ],
            ),
            MarketSeed(
                market_id="CTRL-01",
                title="Control market (normal spread)",
                bid_price=48,
                ask_price=52,
                last_price=50,
            ),
        ],
        tags=["internal", "healthy"],
    )


def healthy_cross_market_arb() -> Scenario:
    """Two related markets with a crossable price gap."""
    return Scenario(
        name="healthy_cross_market_arb",
        description="Cross-market arb: sell m1@65 / buy m2@55",
        markets=[
            MarketSeed(
                market_id="X-MKT-A",
                title="Candidate A wins",
                category="election",
                bid_price=65,
                ask_price=66,
                last_price=65,
                bid_levels=[
                    {"price": 65, "count": 40},
                    {"price": 64, "count": 20},
                ],
                ask_levels=[
                    {"price": 66, "count": 40},
                    {"price": 67, "count": 20},
                ],
            ),
            MarketSeed(
                market_id="X-MKT-B",
                title="Candidate A wins (mirror venue)",
                category="election",
                bid_price=54,
                ask_price=55,
                last_price=54,
                bid_levels=[
                    {"price": 54, "count": 40},
                    {"price": 53, "count": 20},
                ],
                ask_levels=[
                    {"price": 55, "count": 40},
                    {"price": 56, "count": 20},
                ],
            ),
        ],
        tags=["cross_market", "healthy"],
    )


def no_opportunity() -> Scenario:
    """Tight spreads with no arbitrage edge."""
    return Scenario(
        name="no_opportunity",
        description="Normal books — detector should find nothing",
        markets=[
            MarketSeed(
                market_id="FLAT-01",
                title="Flat market 1",
                bid_price=49,
                ask_price=51,
                last_price=50,
            ),
            MarketSeed(
                market_id="FLAT-02",
                title="Flat market 2",
                bid_price=48,
                ask_price=50,
                last_price=49,
            ),
        ],
        expect_opportunities=False,
        expect_successful_trades=False,
        min_opportunities_per_cycle=0,
        tags=["negative", "healthy"],
    )


def one_sided_fill_failure() -> Scenario:
    """Healthy detection, but sell leg fails — exercises emergency cancel path."""
    scenario = healthy_cross_market_arb()
    scenario.name = "one_sided_fill_failure"
    scenario.description = "Buy fills, sell rejects — one-sided risk handling"
    scenario.failure = FailureInjection(fail_sell_leg=True)
    scenario.expect_successful_trades = False
    scenario.expect_one_sided_risk = True
    scenario.tags = ["cross_market", "failure", "risk"]
    return scenario


def partial_fills() -> Scenario:
    """Orders only partially fill to exercise reconciliation math."""
    scenario = healthy_internal_arb()
    scenario.name = "partial_fills"
    scenario.description = "50% partial fills on both legs"
    scenario.failure = FailureInjection(partial_fill_ratio=0.5)
    scenario.expect_successful_trades = True
    scenario.tags = ["internal", "partial", "reconciliation"]
    return scenario


def insufficient_balance() -> Scenario:
    """Opportunity exists but balance cannot cover the buy leg."""
    scenario = healthy_internal_arb()
    scenario.name = "insufficient_balance"
    scenario.description = "Arb exists but balance too low to execute"
    scenario.initial_balance_cents = 100  # $1.00
    scenario.failure = FailureInjection(force_insufficient_balance=True)
    scenario.expect_successful_trades = False
    scenario.tags = ["risk", "balance"]
    return scenario


def daily_loss_circuit() -> Scenario:
    """Scenario used with harness pre-seeded losses to trip daily loss limit."""
    scenario = healthy_internal_arb()
    scenario.name = "daily_loss_circuit"
    scenario.description = "Risk manager should block new trades after daily loss"
    scenario.expect_successful_trades = False
    scenario.tags = ["risk", "circuit_breaker"]
    return scenario


SCENARIOS: Dict[str, Scenario] = {
    "healthy_internal_arb": healthy_internal_arb(),
    "healthy_cross_market_arb": healthy_cross_market_arb(),
    "no_opportunity": no_opportunity(),
    "one_sided_fill_failure": one_sided_fill_failure(),
    "partial_fills": partial_fills(),
    "insufficient_balance": insufficient_balance(),
    "daily_loss_circuit": daily_loss_circuit(),
}


def get_scenario(name: str) -> Scenario:
    if name not in SCENARIOS:
        available = ", ".join(sorted(SCENARIOS))
        raise KeyError(f"Unknown scenario '{name}'. Available: {available}")
    # Return a fresh copy so mutation in one run does not leak
    factory = {
        "healthy_internal_arb": healthy_internal_arb,
        "healthy_cross_market_arb": healthy_cross_market_arb,
        "no_opportunity": no_opportunity,
        "one_sided_fill_failure": one_sided_fill_failure,
        "partial_fills": partial_fills,
        "insufficient_balance": insufficient_balance,
        "daily_loss_circuit": daily_loss_circuit,
    }
    return factory[name]()


def list_scenarios() -> List[Dict[str, Any]]:
    return [
        {
            "name": s.name,
            "description": s.description,
            "tags": s.tags,
            "expect_opportunities": s.expect_opportunities,
            "expect_successful_trades": s.expect_successful_trades,
        }
        for s in (get_scenario(n) for n in SCENARIOS)
    ]
