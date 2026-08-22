"""Scenario-aware mock exchange used by sandbox validation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.sandbox.scenarios import FailureInjection, MarketSeed, Scenario
from src.utils.logging_utils import get_logger

logger = get_logger("sandbox.exchange")


class SandboxExchange:
    """Deterministic mock exchange with failure injection for E2E validation.

    Response shapes align with the fields the sandbox executor needs:
    flat order dicts with order_id / status / filled_quantity.
    """

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.failure: FailureInjection = scenario.failure
        self.balance_cents = scenario.initial_balance_cents
        self.orders: Dict[str, Dict[str, Any]] = {}
        self.positions: Dict[str, int] = {}
        self.markets: Dict[str, Dict[str, Any]] = {}
        self.orderbooks: Dict[str, Dict[str, Any]] = {}
        self._order_counter = 0
        self._sell_failures = 0
        self._buy_failures = 0
        self._load_markets(scenario.markets)

    def _load_markets(self, seeds: List[MarketSeed]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        for seed in seeds:
            self.markets[seed.market_id] = {
                "market_id": seed.market_id,
                "title": seed.title,
                "category": seed.category,
                "status": seed.status,
                "bid_price": seed.bid_price,
                "ask_price": seed.ask_price,
                "last_price": seed.last_price,
                "open_time": now,
                "close_time": "2026-12-31T23:59:59Z",
                "liquidity": seed.liquidity,
            }
            bids = [
                {
                    "price": lvl["price"],
                    "count": lvl["count"],
                    "total": lvl["price"] * lvl["count"],
                }
                for lvl in seed.bid_levels
            ]
            asks = [
                {
                    "price": lvl["price"],
                    "count": lvl["count"],
                    "total": lvl["price"] * lvl["count"],
                }
                for lvl in seed.ask_levels
            ]
            best_bid = bids[0]["price"] if bids else seed.bid_price
            best_ask = asks[0]["price"] if asks else seed.ask_price
            self.orderbooks[seed.market_id] = {
                "market_id": seed.market_id,
                "bids": bids,
                "asks": asks,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "timestamp": now,
                "ts": now,
            }

    async def get_markets(self, status: str = "open") -> List[Dict[str, Any]]:
        markets = list(self.markets.values())
        if status.lower() != "all":
            markets = [m for m in markets if m["status"].lower() == status.lower()]
        return markets

    async def get_market_orderbook(self, market_id: str) -> Dict[str, Any]:
        if market_id not in self.orderbooks:
            raise ValueError(f"Market {market_id} not found")
        return dict(self.orderbooks[market_id])

    async def create_order(
        self,
        market_id: str,
        side: str,
        order_type: str,
        price: int,
        count: int,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        side_norm = side.upper()
        if side_norm in ("YES",):
            side_norm = "BUY"
        if side_norm in ("NO",):
            side_norm = "SELL"

        if self.failure.network_error_on_order:
            raise ConnectionError("Injected network error on create_order")

        if market_id not in self.markets:
            raise ValueError(f"Market {market_id} not found")

        if count <= 0:
            raise ValueError("Count must be positive")

        if self.failure.force_insufficient_balance and side_norm == "BUY":
            raise ValueError("Insufficient balance")

        if side_norm == "BUY":
            cost = price * count
            if cost > self.balance_cents:
                raise ValueError("Insufficient balance")

        if self.failure.fail_buy_leg and side_norm == "BUY":
            self._buy_failures += 1
            raise ValueError("Injected buy-leg rejection")

        if self.failure.fail_sell_leg and side_norm == "SELL":
            self._sell_failures += 1
            raise ValueError("Injected sell-leg rejection")

        self._order_counter += 1
        order_id = f"sbx_{self._order_counter}"

        fill_qty = count
        ratio = self.failure.partial_fill_ratio
        if 0 < ratio < 1.0:
            fill_qty = max(1, int(count * ratio))

        status = "PENDING"
        filled_quantity = 0
        filled_at = None

        if order_type.upper() in ("MARKET", "LIMIT"):
            # Immediate fill simulation for sandbox
            filled_quantity = fill_qty
            status = "FILLED" if filled_quantity == count else "PARTIAL"
            filled_at = datetime.now(timezone.utc).isoformat()
            self._apply_fill(market_id, side_norm, price, filled_quantity)

        order = {
            "order_id": order_id,
            "market_id": market_id,
            "side": side_norm,
            "price": price,
            "quantity": count,
            "count": count,
            "status": status,
            "filled_quantity": filled_quantity,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "filled_at": filled_at,
            # Nested shape for TradingExecutor compatibility
            "order": {
                "id": order_id,
                "status": status.lower(),
                "count": filled_quantity,
            },
        }
        self.orders[order_id] = order
        return order

    def _apply_fill(
        self, market_id: str, side: str, price: int, quantity: int
    ) -> None:
        cost = price * quantity
        if side == "BUY":
            self.balance_cents -= cost
            self.positions[market_id] = self.positions.get(market_id, 0) + quantity
        else:
            self.balance_cents += cost
            self.positions[market_id] = self.positions.get(market_id, 0) - quantity

    async def cancel_order(self, order_id: str) -> Dict[str, Any]:
        if order_id not in self.orders:
            raise ValueError(f"Order {order_id} not found")
        order = self.orders[order_id]
        if order["status"] in ("FILLED", "CANCELLED"):
            return order
        order["status"] = "CANCELLED"
        order["order"]["status"] = "cancelled"
        return order

    async def get_order(self, order_id: str) -> Dict[str, Any]:
        if order_id not in self.orders:
            raise ValueError(f"Order {order_id} not found")
        return self.orders[order_id]

    async def get_portfolio(self) -> Dict[str, Any]:
        positions_value = 0
        for mid, qty in self.positions.items():
            if mid in self.markets and qty != 0:
                positions_value += self.markets[mid]["last_price"] * abs(qty)
        return {
            "balance_cents": self.balance_cents,
            "positions": dict(self.positions),
            "total_value_cents": self.balance_cents + positions_value,
        }

    async def get_balance(self) -> Dict[str, Any]:
        return {"balance": self.balance_cents, "balance_cents": self.balance_cents}

    async def get_positions(self) -> Dict[str, Any]:
        return {
            "positions": [
                {"market_id": mid, "count": qty, "side": "yes" if qty >= 0 else "no"}
                for mid, qty in self.positions.items()
                if qty != 0
            ]
        }

    def reset(self) -> None:
        self.orders.clear()
        self.positions.clear()
        self.balance_cents = self.scenario.initial_balance_cents
        self._order_counter = 0
        self._sell_failures = 0
        self._buy_failures = 0
        self._load_markets(self.scenario.markets)
