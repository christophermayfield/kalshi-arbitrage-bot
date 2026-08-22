"""Two-leg arbitrage executor for sandbox validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.core.arbitrage import ArbitrageOpportunity
from src.core.portfolio import PortfolioManager, PositionSide
from src.sandbox.exchange import SandboxExchange
from src.utils.logging_utils import get_logger

logger = get_logger("sandbox.executor")


@dataclass
class LegResult:
    success: bool
    order_id: Optional[str] = None
    filled_quantity: int = 0
    filled_price: int = 0
    error: Optional[str] = None


@dataclass
class ExecutionResult:
    success: bool
    opportunity_id: str
    buy: Optional[LegResult] = None
    sell: Optional[LegResult] = None
    realized_pnl_cents: int = 0
    one_sided: bool = False
    emergency_cancelled: bool = False
    error: Optional[str] = None
    notes: List[str] = field(default_factory=list)


class SandboxExecutor:
    """Execute detected opportunities against the sandbox exchange.

    Unlike TradingExecutor.paper_mode (which no-ops), this actually places both
    legs, records fills, reconciles the portfolio, and flags one-sided risk.
    """

    def __init__(
        self,
        exchange: SandboxExchange,
        portfolio: PortfolioManager,
        max_order_value_cents: int = 10000,
    ):
        self.exchange = exchange
        self.portfolio = portfolio
        self.max_order_value_cents = max_order_value_cents

    async def execute(self, opportunity: ArbitrageOpportunity) -> ExecutionResult:
        allowed, reason = self.portfolio.check_risk_limits()
        if not allowed:
            return ExecutionResult(
                success=False,
                opportunity_id=opportunity.id,
                error=f"Risk blocked: {reason}",
            )

        order_value = opportunity.buy_price * opportunity.quantity
        if order_value > self.max_order_value_cents:
            return ExecutionResult(
                success=False,
                opportunity_id=opportunity.id,
                error=(
                    f"Order value {order_value} exceeds max "
                    f"{self.max_order_value_cents}"
                ),
            )

        can_open, open_reason = self.portfolio.can_open_position(
            opportunity.quantity, opportunity.buy_price
        )
        if not can_open:
            return ExecutionResult(
                success=False,
                opportunity_id=opportunity.id,
                error=f"Cannot open position: {open_reason}",
            )

        buy = await self._place_leg(
            market_id=opportunity.buy_market_id,
            side="BUY",
            price=opportunity.buy_price,
            quantity=opportunity.quantity,
        )
        sell = await self._place_leg(
            market_id=opportunity.sell_market_id,
            side="SELL",
            price=opportunity.sell_price,
            quantity=opportunity.quantity,
        )

        result = ExecutionResult(
            success=False,
            opportunity_id=opportunity.id,
            buy=buy,
            sell=sell,
        )

        if buy.success and sell.success:
            # Use actual filled quantities (handles partial fills)
            filled_qty = min(buy.filled_quantity, sell.filled_quantity)
            pnl = (sell.filled_price - buy.filled_price) * filled_qty
            # Approximate fees at 1% of gross each side
            fees = int(abs(pnl) * 0.01 * 2) if pnl else 0
            net = pnl - fees
            result.success = True
            result.realized_pnl_cents = net
            self._reconcile_success(opportunity, buy, sell, net)
            logger.info(
                "Executed %s qty=%s pnl=%s¢",
                opportunity.id,
                filled_qty,
                net,
            )
            return result

        # One-sided or total failure
        if buy.success != sell.success:
            result.one_sided = True
            result.error = "One-sided fill"
            await self._handle_one_sided(buy, sell)
            result.emergency_cancelled = True
            self.portfolio.circuit_breaker_count += 1
            logger.warning(
                "One-sided fill on %s buy=%s sell=%s",
                opportunity.id,
                buy.success,
                sell.success,
            )
            return result

        result.error = buy.error or sell.error or "Both legs failed"
        logger.warning("Execution failed for %s: %s", opportunity.id, result.error)
        return result

    async def _place_leg(
        self, market_id: str, side: str, price: int, quantity: int
    ) -> LegResult:
        try:
            order = await self.exchange.create_order(
                market_id=market_id,
                side=side,
                order_type="LIMIT",
                price=price,
                count=quantity,
            )
            status = order.get("status", "")
            filled = int(order.get("filled_quantity", 0))
            if status in ("FILLED", "PARTIAL") and filled > 0:
                return LegResult(
                    success=True,
                    order_id=order.get("order_id"),
                    filled_quantity=filled,
                    filled_price=price,
                )
            return LegResult(
                success=False,
                order_id=order.get("order_id"),
                error=f"Unexpected status {status}",
            )
        except Exception as e:
            return LegResult(success=False, error=str(e))

    async def _handle_one_sided(self, buy: LegResult, sell: LegResult) -> None:
        """Best-effort flatten / cancel after a one-sided fill."""
        for leg in (buy, sell):
            if leg.order_id and not leg.success:
                try:
                    await self.exchange.cancel_order(leg.order_id)
                except Exception as e:
                    logger.error("Emergency cancel failed for %s: %s", leg.order_id, e)

        # If buy filled but sell failed, try to unwind the long
        if buy.success and not sell.success and buy.order_id:
            try:
                buy_order = await self.exchange.get_order(buy.order_id)
                market_id = buy_order["market_id"]
                await self.exchange.create_order(
                    market_id=market_id,
                    side="SELL",
                    order_type="MARKET",
                    price=max(1, buy.filled_price - 1),
                    count=buy.filled_quantity,
                )
                logger.info("Unwound one-sided long on %s", market_id)
            except Exception as e:
                logger.error("Failed to unwind one-sided buy: %s", e)

    def _reconcile_success(
        self,
        opportunity: ArbitrageOpportunity,
        buy: LegResult,
        sell: LegResult,
        net_pnl: int,
    ) -> None:
        filled = min(buy.filled_quantity, sell.filled_quantity)
        # Cash already mutated on the exchange; sync portfolio cash + trade log
        self.portfolio.set_balance(self.exchange.balance_cents)
        self.portfolio.record_trade(
            market_id=opportunity.buy_market_id,
            side=PositionSide.YES,
            quantity=filled,
            price=buy.filled_price,
            pnl=net_pnl,
        )
        self.portfolio.daily_stats["daily_pnl"] = (
            self.portfolio.daily_stats.get("daily_pnl", 0) + net_pnl
        )
        # Flat after successful arb — clear residual position tracking on exchange
        # for same-market internal arb; for cross-market leave residual inventory.
        if opportunity.buy_market_id == opportunity.sell_market_id:
            self.exchange.positions[opportunity.buy_market_id] = 0
