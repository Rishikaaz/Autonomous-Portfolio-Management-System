"""Agent 5: Execution & Idempotent Settlement Agent."""

from __future__ import annotations

from typing import Dict, List, Tuple

from src.models.domain import (
    AuditAction,
    AuditEvent,
    Order,
    OrderSide,
    PortfolioState,
    Trade,
)


class ExecutionSettlementAgent:
    """Executes compliance-approved orders with slippage, tx costs, and idempotency."""

    def __init__(self, tx_cost_bps: float = 5.0) -> None:
        self.tx_cost_rate = tx_cost_bps / 10_000.0

    def execute_orders(
        self,
        day: int,
        cycle_id: str,
        portfolio: PortfolioState,
        approved_orders: List[Order],
        prices: Dict[str, float],
    ) -> Tuple[List[Trade], List[AuditEvent]]:
        """Execute approved orders idempotently and update portfolio state in-place."""
        if cycle_id in portfolio.settled_cycle_ids:
            return [], [
                AuditEvent(
                    day=day,
                    cycle_id=cycle_id,
                    client_id=portfolio.client_id,
                    action=AuditAction.SKIPPED_IDEMPOTENT,
                    rule_code="RULE_IDEMPOTENT_CYCLE",
                    details=f"Cycle {cycle_id} already settled; duplicate execution prevented",
                )
            ]

        trades: List[Trade] = []
        audits: List[AuditEvent] = []

        # Execute SELLs before BUYs
        ordered = sorted(approved_orders, key=lambda o: 0 if o.side == OrderSide.SELL else 1)

        for order in ordered:
            price = prices[order.ticker]
            if order.side == OrderSide.SELL:
                owned_shares = portfolio.holdings.get(order.ticker, 0.0)
                shares = min(owned_shares, order.notional_usd / price)
                if shares <= 1e-9:
                    continue
                gross = shares * price
                tx_cost = gross * self.tx_cost_rate
                portfolio.holdings[order.ticker] = max(0.0, owned_shares - shares)
                if portfolio.holdings[order.ticker] <= 1e-9:
                    portfolio.holdings.pop(order.ticker, None)
                    portfolio.cost_basis.pop(order.ticker, None)
                portfolio.cash += gross - tx_cost
                portfolio.cumulative_tx_costs += tx_cost
                trades.append(
                    Trade(
                        cycle_id=cycle_id,
                        day=day,
                        client_id=portfolio.client_id,
                        ticker=order.ticker,
                        side=OrderSide.SELL,
                        notional_usd=gross,
                        shares=shares,
                        execution_price=price,
                        tx_cost_usd=tx_cost,
                    )
                )
            else:
                max_gross = portfolio.cash / (1.0 + self.tx_cost_rate)
                gross = min(order.notional_usd, max_gross)
                if gross < 1.0:
                    continue
                tx_cost = gross * self.tx_cost_rate
                shares = gross / price
                prev_shares = portfolio.holdings.get(order.ticker, 0.0)
                prev_cost = portfolio.cost_basis.get(order.ticker, price)
                new_shares = prev_shares + shares
                portfolio.cost_basis[order.ticker] = (
                    (prev_shares * prev_cost + gross) / new_shares
                )
                portfolio.holdings[order.ticker] = new_shares
                portfolio.cash = max(0.0, portfolio.cash - gross - tx_cost)
                portfolio.cumulative_tx_costs += tx_cost
                trades.append(
                    Trade(
                        cycle_id=cycle_id,
                        day=day,
                        client_id=portfolio.client_id,
                        ticker=order.ticker,
                        side=OrderSide.BUY,
                        notional_usd=gross,
                        shares=shares,
                        execution_price=price,
                        tx_cost_usd=tx_cost,
                    )
                )

        # Mark cycle settled (keep bounded window for memory efficiency)
        portfolio.settled_cycle_ids.append(cycle_id)
        if len(portfolio.settled_cycle_ids) > 32:
            portfolio.settled_cycle_ids.pop(0)

        # Recompute exact NAV
        invested = sum(
            portfolio.holdings.get(t, 0.0) * prices[t] for t in portfolio.holdings
        )
        portfolio.nav = portfolio.cash + invested
        portfolio.peak_nav = max(portfolio.peak_nav, portfolio.nav)
        portfolio.realized_drawdown = max(
            0.0, (portfolio.peak_nav - portfolio.nav) / portfolio.peak_nav
        )
        portfolio.day = day

        return trades, audits
