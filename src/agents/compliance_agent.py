"""Agent 4: Compliance & Risk Guardian Agent (Hard Pre-Trade & Drift Gate)."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from src.agents.suitability_agent import _TIER_ORDER
from src.models.domain import (
    Asset,
    AssetClass,
    AuditAction,
    AuditEvent,
    ClientProfile,
    Order,
    OrderSide,
    PortfolioState,
)


class ComplianceGuardianAgent:
    """Independent pre-trade and post-drift compliance enforcer guaranteeing 0 breaches."""

    def __init__(self, assets: List[Asset], tx_cost_bps: float = 5.0) -> None:
        self.assets = assets
        self.asset_map: Dict[str, Asset] = {a.ticker: a for a in assets}
        self.tickers = [a.ticker for a in assets]
        self.ticker_idx = {t: i for i, t in enumerate(self.tickers)}
        self.tx_cost_rate = tx_cost_bps / 10_000.0

    def _is_suitable(self, asset: Asset, client: ClientProfile) -> Tuple[bool, str]:
        m = client.mandate
        if asset.ticker in m.excluded_tickers:
            return False, f"Ticker {asset.ticker} is on client exclusion list"
        if not asset.esg_flags.isdisjoint(m.excluded_esg_flags):
            overlap = sorted(asset.esg_flags & m.excluded_esg_flags)
            return False, f"ESG exclusion violation: {overlap}"
        if _TIER_ORDER[asset.min_risk_tier] > _TIER_ORDER[m.risk_tier]:
            return (
                False,
                f"Asset min_risk_tier={asset.min_risk_tier.value} exceeds client={m.risk_tier.value}",
            )
        return True, ""

    def _portfolio_ex_ante_vol(
        self, holdings: Dict[str, float], prices: Dict[str, float], nav: float, cov: np.ndarray
    ) -> float:
        if nav <= 0:
            return 0.0
        w = np.zeros(len(self.tickers), dtype=float)
        for t, shares in holdings.items():
            if t in self.ticker_idx and shares > 0:
                w[self.ticker_idx[t]] = (shares * prices[t]) / nav
        var = float(w @ cov @ w)
        return float(np.sqrt(max(var, 0.0)))

    def gate_orders(
        self,
        day: int,
        cycle_id: str,
        client: ClientProfile,
        portfolio: PortfolioState,
        proposed_orders: List[Order],
        prices: Dict[str, float],
        annual_cov: np.ndarray,
    ) -> Tuple[List[Order], List[AuditEvent]]:
        """Validate, clip, or reject proposed orders against all hard mandate invariants."""
        mandate = client.mandate
        nav = portfolio.nav
        if nav <= 0:
            return [], []

        sim_cash = portfolio.cash
        sim_holdings = dict(portfolio.holdings)
        approved: List[Order] = []
        audits: List[AuditEvent] = []
        cumulative_turnover = 0.0
        max_turnover_usd = mandate.max_daily_turnover * nav

        # Process SELLs first, then BUYs
        ordered = sorted(proposed_orders, key=lambda o: 0 if o.side == OrderSide.SELL else 1)

        for order in ordered:
            if order.ticker not in self.asset_map:
                audits.append(
                    AuditEvent(
                        day=day,
                        cycle_id=cycle_id,
                        client_id=client.client_id,
                        ticker=order.ticker,
                        action=AuditAction.REJECTED,
                        rule_code="RULE_UNKNOWN_ASSET",
                        details=f"Unknown ticker {order.ticker}",
                    )
                )
                continue

            asset = self.asset_map[order.ticker]
            price = prices[order.ticker]
            notional = order.notional_usd

            if order.side == OrderSide.SELL:
                owned_usd = sim_holdings.get(order.ticker, 0.0) * price
                if owned_usd <= 1e-6:
                    audits.append(
                        AuditEvent(
                            day=day,
                            cycle_id=cycle_id,
                            client_id=client.client_id,
                            ticker=order.ticker,
                            action=AuditAction.REJECTED,
                            rule_code="RULE_NO_SHORT_SELLING",
                            details="Cannot sell asset with zero holdings",
                        )
                    )
                    continue

                clipped_reasons: List[str] = []
                if notional > owned_usd:
                    notional = owned_usd
                    clipped_reasons.append("RULE_NO_SHORT_SELLING")

                rem_turnover = max(0.0, max_turnover_usd - cumulative_turnover)
                if notional > rem_turnover:
                    notional = rem_turnover
                    clipped_reasons.append("RULE_MAX_DAILY_TURNOVER")

                if notional < 1.0:
                    audits.append(
                        AuditEvent(
                            day=day,
                            cycle_id=cycle_id,
                            client_id=client.client_id,
                            ticker=order.ticker,
                            action=AuditAction.REJECTED,
                            rule_code="RULE_MAX_DAILY_TURNOVER",
                            details="Daily turnover budget exhausted",
                        )
                    )
                    continue

                shares_sold = notional / price
                sim_holdings[order.ticker] = max(0.0, sim_holdings.get(order.ticker, 0.0) - shares_sold)
                sim_cash += notional * (1.0 - self.tx_cost_rate)
                cumulative_turnover += notional

                action = AuditAction.CLIPPED if clipped_reasons else AuditAction.APPROVED
                rule = ",".join(clipped_reasons) if clipped_reasons else "RULE_PASS"
                approved.append(order.model_copy(update={"notional_usd": notional}))
                audits.append(
                    AuditEvent(
                        day=day,
                        cycle_id=cycle_id,
                        client_id=client.client_id,
                        ticker=order.ticker,
                        action=action,
                        rule_code=rule,
                        details=f"SELL ${notional:,.2f}",
                    )
                )
                continue

            # BUY order checks
            ok, reason = self._is_suitable(asset, client)
            if not ok:
                audits.append(
                    AuditEvent(
                        day=day,
                        cycle_id=cycle_id,
                        client_id=client.client_id,
                        ticker=order.ticker,
                        action=AuditAction.REJECTED,
                        rule_code="RULE_SUITABILITY_OR_ESG",
                        details=reason,
                    )
                )
                continue

            clipped_reasons = []

            # 1. Cash floor & no-leverage check
            min_cash_usd = mandate.min_cash_weight * nav
            max_spendable = max(0.0, (sim_cash - min_cash_usd) / (1.0 + self.tx_cost_rate))
            if notional > max_spendable:
                notional = max_spendable
                clipped_reasons.append("RULE_MIN_CASH_FLOOR")

            # 2. Single-asset concentration cap
            curr_asset_usd = sim_holdings.get(order.ticker, 0.0) * price
            max_asset_room = max(0.0, mandate.max_single_asset_weight * nav - curr_asset_usd)
            if notional > max_asset_room:
                notional = max_asset_room
                clipped_reasons.append("RULE_MAX_ASSET_CONC")

            # 3. Sector concentration cap
            curr_sector_usd = sum(
                sim_holdings.get(t, 0.0) * prices[t]
                for t in self.tickers
                if self.asset_map[t].sector == asset.sector
            )
            max_sector_room = max(0.0, mandate.max_sector_weight * nav - curr_sector_usd)
            if notional > max_sector_room:
                notional = max_sector_room
                clipped_reasons.append("RULE_MAX_SECTOR_CONC")

            # 4. Equity allocation ceiling
            if asset.asset_class == AssetClass.EQUITY:
                curr_eq_usd = sum(
                    sim_holdings.get(t, 0.0) * prices[t]
                    for t in self.tickers
                    if self.asset_map[t].asset_class == AssetClass.EQUITY
                )
                max_eq_room = max(0.0, mandate.max_equity_weight * nav - curr_eq_usd)
                if notional > max_eq_room:
                    notional = max_eq_room
                    clipped_reasons.append("RULE_MAX_EQUITY_CAP")

            # 5. Daily turnover ceiling
            rem_turnover = max(0.0, max_turnover_usd - cumulative_turnover)
            if notional > rem_turnover:
                notional = rem_turnover
                clipped_reasons.append("RULE_MAX_DAILY_TURNOVER")

            if notional < 1.0:
                audits.append(
                    AuditEvent(
                        day=day,
                        cycle_id=cycle_id,
                        client_id=client.client_id,
                        ticker=order.ticker,
                        action=AuditAction.REJECTED,
                        rule_code=clipped_reasons[0] if clipped_reasons else "RULE_DUST",
                        details="Buy order reduced to zero by mandate constraints",
                    )
                )
                continue

            # 6. Ex-ante portfolio volatility ceiling
            cand_holdings = dict(sim_holdings)
            cand_holdings[order.ticker] = cand_holdings.get(order.ticker, 0.0) + notional / price
            ex_ante_vol = self._portfolio_ex_ante_vol(cand_holdings, prices, nav, annual_cov)
            if ex_ante_vol > mandate.max_annualized_vol:
                # Binary search / scale factor to stay under vol limit
                curr_vol = self._portfolio_ex_ante_vol(sim_holdings, prices, nav, annual_cov)
                if curr_vol >= mandate.max_annualized_vol:
                    audits.append(
                        AuditEvent(
                            day=day,
                            cycle_id=cycle_id,
                            client_id=client.client_id,
                            ticker=order.ticker,
                            action=AuditAction.REJECTED,
                            rule_code="RULE_MAX_PORTFOLIO_VOL",
                            details=f"Ex-ante vol {ex_ante_vol:.3f} > limit {mandate.max_annualized_vol:.3f}",
                        )
                    )
                    continue
                lo, hi = 0.0, 1.0
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    test_h = dict(sim_holdings)
                    test_h[order.ticker] = test_h.get(order.ticker, 0.0) + (notional * mid) / price
                    if self._portfolio_ex_ante_vol(test_h, prices, nav, annual_cov) <= mandate.max_annualized_vol:
                        lo = mid
                    else:
                        hi = mid
                notional *= lo
                clipped_reasons.append("RULE_MAX_PORTFOLIO_VOL")
                if notional < 1.0:
                    audits.append(
                        AuditEvent(
                            day=day,
                            cycle_id=cycle_id,
                            client_id=client.client_id,
                            ticker=order.ticker,
                            action=AuditAction.REJECTED,
                            rule_code="RULE_MAX_PORTFOLIO_VOL",
                            details="Buy clipped to zero by volatility ceiling",
                        )
                    )
                    continue

            sim_holdings[order.ticker] = sim_holdings.get(order.ticker, 0.0) + notional / price
            sim_cash -= notional * (1.0 + self.tx_cost_rate)
            cumulative_turnover += notional

            action = AuditAction.CLIPPED if clipped_reasons else AuditAction.APPROVED
            rule = ",".join(clipped_reasons) if clipped_reasons else "RULE_PASS"
            approved.append(order.model_copy(update={"notional_usd": notional}))
            audits.append(
                AuditEvent(
                    day=day,
                    cycle_id=cycle_id,
                    client_id=client.client_id,
                    ticker=order.ticker,
                    action=action,
                    rule_code=rule,
                    details=f"BUY ${notional:,.2f}",
                )
            )

        return approved, audits

    def build_drift_remediation_orders(
        self,
        day: int,
        cycle_id: str,
        client: ClientProfile,
        portfolio: PortfolioState,
        prices: Dict[str, float],
    ) -> List[Order]:
        """Generate mandatory SELL orders if market drift or cash withdrawal breached a limit."""
        mandate = client.mandate
        nav = portfolio.nav
        if nav <= 0:
            return []

        sell_needs: Dict[str, float] = {}

        # 1. Any unsuitable / excluded holdings must be liquidated
        for t, shares in portfolio.holdings.items():
            if shares > 0 and t in self.asset_map:
                ok, _ = self._is_suitable(self.asset_map[t], client)
                if not ok:
                    sell_needs[t] = shares * prices[t]

        # 2. Single-asset concentration drift
        for t, shares in portfolio.holdings.items():
            if shares > 0 and t in self.asset_map:
                val = shares * prices[t]
                excess = val - mandate.max_single_asset_weight * nav
                if excess > 1.0:
                    sell_needs[t] = max(sell_needs.get(t, 0.0), excess)

        # 3. Equity cap drift
        eq_val = sum(
            portfolio.holdings.get(t, 0.0) * prices[t]
            for t in self.tickers
            if self.asset_map[t].asset_class == AssetClass.EQUITY
        )
        eq_excess = eq_val - mandate.max_equity_weight * nav
        if eq_excess > 1.0 and eq_val > 0:
            for t in self.tickers:
                if self.asset_map[t].asset_class == AssetClass.EQUITY:
                    val = portfolio.holdings.get(t, 0.0) * prices[t]
                    if val > 0:
                        prop_sell = eq_excess * (val / eq_val) + 1.0
                        sell_needs[t] = max(sell_needs.get(t, 0.0), min(val, prop_sell))

        # 4. Cash floor drift (e.g. after client withdrawal)
        min_cash_usd = mandate.min_cash_weight * nav
        if portfolio.cash < min_cash_usd - 1e-3:
            cash_deficit = (min_cash_usd - portfolio.cash) * (1.0 + self.tx_cost_rate) + 1.0
            invested_val = sum(
                portfolio.holdings.get(t, 0.0) * prices[t] for t in self.tickers
            )
            if invested_val > 0:
                for t in self.tickers:
                    val = portfolio.holdings.get(t, 0.0) * prices[t]
                    if val > 0:
                        prop_sell = min(val, cash_deficit * (val / invested_val))
                        sell_needs[t] = max(sell_needs.get(t, 0.0), prop_sell)

        return [
            Order(
                cycle_id=cycle_id,
                client_id=client.client_id,
                ticker=t,
                side=OrderSide.SELL,
                notional_usd=amt,
                target_weight=0.0,
                reason="Mandatory compliance drift remediation",
            )
            for t, amt in sell_needs.items()
            if amt >= 1.0
        ]

    def verify_invariants(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        prices: Dict[str, float],
        tol: float = 1e-3,
    ) -> List[str]:
        """Return list of invariant violations for the portfolio (must be empty)."""
        violations: List[str] = []
        mandate = client.mandate
        nav = portfolio.nav

        if portfolio.cash < -tol:
            violations.append(f"NEGATIVE_CASH: {portfolio.cash:.4f}")
        if nav <= 0:
            violations.append(f"NON_POSITIVE_NAV: {nav:.4f}")
            return violations

        w = portfolio.weights(prices)
        weight_sum = sum(w.values())
        if abs(weight_sum - 1.0) > 1e-4:
            violations.append(f"WEIGHT_SUM_MISMATCH: {weight_sum:.6f}")

        if w.get("CASH", 0.0) + tol < mandate.min_cash_weight:
            violations.append(
                f"CASH_BELOW_FLOOR: {w.get('CASH', 0.0):.4f} < {mandate.min_cash_weight:.4f}"
            )

        eq_weight = sum(
            w.get(t, 0.0)
            for t in self.tickers
            if self.asset_map[t].asset_class == AssetClass.EQUITY
        )
        if eq_weight - tol > mandate.max_equity_weight:
            violations.append(
                f"EQUITY_ABOVE_CAP: {eq_weight:.4f} > {mandate.max_equity_weight:.4f}"
            )

        for t, wt in w.items():
            if t == "CASH":
                continue
            asset = self.asset_map[t]
            ok, reason = self._is_suitable(asset, client)
            if not ok and wt > tol:
                violations.append(f"UNSUITABLE_HOLDING_{t}: {reason}")
            if wt - tol > mandate.max_single_asset_weight:
                violations.append(
                    f"SINGLE_ASSET_CAP_{t}: {wt:.4f} > {mandate.max_single_asset_weight:.4f}"
                )

        return violations
