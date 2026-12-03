"""Agent 3: Portfolio Strategist (Constrained Optimizer) Agent."""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from src.agents.regime_analyst import RegimeEstimate
from src.agents.suitability_agent import SuitabilityAssessment
from src.models.domain import Asset, AssetClass, ClientProfile, Order, OrderSide, PortfolioState


class PortfolioStrategistAgent:
    """Computes constrained mean-variance target weights via projected gradient ascent."""

    def __init__(
        self,
        assets: List[Asset],
        deadband: float = 0.02,
        turnover_penalty: float = 0.10,
        rebalance_interval_days: int = 10,
    ) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.n_assets = len(assets)
        self.deadband = deadband
        self.turnover_penalty = turnover_penalty
        self.rebalance_interval_days = rebalance_interval_days
        self._equity_mask = np.array(
            [a.asset_class == AssetClass.EQUITY for a in assets], dtype=bool
        )
        self._sectors = sorted({a.sector for a in assets})
        self._sector_masks = {
            s: np.array([a.sector == s for a in assets], dtype=bool) for s in self._sectors
        }

    def _project_constraints(
        self,
        w: np.ndarray,
        eligible: np.ndarray,
        investable_budget: float,
        max_single: float,
        max_equity: float,
        max_sector: float,
    ) -> np.ndarray:
        """Project weight vector onto eligibility, box, equity, sector, and budget constraints."""
        w = np.where(eligible, np.clip(w, 0.0, max_single), 0.0)

        for _ in range(6):
            # Equity cap
            eq_sum = float(np.sum(w[self._equity_mask]))
            if eq_sum > max_equity > 0:
                w[self._equity_mask] *= max_equity / eq_sum

            # Sector caps
            for s_mask in self._sector_masks.values():
                s_sum = float(np.sum(w[s_mask]))
                if s_sum > max_sector > 0:
                    w[s_mask] *= max_sector / s_sum

            # Re-scale remaining room to hit investable_budget without violating caps
            total = float(np.sum(w))
            if total > 1e-9:
                diff = investable_budget - total
                if abs(diff) < 1e-6:
                    break
                if diff < 0:
                    w *= investable_budget / total
                else:
                    # Add proportionally to non-capped eligible assets
                    headroom = np.where(eligible, np.maximum(0.0, max_single - w), 0.0)
                    h_sum = float(np.sum(headroom))
                    if h_sum > 1e-9:
                        w += headroom * min(1.0, diff / h_sum)
            else:
                break

        return np.where(eligible, np.clip(w, 0.0, max_single), 0.0)

    def optimize_target_weights(
        self,
        client: ClientProfile,
        current_weights: np.ndarray,
        regime_est: RegimeEstimate,
        suitability: SuitabilityAssessment,
    ) -> np.ndarray:
        """Solve constrained utility maximization via fast projected gradient ascent."""
        mandate = client.mandate
        investable_budget = max(0.0, 1.0 - suitability.target_cash_weight)
        eligible = suitability.eligible_mask

        if investable_budget <= 1e-6 or not np.any(eligible):
            return np.zeros(self.n_assets, dtype=float)

        mu = regime_est.annual_mu
        cov = regime_est.annual_cov
        gamma = suitability.effective_risk_aversion
        tau = self.turnover_penalty

        # Start from current feasible weights or uniform
        w = np.where(eligible, np.maximum(current_weights, 0.0), 0.0)
        if float(np.sum(w)) < 1e-6:
            w[eligible] = investable_budget / float(np.sum(eligible))
        w = self._project_constraints(
            w,
            eligible,
            investable_budget,
            mandate.max_single_asset_weight,
            suitability.effective_max_equity,
            mandate.max_sector_weight,
        )

        # Lipschitz-safe step size from max eigenvalue / trace bound
        lip = gamma * float(np.trace(cov)) + 2.0 * tau + 1.0
        step = 1.0 / lip

        for _ in range(25):
            grad = mu - gamma * (cov @ w) - 2.0 * tau * (w - current_weights)
            w_next = self._project_constraints(
                w + step * grad,
                eligible,
                investable_budget,
                mandate.max_single_asset_weight,
                suitability.effective_max_equity,
                mandate.max_sector_weight,
            )
            if float(np.max(np.abs(w_next - w))) < 1e-4:
                w = w_next
                break
            w = w_next

        return w

    def propose_orders(
        self,
        day: int,
        cycle_id: str,
        client: ClientProfile,
        portfolio: PortfolioState,
        prices: Dict[str, float],
        regime_est: RegimeEstimate,
        suitability: SuitabilityAssessment,
        force_rebalance: bool = False,
    ) -> List[Order]:
        """Generate proposed BUY/SELL orders respecting deadband and rebalance cadence."""
        if not force_rebalance and day > 1 and (day % self.rebalance_interval_days != 0):
            return []

        nav = portfolio.nav
        if nav <= 0:
            return []

        w_dict = portfolio.weights(prices)
        w_curr = np.array([w_dict.get(t, 0.0) for t in self.tickers], dtype=float)
        w_target = self.optimize_target_weights(client, w_curr, regime_est, suitability)

        max_diff = float(np.max(np.abs(w_target - w_curr)))
        if not force_rebalance and day > 1 and max_diff < self.deadband:
            return []

        sells: List[Order] = []
        buys: List[Order] = []

        for idx, ticker in enumerate(self.tickers):
            diff_w = float(w_target[idx] - w_curr[idx])
            notional = abs(diff_w) * nav
            if notional < 25.0:  # Ignore dust orders under $25
                continue
            if diff_w < 0:
                sells.append(
                    Order(
                        cycle_id=cycle_id,
                        client_id=client.client_id,
                        ticker=ticker,
                        side=OrderSide.SELL,
                        notional_usd=notional,
                        target_weight=float(w_target[idx]),
                        reason="Rebalance trim",
                    )
                )
            else:
                buys.append(
                    Order(
                        cycle_id=cycle_id,
                        client_id=client.client_id,
                        ticker=ticker,
                        side=OrderSide.BUY,
                        notional_usd=notional,
                        target_weight=float(w_target[idx]),
                        reason="Rebalance allocate",
                    )
                )

        # Always emit SELLs before BUYs so freed cash is available
        return sells + buys
