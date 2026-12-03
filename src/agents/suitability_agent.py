"""Agent 2: Client Suitability & Risk-Budget Profiling Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np

from src.agents.regime_analyst import RegimeEstimate
from src.models.domain import Asset, ClientProfile, MarketRegime, PortfolioState, RiskTier


_TIER_ORDER = {
    RiskTier.CONSERVATIVE: 0,
    RiskTier.MODERATE: 1,
    RiskTier.GROWTH: 2,
    RiskTier.AGGRESSIVE: 3,
}

_BASE_RISK_AVERSION = {
    RiskTier.CONSERVATIVE: 10.0,
    RiskTier.MODERATE: 5.5,
    RiskTier.GROWTH: 3.0,
    RiskTier.AGGRESSIVE: 1.6,
}


@dataclass(frozen=True)
class SuitabilityAssessment:
    """Dynamic risk budget and asset eligibility mask for a client account."""

    client_id: str
    eligible_mask: np.ndarray
    effective_risk_aversion: float
    effective_max_equity: float
    target_cash_weight: float
    drawdown_throttle_active: bool


class ClientSuitabilityAgent:
    """Evaluates per-client suitability, ESG exclusions, and dynamic drawdown risk budgets."""

    def __init__(self, assets: List[Asset]) -> None:
        self.assets = assets
        self.n_assets = len(assets)

    def is_asset_suitable(self, asset: Asset, client: ClientProfile) -> bool:
        """Deterministic check of ESG flags, ticker exclusions, and risk-tier suitability."""
        mandate = client.mandate
        if asset.ticker in mandate.excluded_tickers:
            return False
        if not asset.esg_flags.isdisjoint(mandate.excluded_esg_flags):
            return False
        if _TIER_ORDER[asset.min_risk_tier] > _TIER_ORDER[mandate.risk_tier]:
            return False
        return True

    def assess(
        self,
        client: ClientProfile,
        portfolio: PortfolioState,
        regime_est: RegimeEstimate,
    ) -> SuitabilityAssessment:
        """Compute eligible asset mask and regime/drawdown-adjusted risk budget."""
        mandate = client.mandate
        eligible = np.array(
            [self.is_asset_suitable(a, client) for a in self.assets],
            dtype=bool,
        )

        gamma = _BASE_RISK_AVERSION[mandate.risk_tier]
        max_eq = mandate.max_equity_weight
        target_cash = mandate.min_cash_weight + 0.01  # 1% operational buffer above hard floor

        # Age & horizon adjustment
        if client.horizon_years <= 5:
            gamma *= 1.20
            max_eq = min(max_eq, 0.50)

        # Crisis regime defensive tilt
        if regime_est.inferred_regime == MarketRegime.HIGH_VOL_CRISIS:
            gamma *= 1.50
            max_eq = max_eq * 0.75
            target_cash = min(0.25, mandate.min_cash_weight + 0.04)

        # Drawdown protection throttle: tighten risk budget if drawdown > 60% of limit
        dd_throttle = False
        if portfolio.realized_drawdown >= 0.60 * mandate.max_drawdown_limit:
            dd_throttle = True
            gamma *= 1.80
            max_eq = max_eq * 0.65
            target_cash = min(0.30, mandate.min_cash_weight + 0.06)

        return SuitabilityAssessment(
            client_id=client.client_id,
            eligible_mask=eligible,
            effective_risk_aversion=gamma,
            effective_max_equity=max_eq,
            target_cash_weight=target_cash,
            drawdown_throttle_active=dd_throttle,
        )
