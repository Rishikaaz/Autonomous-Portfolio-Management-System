"""Agent 1: Market Regime & Macro Analyst Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from src.models.domain import Asset, AssetClass, MarketRegime, MarketSnapshot


@dataclass(frozen=True)
class RegimeEstimate:
    """Observable-only macro & covariance estimate produced by RegimeAnalystAgent."""

    day: int
    inferred_regime: MarketRegime
    annual_mu: np.ndarray
    annual_cov: np.ndarray
    equity_ann_vol: float
    risk_free_annual: float


class MarketRegimeAnalystAgent:
    """Estimates shrunk covariance and infers market regime from observable returns."""

    def __init__(
        self,
        assets: List[Asset],
        lookback: int = 60,
        shrinkage: float = 0.25,
    ) -> None:
        self.assets = assets
        self.tickers = [a.ticker for a in assets]
        self.n_assets = len(assets)
        self.lookback = lookback
        self.shrinkage = shrinkage
        self._return_history: List[np.ndarray] = []
        self._equity_idx = [i for i, a in enumerate(assets) if a.asset_class == AssetClass.EQUITY]
        self._bond_idx = [
            i
            for i, a in enumerate(assets)
            if a.asset_class == AssetClass.FIXED_INCOME and a.ticker != "SGOV"
        ]
        self._base_mu = np.array([a.annual_mu_base for a in assets], dtype=float)
        self._base_vol = np.array([a.annual_vol_base for a in assets], dtype=float)

    def observe(self, snapshot: MarketSnapshot) -> RegimeEstimate:
        """Ingest day's market snapshot and emit updated regime & covariance estimate."""
        ret_vec = np.array([snapshot.daily_returns[t] for t in self.tickers], dtype=float)
        if snapshot.day > 0:
            self._return_history.append(ret_vec)
            if len(self._return_history) > self.lookback:
                self._return_history.pop(0)

        if len(self._return_history) < 15:
            cov_ann = np.diag(self._base_vol ** 2)
            return RegimeEstimate(
                day=snapshot.day,
                inferred_regime=MarketRegime.SIDEWAYS_NORMAL,
                annual_mu=self._base_mu.copy(),
                annual_cov=cov_ann,
                equity_ann_vol=0.16,
                risk_free_annual=snapshot.risk_free_rate_annual,
            )

        mat = np.vstack(self._return_history)
        sample_cov = np.cov(mat, rowvar=False, ddof=1) * 252.0
        diag_cov = np.diag(np.diag(sample_cov))
        shrunk_cov = (1.0 - self.shrinkage) * sample_cov + self.shrinkage * diag_cov
        # Floor eigenvalues for numerical stability
        shrunk_cov = 0.5 * (shrunk_cov + shrunk_cov.T) + np.eye(self.n_assets) * 1e-5

        eq_vol = float(np.sqrt(np.mean(np.diag(shrunk_cov)[self._equity_idx])))
        eq_ret_20 = float(np.mean(mat[-min(20, len(mat)) :, self._equity_idx]) * 252.0)
        bond_ret_20 = float(np.mean(mat[-min(20, len(mat)) :, self._bond_idx]) * 252.0)

        if eq_vol > 0.25 or eq_ret_20 < -0.15:
            regime = MarketRegime.HIGH_VOL_CRISIS
            mu_adj = self._base_mu.copy()
            mu_adj[self._equity_idx] *= 0.45
        elif bond_ret_20 < -0.02 and snapshot.risk_free_rate_annual >= 0.05:
            regime = MarketRegime.RATE_HIKE_INFLATION
            mu_adj = self._base_mu.copy()
            mu_adj[self._bond_idx] *= 0.40
        elif eq_vol < 0.15 and eq_ret_20 > 0.06:
            regime = MarketRegime.BULL_LOW_VOL
            mu_adj = self._base_mu * 1.10
        else:
            regime = MarketRegime.SIDEWAYS_NORMAL
            mu_adj = self._base_mu.copy()

        return RegimeEstimate(
            day=snapshot.day,
            inferred_regime=regime,
            annual_mu=mu_adj,
            annual_cov=shrunk_cov,
            equity_ann_vol=eq_vol,
            risk_free_annual=snapshot.risk_free_rate_annual,
        )
