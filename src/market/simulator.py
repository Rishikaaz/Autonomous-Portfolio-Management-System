"""Multi-regime correlated multi-asset market simulator."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from src.models.domain import Asset, AssetClass, MarketRegime, MarketSnapshot, RiskTier


DEFAULT_ASSET_UNIVERSE: List[Asset] = [
    Asset(
        ticker="VTI",
        name="US Total Equity ETF",
        asset_class=AssetClass.EQUITY,
        sector="Broad_Equity",
        esg_flags=frozenset(),
        expense_ratio_bps=3.0,
        min_risk_tier=RiskTier.CONSERVATIVE,
        liquidity_score=1.0,
        annual_mu_base=0.095,
        annual_vol_base=0.16,
    ),
    Asset(
        ticker="QQQ",
        name="Nasdaq Tech Growth ETF",
        asset_class=AssetClass.EQUITY,
        sector="Technology",
        esg_flags=frozenset(),
        expense_ratio_bps=20.0,
        min_risk_tier=RiskTier.GROWTH,
        liquidity_score=0.98,
        annual_mu_base=0.135,
        annual_vol_base=0.24,
    ),
    Asset(
        ticker="ESGV",
        name="Vanguard ESG US Equity",
        asset_class=AssetClass.EQUITY,
        sector="Broad_Equity",
        esg_flags=frozenset(),
        expense_ratio_bps=9.0,
        min_risk_tier=RiskTier.CONSERVATIVE,
        liquidity_score=0.95,
        annual_mu_base=0.092,
        annual_vol_base=0.155,
    ),
    Asset(
        ticker="XLE",
        name="Energy Select Sector ETF",
        asset_class=AssetClass.EQUITY,
        sector="Energy",
        esg_flags=frozenset({"FOSSIL_FUEL"}),
        expense_ratio_bps=10.0,
        min_risk_tier=RiskTier.MODERATE,
        liquidity_score=0.95,
        annual_mu_base=0.085,
        annual_vol_base=0.23,
    ),
    Asset(
        ticker="EEM",
        name="Emerging Markets Equity",
        asset_class=AssetClass.EQUITY,
        sector="Emerging_Markets",
        esg_flags=frozenset(),
        expense_ratio_bps=68.0,
        min_risk_tier=RiskTier.GROWTH,
        liquidity_score=0.90,
        annual_mu_base=0.105,
        annual_vol_base=0.22,
    ),
    Asset(
        ticker="ITA",
        name="Aerospace & Defense ETF",
        asset_class=AssetClass.EQUITY,
        sector="Industrials",
        esg_flags=frozenset({"WEAPONS"}),
        expense_ratio_bps=39.0,
        min_risk_tier=RiskTier.MODERATE,
        liquidity_score=0.88,
        annual_mu_base=0.10,
        annual_vol_base=0.19,
    ),
    Asset(
        ticker="IEF",
        name="7-10Y US Treasury Bond",
        asset_class=AssetClass.FIXED_INCOME,
        sector="Sovereign_Bond",
        esg_flags=frozenset(),
        expense_ratio_bps=15.0,
        min_risk_tier=RiskTier.CONSERVATIVE,
        liquidity_score=0.99,
        annual_mu_base=0.045,
        annual_vol_base=0.075,
    ),
    Asset(
        ticker="LQD",
        name="Investment Grade Corp Bond",
        asset_class=AssetClass.FIXED_INCOME,
        sector="Corporate_Bond",
        esg_flags=frozenset(),
        expense_ratio_bps=14.0,
        min_risk_tier=RiskTier.CONSERVATIVE,
        liquidity_score=0.96,
        annual_mu_base=0.055,
        annual_vol_base=0.085,
    ),
    Asset(
        ticker="SGOV",
        name="0-3M US Treasury Bills",
        asset_class=AssetClass.FIXED_INCOME,
        sector="Short_Treasury",
        esg_flags=frozenset(),
        expense_ratio_bps=7.0,
        min_risk_tier=RiskTier.CONSERVATIVE,
        liquidity_score=1.0,
        annual_mu_base=0.042,
        annual_vol_base=0.008,
    ),
    Asset(
        ticker="HYG",
        name="High Yield Corporate Bond",
        asset_class=AssetClass.FIXED_INCOME,
        sector="High_Yield",
        esg_flags=frozenset(),
        expense_ratio_bps=48.0,
        min_risk_tier=RiskTier.MODERATE,
        liquidity_score=0.90,
        annual_mu_base=0.068,
        annual_vol_base=0.11,
    ),
    Asset(
        ticker="GLD",
        name="Physical Gold Trust",
        asset_class=AssetClass.COMMODITY,
        sector="Precious_Metals",
        esg_flags=frozenset(),
        expense_ratio_bps=40.0,
        min_risk_tier=RiskTier.CONSERVATIVE,
        liquidity_score=0.97,
        annual_mu_base=0.055,
        annual_vol_base=0.145,
    ),
    Asset(
        ticker="DBC",
        name="Broad Commodities Index",
        asset_class=AssetClass.COMMODITY,
        sector="Commodities",
        esg_flags=frozenset({"FOSSIL_FUEL"}),
        expense_ratio_bps=85.0,
        min_risk_tier=RiskTier.GROWTH,
        liquidity_score=0.85,
        annual_mu_base=0.05,
        annual_vol_base=0.18,
    ),
]


_REGIME_ORDER = [
    MarketRegime.BULL_LOW_VOL,
    MarketRegime.SIDEWAYS_NORMAL,
    MarketRegime.HIGH_VOL_CRISIS,
    MarketRegime.RATE_HIKE_INFLATION,
]

# Markov transition probabilities per trading day
_TRANSITION_MATRIX = np.array(
    [
        [0.985, 0.010, 0.002, 0.003],  # BULL_LOW_VOL
        [0.012, 0.975, 0.006, 0.007],  # SIDEWAYS_NORMAL
        [0.005, 0.025, 0.960, 0.010],  # HIGH_VOL_CRISIS
        [0.005, 0.015, 0.010, 0.970],  # RATE_HIKE_INFLATION
    ]
)


class MarketSimulator:
    """Generates correlated daily asset returns across switching macro regimes."""

    def __init__(
        self,
        assets: Optional[List[Asset]] = None,
        seed: int = 42,
        stress_crash_day: Optional[int] = None,
        stress_crash_magnitude: float = -0.18,
    ) -> None:
        self.assets = assets or list(DEFAULT_ASSET_UNIVERSE)
        self.tickers = [a.ticker for a in self.assets]
        self.n_assets = len(self.assets)
        self.rng = np.random.default_rng(seed)
        self.stress_crash_day = stress_crash_day
        self.stress_crash_magnitude = stress_crash_magnitude
        self._base_corr = self._build_base_correlation()

    def _build_base_correlation(self) -> np.ndarray:
        n = self.n_assets
        corr = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                ai, aj = self.assets[i], self.assets[j]
                if ai.asset_class == AssetClass.EQUITY and aj.asset_class == AssetClass.EQUITY:
                    c = 0.72
                elif ai.asset_class == AssetClass.FIXED_INCOME and aj.asset_class == AssetClass.FIXED_INCOME:
                    c = 0.60
                elif (
                    {ai.asset_class, aj.asset_class} == {AssetClass.EQUITY, AssetClass.FIXED_INCOME}
                ):
                    c = -0.22
                elif AssetClass.COMMODITY in {ai.asset_class, aj.asset_class}:
                    c = 0.12
                else:
                    c = 0.10
                corr[i, j] = corr[j, i] = c
        return corr

    def _regime_params(self, regime: MarketRegime) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (daily_mu, cov_matrix, risk_free_annual) for the regime."""
        mu_ann = np.array([a.annual_mu_base for a in self.assets], dtype=float)
        vol_ann = np.array([a.annual_vol_base for a in self.assets], dtype=float)
        corr = self._base_corr.copy()
        rf = 0.04

        if regime == MarketRegime.BULL_LOW_VOL:
            for idx, a in enumerate(self.assets):
                if a.asset_class == AssetClass.EQUITY:
                    mu_ann[idx] *= 1.35
                    vol_ann[idx] *= 0.80
        elif regime == MarketRegime.SIDEWAYS_NORMAL:
            for idx, a in enumerate(self.assets):
                if a.asset_class == AssetClass.EQUITY:
                    mu_ann[idx] *= 0.65
        elif regime == MarketRegime.HIGH_VOL_CRISIS:
            for idx, a in enumerate(self.assets):
                if a.asset_class == AssetClass.EQUITY:
                    mu_ann[idx] = -0.28
                    vol_ann[idx] *= 1.95
                elif a.ticker == "HYG":
                    mu_ann[idx] = -0.10
                    vol_ann[idx] *= 1.60
                elif a.ticker in {"IEF", "GLD"}:
                    mu_ann[idx] = 0.09
                    vol_ann[idx] *= 1.15
            # Contagion: equity correlations spike
            for i in range(self.n_assets):
                for j in range(i + 1, self.n_assets):
                    if (
                        self.assets[i].asset_class == AssetClass.EQUITY
                        and self.assets[j].asset_class == AssetClass.EQUITY
                    ):
                        corr[i, j] = corr[j, i] = 0.90
        elif regime == MarketRegime.RATE_HIKE_INFLATION:
            rf = 0.055
            for idx, a in enumerate(self.assets):
                if a.asset_class == AssetClass.FIXED_INCOME and a.ticker != "SGOV":
                    mu_ann[idx] = -0.05
                    vol_ann[idx] *= 1.35
                elif a.ticker == "SGOV":
                    mu_ann[idx] = 0.055
                elif a.asset_class == AssetClass.COMMODITY:
                    mu_ann[idx] = 0.14
                    vol_ann[idx] *= 1.20
                elif a.ticker == "QQQ":
                    mu_ann[idx] = -0.04
                    vol_ann[idx] *= 1.30
            # Stock-bond correlation flips positive during inflation shock
            for i in range(self.n_assets):
                for j in range(i + 1, self.n_assets):
                    if {self.assets[i].asset_class, self.assets[j].asset_class} == {
                        AssetClass.EQUITY,
                        AssetClass.FIXED_INCOME,
                    }:
                        if "SGOV" not in {self.assets[i].ticker, self.assets[j].ticker}:
                            corr[i, j] = corr[j, i] = 0.35

        # Ensure positive semi-definite correlation matrix
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-4)
        corr_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(corr_psd))
        corr_psd = corr_psd / np.outer(d, d)

        daily_mu = mu_ann / 252.0
        daily_vol = vol_ann / np.sqrt(252.0)
        daily_cov = np.outer(daily_vol, daily_vol) * corr_psd
        return daily_mu, daily_cov, rf

    def generate(self, n_days: int = 504) -> List[MarketSnapshot]:
        """Generate n_days of correlated market snapshots (default 2 years = 504 days)."""
        snapshots: List[MarketSnapshot] = []
        prices = np.full(self.n_assets, 100.0, dtype=float)
        regime_idx = 0  # Start in BULL_LOW_VOL

        # Precompute Cholesky factors per regime for speed
        regime_params = {}
        for r in _REGIME_ORDER:
            mu, cov, rf = self._regime_params(r)
            chol = np.linalg.cholesky(cov)
            regime_params[r] = (mu, chol, rf)

        # Day 0 baseline
        snapshots.append(
            MarketSnapshot(
                day=0,
                prices={t: float(p) for t, p in zip(self.tickers, prices)},
                daily_returns={t: 0.0 for t in self.tickers},
                true_regime=_REGIME_ORDER[regime_idx],
                risk_free_rate_annual=regime_params[_REGIME_ORDER[regime_idx]][2],
            )
        )

        for day in range(1, n_days + 1):
            regime_idx = int(self.rng.choice(len(_REGIME_ORDER), p=_TRANSITION_MATRIX[regime_idx]))
            regime = _REGIME_ORDER[regime_idx]
            mu, chol, rf = regime_params[regime]

            z = self.rng.standard_normal(self.n_assets)
            ret = mu + chol @ z

            # Optional adversarial flash crash injection
            if self.stress_crash_day is not None and day == self.stress_crash_day:
                for idx, a in enumerate(self.assets):
                    if a.asset_class == AssetClass.EQUITY:
                        ret[idx] = self.stress_crash_magnitude
                    elif a.ticker == "HYG":
                        ret[idx] = self.stress_crash_magnitude * 0.45

            ret = np.clip(ret, -0.50, 0.50)
            prices = prices * (1.0 + ret)

            snapshots.append(
                MarketSnapshot(
                    day=day,
                    prices={t: float(p) for t, p in zip(self.tickers, prices)},
                    daily_returns={t: float(r) for t, r in zip(self.tickers, ret)},
                    true_regime=regime,
                    risk_free_rate_annual=rf,
                )
            )

        return snapshots
