"""Unit tests for domain models, market simulator, and quantitative math."""

import numpy as np
import pytest
from pydantic import ValidationError

from src.agents import MarketRegimeAnalystAgent
from src.market import DEFAULT_ASSET_UNIVERSE, MarketSimulator
from src.models.domain import ClientMandate, RiskTier
from src.simulation.engine import compute_twr_metrics


def test_mandate_forbids_leverage() -> None:
    with pytest.raises(ValidationError):
        ClientMandate(
            risk_tier=RiskTier.AGGRESSIVE,
            max_equity_weight=0.90,
            min_cash_weight=0.02,
            max_single_asset_weight=0.30,
            max_sector_weight=0.50,
            max_annualized_vol=0.25,
            max_drawdown_limit=0.35,
            allow_leverage=True,
        )


def test_market_simulator_deterministic_and_bounded() -> None:
    sim1 = MarketSimulator(seed=7).generate(n_days=60)
    sim2 = MarketSimulator(seed=7).generate(n_days=60)
    assert len(sim1) == 61
    assert sim1[30].prices == sim2[30].prices
    for snap in sim1:
        for price in snap.prices.values():
            assert price > 0.0


def test_regime_analyst_covariance_is_psd() -> None:
    analyst = MarketRegimeAnalystAgent(DEFAULT_ASSET_UNIVERSE, lookback=30)
    snaps = MarketSimulator(seed=11).generate(n_days=40)
    est = None
    for s in snaps:
        est = analyst.observe(s)
    assert est is not None
    eigvals = np.linalg.eigvalsh(est.annual_cov)
    assert np.all(eigvals > 0.0)


def test_twr_strips_external_cashflows() -> None:
    # Portfolio grows 0% organically, but receives a +$50,000 deposit on day 1
    nav = np.array([100_000.0, 150_000.0, 150_000.0])
    cf = np.array([0.0, 50_000.0, 0.0])
    metrics = compute_twr_metrics(nav, cf)
    assert abs(metrics["twr_total_return"]) < 1e-9
