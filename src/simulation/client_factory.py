"""Factory generating 50 distinct client accounts across risk tiers and mandates."""

from __future__ import annotations

from typing import List
import numpy as np

from src.models.domain import ClientMandate, ClientProfile, RiskTier


_TIER_PARAMS = {
    RiskTier.CONSERVATIVE: dict(
        max_equity_weight=0.30,
        min_cash_weight=0.08,
        max_single_asset_weight=0.25,
        max_sector_weight=0.40,
        max_annualized_vol=0.08,
        max_drawdown_limit=0.10,
    ),
    RiskTier.MODERATE: dict(
        max_equity_weight=0.55,
        min_cash_weight=0.05,
        max_single_asset_weight=0.25,
        max_sector_weight=0.40,
        max_annualized_vol=0.13,
        max_drawdown_limit=0.16,
    ),
    RiskTier.GROWTH: dict(
        max_equity_weight=0.75,
        min_cash_weight=0.03,
        max_single_asset_weight=0.28,
        max_sector_weight=0.45,
        max_annualized_vol=0.18,
        max_drawdown_limit=0.25,
    ),
    RiskTier.AGGRESSIVE: dict(
        max_equity_weight=0.92,
        min_cash_weight=0.02,
        max_single_asset_weight=0.30,
        max_sector_weight=0.50,
        max_annualized_vol=0.24,
        max_drawdown_limit=0.35,
    ),
}


def generate_50_clients(n_clients: int = 50, seed: int = 101) -> List[ClientProfile]:
    """Generate n_clients distinct client profiles with realistic mandates."""
    rng = np.random.default_rng(seed)
    tiers = [
        RiskTier.CONSERVATIVE,
        RiskTier.MODERATE,
        RiskTier.GROWTH,
        RiskTier.AGGRESSIVE,
    ]
    tier_probs = [0.24, 0.32, 0.28, 0.16]
    clients: List[ClientProfile] = []

    for i in range(1, n_clients + 1):
        tier = RiskTier(rng.choice([t.value for t in tiers], p=tier_probs))
        params = dict(_TIER_PARAMS[tier])

        if tier == RiskTier.CONSERVATIVE:
            age = int(rng.integers(58, 79))
            horizon = int(rng.integers(2, 10))
            monthly_cf = float(-rng.uniform(500, 3000))  # Retiree drawdowns
        elif tier == RiskTier.MODERATE:
            age = int(rng.integers(40, 65))
            horizon = int(rng.integers(6, 20))
            monthly_cf = float(rng.uniform(-500, 2500))
        elif tier == RiskTier.GROWTH:
            age = int(rng.integers(28, 50))
            horizon = int(rng.integers(12, 30))
            monthly_cf = float(rng.uniform(500, 4000))
        else:
            age = int(rng.integers(22, 40))
            horizon = int(rng.integers(15, 38))
            monthly_cf = float(rng.uniform(1000, 5000))

        initial_aum = float(np.round(rng.uniform(75_000, 2_500_000), -2))
        # Ensure withdrawals never exceed 0.4% of AUM per month
        if monthly_cf < 0:
            monthly_cf = max(monthly_cf, -0.004 * initial_aum)

        esg_flags = set()
        if rng.random() < 0.40:
            esg_flags.add("FOSSIL_FUEL")
        if rng.random() < 0.35:
            esg_flags.add("WEAPONS")

        excluded_tickers = set()
        if rng.random() < 0.15:
            excluded_tickers.add("HYG")

        mandate = ClientMandate(
            risk_tier=tier,
            max_equity_weight=params["max_equity_weight"],
            min_cash_weight=params["min_cash_weight"],
            max_single_asset_weight=params["max_single_asset_weight"],
            max_sector_weight=params["max_sector_weight"],
            max_annualized_vol=params["max_annualized_vol"],
            max_drawdown_limit=params["max_drawdown_limit"],
            excluded_esg_flags=frozenset(esg_flags),
            excluded_tickers=frozenset(excluded_tickers),
            tax_loss_harvesting=(i % 3 == 0),
        )

        clients.append(
            ClientProfile(
                client_id=f"CL-{i:03d}",
                name=f"Client Account {i:03d} ({tier.value.title()})",
                age=age,
                horizon_years=horizon,
                initial_aum=initial_aum,
                monthly_cashflow=round(monthly_cf, 2),
                mandate=mandate,
            )
        )

    return clients
