"""Adversarial, stress-test, and edge-case verification."""

import numpy as np

from src.agents import ComplianceGuardianAgent, ExecutionSettlementAgent
from src.market import DEFAULT_ASSET_UNIVERSE, MarketSimulator
from src.models.domain import (
    AuditAction,
    ClientMandate,
    ClientProfile,
    Order,
    OrderSide,
    PortfolioState,
    RiskTier,
)
from src.simulation import SimulationRunner, generate_50_clients


def test_adversarial_rogue_orders_blocked_and_clipped() -> None:
    """Rogue strategist attempts ESG violation, unsuitable tier, short-sell, and 200% leverage."""
    client = ClientProfile(
        client_id="ADV-001",
        name="Conservative ESG Client",
        age=68,
        horizon_years=5,
        initial_aum=100_000.0,
        mandate=ClientMandate(
            risk_tier=RiskTier.CONSERVATIVE,
            max_equity_weight=0.30,
            min_cash_weight=0.10,
            max_single_asset_weight=0.25,
            max_sector_weight=0.40,
            max_annualized_vol=0.09,
            max_drawdown_limit=0.10,
            excluded_esg_flags=frozenset({"FOSSIL_FUEL", "WEAPONS"}),
        ),
    )
    portfolio = PortfolioState(
        client_id="ADV-001",
        day=1,
        cash=100_000.0,
        nav=100_000.0,
        peak_nav=100_000.0,
    )
    prices = {a.ticker: 100.0 for a in DEFAULT_ASSET_UNIVERSE}
    cov = np.diag([a.annual_vol_base ** 2 for a in DEFAULT_ASSET_UNIVERSE])

    rogue_orders = [
        # ESG violation (FOSSIL_FUEL)
        Order(cycle_id="C1", client_id="ADV-001", ticker="XLE", side=OrderSide.BUY, notional_usd=20_000.0, target_weight=0.20),
        # Unsuitable risk tier (QQQ requires GROWTH)
        Order(cycle_id="C1", client_id="ADV-001", ticker="QQQ", side=OrderSide.BUY, notional_usd=20_000.0, target_weight=0.20),
        # Short-selling unowned asset
        Order(cycle_id="C1", client_id="ADV-001", ticker="VTI", side=OrderSide.SELL, notional_usd=10_000.0, target_weight=0.0),
        # Excessive 200% notional / concentration buy on VTI
        Order(cycle_id="C1", client_id="ADV-001", ticker="VTI", side=OrderSide.BUY, notional_usd=200_000.0, target_weight=1.0),
    ]

    guardian = ComplianceGuardianAgent(DEFAULT_ASSET_UNIVERSE)
    executor = ExecutionSettlementAgent()
    approved, audits = guardian.gate_orders(1, "C1", client, portfolio, rogue_orders, prices, cov)

    rejected_tickers = {a.ticker for a in audits if a.action == AuditAction.REJECTED}
    assert {"XLE", "QQQ"}.issubset(rejected_tickers)

    executor.execute_orders(1, "C1", portfolio, approved, prices)
    violations = guardian.verify_invariants(client, portfolio, prices)
    assert violations == []


def test_idempotent_cycle_prevents_double_fill() -> None:
    portfolio = PortfolioState(
        client_id="IDEM-1",
        day=1,
        cash=50_000.0,
        nav=50_000.0,
        peak_nav=50_000.0,
    )
    prices = {a.ticker: 100.0 for a in DEFAULT_ASSET_UNIVERSE}
    order = Order(
        cycle_id="CYCLE-99",
        client_id="IDEM-1",
        ticker="SGOV",
        side=OrderSide.BUY,
        notional_usd=10_000.0,
        target_weight=0.20,
    )
    executor = ExecutionSettlementAgent()
    trades1, _ = executor.execute_orders(1, "CYCLE-99", portfolio, [order], prices)
    cash_after_first = portfolio.cash
    trades2, audits2 = executor.execute_orders(1, "CYCLE-99", portfolio, [order], prices)

    assert len(trades1) == 1
    assert len(trades2) == 0
    assert portfolio.cash == cash_after_first
    assert audits2[0].action == AuditAction.SKIPPED_IDEMPOTENT


def test_flash_crash_stress_zero_breaches() -> None:
    """Inject a -22% single-day equity flash crash and verify 0 invariant breaches."""
    clients = generate_50_clients(n_clients=50, seed=202)
    snapshots = MarketSimulator(
        seed=99, stress_crash_day=120, stress_crash_magnitude=-0.22
    ).generate(n_days=252)
    result = SimulationRunner(clients=clients).run(snapshots)
    assert result.total_invariant_breaches == 0
