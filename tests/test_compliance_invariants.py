"""Invariant verification tests across 50 accounts and 504 trading days."""

from src.market import MarketSimulator
from src.simulation import SimulationRunner, generate_50_clients


def test_zero_compliance_breaches_50_accounts_2_years() -> None:
    clients = generate_50_clients(n_clients=50, seed=101)
    snapshots = MarketSimulator(seed=42).generate(n_days=504)
    runner = SimulationRunner(clients=clients)
    result = runner.run(snapshots)

    assert result.n_clients == 50
    assert result.n_days == 504
    assert result.total_account_days == 25_200
    assert result.total_invariant_breaches == 0
    assert result.total_trades_executed > 0
    for s in result.account_summaries:
        assert s.invariant_breaches == 0
        assert s.final_nav > 0.0
