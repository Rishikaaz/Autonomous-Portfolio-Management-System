"""One-command CLI entrypoint for the Autonomous Portfolio Management System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.market import MarketSimulator
from src.report import generate_html_dashboard
from src.simulation import SimulationRunner, generate_50_clients


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Multi-Agent Autonomous Portfolio Management Simulation (50 accounts x 2 years)."
    )
    parser.add_argument("--clients", type=int, default=50, help="Number of client accounts (default: 50)")
    parser.add_argument("--days", type=int, default=504, help="Trading days to simulate (default: 504 = 2 years)")
    parser.add_argument("--seed", type=int, default=42, help="Market simulation RNG seed")
    parser.add_argument("--stress-crash-day", type=int, default=None, help="Optional day to inject flash crash")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Directory for reports")
    args = parser.parse_args()

    clients = generate_50_clients(n_clients=args.clients, seed=101)
    market = MarketSimulator(seed=args.seed, stress_crash_day=args.stress_crash_day)
    snapshots = market.generate(n_days=args.days)

    runner = SimulationRunner(clients=clients)
    result = runner.run(snapshots)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dash_path = generate_html_dashboard(result, args.output_dir / "dashboard.html")

    summary_payload = {
        "n_clients": result.n_clients,
        "n_days": result.n_days,
        "total_account_days": result.total_account_days,
        "total_runtime_sec": round(result.total_runtime_sec, 4),
        "account_days_per_sec": round(result.account_days_per_sec, 2),
        "cycle_latency_p50_ms": round(result.cycle_latency_p50_ms, 3),
        "cycle_latency_p95_ms": round(result.cycle_latency_p95_ms, 3),
        "cycle_latency_p99_ms": round(result.cycle_latency_p99_ms, 3),
        "total_invariant_breaches": result.total_invariant_breaches,
        "total_trades_executed": result.total_trades_executed,
        "total_orders_clipped": result.total_orders_clipped,
        "total_orders_rejected": result.total_orders_rejected,
        "mean_sharpe": round(result.mean_sharpe, 4),
        "mean_sortino": round(result.mean_sortino, 4),
        "mean_max_drawdown": round(result.mean_max_drawdown, 4),
        "total_initial_aum": round(result.total_initial_aum, 2),
        "total_final_nav": round(result.total_final_nav, 2),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print("=== Autonomous Portfolio Management System (50 Accounts x 2 Years) ===")
    print(f"Account-Days Simulated : {result.total_account_days:,}")
    print(f"Total Runtime          : {result.total_runtime_sec:.2f}s ({result.account_days_per_sec:,.0f} account-days/sec)")
    print(
        f"Cycle Latency (ms)     : p50={result.cycle_latency_p50_ms:.2f} | "
        f"p95={result.cycle_latency_p95_ms:.2f} | p99={result.cycle_latency_p99_ms:.2f}"
    )
    print(f"Compliance Breaches    : {result.total_invariant_breaches}")
    print(f"Trades Executed        : {result.total_trades_executed:,}")
    print(f"Orders Clipped/Rejected: {result.total_orders_clipped} clipped, {result.total_orders_rejected} rejected")
    print(f"Mean Sharpe / Sortino  : {result.mean_sharpe:.3f} / {result.mean_sortino:.3f}")
    print(f"Mean Max Drawdown      : {result.mean_max_drawdown * 100:.2f}%")
    print(f"Total Initial AUM      : ${result.total_initial_aum:,.2f}")
    print(f"Total Final NAV        : ${result.total_final_nav:,.2f}")
    print(f"Dashboard HTML         : {dash_path}")

    return 0 if result.total_invariant_breaches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
