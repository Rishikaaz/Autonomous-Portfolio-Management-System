"""Multi-agent portfolio management simulation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional
import numpy as np

from src.agents import (
    AgentMessage,
    ClientSuitabilityAgent,
    ComplianceGuardianAgent,
    ExecutionSettlementAgent,
    MarketRegimeAnalystAgent,
    MessageBus,
    PortfolioStrategistAgent,
)
from src.market import DEFAULT_ASSET_UNIVERSE, MarketSimulator
from src.models.domain import (
    Asset,
    AuditAction,
    AuditEvent,
    ClientProfile,
    MarketSnapshot,
    PortfolioState,
    RiskTier,
)


@dataclass
class AccountSummary:
    """Quantitative summary for one client account over the 2-year horizon."""

    client_id: str
    risk_tier: RiskTier
    initial_aum: float
    net_cashflows: float
    final_nav: float
    twr_total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    total_tx_costs: float
    trades_executed: int
    orders_clipped: int
    orders_rejected: int
    invariant_breaches: int
    nav_history: List[float] = field(default_factory=list)


@dataclass
class SimulationResult:
    """Aggregate results across all 50 accounts and 504 trading days."""

    n_clients: int
    n_days: int
    total_account_days: int
    total_runtime_sec: float
    account_days_per_sec: float
    cycle_latency_p50_ms: float
    cycle_latency_p95_ms: float
    cycle_latency_p99_ms: float
    total_invariant_breaches: int
    total_trades_executed: int
    total_orders_clipped: int
    total_orders_rejected: int
    total_messages_exchanged: int
    mean_sharpe: float
    mean_sortino: float
    mean_max_drawdown: float
    total_initial_aum: float
    total_final_nav: float
    account_summaries: List[AccountSummary]
    audit_sample: List[AuditEvent]
    regime_history: List[str]
    inferred_regime_history: List[str]


def compute_twr_metrics(
    nav_series: np.ndarray,
    cf_series: np.ndarray,
    rf_annual: float = 0.04,
) -> Dict[str, float]:
    """Compute Time-Weighted Return (TWR) risk-adjusted metrics stripping external cashflows."""
    # Daily TWR return: (NAV_t - CF_t) / NAV_{t-1} - 1
    prev_nav = nav_series[:-1]
    curr_nav_ex_cf = nav_series[1:] - cf_series[1:]
    daily_ret = np.where(prev_nav > 0, (curr_nav_ex_cf / prev_nav) - 1.0, 0.0)

    cum_twr = float(np.prod(1.0 + daily_ret) - 1.0)
    n_days = len(daily_ret)
    ann_ret = float((1.0 + cum_twr) ** (252.0 / max(n_days, 1)) - 1.0)
    ann_vol = float(np.std(daily_ret, ddof=1) * np.sqrt(252.0)) if n_days > 1 else 0.0
    sharpe = (ann_ret - rf_annual) / ann_vol if ann_vol > 1e-8 else 0.0

    downside = np.minimum(daily_ret - rf_annual / 252.0, 0.0)
    downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = (ann_ret - rf_annual) / downside_vol if downside_vol > 1e-8 else 0.0

    wealth = np.cumprod(1.0 + daily_ret)
    peaks = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    drawdowns = (peaks - wealth) / np.maximum(peaks, 1e-9)
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
    calmar = ann_ret / max_dd if max_dd > 1e-8 else 0.0

    return {
        "twr_total_return": cum_twr,
        "annualized_return": ann_ret,
        "annualized_vol": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
    }


class SimulationRunner:
    """Orchestrates the 5-agent portfolio management pipeline across N accounts."""

    def __init__(
        self,
        clients: List[ClientProfile],
        assets: Optional[List[Asset]] = None,
        tx_cost_bps: float = 5.0,
        rebalance_interval_days: int = 10,
    ) -> None:
        self.clients = clients
        self.assets = assets or list(DEFAULT_ASSET_UNIVERSE)
        self.bus = MessageBus(keep_history=False)
        self.regime_analyst = MarketRegimeAnalystAgent(self.assets)
        self.suitability_agent = ClientSuitabilityAgent(self.assets)
        self.strategist = PortfolioStrategistAgent(
            self.assets, rebalance_interval_days=rebalance_interval_days
        )
        self.compliance = ComplianceGuardianAgent(self.assets, tx_cost_bps=tx_cost_bps)
        self.executor = ExecutionSettlementAgent(tx_cost_bps=tx_cost_bps)

    def run(self, snapshots: List[MarketSnapshot]) -> SimulationResult:
        """Execute continuous daily management across all clients over all snapshots."""
        t_start = time.perf_counter()
        n_days = len(snapshots) - 1

        portfolios: Dict[str, PortfolioState] = {
            c.client_id: PortfolioState(
                client_id=c.client_id,
                day=0,
                cash=c.initial_aum,
                nav=c.initial_aum,
                peak_nav=c.initial_aum,
            )
            for c in self.clients
        }

        nav_histories: Dict[str, List[float]] = {
            c.client_id: [c.initial_aum] for c in self.clients
        }
        cf_histories: Dict[str, List[float]] = {c.client_id: [0.0] for c in self.clients}
        trades_count: Dict[str, int] = {c.client_id: 0 for c in self.clients}
        clipped_count: Dict[str, int] = {c.client_id: 0 for c in self.clients}
        rejected_count: Dict[str, int] = {c.client_id: 0 for c in self.clients}
        breach_count: Dict[str, int] = {c.client_id: 0 for c in self.clients}
        audit_sample: List[AuditEvent] = []
        cycle_latencies_ms: List[float] = []
        regime_history: List[str] = []
        inferred_regime_history: List[str] = []

        # Observe day 0
        self.regime_analyst.observe(snapshots[0])
        prev_inferred = None

        for snap in snapshots[1:]:
            day = snap.day
            t_day_start = time.perf_counter()
            regime_est = self.regime_analyst.observe(snap)
            regime_history.append(snap.true_regime.value)
            inferred_regime_history.append(regime_est.inferred_regime.value)

            regime_shifted = prev_inferred is not None and (
                regime_est.inferred_regime != prev_inferred
                and regime_est.inferred_regime.value == "HIGH_VOL_CRISIS"
            )
            prev_inferred = regime_est.inferred_regime

            self.bus.publish(
                AgentMessage(
                    day=day,
                    sender="MarketRegimeAnalystAgent",
                    recipient="ALL",
                    topic="REGIME_UPDATE",
                    payload={"regime": regime_est.inferred_regime.value},
                )
            )

            for client in self.clients:
                cid = client.client_id
                port = portfolios[cid]

                # 1. Mark-to-market portfolio & apply monthly cashflow (every 21 trading days)
                invested_val = sum(
                    port.holdings.get(t, 0.0) * snap.prices[t] for t in port.holdings
                )
                cf_today = 0.0
                if day % 21 == 0 and client.monthly_cashflow != 0.0:
                    cf_today = client.monthly_cashflow
                    if port.cash + cf_today < 0:
                        # Cap withdrawal to available + liquidatable NAV if needed
                        cf_today = max(cf_today, -0.5 * (port.cash + invested_val))
                    port.cash += cf_today

                # If cash went negative due to withdrawal, immediately liquidate pro-rata before gating
                if port.cash < 0 and invested_val > 0:
                    deficit = -port.cash * (1.0 + self.executor.tx_cost_rate)
                    for t in list(port.holdings.keys()):
                        val = port.holdings[t] * snap.prices[t]
                        sell_amt = min(val, deficit * (val / invested_val) + 1.0)
                        if sell_amt > 0:
                            shares_s = sell_amt / snap.prices[t]
                            port.holdings[t] = max(0.0, port.holdings[t] - shares_s)
                            txc = sell_amt * self.executor.tx_cost_rate
                            port.cash += sell_amt - txc
                            port.cumulative_tx_costs += txc
                    invested_val = sum(
                        port.holdings.get(t, 0.0) * snap.prices[t] for t in port.holdings
                    )

                port.nav = port.cash + invested_val
                port.peak_nav = max(port.peak_nav, port.nav)
                port.realized_drawdown = max(
                    0.0, (port.peak_nav - port.nav) / max(port.peak_nav, 1e-9)
                )

                cycle_id = f"D{day:03d}-{cid}"

                # 2. Suitability assessment
                suitability = self.suitability_agent.assess(client, port, regime_est)

                # 3. Strategist proposes orders
                force_rebal = (day == 1) or regime_shifted
                proposed = self.strategist.propose_orders(
                    day=day,
                    cycle_id=cycle_id,
                    client=client,
                    portfolio=port,
                    prices=snap.prices,
                    regime_est=regime_est,
                    suitability=suitability,
                    force_rebalance=force_rebal,
                )

                # 4. Compliance drift remediation + pre-trade gating
                drift_orders = self.compliance.build_drift_remediation_orders(
                    day, cycle_id, client, port, snap.prices
                )
                all_proposed = drift_orders + proposed

                if all_proposed:
                    approved, audits = self.compliance.gate_orders(
                        day=day,
                        cycle_id=cycle_id,
                        client=client,
                        portfolio=port,
                        proposed_orders=all_proposed,
                        prices=snap.prices,
                        annual_cov=regime_est.annual_cov,
                    )
                    for a in audits:
                        if a.action == AuditAction.CLIPPED:
                            clipped_count[cid] += 1
                        elif a.action == AuditAction.REJECTED:
                            rejected_count[cid] += 1
                        if len(audit_sample) < 200 and a.action != AuditAction.APPROVED:
                            audit_sample.append(a)

                    # 5. Execute approved orders idempotently
                    if approved:
                        trades, exec_audits = self.executor.execute_orders(
                            day, cycle_id, port, approved, snap.prices
                        )
                        trades_count[cid] += len(trades)
                        audit_sample.extend(exec_audits[: max(0, 200 - len(audit_sample))])

                # 6. Continuous daily invariant verification
                violations = self.compliance.verify_invariants(client, port, snap.prices)
                if violations:
                    breach_count[cid] += len(violations)

                nav_histories[cid].append(port.nav)
                cf_histories[cid].append(cf_today)

            cycle_latencies_ms.append((time.perf_counter() - t_day_start) * 1000.0)

        total_runtime = time.perf_counter() - t_start
        summaries: List[AccountSummary] = []

        for client in self.clients:
            cid = client.client_id
            port = portfolios[cid]
            nav_arr = np.array(nav_histories[cid], dtype=float)
            cf_arr = np.array(cf_histories[cid], dtype=float)
            metrics = compute_twr_metrics(nav_arr, cf_arr)
            summaries.append(
                AccountSummary(
                    client_id=cid,
                    risk_tier=client.mandate.risk_tier,
                    initial_aum=client.initial_aum,
                    net_cashflows=float(np.sum(cf_arr)),
                    final_nav=port.nav,
                    twr_total_return=metrics["twr_total_return"],
                    annualized_return=metrics["annualized_return"],
                    annualized_vol=metrics["annualized_vol"],
                    sharpe_ratio=metrics["sharpe_ratio"],
                    sortino_ratio=metrics["sortino_ratio"],
                    max_drawdown=metrics["max_drawdown"],
                    calmar_ratio=metrics["calmar_ratio"],
                    total_tx_costs=port.cumulative_tx_costs,
                    trades_executed=trades_count[cid],
                    orders_clipped=clipped_count[cid],
                    orders_rejected=rejected_count[cid],
                    invariant_breaches=breach_count[cid],
                    nav_history=nav_histories[cid],
                )
            )

        lat_arr = np.array(cycle_latencies_ms, dtype=float)
        total_acc_days = len(self.clients) * n_days

        return SimulationResult(
            n_clients=len(self.clients),
            n_days=n_days,
            total_account_days=total_acc_days,
            total_runtime_sec=total_runtime,
            account_days_per_sec=total_acc_days / max(total_runtime, 1e-9),
            cycle_latency_p50_ms=float(np.percentile(lat_arr, 50)),
            cycle_latency_p95_ms=float(np.percentile(lat_arr, 95)),
            cycle_latency_p99_ms=float(np.percentile(lat_arr, 99)),
            total_invariant_breaches=sum(s.invariant_breaches for s in summaries),
            total_trades_executed=sum(s.trades_executed for s in summaries),
            total_orders_clipped=sum(s.orders_clipped for s in summaries),
            total_orders_rejected=sum(s.orders_rejected for s in summaries),
            total_messages_exchanged=self.bus.total_messages_sent,
            mean_sharpe=float(np.mean([s.sharpe_ratio for s in summaries])),
            mean_sortino=float(np.mean([s.sortino_ratio for s in summaries])),
            mean_max_drawdown=float(np.mean([s.max_drawdown for s in summaries])),
            total_initial_aum=sum(s.initial_aum for s in summaries),
            total_final_nav=sum(s.final_nav for s in summaries),
            account_summaries=summaries,
            audit_sample=audit_sample,
            regime_history=regime_history,
            inferred_regime_history=inferred_regime_history,
        )
