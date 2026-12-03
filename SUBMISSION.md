**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** Rishika Patel  
**Institution & Roll Identifier:** VIT Bhopal | 23BCY10241  
**GitHub Repository Link:** https://github.com/Rishikaaz/Autonomous-Portfolio-Management-System  
**Target Commit Hash:** Frozen `main` SHA upon PR merge (`git rev-parse HEAD`)

---

## 1. Problem Definition
The challenge requires engineering a multi-agent autonomous portfolio management system that continuously manages **50 distinct client accounts** over a **2-year horizon (504 trading days = 25,200 account-days)** with **zero compliance breaches or unsuitable trades**. Beyond generating risk-adjusted returns across shifting macro regimes, the system must enforce strict per-client mandates (risk tiers, ESG/ticker exclusions, concentration caps, cash floors, volatility ceilings, and external cashflows) under deterministic, reproducible execution.

## 2. Solution Approach with Usecase
From a wealth-manager perspective, each trading day executes a five-stage autonomous pipeline:
1. **Observe Macro State:** Ingest daily prices/returns across 12 multi-asset ETFs (Equities, Sovereign/Corp Bonds, Gold/Commodities).
2. **Profile Clients:** Evaluate each of the 50 accounts' risk budgets, ESG/ticker exclusions, and drawdown throttles.
3. **Optimize Targets:** Compute turnover-aware target weights for accounts exceeding a 2% drift deadband.
4. **Enforce Hard Compliance:** Independently gate every proposed order and remediate market-drift breaches *before* execution.
5. **Settle & Report:** Execute approved sells before buys idempotently, then publish an interactive HTML/JSON audit report.

**Key Trade-Off:** Decoupling the `PortfolioStrategistAgent` from the `ComplianceGuardianAgent` sacrifices single-pass simplicity for **zero-trust safety**—even a corrupted strategist cannot cause a mandate breach.

## 3. User Interface Design
`src/report/dashboard.py` generates a self-contained, zero-CDN HTML dashboard (`output/dashboard.html`) featuring:
- Executive KPI cards (Compliance Breaches, Mean Sharpe/Sortino, Mean Max Drawdown, Throughput, p95 Latency).
- Inline SVG normalized NAV trajectory chart grouped by Risk Tier (`CONSERVATIVE`, `MODERATE`, `GROWTH`, `AGGRESSIVE`).
- Full 50-account drilldown table and Compliance Guardian audit log sample (`CLIPPED`, `REJECTED`, `SKIPPED_IDEMPOTENT`).

## 4. System Architecture & Technical Approach
- **`MarketRegimeAnalystAgent` (`src/agents/regime_analyst.py`):** Computes 60-day Ledoit-Wolf-style shrunk covariance $\Sigma_{\text{shrunk}} = 0.75\,\Sigma_{\text{sample}} + 0.25\,\operatorname{diag}(\Sigma_{\text{sample}})$ and infers regimes (`BULL_LOW_VOL`, `SIDEWAYS_NORMAL`, `HIGH_VOL_CRISIS`, `RATE_HIKE_INFLATION`) strictly from observable returns.
- **`ClientSuitabilityAgent` (`src/agents/suitability_agent.py`):** Filters assets by ESG flags (`FOSSIL_FUEL`, `WEAPONS`), ticker exclusions, and `min_risk_tier`, and throttles equity caps when realized drawdown reaches 60% of a client's limit.
- **`PortfolioStrategistAgent` (`src/agents/strategist_agent.py`):** Maximizes $w^T\mu - \frac{\gamma}{2}w^T\Sigma w - \tau\|w - w_{\text{curr}}\|_2^2$ via 25-step pure-NumPy projected gradient ascent with iterative projection onto box, equity, sector, and budget constraints.
- **`ComplianceGuardianAgent` (`src/agents/compliance_agent.py`):** Simulates post-trade cash, holdings, sector/equity weights, and ex-ante volatility ($\sqrt{w^T\Sigma w}$), clipping or rejecting violating orders and emitting mandatory corrective sells for drift/withdrawals.
- **`ExecutionSettlementAgent` (`src/agents/execution_agent.py`):** Enforces `cycle_id` idempotency and 5 bps transaction costs.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed daily invariants across all 25,200 account-days:
- **Zero Unsuitable/Excluded Trades:** `min_risk_tier <= client.risk_tier` and zero ESG/ticker overlap.
- **No Leverage & Cash Conservation:** `cash >= min_cash_weight * NAV >= 0` and `sum(weights) == 1.0`.
- **Concentration & Volatility Caps:** Single-asset, sector, equity-class, daily turnover, and ex-ante volatility limits enforced pre-trade and post-drift.
- **Idempotency:** Duplicate `cycle_id` submissions return `SKIPPED_IDEMPOTENT` with zero double-fills.

Adversarial tests (`tests/test_adversarial_and_edge.py`) verify rogue ESG/tier/short-sell/200%-notional orders, duplicate cycle IDs, and a -22% single-day flash crash.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11, Python 3.14.7, NumPy 2.5.5, 50 accounts × 504 trading days (5 bps tx cost, bi-weekly rebalance + regime-shift triggers):
- **Total Runtime:** **11.12 s** (**2,267 account-days/sec**)
- **Cycle Latency:** `p50 = 3.19 ms`, `p95 = 131.66 ms`, `p99 = 232.05 ms`
- **Compliance Breaches:** **0** across 25,200 account-days (`455` clipped, `817` rejected)
- **Portfolio Outcomes:** Initial AUM `$58,330,900` → Final NAV `$66,002,673.50`, Mean Sharpe `0.052`, Mean Sortino `0.076`, Mean Max Drawdown `9.96%`

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Pure-NumPy projected gradient ascent trades exact KKT optimality of `SLSQP` for a **17.3× runtime speedup** (`192.74s` → `11.12s`), keeping execution well inside the 3-minute limit.
- **10× Scale Bottleneck:** At 500 accounts × 504 days (~252,000 account-days), the Python per-client loop and Pydantic object instantiation would push runtime near ~110s. **Remediation:** Batch client weight matrices into a single $(N_{\text{clients}} \times N_{\text{assets}})$ NumPy tensor per rebalance day and shard accounts across worker processes.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini (Antigravity coding assistant) for scaffolding, financial model implementation, and test generation.
- **Flawed Logic Diagnosed & Fixed:** The initial AI-generated `PortfolioStrategistAgent` used `scipy.optimize.minimize(..., method="SLSQP")` inside the multi-account loop. Benchmarking revealed `p95 = 1,772 ms` cycle latency and `192.74 s` total runtime—violating the 180 s mandate—due to per-call Python/Fortran wrapper overhead across thousands of small 12-variable problems. I replaced `SLSQP` with a vectorized pure-NumPy projected gradient ascent solver and analytical gradient, cutting total runtime to `11.12 s` while maintaining 0 compliance breaches.
