# Autonomous Portfolio Management System

**Yubi Engineering Campus Challenge — Problem Statement 5**  
Multi-agent autonomous asset management across **50 distinct client accounts** over a **simulated 2-year (504 trading days) horizon** with **zero compliance breaches or unsuitable trades**.

---

## One-Command Execution

### Local Python (Pinned Virtual Environment)
```bash
pip install -r requirements.txt
python -m src.main
```

### Docker (Fully Reproducible Container)
```bash
docker build -t yubi-apms .
docker run --rm yubi-apms
```

### Automated Test Suite
```bash
pytest -v
```

Both `python -m src.main` and `docker run` execute the full 50-account × 504-day simulation, verify daily compliance invariants, and generate:
- `output/summary.json` — Quantitative performance & latency benchmarks
- `output/dashboard.html` — Self-contained interactive HTML performance & audit dashboard

---

## Repository Structure

```text
Autonomous-Portfolio-Management-System/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── main.py                  # One-command CLI entrypoint
│   ├── models/domain.py         # Strictly typed Pydantic domain models
│   ├── market/simulator.py      # 4-regime Markov-switching correlated market simulator
│   ├── agents/
│   │   ├── base.py              # AgentMessage & MessageBus
│   │   ├── regime_analyst.py    # Agent 1: Observable macro regime & shrinkage covariance
│   │   ├── suitability_agent.py # Agent 2: Per-client ESG, risk tier & drawdown throttling
│   │   ├── strategist_agent.py  # Agent 3: Analytical-gradient SLSQP optimizer + deadband
│   │   ├── compliance_agent.py  # Agent 4: Hard pre-trade gate & drift remediator
│   │   └── execution_agent.py   # Agent 5: Idempotent settlement & cash conservation
│   ├── simulation/
│   │   ├── client_factory.py    # 50 diverse client profiles (Conservative -> Aggressive)
│   │   └── engine.py            # 25,200 account-day orchestrator & TWR metrics
│   └── report/dashboard.py      # Zero-dependency SVG + HTML dashboard
└── tests/
    ├── test_math_and_models.py
    ├── test_compliance_invariants.py
    └── test_adversarial_and_edge.py
```

---

## Multi-Agent Architecture

1. **`MarketRegimeAnalystAgent`**: Estimates shrunk covariance ($\lambda=0.25$ toward diagonal) and detects macro regimes (`BULL_LOW_VOL`, `SIDEWAYS_NORMAL`, `HIGH_VOL_CRISIS`, `RATE_HIKE_INFLATION`) strictly from observable market returns.
2. **`ClientSuitabilityAgent`**: Enforces client-specific ESG exclusions (`FOSSIL_FUEL`, `WEAPONS`), ticker exclusions, risk-tier eligibility, and dynamic drawdown throttling.
3. **`PortfolioStrategistAgent`**: Solves constrained mean-variance optimization with analytical gradients, L2 turnover penalty, and a 1.5% no-trade deadband.
4. **`ComplianceGuardianAgent`**: Independent pre-trade and post-drift invariant gate verifying cash floors, no-leverage, equity caps, single-asset/sector concentration limits, ex-ante volatility ceilings, and daily turnover caps.
5. **`ExecutionSettlementAgent`**: Executes approved SELLs before BUYs with realistic transaction costs (5 bps) and `cycle_id` idempotency to prevent double-fills.
