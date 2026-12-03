"""Strictly typed domain models and financial invariants."""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, List, Optional
from pydantic import BaseModel, Field, field_validator


class AssetClass(str, Enum):
    EQUITY = "EQUITY"
    FIXED_INCOME = "FIXED_INCOME"
    COMMODITY = "COMMODITY"
    CASH = "CASH"


class RiskTier(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class MarketRegime(str, Enum):
    BULL_LOW_VOL = "BULL_LOW_VOL"
    SIDEWAYS_NORMAL = "SIDEWAYS_NORMAL"
    HIGH_VOL_CRISIS = "HIGH_VOL_CRISIS"
    RATE_HIKE_INFLATION = "RATE_HIKE_INFLATION"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class AuditAction(str, Enum):
    APPROVED = "APPROVED"
    CLIPPED = "CLIPPED"
    REJECTED = "REJECTED"
    SKIPPED_IDEMPOTENT = "SKIPPED_IDEMPOTENT"


class Asset(BaseModel):
    """Tradable financial instrument with metadata for suitability and ESG checks."""

    ticker: str
    name: str
    asset_class: AssetClass
    sector: str
    esg_flags: FrozenSet[str] = Field(default_factory=frozenset)
    expense_ratio_bps: float = Field(ge=0.0, default=10.0)
    min_risk_tier: RiskTier = RiskTier.CONSERVATIVE
    liquidity_score: float = Field(ge=0.0, le=1.0, default=1.0)
    annual_mu_base: float
    annual_vol_base: float = Field(gt=0.0)


class ClientMandate(BaseModel):
    """Hard compliance and suitability constraints for a client account."""

    risk_tier: RiskTier
    max_equity_weight: float = Field(ge=0.0, le=1.0)
    min_cash_weight: float = Field(ge=0.0, le=1.0)
    max_single_asset_weight: float = Field(gt=0.0, le=1.0)
    max_sector_weight: float = Field(gt=0.0, le=1.0)
    max_annualized_vol: float = Field(gt=0.0)
    max_drawdown_limit: float = Field(gt=0.0, le=1.0)
    max_daily_turnover: float = Field(gt=0.0, le=1.0, default=0.35)
    excluded_esg_flags: FrozenSet[str] = Field(default_factory=frozenset)
    excluded_tickers: FrozenSet[str] = Field(default_factory=frozenset)
    allow_leverage: bool = False
    tax_loss_harvesting: bool = False

    @field_validator("allow_leverage")
    @classmethod
    def _forbid_leverage(cls, v: bool) -> bool:
        if v:
            raise ValueError("Leverage is strictly prohibited in this mandate model.")
        return v


class ClientProfile(BaseModel):
    """Distinct client account profile."""

    client_id: str
    name: str
    age: int = Field(ge=18, le=100)
    horizon_years: int = Field(ge=1, le=50)
    initial_aum: float = Field(gt=0.0)
    monthly_cashflow: float = 0.0  # positive = contribution, negative = withdrawal
    mandate: ClientMandate


class MarketSnapshot(BaseModel):
    """Point-in-time market state for day t."""

    day: int = Field(ge=0)
    prices: Dict[str, float]
    daily_returns: Dict[str, float]
    true_regime: MarketRegime
    risk_free_rate_annual: float = 0.04


class Order(BaseModel):
    """Proposed trade order prior to compliance gating."""

    cycle_id: str
    client_id: str
    ticker: str
    side: OrderSide
    notional_usd: float = Field(ge=0.0)
    target_weight: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class Trade(BaseModel):
    """Executed and settled trade record."""

    cycle_id: str
    day: int
    client_id: str
    ticker: str
    side: OrderSide
    notional_usd: float = Field(ge=0.0)
    shares: float = Field(ge=0.0)
    execution_price: float = Field(gt=0.0)
    tx_cost_usd: float = Field(ge=0.0)


class AuditEvent(BaseModel):
    """Immutable compliance & suitability audit log entry."""

    day: int
    cycle_id: str
    client_id: str
    ticker: Optional[str] = None
    action: AuditAction
    rule_code: str
    details: str


class PortfolioState(BaseModel):
    """Mutable account state tracked across the 504-day horizon."""

    client_id: str
    day: int = 0
    cash: float = Field(ge=0.0)
    holdings: Dict[str, float] = Field(default_factory=dict)  # ticker -> shares
    cost_basis: Dict[str, float] = Field(default_factory=dict)  # ticker -> avg cost
    nav: float = Field(gt=0.0)
    peak_nav: float = Field(gt=0.0)
    realized_drawdown: float = 0.0
    cumulative_tx_costs: float = 0.0
    settled_cycle_ids: List[str] = Field(default_factory=list)

    def weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        """Compute current portfolio weights including cash."""
        total = self.cash + sum(
            self.holdings.get(t, 0.0) * prices[t] for t in self.holdings if t in prices
        )
        if total <= 0:
            return {"CASH": 1.0}
        w = {t: (self.holdings[t] * prices[t]) / total for t in self.holdings if self.holdings[t] > 0}
        w["CASH"] = self.cash / total
        return w
