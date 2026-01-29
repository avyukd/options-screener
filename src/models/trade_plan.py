from datetime import date
from enum import Enum
from pydantic import BaseModel


class StructureType(str, Enum):
    # Bullish
    LONG_CALL = "long_call"
    CALL_DEBIT_SPREAD = "call_debit_spread"
    CALL_RATIO_BACKSPREAD = "call_ratio_backspread"
    # Bearish
    LONG_PUT = "long_put"
    PUT_DEBIT_SPREAD = "put_debit_spread"
    PUT_RATIO_BACKSPREAD = "put_ratio_backspread"


class LegType(str, Enum):
    BUY_CALL = "buy_call"
    SELL_CALL = "sell_call"
    BUY_PUT = "buy_put"
    SELL_PUT = "sell_put"


class LegPricing(BaseModel):
    """Pricing breakdown for a leg."""
    bid: float | None
    ask: float | None
    mid: float | None
    last: float | None
    source: str  # "market" or "model" (BS estimate)


class TradeLeg(BaseModel):
    """A single leg of an options trade."""
    leg_type: LegType
    strike: float
    expiration: date
    quantity: int  # positive = long, but leg_type clarifies direction
    estimated_price: float | None  # mid price at time of plan (for backwards compat)
    pricing: LegPricing | None = None  # detailed pricing breakdown


class EntryRule(BaseModel):
    """Condition for entering the trade."""
    rule: str
    description: str


class ExitRule(BaseModel):
    """Condition for exiting the trade."""
    rule: str
    target_type: str  # "profit", "stop", "time"
    description: str


class InvalidationRule(BaseModel):
    """Condition that invalidates the thesis."""
    rule: str
    description: str


class AccountState(BaseModel):
    """Account parameters for sizing (optional)."""
    account_value: float | None = None
    max_risk_per_trade: float = 0.02  # as decimal, e.g., 0.02 = 2%


class RiskRewardMetrics(BaseModel):
    """Risk/reward analysis for the trade."""
    max_profit: float  # max profit per unit (or for capped structures)
    max_profit_pct: float  # max profit as % of cost
    reward_risk_ratio: float  # max_profit / max_loss
    roic_at_target: float  # return on invested capital if target hit
    prob_itm: float  # probability of being ITM at expiry (based on IV)
    prob_profit: float  # probability of profit (reaching breakeven)
    prob_target: float  # probability of reaching target price


class TradeConstructionConfig(BaseModel):
    """Optional configuration for trade construction."""
    allowed_structures: list[StructureType] | None = None
    min_open_interest: int = 100
    max_spread_pct: float = 0.10  # 10% max bid-ask spread
    backspread_min_move_pct: float = 0.20  # 20% min required move for backspread
    max_structures: int = 1  # max number of trade structures to return (1 = best only)


class TradePlan(BaseModel):
    """Component E output: fully specified trade plan."""
    symbol: str
    as_of: date

    # Structure
    structure_type: StructureType
    structure_rationale: str
    legs: list[TradeLeg]

    # Risk metrics
    max_loss_per_unit: float  # max loss per unit
    total_cost_per_unit: float  # debit per unit
    breakevens: list[float]
    target_region: tuple[float, float]  # price range for profit target
    exit_price: float | None = None  # price at which max profit is achieved (for spreads: short strike)

    # Risk/reward
    risk_reward: RiskRewardMetrics

    # Sizing (optional - only if account provided)
    quantity: int | None  # number of units
    max_loss: float | None  # total max loss for position
    risk_pct: float | None  # actual risk as % of account
    total_cost: float | None  # total debit to enter

    # Rules
    entry_rules: list[EntryRule]
    exit_rules: list[ExitRule]
    invalidation_rules: list[InvalidationRule]
