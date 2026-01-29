from datetime import date
from pydantic import BaseModel


class ImpliedMove(BaseModel):
    """Implied move for a specific expiry."""
    expiration: date
    dte: int
    implied_move_pct: float  # ATM straddle implied move
    atm_iv: float


class CallSkewPoint(BaseModel):
    """Call skew at a specific strike/expiry."""
    expiration: date
    strike: float
    strike_pct_from_spot: float  # e.g., 1.10 = 10% OTM call
    iv: float
    skew: float  # IV - ATM_IV


class TermStructurePoint(BaseModel):
    """IV term structure point."""
    expiration: date
    dte: int
    atm_iv: float


class LocalCurvature(BaseModel):
    """Curvature of IV smile near target strike."""
    expiration: date
    target_strike: float
    iv_at_target: float | None
    iv_slope: float | None  # dIV/dK normalized
    iv_convexity: float | None  # d2IV/dK2 normalized


class LiquidityMetrics(BaseModel):
    """Liquidity diagnostics for an expiry."""
    expiration: date
    avg_spread_pct: float | None
    total_volume: int
    total_open_interest: int
    liquid_strike_count: int  # strikes with OI > threshold


class SurfaceDelta(BaseModel):
    """Change in surface vs prior snapshot."""
    expiration: date
    delta_atm_iv: float | None
    delta_target_iv: float | None
    delta_call_skew_10pct: float | None  # change in skew at spot+10%


class ContractPricing(BaseModel):
    """Pricing data for a single option contract."""
    strike: float
    expiration: date
    option_type: str  # "call" or "put"
    bid: float | None
    ask: float | None
    mid: float | None  # (bid + ask) / 2
    last: float | None
    volume: int | None
    open_interest: int | None
    implied_vol: float | None


class OptionsSurfaceState(BaseModel):
    """Component Cₐ output: descriptive representation of options surface."""
    symbol: str
    spot_price: float
    target_price: float
    as_of: date
    prior_snapshot_date: date | None

    implied_moves: list[ImpliedMove]
    call_skew: list[CallSkewPoint]
    term_structure: list[TermStructurePoint]
    local_curvature: list[LocalCurvature]
    liquidity: list[LiquidityMetrics]
    surface_deltas: list[SurfaceDelta] | None  # None if no prior snapshot

    # Raw data for inspection
    expirations_used: list[date]
    strike_range: tuple[float, float]
    contracts_fetched: int
    contracts_after_filter: int

    # Raw contract pricing for trade construction
    contracts: list[ContractPricing] | None = None
