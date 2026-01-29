from datetime import date
from pydantic import BaseModel


class CatalystEvent(BaseModel):
    date: date
    expected_direction: str  # positive / negative / neutral
    comment: str | None = None


class PricePriorInput(BaseModel):
    symbol: str
    target_price: float
    horizon_days: int
    sector_etf: str | None = None
    catalyst_calendar: list[CatalystEvent] | None = None


class PricePrior(BaseModel):
    symbol: str
    spot_price: float
    target_price: float
    horizon_days: int
    sector_etf: str
    required_move_pct: float
    required_move_annualized_vol_equiv: float
    catalyst_dates: list[CatalystEvent]
