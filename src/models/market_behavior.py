from datetime import date
from pydantic import BaseModel


class TimeSeriesPoint(BaseModel):
    date: date
    value: float


class RollingMetrics(BaseModel):
    """Metrics computed over a specific rolling window."""
    window: int
    beta_spy: list[TimeSeriesPoint]
    beta_sector: list[TimeSeriesPoint] | None  # None if sector_etf == SPY
    corr_spy: list[TimeSeriesPoint]
    corr_sector: list[TimeSeriesPoint] | None  # None if sector_etf == SPY
    realized_vol: list[TimeSeriesPoint]


class RelativeStrength(BaseModel):
    """Relative strength vs benchmark."""
    vs_spy: list[TimeSeriesPoint]
    vs_sector: list[TimeSeriesPoint] | None  # None if sector_etf == SPY


class CompressionMetrics(BaseModel):
    """Stored energy detection."""
    atr_ratio_20_60: list[TimeSeriesPoint]  # ATR(20) / ATR(60)
    atr_ratio_20_120: list[TimeSeriesPoint]  # ATR(20) / ATR(120)
    bollinger_bandwidth: list[TimeSeriesPoint]  # (upper - lower) / middle


class GapMetrics(BaseModel):
    """Discontinuous price behavior."""
    gap_threshold_pct: float
    gap_count: int
    mean_gap_size: float
    gap_directionality: float  # positive = gaps tend up, negative = down


class TrendChopMetrics(BaseModel):
    """Trend vs chop detection."""
    signed_return_ratio: float  # sum(returns) / sum(|returns|), -1 to 1
    positive_magnitude_ratio: float  # sum(|positive returns|) / sum(|all returns|)
    mean_run_length: float  # avg consecutive days same direction


class PathDiagnostics(BaseModel):
    compression: CompressionMetrics
    gaps: GapMetrics
    trend_chop: TrendChopMetrics


class MarketBehaviorState(BaseModel):
    symbol: str
    sector_etf: str
    lookback_days: int
    relative_strength: RelativeStrength
    rolling_metrics: list[RollingMetrics]  # one per window (20, 60, 120)
    path_diagnostics: PathDiagnostics
    diagnostic_flags: list[str]
