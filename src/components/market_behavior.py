import logging
import math
from datetime import date

from src.models.price_prior import PricePrior
from src.models.market_behavior import (
    MarketBehaviorState,
    TimeSeriesPoint,
    RollingMetrics,
    RelativeStrength,
    CompressionMetrics,
    GapMetrics,
    TrendChopMetrics,
    PathDiagnostics,
)
from src.data.yfinance_options import get_ohlcv, OHLCVBar

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
ROLLING_WINDOWS = [20, 60, 120]
GAP_THRESHOLD_PCT = 0.02  # 2%


def compute_market_behavior(price_prior: PricePrior) -> MarketBehaviorState:
    """Component B: Extract market behavior from historical price action."""

    lookback_days = max(252, 4 * price_prior.horizon_days)
    has_sector = price_prior.sector_etf != "SPY"

    # Fetch OHLCV data
    symbol_bars = get_ohlcv(price_prior.symbol, lookback_days)
    spy_bars = get_ohlcv("SPY", lookback_days)

    if has_sector:
        sector_bars = get_ohlcv(price_prior.sector_etf, lookback_days)
        symbol_bars, spy_bars, sector_bars = _align_bars(symbol_bars, spy_bars, sector_bars)
        sector_returns = _log_returns(sector_bars)
    else:
        symbol_bars, spy_bars = _align_bars(symbol_bars, spy_bars)
        sector_bars = None
        sector_returns = None

    # Compute log returns
    symbol_returns = _log_returns(symbol_bars)
    spy_returns = _log_returns(spy_bars)

    # Relative strength
    relative_strength = _compute_relative_strength(symbol_bars, spy_bars, sector_bars)

    # Rolling metrics for each window
    rolling_metrics = [
        _compute_rolling_metrics(symbol_bars, symbol_returns, spy_returns, sector_returns, window)
        for window in ROLLING_WINDOWS
    ]

    # Path diagnostics
    path_diagnostics = _compute_path_diagnostics(symbol_bars, symbol_returns)

    # Generate diagnostic flags
    diagnostic_flags = _generate_flags(rolling_metrics, path_diagnostics)

    return MarketBehaviorState(
        symbol=price_prior.symbol,
        sector_etf=price_prior.sector_etf,
        lookback_days=lookback_days,
        relative_strength=relative_strength,
        rolling_metrics=rolling_metrics,
        path_diagnostics=path_diagnostics,
        diagnostic_flags=diagnostic_flags,
    )


def _align_bars(
    *bar_lists: list[OHLCVBar],
) -> tuple[list[OHLCVBar], ...]:
    """Align multiple bar lists to common dates."""
    date_sets = [set(bar.date for bar in bars) for bars in bar_lists]
    common_dates = set.intersection(*date_sets)

    aligned = []
    for bars in bar_lists:
        aligned.append(sorted([b for b in bars if b.date in common_dates], key=lambda x: x.date))

    return tuple(aligned)


def _log_returns(bars: list[OHLCVBar]) -> list[tuple[date, float]]:
    """Compute log returns from bars."""
    returns = []
    for i in range(1, len(bars)):
        log_ret = math.log(bars[i].close / bars[i - 1].close)
        returns.append((bars[i].date, log_ret))
    return returns


def _compute_relative_strength(
    symbol_bars: list[OHLCVBar],
    spy_bars: list[OHLCVBar],
    sector_bars: list[OHLCVBar] | None,
) -> RelativeStrength:
    """Compute relative strength as price ratio over time."""
    vs_spy = []
    vs_sector = [] if sector_bars else None

    # Normalize to starting point
    symbol_start = symbol_bars[0].close
    spy_start = spy_bars[0].close
    sector_start = sector_bars[0].close if sector_bars else None

    for i in range(len(symbol_bars)):
        d = symbol_bars[i].date
        symbol_norm = symbol_bars[i].close / symbol_start
        spy_norm = spy_bars[i].close / spy_start

        vs_spy.append(TimeSeriesPoint(date=d, value=symbol_norm / spy_norm))

        if sector_bars and sector_start:
            sector_norm = sector_bars[i].close / sector_start
            vs_sector.append(TimeSeriesPoint(date=d, value=symbol_norm / sector_norm))

    return RelativeStrength(vs_spy=vs_spy, vs_sector=vs_sector)


def _compute_rolling_metrics(
    bars: list[OHLCVBar],
    symbol_returns: list[tuple[date, float]],
    spy_returns: list[tuple[date, float]],
    sector_returns: list[tuple[date, float]] | None,
    window: int,
) -> RollingMetrics:
    """Compute rolling beta, correlation, and realized vol vs SPY and sector."""
    beta_spy_ts = []
    beta_sector_ts = [] if sector_returns else None
    corr_spy_ts = []
    corr_sector_ts = [] if sector_returns else None
    vol_ts = []

    for i in range(window, len(symbol_returns) + 1):
        sym_window = [r[1] for r in symbol_returns[i - window : i]]
        spy_window = [r[1] for r in spy_returns[i - window : i]]
        d = symbol_returns[i - 1][0]

        # Realized vol (annualized)
        vol = _std(sym_window) * math.sqrt(TRADING_DAYS_PER_YEAR)
        vol_ts.append(TimeSeriesPoint(date=d, value=vol))

        # Beta and correlation vs SPY
        beta_spy, corr_spy = _beta_corr(sym_window, spy_window)
        beta_spy_ts.append(TimeSeriesPoint(date=d, value=beta_spy))
        corr_spy_ts.append(TimeSeriesPoint(date=d, value=corr_spy))

        # Beta and correlation vs sector
        if sector_returns:
            sector_window = [r[1] for r in sector_returns[i - window : i]]
            beta_sector, corr_sector = _beta_corr(sym_window, sector_window)
            beta_sector_ts.append(TimeSeriesPoint(date=d, value=beta_sector))
            corr_sector_ts.append(TimeSeriesPoint(date=d, value=corr_sector))

    return RollingMetrics(
        window=window,
        beta_spy=beta_spy_ts,
        beta_sector=beta_sector_ts,
        corr_spy=corr_spy_ts,
        corr_sector=corr_sector_ts,
        realized_vol=vol_ts,
    )


def _compute_path_diagnostics(
    bars: list[OHLCVBar],
    returns: list[tuple[date, float]],
) -> PathDiagnostics:
    """Compute compression, gaps, and trend/chop metrics."""
    compression = _compute_compression(bars)
    gaps = _compute_gaps(bars)
    trend_chop = _compute_trend_chop(returns)

    return PathDiagnostics(
        compression=compression,
        gaps=gaps,
        trend_chop=trend_chop,
    )


def _compute_compression(bars: list[OHLCVBar]) -> CompressionMetrics:
    """Compute ATR ratios and Bollinger bandwidth."""
    atr_20 = _rolling_atr(bars, 20)
    atr_60 = _rolling_atr(bars, 60)
    atr_120 = _rolling_atr(bars, 120)

    # ATR ratios
    atr_ratio_20_60 = []
    atr_ratio_20_120 = []

    for i in range(len(atr_120)):
        d = atr_120[i].date
        a20 = next((x.value for x in atr_20 if x.date == d), None)
        a60 = next((x.value for x in atr_60 if x.date == d), None)
        a120 = atr_120[i].value

        if a20 and a60 and a120 > 0:
            atr_ratio_20_60.append(TimeSeriesPoint(date=d, value=a20 / a60))
            atr_ratio_20_120.append(TimeSeriesPoint(date=d, value=a20 / a120))

    # Bollinger bandwidth (20-day, 2 std)
    bb = _bollinger_bandwidth(bars, 20, 2)

    return CompressionMetrics(
        atr_ratio_20_60=atr_ratio_20_60,
        atr_ratio_20_120=atr_ratio_20_120,
        bollinger_bandwidth=bb,
    )


def _compute_gaps(bars: list[OHLCVBar]) -> GapMetrics:
    """Compute gap statistics."""
    gaps = []
    for i in range(1, len(bars)):
        prev_close = bars[i - 1].close
        curr_open = bars[i].open
        gap_pct = (curr_open - prev_close) / prev_close
        if abs(gap_pct) > GAP_THRESHOLD_PCT:
            gaps.append(gap_pct)

    if not gaps:
        return GapMetrics(
            gap_threshold_pct=GAP_THRESHOLD_PCT,
            gap_count=0,
            mean_gap_size=0.0,
            gap_directionality=0.0,
        )

    mean_gap = sum(abs(g) for g in gaps) / len(gaps)
    directionality = sum(gaps) / sum(abs(g) for g in gaps) if gaps else 0.0

    return GapMetrics(
        gap_threshold_pct=GAP_THRESHOLD_PCT,
        gap_count=len(gaps),
        mean_gap_size=mean_gap,
        gap_directionality=directionality,
    )


def _compute_trend_chop(returns: list[tuple[date, float]]) -> TrendChopMetrics:
    """Compute trend vs chop metrics."""
    rets = [r[1] for r in returns]

    if not rets:
        return TrendChopMetrics(
            signed_return_ratio=0.0,
            positive_magnitude_ratio=0.5,
            mean_run_length=1.0,
        )

    # Signed return ratio: sum(returns) / sum(|returns|)
    total_abs = sum(abs(r) for r in rets)
    signed_ratio = sum(rets) / total_abs if total_abs > 0 else 0.0

    # Positive magnitude ratio: sum(|positive returns|) / sum(|all returns|)
    pos_sum = sum(r for r in rets if r > 0)
    pos_mag_ratio = pos_sum / total_abs if total_abs > 0 else 0.5

    # Mean run length
    run_length = _mean_run_length(rets)

    return TrendChopMetrics(
        signed_return_ratio=signed_ratio,
        positive_magnitude_ratio=pos_mag_ratio,
        mean_run_length=run_length,
    )


def _mean_run_length(returns: list[float]) -> float:
    """Compute average consecutive days of same-sign returns."""
    if not returns:
        return 1.0

    runs = []
    current_run = 1
    current_sign = returns[0] >= 0

    for r in returns[1:]:
        sign = r >= 0
        if sign == current_sign:
            current_run += 1
        else:
            runs.append(current_run)
            current_run = 1
            current_sign = sign

    runs.append(current_run)
    return sum(runs) / len(runs)


def _rolling_atr(bars: list[OHLCVBar], window: int) -> list[TimeSeriesPoint]:
    """Compute rolling Average True Range."""
    trs = []
    for i in range(1, len(bars)):
        high = bars[i].high
        low = bars[i].low
        prev_close = bars[i - 1].close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append((bars[i].date, tr))

    atr_ts = []
    for i in range(window, len(trs) + 1):
        window_trs = [t[1] for t in trs[i - window : i]]
        atr = sum(window_trs) / window
        atr_ts.append(TimeSeriesPoint(date=trs[i - 1][0], value=atr))

    return atr_ts


def _bollinger_bandwidth(
    bars: list[OHLCVBar], window: int, num_std: float
) -> list[TimeSeriesPoint]:
    """Compute Bollinger bandwidth: (upper - lower) / middle."""
    bb_ts = []
    closes = [b.close for b in bars]

    for i in range(window, len(bars) + 1):
        window_closes = closes[i - window : i]
        middle = sum(window_closes) / window
        std = _std(window_closes)
        upper = middle + num_std * std
        lower = middle - num_std * std
        bandwidth = (upper - lower) / middle if middle > 0 else 0.0
        bb_ts.append(TimeSeriesPoint(date=bars[i - 1].date, value=bandwidth))

    return bb_ts


def _std(values: list[float]) -> float:
    """Compute sample standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(variance)


def _beta_corr(y: list[float], x: list[float]) -> tuple[float, float]:
    """Compute beta and correlation between two return series."""
    n = len(y)
    if n < 2:
        return 0.0, 0.0

    mean_y = sum(y) / n
    mean_x = sum(x) / n

    cov = sum((y[i] - mean_y) * (x[i] - mean_x) for i in range(n)) / (n - 1)
    var_x = sum((x[i] - mean_x) ** 2 for i in range(n)) / (n - 1)
    var_y = sum((y[i] - mean_y) ** 2 for i in range(n)) / (n - 1)

    beta = cov / var_x if var_x > 0 else 0.0
    std_x = math.sqrt(var_x)
    std_y = math.sqrt(var_y)
    corr = cov / (std_x * std_y) if std_x > 0 and std_y > 0 else 0.0

    return beta, corr


def _generate_flags(
    rolling_metrics: list[RollingMetrics],
    path_diagnostics: PathDiagnostics,
) -> list[str]:
    """Generate human-readable diagnostic flags."""
    flags = []

    # Check latest values from rolling metrics
    for rm in rolling_metrics:
        if rm.realized_vol and rm.realized_vol[-1].value > 0.5:
            flags.append(f"high_vol_{rm.window}d: {rm.realized_vol[-1].value:.0%}")
        if rm.corr_spy and rm.corr_spy[-1].value > 0.8:
            flags.append(f"high_spy_corr_{rm.window}d: {rm.corr_spy[-1].value:.2f}")
        if rm.corr_sector and rm.corr_sector[-1].value > 0.8:
            flags.append(f"high_sector_corr_{rm.window}d: {rm.corr_sector[-1].value:.2f}")
        if rm.beta_spy and abs(rm.beta_spy[-1].value) > 1.5:
            flags.append(f"high_beta_spy_{rm.window}d: {rm.beta_spy[-1].value:.2f}")
        if rm.beta_sector and abs(rm.beta_sector[-1].value) > 1.5:
            flags.append(f"high_beta_sector_{rm.window}d: {rm.beta_sector[-1].value:.2f}")

    # Compression flags
    comp = path_diagnostics.compression
    if comp.atr_ratio_20_60 and comp.atr_ratio_20_60[-1].value < 0.7:
        flags.append(f"vol_compression: ATR20/60={comp.atr_ratio_20_60[-1].value:.2f}")
    if comp.bollinger_bandwidth and comp.bollinger_bandwidth[-1].value < 0.1:
        flags.append(f"bb_squeeze: {comp.bollinger_bandwidth[-1].value:.2%}")

    # Gap flags
    gaps = path_diagnostics.gaps
    if gaps.gap_count > 10:
        flags.append(f"frequent_gaps: {gaps.gap_count} gaps >{gaps.gap_threshold_pct:.0%}")

    # Trend/chop flags
    tc = path_diagnostics.trend_chop
    if abs(tc.signed_return_ratio) > 0.3:
        direction = "up" if tc.signed_return_ratio > 0 else "down"
        flags.append(f"trending_{direction}: ratio={tc.signed_return_ratio:.2f}")
    if tc.mean_run_length < 1.5:
        flags.append(f"choppy: run_length={tc.mean_run_length:.1f}")

    return flags
