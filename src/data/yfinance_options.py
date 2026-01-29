from datetime import date, datetime

import yfinance as yf
from pydantic import BaseModel


class OHLCVBar(BaseModel):
    """OHLCV bar for a single trading day."""
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


def get_spot_price(symbol: str) -> float:
    """Fetch current spot price for a symbol from yfinance."""
    ticker = yf.Ticker(symbol)
    # Use fast_info for quick access to current price
    try:
        price = ticker.fast_info.last_price
        if price and price > 0:
            return float(price)
    except Exception:
        pass

    # Fallback to history
    hist = ticker.history(period="1d")
    if hist.empty:
        raise ValueError(f"No price data found for {symbol}")
    return float(hist["Close"].iloc[-1])


def get_ohlcv(symbol: str, lookback_days: int) -> list[OHLCVBar]:
    """Fetch daily OHLCV data for a symbol from yfinance.

    Args:
        symbol: Stock ticker (e.g., "AAPL")
        lookback_days: Number of trading days to fetch

    Returns:
        List of OHLCV bars, most recent last
    """
    ticker = yf.Ticker(symbol)

    # Fetch with buffer for weekends/holidays
    calendar_days = int(lookback_days * 1.5) + 10
    hist = ticker.history(period=f"{calendar_days}d")

    if hist.empty:
        raise ValueError(f"No OHLCV data found for {symbol}")

    bars = []
    for idx, row in hist.iterrows():
        bar_date = idx.date() if hasattr(idx, 'date') else idx
        bars.append(OHLCVBar(
            date=bar_date,
            open=float(row["Open"]),
            high=float(row["High"]),
            low=float(row["Low"]),
            close=float(row["Close"]),
            volume=int(row["Volume"]),
        ))

    # Return most recent lookback_days
    return bars[-lookback_days:]


class OptionContract(BaseModel):
    symbol: str
    underlying: str
    option_type: str  # "call" or "put"
    strike: float
    expiration: date
    data_date: date
    bid: float | None
    ask: float | None
    bid_size: int | None
    ask_size: int | None
    last: float | None
    volume: int | None
    open_interest: int | None
    implied_vol: float | None
    delta: float | None
    gamma: float | None
    theta: float | None
    vega: float | None
    rho: float | None


def get_options_chain(symbol: str, as_of_date: date | None = None) -> list[OptionContract]:
    """Fetch options chain for a symbol from yfinance.

    Args:
        symbol: Stock ticker (e.g., "AAPL")
        as_of_date: Date for data_date field (default: today)

    Returns:
        List of all option contracts available
    """
    if as_of_date is None:
        as_of_date = date.today()

    ticker = yf.Ticker(symbol)
    expirations = ticker.options  # list of expiration date strings

    all_contracts = []

    for exp_str in expirations:
        try:
            chain = ticker.option_chain(exp_str)
        except Exception:
            continue

        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()

        # Process calls
        for _, row in chain.calls.iterrows():
            contract = _parse_row(row, symbol, exp_date, "call", as_of_date)
            if contract:
                all_contracts.append(contract)

        # Process puts
        for _, row in chain.puts.iterrows():
            contract = _parse_row(row, symbol, exp_date, "put", as_of_date)
            if contract:
                all_contracts.append(contract)

    return all_contracts


def _parse_row(
    row,
    underlying: str,
    expiration: date,
    option_type: str,
    as_of_date: date,
) -> OptionContract | None:
    """Parse a yfinance options DataFrame row into OptionContract."""
    strike = row.get("strike")
    if strike is None:
        return None

    return OptionContract(
        symbol=row.get("contractSymbol", ""),
        underlying=underlying,
        option_type=option_type,
        strike=float(strike),
        expiration=expiration,
        data_date=as_of_date,
        bid=_safe_float(row.get("bid")),
        ask=_safe_float(row.get("ask")),
        bid_size=_safe_int(row.get("bidSize")),
        ask_size=_safe_int(row.get("askSize")),
        last=_safe_float(row.get("lastPrice")),
        volume=_safe_int(row.get("volume")),
        open_interest=_safe_int(row.get("openInterest")),
        implied_vol=_safe_float(row.get("impliedVolatility")),
        # yfinance doesn't provide greeks
        delta=None,
        gamma=None,
        theta=None,
        vega=None,
        rho=None,
    )


def _safe_float(val) -> float | None:
    if val is None or (isinstance(val, float) and val != val):  # NaN check
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_int(val) -> int | None:
    if val is None or (isinstance(val, float) and val != val):  # NaN check
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None
