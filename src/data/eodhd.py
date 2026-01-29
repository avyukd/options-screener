import os
from datetime import date, timedelta

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

EODHD_API_KEY = os.getenv("EODHD_API_KEY")
BASE_URL = "https://eodhd.com/api"


class OHLCVBar(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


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
    implied_vol: float | None  # provider-supplied IV
    delta: float | None
    gamma: float | None
    theta: float | None
    vega: float | None
    rho: float | None


def get_spot_price(symbol: str) -> float:
    """Fetch current spot price for a symbol from EODHD."""
    if not EODHD_API_KEY:
        raise ValueError("EODHD_API_KEY not found in environment")

    url = f"{BASE_URL}/real-time/{symbol}.US"
    params = {"api_token": EODHD_API_KEY, "fmt": "json"}

    response = httpx.get(url, params=params)
    response.raise_for_status()

    data = response.json()
    return float(data["close"])


def get_ohlcv(symbol: str, lookback_days: int) -> list[OHLCVBar]:
    """Fetch daily OHLCV data for a symbol from EODHD."""
    if not EODHD_API_KEY:
        raise ValueError("EODHD_API_KEY not found in environment")

    # Add buffer for weekends/holidays
    calendar_days = int(lookback_days * 1.5)
    start_date = date.today() - timedelta(days=calendar_days)

    url = f"{BASE_URL}/eod/{symbol}.US"
    params = {
        "api_token": EODHD_API_KEY,
        "fmt": "json",
        "from": start_date.isoformat(),
    }

    response = httpx.get(url, params=params)
    response.raise_for_status()

    data = response.json()
    bars = [
        OHLCVBar(
            date=row["date"],
            open=row["open"],
            high=row["high"],
            low=row["low"],
            close=row["close"],
            volume=int(row["volume"]),
        )
        for row in data
    ]

    # Return most recent lookback_days
    return bars[-lookback_days:]


def get_options_chain(symbol: str, as_of_date: date | None = None) -> list[OptionContract]:
    """Fetch options chain for a symbol from EODHD.

    Args:
        symbol: Stock ticker (e.g., "AAPL")
        as_of_date: Date to fetch options for (default: today)

    Returns:
        List of all option contracts available
    """
    if not EODHD_API_KEY:
        raise ValueError("EODHD_API_KEY not found in environment")

    if as_of_date is None:
        as_of_date = date.today()

    url = f"{BASE_URL}/v2/options/{symbol}.US"

    all_contracts = []
    offset = 0
    limit = 1000

    while True:
        params = {
            "api_token": EODHD_API_KEY,
            "from": as_of_date.isoformat(),
            "to": as_of_date.isoformat(),
            "page[offset]": offset,
            "page[limit]": limit,
        }

        response = httpx.get(url, params=params, timeout=60.0)
        response.raise_for_status()

        result = response.json()
        data = result.get("data", [])

        if not data:
            break

        for row in data:
            contract = OptionContract(
                symbol=row.get("symbol", ""),
                underlying=row.get("underlying_symbol", symbol),
                option_type=row.get("type", "").lower(),
                strike=float(row.get("strike", 0)),
                expiration=row.get("expiration", row.get("exp_date", as_of_date)),
                data_date=row.get("date", row.get("data_date", as_of_date)),
                bid=_safe_float(row.get("bid")),
                ask=_safe_float(row.get("ask")),
                bid_size=_safe_int(row.get("bid_size")),
                ask_size=_safe_int(row.get("ask_size")),
                last=_safe_float(row.get("last")),
                volume=_safe_int(row.get("volume")),
                open_interest=_safe_int(row.get("open_interest")),
                implied_vol=_safe_float(row.get("volatility")),
                delta=_safe_float(row.get("delta")),
                gamma=_safe_float(row.get("gamma")),
                theta=_safe_float(row.get("theta")),
                vega=_safe_float(row.get("vega")),
                rho=_safe_float(row.get("rho")),
            )
            all_contracts.append(contract)

        # Check if more pages
        if len(data) < limit:
            break
        offset += limit

    return all_contracts


def _safe_float(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_int(val) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None
