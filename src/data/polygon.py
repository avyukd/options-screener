import os
from datetime import date, datetime

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

POLYGON_API_KEY = os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"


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
    """Fetch options chain for a symbol from Polygon.

    Args:
        symbol: Stock ticker (e.g., "AAPL")
        as_of_date: Date for snapshot (default: today, used for data_date)

    Returns:
        List of all option contracts available
    """
    if not POLYGON_API_KEY:
        raise ValueError("POLYGON_API_KEY not found in environment")

    if as_of_date is None:
        as_of_date = date.today()

    url = f"{BASE_URL}/v3/snapshot/options/{symbol}"

    all_contracts = []
    next_url = url

    while next_url:
        params = {"apiKey": POLYGON_API_KEY, "limit": 250}

        # For pagination, next_url already has params, so handle differently
        if next_url != url:
            response = httpx.get(f"{next_url}&apiKey={POLYGON_API_KEY}", timeout=60.0)
        else:
            response = httpx.get(next_url, params=params, timeout=60.0)

        response.raise_for_status()
        result = response.json()

        for item in result.get("results", []):
            contract = _parse_contract(item, symbol, as_of_date)
            if contract:
                all_contracts.append(contract)

        # Handle pagination
        next_url = result.get("next_url")

    return all_contracts


def _parse_contract(item: dict, underlying: str, as_of_date: date) -> OptionContract | None:
    """Parse a Polygon options snapshot result into OptionContract."""
    details = item.get("details", {})
    greeks = item.get("greeks", {})
    last_quote = item.get("last_quote", {})
    last_trade = item.get("last_trade", {})
    day = item.get("day", {})

    # Extract contract details
    contract_type = details.get("contract_type", "").lower()
    if contract_type not in ("call", "put"):
        return None

    strike = details.get("strike_price")
    if strike is None:
        return None

    # Parse expiration date
    exp_str = details.get("expiration_date")
    if not exp_str:
        return None

    try:
        expiration = datetime.strptime(exp_str, "%Y-%m-%d").date()
    except ValueError:
        return None

    # Extract pricing
    bid = last_quote.get("bid")
    ask = last_quote.get("ask")
    bid_size = last_quote.get("bid_size")
    ask_size = last_quote.get("ask_size")

    # Last trade price
    last = last_trade.get("price") if last_trade else None

    # Volume and OI
    volume = day.get("volume")
    open_interest = item.get("open_interest")

    # IV and Greeks
    implied_vol = item.get("implied_volatility")
    delta = greeks.get("delta")
    gamma = greeks.get("gamma")
    theta = greeks.get("theta")
    vega = greeks.get("vega")
    rho = greeks.get("rho")

    return OptionContract(
        symbol=details.get("ticker", ""),
        underlying=underlying,
        option_type=contract_type,
        strike=float(strike),
        expiration=expiration,
        data_date=as_of_date,
        bid=_safe_float(bid),
        ask=_safe_float(ask),
        bid_size=_safe_int(bid_size),
        ask_size=_safe_int(ask_size),
        last=_safe_float(last),
        volume=_safe_int(volume),
        open_interest=_safe_int(open_interest),
        implied_vol=_safe_float(implied_vol),
        delta=_safe_float(delta),
        gamma=_safe_float(gamma),
        theta=_safe_float(theta),
        vega=_safe_float(vega),
        rho=_safe_float(rho),
    )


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
