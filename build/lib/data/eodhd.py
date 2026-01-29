import os
import httpx
from dotenv import load_dotenv

load_dotenv()

EODHD_API_KEY = os.getenv("EODHD_API_KEY")
BASE_URL = "https://eodhd.com/api"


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
