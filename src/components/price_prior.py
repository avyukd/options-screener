import logging
import math

from src.models.price_prior import PricePrior, PricePriorInput
from src.data.yfinance_options import get_spot_price

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


def compute_price_prior(input: PricePriorInput) -> PricePrior:
    """Component A: Convert human thesis into structured price prior."""

    assert input.horizon_days > 0, "horizon_days must be positive"
    assert input.target_price > 0, "target_price must be positive"

    spot_price = get_spot_price(input.symbol)
    logger.info(f"{input.symbol}: spot=${spot_price:.2f}, target=${input.target_price:.2f}")

    required_move_pct = (input.target_price - spot_price) / spot_price

    # Annualized vol equivalent: what annualized vol would make this a 1-sigma move?
    # move = vol * sqrt(T) => vol = move / sqrt(T)
    horizon_years = input.horizon_days / TRADING_DAYS_PER_YEAR
    required_move_annualized_vol_equiv = abs(required_move_pct) / math.sqrt(horizon_years)

    catalyst_dates = input.catalyst_calendar or []

    # Warnings for suspicious inputs
    if abs(required_move_pct) > 0.5:
        logger.warning(f"Large move required: {required_move_pct:.1%}")

    if required_move_annualized_vol_equiv > 1.0:
        logger.warning(
            f"Required move implies {required_move_annualized_vol_equiv:.0%} annualized vol"
        )

    if input.horizon_days > 180:
        logger.warning(f"Long horizon: {input.horizon_days} days")

    sector_etf = input.sector_etf or "SPY"

    return PricePrior(
        symbol=input.symbol,
        spot_price=spot_price,
        target_price=input.target_price,
        horizon_days=input.horizon_days,
        sector_etf=sector_etf,
        required_move_pct=required_move_pct,
        required_move_annualized_vol_equiv=required_move_annualized_vol_equiv,
        catalyst_dates=catalyst_dates,
    )
