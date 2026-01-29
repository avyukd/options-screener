import logging
import click

from src.models.price_prior import PricePriorInput
from src.components.price_prior import compute_price_prior

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


@click.group()
def main():
    """Options mispricing research system."""
    pass


@main.command()
@click.argument("symbol")
@click.argument("target_price", type=float)
@click.argument("horizon_days", type=int)
def price_prior(symbol: str, target_price: float, horizon_days: int):
    """Compute price prior for a symbol.

    SYMBOL: Stock ticker (e.g., AAPL)
    TARGET_PRICE: Your target price
    HORIZON_DAYS: Days to target
    """
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target_price,
        horizon_days=horizon_days,
    )

    result = compute_price_prior(input)

    click.echo(f"\n{'='*50}")
    click.echo(f"Price Prior: {result.symbol}")
    click.echo(f"{'='*50}")
    click.echo(f"Spot Price:      ${result.spot_price:.2f}")
    click.echo(f"Target Price:    ${result.target_price:.2f}")
    click.echo(f"Horizon:         {result.horizon_days} days")
    click.echo(f"Required Move:   {result.required_move_pct:+.2%}")
    click.echo(f"Ann. Vol Equiv:  {result.required_move_annualized_vol_equiv:.1%}")
    click.echo(f"{'='*50}\n")


if __name__ == "__main__":
    main()
