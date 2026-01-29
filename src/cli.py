import logging
import csv
from pathlib import Path
import click

from src.models.price_prior import PricePriorInput
from src.models.trade_plan import AccountState, TradeConstructionConfig
from src.components.price_prior import compute_price_prior
from src.data.yfinance_options import get_spot_price
from src.components.market_behavior import compute_market_behavior
from src.components.options_surface import compute_options_surface
from src.components.misalignment import compute_misalignment
from src.components.gating import compute_gating
from src.components.trade_construction import construct_trade, construct_trades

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
@click.option("--target", "-t", required=True, type=float, help="Target price")
@click.option("--horizon",
              "-h",
              required=True,
              type=int,
              help="Days to target")
@click.option("--sector-etf",
              "-s",
              type=str,
              default=None,
              help="Sector ETF (default: SPY)")
def price_prior(symbol: str, target: float, horizon: int,
                sector_etf: str | None):
    """Compute price prior for a symbol."""
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    result = compute_price_prior(input)

    click.echo(f"\n{'='*50}")
    click.echo(f"Price Prior: {result.symbol}")
    click.echo(f"{'='*50}")
    click.echo(f"Spot Price:      ${result.spot_price:.2f}")
    click.echo(f"Target Price:    ${result.target_price:.2f}")
    click.echo(f"Horizon:         {result.horizon_days} days")
    click.echo(f"Sector ETF:      {result.sector_etf}")
    click.echo(f"Required Move:   {result.required_move_pct:+.2%}")
    click.echo(
        f"Ann. Vol Equiv:  {result.required_move_annualized_vol_equiv:.1%}")
    click.echo(f"{'='*50}\n")


@main.command()
@click.argument("symbol")
@click.option("--target", "-t", required=True, type=float, help="Target price")
@click.option("--horizon",
              "-h",
              required=True,
              type=int,
              help="Days to target")
@click.option("--sector-etf",
              "-s",
              type=str,
              default=None,
              help="Sector ETF (default: SPY)")
def market_behavior(symbol: str, target: float, horizon: int,
                    sector_etf: str | None):
    """Compute market behavior for a symbol (runs A → B)."""
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    prior = compute_price_prior(input)
    behavior = compute_market_behavior(prior)

    has_sector = behavior.sector_etf != "SPY"

    click.echo(f"\n{'='*60}")
    click.echo(f"Market Behavior: {behavior.symbol}")
    click.echo(f"{'='*60}")
    click.echo(f"Lookback:        {behavior.lookback_days} days")
    if has_sector:
        click.echo(f"Sector ETF:      {behavior.sector_etf}")

    # Latest rolling metrics
    click.echo(f"\n--- Rolling Metrics (latest) ---")
    for rm in behavior.rolling_metrics:
        vol = rm.realized_vol[-1].value if rm.realized_vol else 0
        beta_spy = rm.beta_spy[-1].value if rm.beta_spy else 0
        corr_spy = rm.corr_spy[-1].value if rm.corr_spy else 0
        click.echo(f"  {rm.window}d: vol={vol:.1%}")
        click.echo(f"       SPY:    beta={beta_spy:.2f}  corr={corr_spy:.2f}")
        if has_sector and rm.beta_sector and rm.corr_sector:
            beta_sec = rm.beta_sector[-1].value
            corr_sec = rm.corr_sector[-1].value
            click.echo(
                f"       Sector: beta={beta_sec:.2f}  corr={corr_sec:.2f}")

    # Relative strength
    rs = behavior.relative_strength
    click.echo(f"\n--- Relative Strength (latest) ---")
    if rs.vs_spy:
        click.echo(f"  vs SPY:    {rs.vs_spy[-1].value:.3f}")
    if rs.vs_sector:
        click.echo(f"  vs Sector: {rs.vs_sector[-1].value:.3f}")

    # Path diagnostics
    pd = behavior.path_diagnostics
    click.echo(f"\n--- Path Diagnostics ---")
    click.echo(
        f"  Gaps: {pd.gaps.gap_count} (>{pd.gaps.gap_threshold_pct:.0%}), "
        f"mean={pd.gaps.mean_gap_size:.2%}, dir={pd.gaps.gap_directionality:+.2f}"
    )
    click.echo(
        f"  Trend: signed_ratio={pd.trend_chop.signed_return_ratio:+.2f}, "
        f"pos_mag={pd.trend_chop.positive_magnitude_ratio:.2f}, "
        f"run_len={pd.trend_chop.mean_run_length:.1f}")

    # Flags
    if behavior.diagnostic_flags:
        click.echo(f"\n--- Flags ---")
        for flag in behavior.diagnostic_flags:
            click.echo(f"  • {flag}")

    click.echo(f"{'='*60}\n")


@main.command()
@click.argument("symbol")
@click.option("--target", "-t", required=True, type=float, help="Target price")
@click.option("--horizon",
              "-h",
              required=True,
              type=int,
              help="Days to target")
@click.option("--sector-etf",
              "-s",
              type=str,
              default=None,
              help="Sector ETF (default: SPY)")
def options_surface(symbol: str, target: float, horizon: int,
                    sector_etf: str | None):
    """Compute options surface representation (runs A → Cₐ)."""
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    prior = compute_price_prior(input)
    surface = compute_options_surface(prior)

    click.echo(f"\n{'='*70}")
    click.echo(f"Options Surface: {surface.symbol}")
    click.echo(f"{'='*70}")
    click.echo(
        f"Spot: ${surface.spot_price:.2f}  |  Target: ${surface.target_price:.2f}"
    )
    click.echo(f"As of: {surface.as_of}")
    click.echo(
        f"Contracts: {surface.contracts_fetched} fetched → {surface.contracts_after_filter} filtered"
    )
    click.echo(
        f"Expiries: {len(surface.expirations_used)}  |  Strikes: {surface.strike_range[0]:.0f} - {surface.strike_range[1]:.0f}"
    )

    # Implied moves / term structure
    click.echo(f"\n--- Term Structure & Implied Moves ---")
    for im in surface.implied_moves:
        click.echo(
            f"  {im.expiration} ({im.dte:3d}d): ATM IV={im.atm_iv:.1%}  Implied Move={im.implied_move_pct:.1%}"
        )

    # Call skew
    click.echo(f"\n--- Call Skew ---")
    by_exp = {}
    for cs in surface.call_skew:
        by_exp.setdefault(cs.expiration, []).append(cs)

    for exp in sorted(by_exp.keys()):
        skews = by_exp[exp]
        skew_strs = [
            f"{cs.strike_pct_from_spot:.0%}:{cs.skew:+.1%}"
            for cs in sorted(skews, key=lambda x: x.strike)
        ]
        click.echo(f"  {exp}: {', '.join(skew_strs)}")

    # Local curvature at target
    click.echo(
        f"\n--- Curvature Near Target (${surface.target_price:.0f}) ---")
    for lc in surface.local_curvature:
        iv_str = f"{lc.iv_at_target:.1%}" if lc.iv_at_target else "N/A"
        slope_str = f"{lc.iv_slope:.4f}" if lc.iv_slope else "N/A"
        click.echo(f"  {lc.expiration}: IV={iv_str}  slope={slope_str}")

    # Liquidity
    click.echo(f"\n--- Liquidity ---")
    for liq in surface.liquidity:
        spread_str = f"{liq.avg_spread_pct:.1%}" if liq.avg_spread_pct else "N/A"
        click.echo(
            f"  {liq.expiration}: spread={spread_str}  vol={liq.total_volume:,}  OI={liq.total_open_interest:,}  liquid_strikes={liq.liquid_strike_count}"
        )

    # Surface deltas
    if surface.surface_deltas and surface.prior_snapshot_date:
        click.echo(f"\n--- Changes vs {surface.prior_snapshot_date} ---")
        for sd in surface.surface_deltas:
            parts = []
            if sd.delta_atm_iv is not None:
                parts.append(f"ΔATM={sd.delta_atm_iv:+.1%}")
            if sd.delta_call_skew_10pct is not None:
                parts.append(f"Δskew10%={sd.delta_call_skew_10pct:+.1%}")
            if parts:
                click.echo(f"  {sd.expiration}: {', '.join(parts)}")

    click.echo(f"{'='*70}\n")


@main.command()
@click.argument("symbol")
@click.option("--target", "-t", required=True, type=float, help="Target price")
@click.option("--horizon",
              "-h",
              required=True,
              type=int,
              help="Days to target")
@click.option("--sector-etf",
              "-s",
              type=str,
              default=None,
              help="Sector ETF (default: SPY)")
def misalignment(symbol: str, target: float, horizon: int,
                 sector_etf: str | None):
    """Compute misalignment analysis (runs A → B → Cₐ → C_b)."""
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    prior = compute_price_prior(input)
    behavior = compute_market_behavior(prior)
    surface = compute_options_surface(prior)
    misalign = compute_misalignment(prior, behavior, surface)

    click.echo(f"\n{'='*70}")
    click.echo(f"Misalignment Analysis: {misalign.symbol}")
    click.echo(f"{'='*70}")
    click.echo(
        f"Spot: ${misalign.spot_price:.2f}  |  Target: ${misalign.target_price:.2f}  |  Horizon: {misalign.horizon_days}d"
    )

    # Alignment summaries
    click.echo(f"\n--- Alignment Summary ---")
    for align in [
            misalign.magnitude_alignment, misalign.skew_alignment,
            misalign.timing_alignment, misalign.path_alignment
    ]:
        status_icon = {
            "aligned": "✓",
            "misaligned": "✗",
            "unclear": "?"
        }.get(align.status, "?")
        metric_str = f" [{align.key_metric:.2f}]" if align.key_metric is not None else ""
        click.echo(
            f"  {status_icon} {align.dimension.upper()}: {align.description}{metric_str}"
        )

    # Evidence traces (summary for primary expiry)
    if misalign.evidence_traces:
        # Find trace closest to horizon
        primary = min(misalign.evidence_traces,
                      key=lambda e: abs(e.dte - horizon))
        click.echo(
            f"\n--- Evidence @ {primary.expiration} ({primary.dte}d) ---")

        if primary.magnitude:
            m = primary.magnitude
            click.echo(f"  Magnitude:")
            click.echo(
                f"    Thesis requires: {m.thesis_required_move_pct:+.1%}")
            click.echo(
                f"    Options imply:   {m.options_implied_move_pct:.1%}")
            click.echo(
                f"    ATM IV: {m.options_atm_iv:.1%}  |  RV20d: {m.realized_vol_20d:.1%}  |  RV60d: {m.realized_vol_60d:.1%}"
            )
            click.echo(
                f"    IV/RV20d: {m.implied_vs_realized_20d:.2f}x  |  IV/RV60d: {m.implied_vs_realized_60d:.2f}x"
            )

        if primary.skew:
            s = primary.skew
            click.echo(f"  Skew:")
            skew_parts = []
            if s.call_skew_at_10pct is not None:
                skew_parts.append(f"+10%={s.call_skew_at_10pct:+.1%}")
            if s.call_skew_at_20pct is not None:
                skew_parts.append(f"+20%={s.call_skew_at_20pct:+.1%}")
            if s.call_skew_at_target is not None:
                skew_parts.append(f"target={s.call_skew_at_target:+.1%}")
            click.echo(
                f"    Call skew: {', '.join(skew_parts) if skew_parts else 'N/A'}"
            )
            click.echo(
                f"    Historical: gap_dir={s.historical_gap_directionality:+.2f}, trend={s.historical_trend_ratio:+.2f}"
            )

        if primary.path:
            p = primary.path
            click.echo(f"  Path:")
            atr_str = f"{p.atr_ratio_20_60:.2f}" if p.atr_ratio_20_60 else "N/A"
            click.echo(
                f"    Compression: {'YES' if p.compression_detected else 'NO'} (ATR20/60={atr_str})"
            )
            click.echo(
                f"    Choppy: {'YES' if p.choppy else 'NO'} (run_len={p.mean_run_length:.1f})"
            )
            if p.iv_percentile_estimate:
                click.echo(f"    IV vs RV: {p.iv_percentile_estimate:.2f}x")

    click.echo(f"{'='*70}\n")


@main.command()
@click.argument("symbol")
@click.option("--target", "-t", required=True, type=float, help="Target price")
@click.option("--horizon",
              "-h",
              required=True,
              type=int,
              help="Days to target")
@click.option("--sector-etf",
              "-s",
              type=str,
              default=None,
              help="Sector ETF (default: SPY)")
def scan(symbol: str, target: float, horizon: int, sector_etf: str | None):
    """Full pipeline scan (A → B → Cₐ → C_b → D)."""
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    click.echo(f"\nRunning full pipeline for {symbol.upper()}...")

    prior = compute_price_prior(input)
    click.echo(
        f"  ✓ Price Prior: {prior.required_move_pct:+.1%} required move")

    behavior = compute_market_behavior(prior)
    rv_20 = behavior.rolling_metrics[0].realized_vol[
        -1].value if behavior.rolling_metrics else 0
    click.echo(f"  ✓ Market Behavior: {rv_20:.1%} realized vol (20d)")

    surface = compute_options_surface(prior)
    click.echo(
        f"  ✓ Options Surface: {len(surface.expirations_used)} expiries, {surface.contracts_after_filter} contracts"
    )

    misalign = compute_misalignment(prior, behavior, surface)
    click.echo(f"  ✓ Misalignment: analyzed")

    candidate = compute_gating(prior, behavior, misalign)
    click.echo(f"  ✓ Gating: complete")

    # Display result
    flag_icon = {
        "READY": "🟢",
        "WATCH": "🟡",
        "REJECT": "🔴",
    }.get(candidate.readiness_flag.value, "⚪")

    click.echo(f"\n{'='*70}")
    click.echo(
        f"{flag_icon} {candidate.readiness_flag.value}: {candidate.symbol}")
    click.echo(f"{'='*70}")
    click.echo(f"Summary: {candidate.summary}")

    if candidate.expiry_focus:
        click.echo(f"Expiry Focus: {candidate.expiry_focus}")

    click.echo(f"\n--- Factors ---")
    for reason in candidate.reasons:
        icon = {
            "positive": "+",
            "negative": "-",
            "neutral": "○"
        }.get(reason.assessment, "?")
        click.echo(f"  [{icon}] {reason.factor}: {reason.description}")

    click.echo(f"{'='*70}\n")


@main.command()
@click.argument("symbol")
@click.option("--target", "-t", required=True, type=float, help="Target price")
@click.option("--horizon",
              "-h",
              required=True,
              type=int,
              help="Days to target")
@click.option("--sector-etf",
              "-s",
              type=str,
              default=None,
              help="Sector ETF (default: SPY)")
@click.option("--account-value",
              "-a",
              type=float,
              default=None,
              help="Account value in dollars (optional)")
@click.option("--max-risk",
              "-r",
              default=0.02,
              type=float,
              help="Max risk per trade as decimal (default: 0.02)")
def trade_plan(
    symbol: str,
    target: float,
    horizon: int,
    sector_etf: str | None,
    account_value: float | None,
    max_risk: float,
):
    """Construct trade plan (A → B → Cₐ → C_b → D → E)."""
    input = PricePriorInput(
        symbol=symbol.upper(),
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    account = None
    if account_value:
        account = AccountState(
            account_value=account_value,
            max_risk_per_trade=max_risk,
        )

    click.echo(
        f"\nRunning full pipeline + trade construction for {symbol.upper()}..."
    )

    prior = compute_price_prior(input)
    behavior = compute_market_behavior(prior)
    surface = compute_options_surface(prior)
    misalign = compute_misalignment(prior, behavior, surface)
    candidate = compute_gating(prior, behavior, misalign)

    if candidate.readiness_flag.value != "READY":
        click.echo(
            f"\n⚠️  Candidate is {candidate.readiness_flag.value}, not READY")
        click.echo(f"   {candidate.summary}")
        click.echo(f"   Trade construction requires READY status.\n")
        return

    plan = construct_trade(candidate, prior, surface, misalign, account)

    click.echo(f"\n{'='*70}")
    click.echo(f"Trade Plan: {plan.symbol}")
    click.echo(f"{'='*70}")

    click.echo(f"\n--- Structure ---")
    click.echo(f"  Type: {plan.structure_type.value}")
    click.echo(f"  Rationale: {plan.structure_rationale}")

    click.echo(f"\n--- Legs ---")
    for leg in plan.legs:
        action = "BUY" if leg.leg_type.value.startswith("buy") else "SELL"
        option_type = "C" if "call" in leg.leg_type.value else "P"
        price_str = f"@ ${leg.estimated_price:.2f}" if leg.estimated_price else ""
        click.echo(
            f"  {action} {leg.quantity}x {leg.strike:.0f}{option_type} {leg.expiration} {price_str}"
        )

    click.echo(f"\n--- Risk/Reward ---")
    rr = plan.risk_reward
    click.echo(f"  Max Loss/Unit:   ${plan.max_loss_per_unit:,.2f}")
    click.echo(f"  Max Profit/Unit: ${rr.max_profit:,.2f}")
    click.echo(f"  Cost/Unit:       ${plan.total_cost_per_unit:,.2f}")
    click.echo(f"  Max Profit %:    {rr.max_profit_pct:.1%}")
    click.echo(f"  Reward/Risk:     {rr.reward_risk_ratio:.2f}x")
    click.echo(f"  ROIC at Target:  {rr.roic_at_target:.1%}")

    click.echo(f"\n--- Probabilities (IV-implied) ---")
    click.echo(f"  P(ITM):          {rr.prob_itm:.1%}")
    click.echo(f"  P(Profit):       {rr.prob_profit:.1%}")
    click.echo(f"  P(Target):       {rr.prob_target:.1%}")

    if plan.quantity is not None:
        click.echo(f"\n--- Position Sizing ---")
        click.echo(f"  Quantity:    {plan.quantity} unit(s)")
        click.echo(f"  Total Cost:  ${plan.total_cost:,.2f}")
        click.echo(
            f"  Max Loss:    ${plan.max_loss:,.2f} ({plan.risk_pct:.2%} of account)"
        )

    click.echo(f"\n--- Targets ---")
    be_str = ", ".join([f"${b:.2f}" for b in plan.breakevens])
    click.echo(f"  Breakeven(s): {be_str}")
    click.echo(
        f"  Target Region: ${plan.target_region[0]:.2f} - ${plan.target_region[1]:.2f}"
    )

    click.echo(f"\n--- Entry Rules ---")
    for rule in plan.entry_rules:
        click.echo(f"  • {rule.description}")

    click.echo(f"\n--- Exit Rules ---")
    for rule in plan.exit_rules:
        click.echo(f"  [{rule.target_type}] {rule.description}")

    click.echo(f"\n--- Invalidation ---")
    for rule in plan.invalidation_rules:
        click.echo(f"  ✗ {rule.description}")

    click.echo(f"{'='*70}\n")


@main.command()
@click.argument("watchlist_path", type=click.Path(exists=True))
@click.option("--output",
              "-o",
              type=click.Path(),
              default=None,
              help="Output PSV path (default: stdout)")
@click.option("--max-structures",
              "-m",
              type=int,
              default=1,
              help="Max structures per symbol (default: 1)")
@click.option("--account-value",
              "-a",
              type=float,
              default=None,
              help="Account value in dollars (optional)")
@click.option("--max-risk",
              "-r",
              default=0.02,
              type=float,
              help="Max risk per trade as decimal (default: 0.02)")
def watchlist(
    watchlist_path: str,
    output: str | None,
    max_structures: int,
    account_value: float | None,
    max_risk: float,
):
    """
    Process watchlist and output results as PSV.

    WATCHLIST_PATH: Path to watchlist.psv file with columns:
    ticker|pct_price_move|price_target|sector_etf|horizon|comment
    """
    account = None
    if account_value:
        account = AccountState(account_value=account_value,
                               max_risk_per_trade=max_risk)

    config = TradeConstructionConfig(max_structures=max_structures)

    # Read watchlist
    rows = _read_watchlist(watchlist_path)
    if not rows:
        click.echo("No valid rows in watchlist.")
        return

    # Process each row
    results = []
    for row in rows:
        ticker = row["ticker"].upper()
        click.echo(f"Processing {ticker}...", err=True)

        try:
            result = _process_watchlist_row(row, account, config)
            results.extend(result)
        except Exception as e:
            # Add error row
            results.append({
                "ticker": ticker,
                "status": "ERROR",
                "error": str(e),
                "structure": "",
                "expiry": "",
                "legs": "",
                "exit_price": "",
                "entry_mid": "",
                "entry_bid": "",
                "entry_ask": "",
                "entry_last": "",
                "price_source": "",
                "max_loss": "",
                "max_profit": "",
                "reward_risk": "0.00",
                "prob_profit": "",
                "prob_target": "",
                "iv_ratio": "",
                "atm_iv": "",
                "skew": "",
                "rationale": "",
            })

    # Output results
    _write_results(results, output)


def _read_watchlist(path: str) -> list[dict]:
    """Read watchlist PSV file."""
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f, delimiter="|")
        for row in reader:
            # Skip empty rows
            if not row.get("ticker"):
                continue
            rows.append(row)
    return rows


def _parse_pct(value: str) -> float | None:
    """Parse percentage string like '+15%' or '-10%' to decimal."""
    if not value or value.strip().upper() in ("", "N/A", "NA"):
        return None
    value = value.strip().replace("%", "")
    return float(value) / 100


def _process_watchlist_row(
    row: dict,
    account: AccountState | None,
    config: TradeConstructionConfig,
) -> list[dict]:
    """Process a single watchlist row and return result dicts."""
    ticker = row["ticker"].upper()
    pct_move = _parse_pct(row.get("pct_price_move", ""))
    price_target_str = row.get("price_target", "").strip()
    sector_etf = row.get("sector_etf", "").strip() or None
    horizon = int(row.get("horizon", "30"))
    comment = row.get("comment", "").strip()

    if sector_etf and sector_etf.upper() in ("", "N/A", "NA"):
        sector_etf = None

    # Get spot price directly
    spot = get_spot_price(ticker)

    # Determine target price
    if pct_move is not None:
        target = spot * (1 + pct_move)
    elif price_target_str and price_target_str.upper() not in ("", "N/A",
                                                               "NA"):
        target = float(price_target_str)
    else:
        raise ValueError(f"No target specified for {ticker}")

    # Now run full pipeline
    input_data = PricePriorInput(
        symbol=ticker,
        target_price=target,
        horizon_days=horizon,
        sector_etf=sector_etf,
    )

    prior = compute_price_prior(input_data)
    behavior = compute_market_behavior(prior)
    surface = compute_options_surface(prior)
    misalign = compute_misalignment(prior, behavior, surface)
    candidate = compute_gating(prior, behavior, misalign)

    # Get key metrics for output
    iv_ratio = 1.0
    atm_iv = 0.0
    skew = 0.0

    if misalign.evidence_traces:
        primary = min(misalign.evidence_traces,
                      key=lambda e: abs(e.dte - horizon))
        if primary.magnitude:
            iv_ratio = primary.magnitude.implied_vs_realized_20d
            atm_iv = primary.magnitude.options_atm_iv
        if primary.skew and primary.skew.call_skew_at_10pct is not None:
            skew = primary.skew.call_skew_at_10pct

    # Base result info
    status = candidate.readiness_flag.value
    results = []

    if status != "READY":
        # Not ready - return single row with status
        results.append({
            "ticker": ticker,
            "status": status,
            "error": "",
            "structure": "",
            "expiry": "",
            "legs": "",
            "exit_price": "",
            "entry_mid": "",
            "entry_bid": "",
            "entry_ask": "",
            "entry_last": "",
            "price_source": "",
            "max_loss": "",
            "max_profit": "",
            "reward_risk": "0.00",
            "prob_profit": "",
            "prob_target": "",
            "iv_ratio": f"{iv_ratio:.2f}",
            "atm_iv": f"{atm_iv:.1%}",
            "skew": f"{skew:+.1%}",
            "rationale": candidate.summary,
        })
        return results

    # READY - construct trade(s)
    plans = construct_trades(candidate, prior, surface, misalign, account,
                             config)

    if not plans:
        results.append({
            "ticker": ticker,
            "status": "READY",
            "error": "No valid structures",
            "structure": "",
            "expiry": "",
            "legs": "",
            "exit_price": "",
            "entry_mid": "",
            "entry_bid": "",
            "entry_ask": "",
            "entry_last": "",
            "price_source": "",
            "max_loss": "",
            "max_profit": "",
            "reward_risk": "0.00",
            "prob_profit": "",
            "prob_target": "",
            "iv_ratio": f"{iv_ratio:.2f}",
            "atm_iv": f"{atm_iv:.1%}",
            "skew": f"{skew:+.1%}",
            "rationale": "",
        })
        return results

    for plan in plans:
        # Format legs
        legs_parts = []
        for leg in plan.legs:
            action = "B" if leg.leg_type.value.startswith("buy") else "S"
            opt_type = "C" if "call" in leg.leg_type.value else "P"
            legs_parts.append(
                f"{action}{leg.quantity}x{leg.strike:.0f}{opt_type}")
        legs_str = " ".join(legs_parts)

        # Get pricing from primary (first long) leg
        primary_leg = next(
            (l for l in plan.legs if l.leg_type.value.startswith("buy")),
            plan.legs[0] if plan.legs else None)
        pricing = primary_leg.pricing if primary_leg else None

        entry_mid = f"${pricing.mid:.2f}" if pricing and pricing.mid else ""
        entry_bid = f"${pricing.bid:.2f}" if pricing and pricing.bid else ""
        entry_ask = f"${pricing.ask:.2f}" if pricing and pricing.ask else ""
        entry_last = f"${pricing.last:.2f}" if pricing and pricing.last else ""
        price_source = pricing.source if pricing else ""

        exit_price_str = f"${plan.exit_price:.2f}" if plan.exit_price else ""

        rr = plan.risk_reward
        results.append({
            "ticker":
            ticker,
            "status":
            "READY",
            "error":
            "",
            "structure":
            plan.structure_type.value,
            "expiry":
            str(plan.legs[0].expiration) if plan.legs else "",
            "legs":
            legs_str,
            "exit_price":
            exit_price_str,
            "entry_mid":
            entry_mid,
            "entry_bid":
            entry_bid,
            "entry_ask":
            entry_ask,
            "entry_last":
            entry_last,
            "price_source":
            price_source,
            "max_loss":
            f"${plan.max_loss_per_unit:.0f}",
            "max_profit":
            f"${rr.max_profit:.0f}",
            "reward_risk":
            f"{rr.reward_risk_ratio:.2f}",
            "prob_profit":
            f"{rr.prob_profit:.1%}",
            "prob_target":
            f"{rr.prob_target:.1%}",
            "iv_ratio":
            f"{iv_ratio:.2f}",
            "atm_iv":
            f"{atm_iv:.1%}",
            "skew":
            f"{skew:+.1%}",
            "rationale":
            plan.structure_rationale,
        })

    return results


def _write_results(results: list[dict], output_path: str | None):
    """Write results to PSV file or stdout, sorted by reward_risk descending."""
    if not results:
        return

    # Sort by reward_risk descending (best opportunities first)
    def sort_key(r):
        try:
            return float(r.get("reward_risk", "0"))
        except ValueError:
            return 0.0

    results.sort(key=sort_key, reverse=True)

    fieldnames = [
        "ticker", "status", "structure", "expiry", "legs", "exit_price",
        "entry_mid", "entry_bid", "entry_ask", "entry_last", "price_source",
        "max_loss", "max_profit", "reward_risk", "prob_profit", "prob_target",
        "iv_ratio", "atm_iv", "skew", "rationale", "error"
    ]

    if output_path:
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f,
                                    fieldnames=fieldnames,
                                    delimiter="|",
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        click.echo(f"Results written to {output_path}", err=True)
    else:
        # Write to stdout
        writer = csv.DictWriter(click.get_text_stream("stdout"),
                                fieldnames=fieldnames,
                                delimiter="|",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
