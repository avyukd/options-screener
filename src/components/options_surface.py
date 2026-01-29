import json
import logging
import math
from datetime import date
from pathlib import Path

from src.models.price_prior import PricePrior
from src.models.options_surface import (
    OptionsSurfaceState,
    ImpliedMove,
    CallSkewPoint,
    TermStructurePoint,
    LocalCurvature,
    LiquidityMetrics,
    SurfaceDelta,
    ContractPricing,
)
from src.data.yfinance_options import get_options_chain, OptionContract

logger = logging.getLogger(__name__)

SNAPSHOTS_DIR = Path("data/snapshots")
TRADING_DAYS_PER_YEAR = 252
OI_LIQUIDITY_THRESHOLD = 100  # minimum OI to consider a strike "liquid"


def compute_options_surface(
    price_prior: PricePrior,
    as_of_date: date | None = None,
) -> OptionsSurfaceState:
    """Component Cₐ: Extract options surface representation."""

    if as_of_date is None:
        as_of_date = date.today()

    spot = price_prior.spot_price
    target = price_prior.target_price
    horizon = price_prior.horizon_days

    # Fetch full chain
    all_contracts = get_options_chain(price_prior.symbol, as_of_date)
    contracts_fetched = len(all_contracts)

    if not all_contracts:
        raise ValueError(f"No options data found for {price_prior.symbol}")

    # Filter expiries
    filtered_expiries = _select_expiries(all_contracts, horizon, as_of_date)

    # Filter strikes
    filtered_contracts = _filter_strikes(all_contracts, filtered_expiries, spot, target)
    contracts_after_filter = len(filtered_contracts)

    # Group by expiry
    by_expiry = _group_by_expiry(filtered_contracts)

    # Compute metrics
    implied_moves = _compute_implied_moves(by_expiry, spot, as_of_date)
    atm_ivs = {im.expiration: im.atm_iv for im in implied_moves}

    call_skew = _compute_call_skew(by_expiry, spot, target, atm_ivs)
    term_structure = [
        TermStructurePoint(expiration=im.expiration, dte=im.dte, atm_iv=im.atm_iv)
        for im in implied_moves
    ]
    local_curvature = _compute_local_curvature(by_expiry, target, atm_ivs)
    liquidity = _compute_liquidity(by_expiry)

    # Load prior snapshot and compute deltas
    prior_snapshot, prior_date = _load_prior_snapshot(price_prior.symbol)
    surface_deltas = None
    if prior_snapshot:
        surface_deltas = _compute_surface_deltas(
            implied_moves, call_skew, prior_snapshot, spot
        )

    # Convert filtered contracts to ContractPricing
    contract_pricing = _build_contract_pricing(filtered_contracts)

    result = OptionsSurfaceState(
        symbol=price_prior.symbol,
        spot_price=spot,
        target_price=target,
        as_of=as_of_date,
        prior_snapshot_date=prior_date,
        implied_moves=implied_moves,
        call_skew=call_skew,
        term_structure=term_structure,
        local_curvature=local_curvature,
        liquidity=liquidity,
        surface_deltas=surface_deltas,
        expirations_used=sorted(by_expiry.keys()),
        strike_range=_get_strike_range(filtered_contracts),
        contracts_fetched=contracts_fetched,
        contracts_after_filter=contracts_after_filter,
        contracts=contract_pricing,
    )

    # Save snapshot for future comparison
    _save_snapshot(result)

    return result


def _select_expiries(
    contracts: list[OptionContract],
    horizon: int,
    as_of: date,
) -> list[date]:
    """Select 8-12 expiries spread across near/mid/far."""
    min_dte = max(7, int(0.25 * horizon))
    max_dte = min(730, int(2.0 * horizon))

    # Get unique expiries within range
    expiries = set()
    for c in contracts:
        dte = (c.expiration - as_of).days
        if min_dte <= dte <= max_dte:
            expiries.add(c.expiration)

    expiries = sorted(expiries)

    if len(expiries) <= 12:
        return expiries

    # Downsample to 8-12, spread across near/mid/far
    n = len(expiries)
    # Take ~4 near, ~4 mid, ~4 far
    near = expiries[: n // 3]
    mid = expiries[n // 3 : 2 * n // 3]
    far = expiries[2 * n // 3 :]

    selected = []
    for segment in [near, mid, far]:
        if len(segment) <= 4:
            selected.extend(segment)
        else:
            # Evenly sample 4 from segment
            indices = [int(i * (len(segment) - 1) / 3) for i in range(4)]
            selected.extend([segment[i] for i in indices])

    return sorted(set(selected))[:12]


def _filter_strikes(
    contracts: list[OptionContract],
    expiries: list[date],
    spot: float,
    target: float,
) -> list[OptionContract]:
    """Filter strikes to relevant range around spot and target."""
    expiry_set = set(expiries)

    # Define strike bands
    spot_low, spot_high = 0.7 * spot, 1.3 * spot
    target_low, target_high = 0.9 * target, 1.1 * target

    filtered = []
    for c in contracts:
        if c.expiration not in expiry_set:
            continue

        # Include if in spot band or target band
        in_spot_band = spot_low <= c.strike <= spot_high
        in_target_band = target_low <= c.strike <= target_high

        if in_spot_band or in_target_band:
            filtered.append(c)

    # Downsample per expiry if too many strikes
    return _downsample_strikes(filtered, spot, max_per_expiry=60)


def _downsample_strikes(
    contracts: list[OptionContract],
    spot: float,
    max_per_expiry: int,
) -> list[OptionContract]:
    """Downsample strikes with higher density near ATM."""
    by_expiry: dict[date, list[OptionContract]] = {}
    for c in contracts:
        by_expiry.setdefault(c.expiration, []).append(c)

    result = []
    for exp, exp_contracts in by_expiry.items():
        # Get unique strikes
        strikes = sorted(set(c.strike for c in exp_contracts))

        if len(strikes) <= max_per_expiry:
            result.extend(exp_contracts)
            continue

        # Sample with higher density near ATM
        selected_strikes = _sample_strikes_near_atm(strikes, spot, max_per_expiry)
        selected_set = set(selected_strikes)
        result.extend([c for c in exp_contracts if c.strike in selected_set])

    return result


def _sample_strikes_near_atm(
    strikes: list[float],
    spot: float,
    n: int,
) -> list[float]:
    """Sample n strikes with higher density near ATM."""
    if len(strikes) <= n:
        return strikes

    # Find ATM index
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))

    # Weight by distance from ATM (closer = higher weight)
    weights = []
    for i, s in enumerate(strikes):
        dist = abs(i - atm_idx)
        weight = 1.0 / (1.0 + dist * 0.3)
        weights.append(weight)

    # Normalize
    total = sum(weights)
    weights = [w / total for w in weights]

    # Sample based on weights (deterministic: take highest weighted)
    indexed = sorted(enumerate(weights), key=lambda x: -x[1])
    selected_indices = sorted([idx for idx, _ in indexed[:n]])

    return [strikes[i] for i in selected_indices]


def _group_by_expiry(
    contracts: list[OptionContract],
) -> dict[date, list[OptionContract]]:
    """Group contracts by expiration."""
    by_expiry: dict[date, list[OptionContract]] = {}
    for c in contracts:
        by_expiry.setdefault(c.expiration, []).append(c)
    return by_expiry


def _compute_implied_moves(
    by_expiry: dict[date, list[OptionContract]],
    spot: float,
    as_of: date,
) -> list[ImpliedMove]:
    """Compute implied move for each expiry using ATM straddle."""
    results = []

    for exp, contracts in sorted(by_expiry.items()):
        dte = (exp - as_of).days
        if dte <= 0:
            continue

        # Find ATM call and put
        calls = [c for c in contracts if c.option_type == "call"]
        puts = [c for c in contracts if c.option_type == "put"]

        if not calls or not puts:
            continue

        atm_call = min(calls, key=lambda c: abs(c.strike - spot))
        atm_put = min(puts, key=lambda c: abs(c.strike - spot))

        # Use mid price for straddle
        call_mid = _mid_price(atm_call)
        put_mid = _mid_price(atm_put)

        if call_mid is None or put_mid is None:
            continue

        straddle_price = call_mid + put_mid
        implied_move_pct = straddle_price / spot

        # ATM IV (average of call and put IV)
        call_iv = atm_call.implied_vol
        put_iv = atm_put.implied_vol

        if call_iv and put_iv:
            atm_iv = (call_iv + put_iv) / 2
        elif call_iv:
            atm_iv = call_iv
        elif put_iv:
            atm_iv = put_iv
        else:
            # Fallback: derive from straddle price
            atm_iv = _estimate_iv_from_straddle(straddle_price, spot, dte)

        results.append(ImpliedMove(
            expiration=exp,
            dte=dte,
            implied_move_pct=implied_move_pct,
            atm_iv=atm_iv,
        ))

    return results


def _compute_call_skew(
    by_expiry: dict[date, list[OptionContract]],
    spot: float,
    target: float,
    atm_ivs: dict[date, float],
) -> list[CallSkewPoint]:
    """Compute call skew at key strikes for each expiry."""
    results = []

    # Key strikes: spot+10%, spot+20%, target
    key_pcts = [1.10, 1.20]
    key_strikes = [spot * pct for pct in key_pcts]
    if target > spot:
        key_strikes.append(target)
        key_pcts.append(target / spot)

    for exp, contracts in sorted(by_expiry.items()):
        atm_iv = atm_ivs.get(exp)
        if atm_iv is None:
            continue

        calls = [c for c in contracts if c.option_type == "call" and c.implied_vol]

        for strike, pct in zip(key_strikes, key_pcts):
            # Find nearest call
            if not calls:
                continue

            nearest = min(calls, key=lambda c: abs(c.strike - strike))

            # Only use if reasonably close (within 5% of target strike)
            if abs(nearest.strike - strike) / strike > 0.05:
                continue

            if nearest.implied_vol is None:
                continue

            skew = nearest.implied_vol - atm_iv

            results.append(CallSkewPoint(
                expiration=exp,
                strike=nearest.strike,
                strike_pct_from_spot=nearest.strike / spot,
                iv=nearest.implied_vol,
                skew=skew,
            ))

    return results


def _compute_local_curvature(
    by_expiry: dict[date, list[OptionContract]],
    target: float,
    atm_ivs: dict[date, float],
) -> list[LocalCurvature]:
    """Compute IV curvature near target strike."""
    results = []

    for exp, contracts in sorted(by_expiry.items()):
        calls = sorted(
            [c for c in contracts if c.option_type == "call" and c.implied_vol],
            key=lambda c: c.strike,
        )

        if len(calls) < 3:
            results.append(LocalCurvature(
                expiration=exp,
                target_strike=target,
                iv_at_target=None,
                iv_slope=None,
                iv_convexity=None,
            ))
            continue

        # Find strikes around target
        strikes = [c.strike for c in calls]
        ivs = [c.implied_vol for c in calls]

        # Interpolate IV at target
        iv_at_target = _interpolate_iv(strikes, ivs, target)

        # Compute slope and convexity using finite differences
        iv_slope, iv_convexity = _compute_derivatives(strikes, ivs, target)

        results.append(LocalCurvature(
            expiration=exp,
            target_strike=target,
            iv_at_target=iv_at_target,
            iv_slope=iv_slope,
            iv_convexity=iv_convexity,
        ))

    return results


def _compute_liquidity(
    by_expiry: dict[date, list[OptionContract]],
) -> list[LiquidityMetrics]:
    """Compute liquidity metrics for each expiry."""
    results = []

    for exp, contracts in sorted(by_expiry.items()):
        spreads = []
        total_volume = 0
        total_oi = 0
        liquid_count = 0

        for c in contracts:
            if c.bid and c.ask and c.ask > 0:
                spread_pct = (c.ask - c.bid) / c.ask
                spreads.append(spread_pct)

            if c.volume:
                total_volume += c.volume
            if c.open_interest:
                total_oi += c.open_interest
                if c.open_interest >= OI_LIQUIDITY_THRESHOLD:
                    liquid_count += 1

        avg_spread = sum(spreads) / len(spreads) if spreads else None

        results.append(LiquidityMetrics(
            expiration=exp,
            avg_spread_pct=avg_spread,
            total_volume=total_volume,
            total_open_interest=total_oi,
            liquid_strike_count=liquid_count,
        ))

    return results


def _compute_surface_deltas(
    current_moves: list[ImpliedMove],
    current_skew: list[CallSkewPoint],
    prior: dict,
    spot: float,
) -> list[SurfaceDelta]:
    """Compute changes vs prior snapshot."""
    results = []

    prior_moves = {m["expiration"]: m for m in prior.get("implied_moves", [])}
    prior_skew = prior.get("call_skew", [])

    # Build prior skew lookup: (exp, ~strike_pct) -> skew
    prior_skew_10 = {}
    for s in prior_skew:
        if 1.08 <= s.get("strike_pct_from_spot", 0) <= 1.12:
            prior_skew_10[s["expiration"]] = s["skew"]

    for im in current_moves:
        exp_str = im.expiration.isoformat()
        prior_im = prior_moves.get(exp_str)

        delta_atm = None
        if prior_im:
            delta_atm = im.atm_iv - prior_im.get("atm_iv", im.atm_iv)

        # Find current skew at 10%
        current_skew_10 = None
        for cs in current_skew:
            if cs.expiration == im.expiration and 1.08 <= cs.strike_pct_from_spot <= 1.12:
                current_skew_10 = cs.skew
                break

        delta_skew_10 = None
        if current_skew_10 is not None and exp_str in prior_skew_10:
            delta_skew_10 = current_skew_10 - prior_skew_10[exp_str]

        results.append(SurfaceDelta(
            expiration=im.expiration,
            delta_atm_iv=delta_atm,
            delta_target_iv=None,  # TODO: track target IV
            delta_call_skew_10pct=delta_skew_10,
        ))

    return results


def _load_prior_snapshot(symbol: str) -> tuple[dict | None, date | None]:
    """Load most recent prior snapshot for a symbol."""
    if not SNAPSHOTS_DIR.exists():
        return None, None

    pattern = f"{symbol}_*.json"
    snapshots = sorted(SNAPSHOTS_DIR.glob(pattern), reverse=True)

    # Skip today's snapshot if it exists (we want prior)
    today_str = date.today().isoformat()
    for path in snapshots:
        if today_str not in path.name:
            try:
                with open(path) as f:
                    data = json.load(f)
                    prior_date = date.fromisoformat(data.get("as_of", ""))
                    return data, prior_date
            except Exception:
                continue

    return None, None


def _save_snapshot(state: OptionsSurfaceState) -> None:
    """Save snapshot for future comparison."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{state.symbol}_{state.as_of.isoformat()}.json"
    path = SNAPSHOTS_DIR / filename

    with open(path, "w") as f:
        json.dump(state.model_dump(mode="json"), f, default=str)


def _mid_price(contract: OptionContract) -> float | None:
    """Get mid price for a contract."""
    if contract.bid and contract.ask:
        return (contract.bid + contract.ask) / 2
    if contract.last:
        return contract.last
    return None


def _estimate_iv_from_straddle(straddle: float, spot: float, dte: int) -> float:
    """Rough IV estimate from straddle price."""
    # Approximation: straddle ≈ 0.8 * spot * σ * sqrt(T)
    t = dte / TRADING_DAYS_PER_YEAR
    if t <= 0:
        return 0.0
    return straddle / (0.8 * spot * math.sqrt(t))


def _interpolate_iv(strikes: list[float], ivs: list[float], target: float) -> float | None:
    """Linear interpolation of IV at target strike."""
    if not strikes or not ivs:
        return None

    if target <= strikes[0]:
        return ivs[0]
    if target >= strikes[-1]:
        return ivs[-1]

    for i in range(len(strikes) - 1):
        if strikes[i] <= target <= strikes[i + 1]:
            t = (target - strikes[i]) / (strikes[i + 1] - strikes[i])
            return ivs[i] + t * (ivs[i + 1] - ivs[i])

    return None


def _compute_derivatives(
    strikes: list[float],
    ivs: list[float],
    target: float,
) -> tuple[float | None, float | None]:
    """Compute IV slope and convexity at target using finite differences."""
    if len(strikes) < 3:
        return None, None

    # Find index closest to target
    idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - target))

    if idx == 0 or idx == len(strikes) - 1:
        return None, None

    k0, k1, k2 = strikes[idx - 1], strikes[idx], strikes[idx + 1]
    iv0, iv1, iv2 = ivs[idx - 1], ivs[idx], ivs[idx + 1]

    # Normalized slope: dIV/d(K/S)
    dk = (k2 - k0) / 2
    slope = (iv2 - iv0) / (2 * dk) if dk > 0 else None

    # Convexity: d2IV/dK2
    convexity = (iv2 - 2 * iv1 + iv0) / (dk ** 2) if dk > 0 else None

    return slope, convexity


def _get_strike_range(contracts: list[OptionContract]) -> tuple[float, float]:
    """Get min and max strike from contracts."""
    if not contracts:
        return (0.0, 0.0)
    strikes = [c.strike for c in contracts]
    return (min(strikes), max(strikes))


def _build_contract_pricing(contracts: list[OptionContract]) -> list[ContractPricing]:
    """Convert OptionContracts to ContractPricing with mid price."""
    result = []
    for c in contracts:
        mid = None
        if c.bid is not None and c.ask is not None:
            mid = (c.bid + c.ask) / 2

        result.append(ContractPricing(
            strike=c.strike,
            expiration=c.expiration,
            option_type=c.option_type,
            bid=c.bid,
            ask=c.ask,
            mid=mid,
            last=c.last,
            volume=c.volume,
            open_interest=c.open_interest,
            implied_vol=c.implied_vol,
        ))
    return result
