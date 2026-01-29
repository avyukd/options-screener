"""
Component E — Trade Construction & Sizing

Structure selection rules:
- cheap vol + flat skew → long call
- expensive skew or elevated IV → call debit spread
- large expected move + compression + favorable skew → call ratio backspread (1x2)

Guardrails:
- Backspreads require net debit and large target move (≥20%)
- All structures have explicit max loss computation
- Position sizing is mechanical: floor((account × risk) / max_loss_per_unit)
"""

import math
from datetime import date

from src.models.price_prior import PricePrior
from src.models.options_surface import OptionsSurfaceState
from src.models.misalignment import OptionsMisalignmentState
from src.models.gating import CandidateState
from src.models.trade_plan import (
    TradePlan,
    StructureType,
    TradeLeg,
    LegType,
    EntryRule,
    ExitRule,
    InvalidationRule,
    AccountState,
    TradeConstructionConfig,
    RiskRewardMetrics,
)

# Thresholds for structure selection
IV_CHEAP_THRESHOLD = 0.85  # IV/RV < 0.85 = cheap vol
IV_ELEVATED_THRESHOLD = 1.20  # IV/RV > 1.20 = elevated
SKEW_FLAT_THRESHOLD = 0.02  # |skew| < 2% = flat
SKEW_EXPENSIVE_THRESHOLD = 0.05  # skew > 5% = expensive calls
BACKSPREAD_MIN_MOVE = 0.20  # 20% min required move for backspread
COMPRESSION_ATR_THRESHOLD = 0.75  # ATR ratio < 0.75 = compression


def construct_trade(
    candidate: CandidateState,
    price_prior: PricePrior,
    options_surface: OptionsSurfaceState,
    misalignment: OptionsMisalignmentState,
    account: AccountState | None = None,
    config: TradeConstructionConfig | None = None,
) -> TradePlan:
    """
    Component E: Construct a trade plan from upstream analysis.

    Assumes candidate.readiness_flag == READY.
    Pure function, deterministic, no side effects.

    Args:
        account: Optional. If provided, position sizing is computed.
    """
    if config is None:
        config = TradeConstructionConfig()

    as_of = options_surface.as_of
    spot = price_prior.spot_price
    target = price_prior.target_price
    required_move = abs(price_prior.required_move_pct)
    horizon = price_prior.horizon_days

    # Select expiry (use expiry_focus from gating, or find closest to horizon)
    expiry = _select_expiry(candidate, options_surface, horizon)
    dte = (expiry - as_of).days

    # Extract key metrics for structure selection
    iv_ratio = _get_iv_ratio(misalignment, expiry)
    atm_iv = _get_atm_iv(options_surface, expiry)
    skew_at_target = _get_skew_near_target(options_surface, expiry, target, spot)
    compression = _detect_compression(misalignment, expiry)

    # Select structure based on rules
    structure, rationale = _select_structure(
        iv_ratio=iv_ratio,
        skew=skew_at_target,
        required_move=required_move,
        compression=compression,
        config=config,
    )

    # Get option prices for construction
    chain_data = _get_chain_data(options_surface, expiry, spot, target)

    # Build legs based on structure
    legs, max_loss_per_unit, breakevens, target_region, max_profit_per_unit = _build_structure(
        structure=structure,
        spot=spot,
        target=target,
        expiry=expiry,
        chain_data=chain_data,
    )

    # Compute cost per unit
    total_cost_per_unit = _compute_total_cost(legs, 1)

    # Compute risk/reward metrics
    risk_reward = _compute_risk_reward(
        structure=structure,
        spot=spot,
        target=target,
        breakevens=breakevens,
        max_loss_per_unit=max_loss_per_unit,
        max_profit_per_unit=max_profit_per_unit,
        total_cost_per_unit=total_cost_per_unit,
        atm_iv=atm_iv,
        dte=dte,
        legs=legs,
    )

    # Size the position (optional)
    quantity = None
    max_loss = None
    risk_pct = None
    total_cost = None

    if account and account.account_value:
        max_risk_dollars = account.account_value * account.max_risk_per_trade
        quantity = max(1, math.floor(max_risk_dollars / max_loss_per_unit))
        max_loss = max_loss_per_unit * quantity
        risk_pct = max_loss / account.account_value
        total_cost = total_cost_per_unit * quantity

        # Scale leg quantities
        for leg in legs:
            leg.quantity = leg.quantity * quantity

    # Generate rules
    entry_rules = _generate_entry_rules(structure, spot, target, iv_ratio)
    exit_rules = _generate_exit_rules(structure, target, breakevens, expiry)
    invalidation_rules = _generate_invalidation_rules(spot, target, expiry)

    return TradePlan(
        symbol=price_prior.symbol,
        as_of=as_of,
        structure_type=structure,
        structure_rationale=rationale,
        legs=legs,
        max_loss_per_unit=max_loss_per_unit,
        total_cost_per_unit=total_cost_per_unit,
        breakevens=breakevens,
        target_region=target_region,
        risk_reward=risk_reward,
        quantity=quantity,
        max_loss=max_loss,
        risk_pct=risk_pct,
        total_cost=total_cost,
        entry_rules=entry_rules,
        exit_rules=exit_rules,
        invalidation_rules=invalidation_rules,
    )


def _select_expiry(
    candidate: CandidateState,
    surface: OptionsSurfaceState,
    horizon: int,
) -> date:
    """Select expiry from expiry_focus or closest to horizon."""
    if candidate.expiry_focus:
        return candidate.expiry_focus

    if not surface.expirations_used:
        raise ValueError("No expirations available")

    as_of = surface.as_of
    # Find expiry with DTE closest to horizon + 20% buffer
    target_dte = int(horizon * 1.2)

    best = min(
        surface.expirations_used,
        key=lambda e: abs((e - as_of).days - target_dte)
    )
    return best


def _get_iv_ratio(misalignment: OptionsMisalignmentState, expiry: date) -> float:
    """Get IV/RV ratio for the expiry."""
    for trace in misalignment.evidence_traces:
        if trace.expiration == expiry and trace.magnitude:
            return trace.magnitude.implied_vs_realized_20d
    # Fallback: use first available
    for trace in misalignment.evidence_traces:
        if trace.magnitude:
            return trace.magnitude.implied_vs_realized_20d
    return 1.0


def _get_skew_near_target(
    surface: OptionsSurfaceState,
    expiry: date,
    target: float,
    spot: float,
) -> float:
    """Get call skew near target strike."""
    for cs in surface.call_skew:
        if cs.expiration == expiry:
            # Check if near target
            if abs(cs.strike - target) / target < 0.05:
                return cs.skew
            # Or near 10% OTM
            if 1.08 <= cs.strike_pct_from_spot <= 1.12:
                return cs.skew
    return 0.0


def _detect_compression(misalignment: OptionsMisalignmentState, expiry: date) -> bool:
    """Check if compression was detected."""
    for trace in misalignment.evidence_traces:
        if trace.expiration == expiry and trace.path:
            return trace.path.compression_detected
    return False


def _get_atm_iv(surface: OptionsSurfaceState, expiry: date) -> float:
    """Get ATM IV for the expiry."""
    for im in surface.implied_moves:
        if im.expiration == expiry:
            return im.atm_iv
    # Fallback
    if surface.implied_moves:
        return surface.implied_moves[0].atm_iv
    return 0.30


def _select_structure(
    iv_ratio: float,
    skew: float,
    required_move: float,
    compression: bool,
    config: TradeConstructionConfig,
) -> tuple[StructureType, str]:
    """
    Rule-based structure selection.

    Rules:
    - cheap vol + flat skew → long call
    - expensive skew or elevated IV → debit spread
    - large move + compression + favorable skew → backspread
    """
    allowed = config.allowed_structures or list(StructureType)

    # Check backspread conditions first (most specific)
    backspread_eligible = (
        StructureType.CALL_RATIO_BACKSPREAD in allowed and
        required_move >= config.backspread_min_move_pct and
        compression and
        skew <= SKEW_FLAT_THRESHOLD  # favorable = not expensive
    )

    if backspread_eligible:
        return (
            StructureType.CALL_RATIO_BACKSPREAD,
            f"Large move ({required_move:.0%}) + compression + favorable skew ({skew:+.1%}) → backspread"
        )

    # Check debit spread conditions
    spread_conditions = (
        skew > SKEW_EXPENSIVE_THRESHOLD or
        iv_ratio > IV_ELEVATED_THRESHOLD
    )

    if spread_conditions and StructureType.CALL_DEBIT_SPREAD in allowed:
        if skew > SKEW_EXPENSIVE_THRESHOLD:
            return (
                StructureType.CALL_DEBIT_SPREAD,
                f"Expensive call skew ({skew:+.1%}) → debit spread to sell wing"
            )
        else:
            return (
                StructureType.CALL_DEBIT_SPREAD,
                f"Elevated IV ({iv_ratio:.2f}x realized) → debit spread to reduce vega"
            )

    # Default: long call (cheap vol + flat skew)
    if StructureType.LONG_CALL in allowed:
        return (
            StructureType.LONG_CALL,
            f"Cheap vol ({iv_ratio:.2f}x) + flat skew ({skew:+.1%}) → long call"
        )

    # Fallback if long call not allowed
    if StructureType.CALL_DEBIT_SPREAD in allowed:
        return (StructureType.CALL_DEBIT_SPREAD, "Default to debit spread")

    raise ValueError("No allowed structures available")


def _get_chain_data(
    surface: OptionsSurfaceState,
    expiry: date,
    spot: float,
    target: float,
) -> dict:
    """Extract relevant option prices from surface for construction."""
    # Get implied move data for this expiry
    im = next((x for x in surface.implied_moves if x.expiration == expiry), None)
    atm_iv = im.atm_iv if im else 0.30

    # Get liquidity data
    liq = next((x for x in surface.liquidity if x.expiration == expiry), None)

    # Get curvature data for target
    curv = next((x for x in surface.local_curvature if x.expiration == expiry), None)
    target_iv = curv.iv_at_target if curv and curv.iv_at_target else atm_iv

    return {
        "atm_iv": atm_iv,
        "target_iv": target_iv,
        "spot": spot,
        "target": target,
        "expiry": expiry,
        "dte": (expiry - surface.as_of).days,
        "liquidity": liq,
    }


def _build_structure(
    structure: StructureType,
    spot: float,
    target: float,
    expiry: date,
    chain_data: dict,
) -> tuple[list[TradeLeg], float, list[float], tuple[float, float], float]:
    """
    Build legs for the selected structure.

    Returns: (legs, max_loss_per_unit, breakevens, target_region, max_profit_per_unit)
    """
    if structure == StructureType.LONG_CALL:
        return _build_long_call(spot, target, expiry, chain_data)
    elif structure == StructureType.CALL_DEBIT_SPREAD:
        return _build_call_debit_spread(spot, target, expiry, chain_data)
    elif structure == StructureType.CALL_RATIO_BACKSPREAD:
        return _build_call_ratio_backspread(spot, target, expiry, chain_data)
    else:
        raise ValueError(f"Unknown structure: {structure}")


def _build_long_call(
    spot: float,
    target: float,
    expiry: date,
    chain_data: dict,
) -> tuple[list[TradeLeg], float, list[float], tuple[float, float], float]:
    """Build long call structure."""
    # Strike selection: slightly OTM, between spot and target
    # Use ~5% OTM or midpoint to target, whichever is closer to spot
    otm_strike = spot * 1.05
    mid_strike = (spot + target) / 2
    strike = min(otm_strike, mid_strike)
    strike = _round_strike(strike)

    # Estimate price using Black-Scholes approximation
    dte = chain_data["dte"]
    iv = chain_data["atm_iv"]
    price = _estimate_call_price(spot, strike, dte, iv)

    legs = [
        TradeLeg(
            leg_type=LegType.BUY_CALL,
            strike=strike,
            expiration=expiry,
            quantity=1,
            estimated_price=price,
        )
    ]

    max_loss = price * 100  # per contract
    breakeven = strike + price
    target_region = (target * 0.95, target * 1.10)

    # Max profit at target (unlimited upside, but estimate at target)
    profit_at_target = (target - strike - price) * 100
    max_profit = max(0, profit_at_target)

    return legs, max_loss, [breakeven], target_region, max_profit


def _build_call_debit_spread(
    spot: float,
    target: float,
    expiry: date,
    chain_data: dict,
) -> tuple[list[TradeLeg], float, list[float], tuple[float, float], float]:
    """Build call debit spread (bull call spread)."""
    # Long strike: slightly OTM
    long_strike = spot * 1.05
    long_strike = _round_strike(long_strike)

    # Short strike: at or near target, or ~10-15% above long strike
    short_strike = min(target, spot * 1.20)
    short_strike = max(short_strike, long_strike + 5)  # minimum $5 wide
    short_strike = _round_strike(short_strike)

    dte = chain_data["dte"]
    iv = chain_data["atm_iv"]

    long_price = _estimate_call_price(spot, long_strike, dte, iv)
    short_price = _estimate_call_price(spot, short_strike, dte, iv * 1.05)  # skew adjustment

    net_debit = long_price - short_price

    legs = [
        TradeLeg(
            leg_type=LegType.BUY_CALL,
            strike=long_strike,
            expiration=expiry,
            quantity=1,
            estimated_price=long_price,
        ),
        TradeLeg(
            leg_type=LegType.SELL_CALL,
            strike=short_strike,
            expiration=expiry,
            quantity=1,
            estimated_price=short_price,
        ),
    ]

    max_loss = net_debit * 100  # per spread
    breakeven = long_strike + net_debit
    target_region = (short_strike * 0.98, short_strike * 1.05)

    # Max profit = spread width - debit paid
    spread_width = short_strike - long_strike
    max_profit = (spread_width - net_debit) * 100

    return legs, max_loss, [breakeven], target_region, max_profit


def _build_call_ratio_backspread(
    spot: float,
    target: float,
    expiry: date,
    chain_data: dict,
) -> tuple[list[TradeLeg], float, list[float], tuple[float, float], float]:
    """
    Build 1x2 call ratio backspread.

    Sell 1 ATM/near call, buy 2 OTM calls.
    Guardrail: must be net debit or small credit.
    """
    # Short strike: ATM or slightly ITM
    short_strike = spot * 1.02
    short_strike = _round_strike(short_strike)

    # Long strike: OTM, toward target
    long_strike = spot * 1.10
    long_strike = _round_strike(long_strike)

    dte = chain_data["dte"]
    iv = chain_data["atm_iv"]

    short_price = _estimate_call_price(spot, short_strike, dte, iv)
    long_price = _estimate_call_price(spot, long_strike, dte, iv)

    # Net debit = 2 * long - 1 * short
    net_cost = (2 * long_price) - short_price

    # Guardrail: require net debit (net_cost > 0)
    # If net credit, adjust strikes to ensure debit
    if net_cost < 0:
        # Move long strike closer to make it more expensive
        long_strike = spot * 1.07
        long_strike = _round_strike(long_strike)
        long_price = _estimate_call_price(spot, long_strike, dte, iv)
        net_cost = (2 * long_price) - short_price

    legs = [
        TradeLeg(
            leg_type=LegType.SELL_CALL,
            strike=short_strike,
            expiration=expiry,
            quantity=1,
            estimated_price=short_price,
        ),
        TradeLeg(
            leg_type=LegType.BUY_CALL,
            strike=long_strike,
            expiration=expiry,
            quantity=2,
            estimated_price=long_price,
        ),
    ]

    # Max loss for backspread: at long strike at expiry
    # Loss = (long_strike - short_strike) + net_debit (if debit)
    spread_width = long_strike - short_strike
    max_loss = (spread_width + max(0, net_cost)) * 100

    # Breakevens: lower and upper
    # Lower: short_strike - net_credit (if credit) or short_strike + net_debit
    # Upper: long_strike + net_debit + spread_width (simplified)
    if net_cost >= 0:
        lower_be = short_strike + net_cost
    else:
        lower_be = short_strike + net_cost  # will be below short strike

    upper_be = long_strike + net_cost + spread_width

    target_region = (target * 0.95, target * 1.20)

    # Max profit at target: (target - long_strike) * 2 - (target - short_strike) - net_cost
    # = target - 2*long + short - net_cost (simplified for above upper BE)
    profit_at_target = ((target - long_strike) * 2 - (target - short_strike) - net_cost) * 100
    max_profit = max(0, profit_at_target)

    return legs, max_loss, [lower_be, upper_be], target_region, max_profit


def _estimate_call_price(spot: float, strike: float, dte: int, iv: float) -> float:
    """
    Simple call price estimate using simplified Black-Scholes.

    For more accuracy, use py_vollib, but this is sufficient for sizing.
    """
    import math

    if dte <= 0:
        return max(0, spot - strike)

    t = dte / 365
    r = 0.05  # risk-free rate assumption

    # Simplified approximation
    d1 = (math.log(spot / strike) + (r + 0.5 * iv ** 2) * t) / (iv * math.sqrt(t))
    d2 = d1 - iv * math.sqrt(t)

    # Approximate N(d) using error function
    def norm_cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    call_price = spot * norm_cdf(d1) - strike * math.exp(-r * t) * norm_cdf(d2)
    return max(0.01, round(call_price, 2))


def _round_strike(strike: float) -> float:
    """Round strike to standard option increments."""
    if strike < 50:
        return round(strike * 2) / 2  # $0.50 increments
    elif strike < 200:
        return round(strike)  # $1 increments
    else:
        return round(strike / 5) * 5  # $5 increments


def _compute_total_cost(legs: list[TradeLeg], quantity: int) -> float:
    """Compute total debit to enter the trade."""
    total = 0.0
    for leg in legs:
        if leg.estimated_price:
            if leg.leg_type == LegType.BUY_CALL:
                total += leg.estimated_price * leg.quantity * 100
            else:
                total -= leg.estimated_price * leg.quantity * 100
    return total * quantity


def _compute_risk_reward(
    structure: StructureType,
    spot: float,
    target: float,
    breakevens: list[float],
    max_loss_per_unit: float,
    max_profit_per_unit: float,
    total_cost_per_unit: float,
    atm_iv: float,
    dte: int,
    legs: list[TradeLeg],
) -> RiskRewardMetrics:
    """Compute risk/reward metrics including probabilities."""

    # Max profit % (ROIC at max profit)
    if total_cost_per_unit > 0:
        max_profit_pct = max_profit_per_unit / total_cost_per_unit
    else:
        max_profit_pct = 0.0

    # Reward/risk ratio
    if max_loss_per_unit > 0:
        reward_risk_ratio = max_profit_per_unit / max_loss_per_unit
    else:
        reward_risk_ratio = 0.0

    # ROIC at target (profit if spot = target at expiry)
    # For long call: (target - strike - premium) / premium
    # For spreads: capped by max profit
    roic_at_target = max_profit_pct  # Use max profit as proxy (at target = in profit zone)

    # Probability calculations using lognormal assumption
    # P(S_T > K) where S_T is lognormal with vol = IV
    primary_strike = _get_primary_strike(legs)
    breakeven = breakevens[0] if breakevens else primary_strike

    prob_itm = _prob_above(spot, primary_strike, atm_iv, dte)
    prob_profit = _prob_above(spot, breakeven, atm_iv, dte)
    prob_target = _prob_above(spot, target, atm_iv, dte)

    return RiskRewardMetrics(
        max_profit=max_profit_per_unit,
        max_profit_pct=max_profit_pct,
        reward_risk_ratio=reward_risk_ratio,
        roic_at_target=roic_at_target,
        prob_itm=prob_itm,
        prob_profit=prob_profit,
        prob_target=prob_target,
    )


def _get_primary_strike(legs: list[TradeLeg]) -> float:
    """Get the primary (long) strike for probability calculations."""
    for leg in legs:
        if leg.leg_type == LegType.BUY_CALL:
            return leg.strike
    return legs[0].strike if legs else 0.0


def _prob_above(spot: float, level: float, iv: float, dte: int) -> float:
    """
    Probability that spot ends above level at expiry.

    Uses lognormal assumption: S_T = S_0 * exp((r - 0.5*σ²)T + σ*sqrt(T)*Z)
    P(S_T > K) = N(d2) where d2 = (ln(S/K) + (r - 0.5σ²)T) / (σ*sqrt(T))
    """
    if dte <= 0 or iv <= 0:
        return 1.0 if spot > level else 0.0

    t = dte / 365
    r = 0.05  # risk-free rate

    d2 = (math.log(spot / level) + (r - 0.5 * iv ** 2) * t) / (iv * math.sqrt(t))

    # N(d2)
    prob = 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    return round(prob, 4)


def _generate_entry_rules(
    structure: StructureType,
    spot: float,
    target: float,
    iv_ratio: float,
) -> list[EntryRule]:
    """Generate entry rules for the trade."""
    rules = [
        EntryRule(
            rule=f"spot_price >= {spot * 0.97:.2f}",
            description=f"Spot must be within 3% of analysis price (${spot:.2f})",
        ),
        EntryRule(
            rule=f"iv_ratio <= {iv_ratio * 1.15:.2f}",
            description="IV should not have spiked significantly since analysis",
        ),
        EntryRule(
            rule="bid_ask_spread <= 10%",
            description="Ensure reasonable liquidity on entry",
        ),
    ]

    if structure == StructureType.CALL_RATIO_BACKSPREAD:
        rules.append(EntryRule(
            rule="net_debit > 0",
            description="Backspread must be entered for net debit",
        ))

    return rules


def _generate_exit_rules(
    structure: StructureType,
    target: float,
    breakevens: list[float],
    expiry: date,
) -> list[ExitRule]:
    """Generate exit rules for the trade."""
    rules = [
        ExitRule(
            rule=f"spot_price >= {target:.2f}",
            target_type="profit",
            description=f"Take profit at target price ${target:.2f}",
        ),
        ExitRule(
            rule="position_value >= 2 * cost_basis",
            target_type="profit",
            description="Take profit at 100% gain",
        ),
        ExitRule(
            rule="position_value <= 0.5 * cost_basis",
            target_type="stop",
            description="Stop loss at 50% of premium",
        ),
        ExitRule(
            rule=f"dte <= 7",
            target_type="time",
            description="Close position with 7 DTE to avoid gamma risk",
        ),
    ]

    return rules


def _generate_invalidation_rules(
    spot: float,
    target: float,
    expiry: date,
) -> list[InvalidationRule]:
    """Generate invalidation rules for the thesis."""
    # Invalidate if spot moves significantly against thesis
    invalidation_level = spot * 0.92  # 8% below entry

    rules = [
        InvalidationRule(
            rule=f"spot_price <= {invalidation_level:.2f}",
            description=f"Thesis invalid if spot drops 8%+ below ${spot:.2f}",
        ),
        InvalidationRule(
            rule="major_negative_catalyst",
            description="Thesis invalid on material negative news",
        ),
    ]

    return rules
