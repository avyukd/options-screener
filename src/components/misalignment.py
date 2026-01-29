import logging
from datetime import date

from src.models.price_prior import PricePrior
from src.models.market_behavior import MarketBehaviorState
from src.models.options_surface import OptionsSurfaceState
from src.models.misalignment import (
    OptionsMisalignmentState,
    MisalignmentEvidence,
    MagnitudeEvidence,
    SkewEvidence,
    TimingEvidence,
    PathEvidence,
    AlignmentSummary,
)

logger = logging.getLogger(__name__)

# Thresholds for alignment classification
MAGNITUDE_ALIGNED_THRESHOLD = 0.8  # implied/required > 0.8 = aligned
MAGNITUDE_MISALIGNED_THRESHOLD = 0.5  # implied/required < 0.5 = misaligned
IV_REALIZED_HIGH = 1.3  # IV > 130% realized = expensive
IV_REALIZED_LOW = 0.7  # IV < 70% realized = cheap
SKEW_STEEP_THRESHOLD = 0.05  # >5% skew considered steep
COMPRESSION_ATR_THRESHOLD = 0.7  # ATR ratio < 0.7 = compression
CHOPPY_RUN_LENGTH = 1.5  # run length < 1.5 = choppy


def compute_misalignment(
    price_prior: PricePrior,
    market_behavior: MarketBehaviorState,
    options_surface: OptionsSurfaceState,
) -> OptionsMisalignmentState:
    """Component C_b: Compare thesis, behavior, and options surface for misalignment."""

    as_of = options_surface.as_of
    horizon = price_prior.horizon_days

    # Get relevant realized vols (latest values from 20d and 60d windows)
    rv_20d = _get_latest_realized_vol(market_behavior, 20)
    rv_60d = _get_latest_realized_vol(market_behavior, 60)

    # Get path diagnostics
    path_diag = market_behavior.path_diagnostics

    # Build evidence for each expiry
    evidence_traces = []
    for im in options_surface.implied_moves:
        evidence = _build_evidence(
            im.expiration,
            im.dte,
            price_prior,
            market_behavior,
            options_surface,
            rv_20d,
            rv_60d,
        )
        evidence_traces.append(evidence)

    # Find the expiry closest to horizon for primary comparisons
    primary_expiry = _find_closest_expiry(options_surface, horizon)

    # Compute alignment summaries
    magnitude_alignment = _assess_magnitude(
        price_prior, options_surface, primary_expiry, rv_20d, rv_60d
    )
    skew_alignment = _assess_skew(
        price_prior, options_surface, market_behavior, primary_expiry
    )
    timing_alignment = _assess_timing(
        price_prior, options_surface
    )
    path_alignment = _assess_path(
        market_behavior, options_surface, primary_expiry
    )

    return OptionsMisalignmentState(
        symbol=price_prior.symbol,
        as_of=as_of,
        horizon_days=horizon,
        target_price=price_prior.target_price,
        spot_price=price_prior.spot_price,
        magnitude_alignment=magnitude_alignment,
        skew_alignment=skew_alignment,
        timing_alignment=timing_alignment,
        path_alignment=path_alignment,
        evidence_traces=evidence_traces,
    )


def _get_latest_realized_vol(behavior: MarketBehaviorState, window: int) -> float:
    """Get latest realized vol for a specific window."""
    for rm in behavior.rolling_metrics:
        if rm.window == window and rm.realized_vol:
            return rm.realized_vol[-1].value
    return 0.0


def _find_closest_expiry(surface: OptionsSurfaceState, horizon: int) -> date | None:
    """Find expiry closest to horizon."""
    if not surface.implied_moves:
        return None

    closest = min(surface.implied_moves, key=lambda im: abs(im.dte - horizon))
    return closest.expiration


def _build_evidence(
    expiration: date,
    dte: int,
    prior: PricePrior,
    behavior: MarketBehaviorState,
    surface: OptionsSurfaceState,
    rv_20d: float,
    rv_60d: float,
) -> MisalignmentEvidence:
    """Build full evidence trace for an expiry."""

    # Find implied move for this expiry
    im = next((x for x in surface.implied_moves if x.expiration == expiration), None)

    magnitude = None
    if im:
        implied_vs_required = im.implied_move_pct / abs(prior.required_move_pct) if prior.required_move_pct != 0 else 0
        magnitude = MagnitudeEvidence(
            thesis_required_move_pct=prior.required_move_pct,
            thesis_annualized_vol_equiv=prior.required_move_annualized_vol_equiv,
            options_implied_move_pct=im.implied_move_pct,
            options_atm_iv=im.atm_iv,
            realized_vol_20d=rv_20d,
            realized_vol_60d=rv_60d,
            implied_vs_required=implied_vs_required,
            implied_vs_realized_20d=im.atm_iv / rv_20d if rv_20d > 0 else 0,
            implied_vs_realized_60d=im.atm_iv / rv_60d if rv_60d > 0 else 0,
        )

    # Skew evidence
    skew = _build_skew_evidence(expiration, prior, behavior, surface)

    # Timing evidence
    timing = _build_timing_evidence(expiration, dte, prior, surface)

    # Path evidence
    path = _build_path_evidence(behavior, surface, expiration)

    return MisalignmentEvidence(
        expiration=expiration,
        dte=dte,
        magnitude=magnitude,
        skew=skew,
        timing=timing,
        path=path,
    )


def _build_skew_evidence(
    expiration: date,
    prior: PricePrior,
    behavior: MarketBehaviorState,
    surface: OptionsSurfaceState,
) -> SkewEvidence | None:
    """Build skew evidence for an expiry."""
    # Find call skew data for this expiry
    skew_data = [cs for cs in surface.call_skew if cs.expiration == expiration]

    if not skew_data:
        return None

    target_pct = prior.target_price / prior.spot_price

    # Find skew at target, 10%, 20%
    skew_at_target = None
    skew_at_10 = None
    skew_at_20 = None

    for cs in skew_data:
        if abs(cs.strike - prior.target_price) / prior.target_price < 0.03:
            skew_at_target = cs.skew
        if 1.08 <= cs.strike_pct_from_spot <= 1.12:
            skew_at_10 = cs.skew
        if 1.18 <= cs.strike_pct_from_spot <= 1.22:
            skew_at_20 = cs.skew

    return SkewEvidence(
        expiration=expiration,
        target_strike=prior.target_price,
        target_strike_pct=target_pct,
        call_skew_at_target=skew_at_target,
        call_skew_at_10pct=skew_at_10,
        call_skew_at_20pct=skew_at_20,
        historical_gap_directionality=behavior.path_diagnostics.gaps.gap_directionality,
        historical_trend_ratio=behavior.path_diagnostics.trend_chop.signed_return_ratio,
    )


def _build_timing_evidence(
    expiration: date,
    dte: int,
    prior: PricePrior,
    surface: OptionsSurfaceState,
) -> TimingEvidence:
    """Build timing evidence."""
    # Get term structure
    moves = sorted(surface.implied_moves, key=lambda x: x.dte)

    iv_near = moves[0].atm_iv if moves else 0
    iv_mid = moves[len(moves) // 2].atm_iv if len(moves) > 2 else None
    iv_far = moves[-1].atm_iv if len(moves) > 1 else None

    # Term structure slope
    slope = None
    if iv_far is not None and len(moves) > 1:
        dte_diff = moves[-1].dte - moves[0].dte
        if dte_diff > 0:
            slope = (iv_far - iv_near) / dte_diff

    # Catalyst timing
    catalyst_count = len(prior.catalyst_dates)
    catalyst_before_horizon = sum(
        1 for c in prior.catalyst_dates
        if (c.date - surface.as_of).days <= prior.horizon_days
    )

    return TimingEvidence(
        horizon_days=prior.horizon_days,
        nearest_expiry=expiration,
        nearest_expiry_dte=dte,
        iv_near=iv_near,
        iv_mid=iv_mid,
        iv_far=iv_far,
        term_structure_slope=slope,
        catalyst_count=catalyst_count,
        catalyst_before_horizon=catalyst_before_horizon,
    )


def _build_path_evidence(
    behavior: MarketBehaviorState,
    surface: OptionsSurfaceState,
    expiration: date,
) -> PathEvidence:
    """Build path evidence."""
    comp = behavior.path_diagnostics.compression
    trend = behavior.path_diagnostics.trend_chop

    atr_ratio = comp.atr_ratio_20_60[-1].value if comp.atr_ratio_20_60 else None
    bb = comp.bollinger_bandwidth[-1].value if comp.bollinger_bandwidth else None

    compression_detected = (
        (atr_ratio is not None and atr_ratio < COMPRESSION_ATR_THRESHOLD) or
        (bb is not None and bb < 0.1)
    )

    # Rough IV percentile: compare ATM IV to realized vol
    rv_20d = _get_latest_realized_vol(behavior, 20)
    im = next((x for x in surface.implied_moves if x.expiration == expiration), None)
    iv_percentile = None
    if im and rv_20d > 0:
        iv_percentile = im.atm_iv / rv_20d

    choppy = trend.mean_run_length < CHOPPY_RUN_LENGTH

    return PathEvidence(
        atr_ratio_20_60=atr_ratio,
        bb_bandwidth=bb,
        compression_detected=compression_detected,
        iv_percentile_estimate=iv_percentile,
        mean_run_length=trend.mean_run_length,
        choppy=choppy,
    )


def _assess_magnitude(
    prior: PricePrior,
    surface: OptionsSurfaceState,
    primary_expiry: date | None,
    rv_20d: float,
    rv_60d: float,
) -> AlignmentSummary:
    """Assess magnitude alignment."""
    if primary_expiry is None:
        return AlignmentSummary(
            dimension="magnitude",
            status="unclear",
            description="No options data for assessment",
            key_metric=None,
        )

    im = next((x for x in surface.implied_moves if x.expiration == primary_expiry), None)
    if im is None:
        return AlignmentSummary(
            dimension="magnitude",
            status="unclear",
            description="No implied move data",
            key_metric=None,
        )

    required = abs(prior.required_move_pct)
    implied = im.implied_move_pct
    ratio = implied / required if required > 0 else 0

    if ratio >= MAGNITUDE_ALIGNED_THRESHOLD:
        status = "aligned"
        desc = f"Options imply {implied:.1%} move, thesis requires {required:.1%} ({ratio:.1f}x)"
    elif ratio < MAGNITUDE_MISALIGNED_THRESHOLD:
        status = "misaligned"
        desc = f"Options only imply {implied:.1%} move vs {required:.1%} required — potential underpricing"
    else:
        status = "unclear"
        desc = f"Options imply {implied:.1%} vs {required:.1%} required — moderate gap"

    return AlignmentSummary(
        dimension="magnitude",
        status=status,
        description=desc,
        key_metric=ratio,
    )


def _assess_skew(
    prior: PricePrior,
    surface: OptionsSurfaceState,
    behavior: MarketBehaviorState,
    primary_expiry: date | None,
) -> AlignmentSummary:
    """Assess skew alignment."""
    if primary_expiry is None:
        return AlignmentSummary(
            dimension="skew",
            status="unclear",
            description="No options data for assessment",
            key_metric=None,
        )

    # Find skew at ~target or 10% OTM
    skew_data = [cs for cs in surface.call_skew if cs.expiration == primary_expiry]

    skew_value = None
    for cs in skew_data:
        if abs(cs.strike - prior.target_price) / prior.target_price < 0.05:
            skew_value = cs.skew
            break
        if 1.08 <= cs.strike_pct_from_spot <= 1.12:
            skew_value = cs.skew

    if skew_value is None:
        return AlignmentSummary(
            dimension="skew",
            status="unclear",
            description="No skew data near target",
            key_metric=None,
        )

    gap_dir = behavior.path_diagnostics.gaps.gap_directionality
    trend = behavior.path_diagnostics.trend_chop.signed_return_ratio

    # Logic: if stock gaps up / trends up but calls are cheap (low skew), misaligned
    # If stock is choppy/down but calls are expensive (high skew), misaligned
    upward_tendency = gap_dir > 0.2 or trend > 0.2

    if upward_tendency and skew_value < 0:
        status = "misaligned"
        desc = f"Stock shows upward tendency but calls cheap (skew={skew_value:+.1%})"
    elif not upward_tendency and skew_value > SKEW_STEEP_THRESHOLD:
        status = "misaligned"
        desc = f"Stock choppy/down but calls expensive (skew={skew_value:+.1%})"
    else:
        status = "aligned"
        desc = f"Skew ({skew_value:+.1%}) consistent with behavior"

    return AlignmentSummary(
        dimension="skew",
        status=status,
        description=desc,
        key_metric=skew_value,
    )


def _assess_timing(
    prior: PricePrior,
    surface: OptionsSurfaceState,
) -> AlignmentSummary:
    """Assess timing alignment."""
    moves = sorted(surface.implied_moves, key=lambda x: x.dte)

    if len(moves) < 2:
        return AlignmentSummary(
            dimension="timing",
            status="unclear",
            description="Insufficient term structure data",
            key_metric=None,
        )

    iv_near = moves[0].atm_iv
    iv_far = moves[-1].atm_iv

    # Check for catalysts
    catalysts_before = sum(
        1 for c in prior.catalyst_dates
        if (c.date - surface.as_of).days <= prior.horizon_days
    )

    # If catalysts exist but term structure is flat/inverted, misaligned
    term_slope = iv_far - iv_near

    if catalysts_before > 0 and term_slope >= 0:
        # Catalysts exist but no term structure kink
        status = "unclear"
        desc = f"{catalysts_before} catalyst(s) before horizon but term structure flat"
    elif catalysts_before == 0 and term_slope < -0.05:
        # No catalysts but term structure inverted
        status = "unclear"
        desc = f"Term structure inverted ({term_slope:+.1%}) without known catalysts"
    else:
        status = "aligned"
        desc = f"Term structure shape consistent with catalyst timing"

    return AlignmentSummary(
        dimension="timing",
        status=status,
        description=desc,
        key_metric=term_slope,
    )


def _assess_path(
    behavior: MarketBehaviorState,
    surface: OptionsSurfaceState,
    primary_expiry: date | None,
) -> AlignmentSummary:
    """Assess path alignment."""
    comp = behavior.path_diagnostics.compression
    trend = behavior.path_diagnostics.trend_chop

    atr_ratio = comp.atr_ratio_20_60[-1].value if comp.atr_ratio_20_60 else None
    compression = atr_ratio is not None and atr_ratio < COMPRESSION_ATR_THRESHOLD

    # Get IV vs realized
    rv_20d = _get_latest_realized_vol(behavior, 20)
    im = next((x for x in surface.implied_moves if x.expiration == primary_expiry), None) if primary_expiry else None

    if im is None or rv_20d == 0:
        return AlignmentSummary(
            dimension="path",
            status="unclear",
            description="Insufficient data for path assessment",
            key_metric=None,
        )

    iv_vs_rv = im.atm_iv / rv_20d

    # Compression + low IV = misaligned (stored energy not priced)
    if compression and iv_vs_rv < IV_REALIZED_LOW:
        status = "misaligned"
        desc = f"Compression detected (ATR ratio={atr_ratio:.2f}) but IV cheap vs realized ({iv_vs_rv:.1f}x)"
    # No compression + high IV = potential misalignment
    elif not compression and iv_vs_rv > IV_REALIZED_HIGH:
        status = "unclear"
        desc = f"No compression but IV elevated vs realized ({iv_vs_rv:.1f}x)"
    else:
        status = "aligned"
        desc = f"IV ({iv_vs_rv:.1f}x realized) consistent with path behavior"

    return AlignmentSummary(
        dimension="path",
        status=status,
        description=desc,
        key_metric=iv_vs_rv,
    )
