import logging
from datetime import date

from src.models.price_prior import PricePrior
from src.models.market_behavior import MarketBehaviorState
from src.models.misalignment import OptionsMisalignmentState
from src.models.gating import CandidateState, ReadinessFlag, GatingReason

logger = logging.getLogger(__name__)


def compute_gating(
    price_prior: PricePrior,
    market_behavior: MarketBehaviorState,
    misalignment: OptionsMisalignmentState,
) -> CandidateState:
    """Component D: Rule-based gating decision."""

    reasons: list[GatingReason] = []

    # Evaluate each dimension
    _evaluate_magnitude(misalignment, reasons)
    _evaluate_skew(misalignment, reasons)
    _evaluate_timing(misalignment, reasons)
    _evaluate_path(misalignment, reasons)
    _evaluate_liquidity(misalignment, reasons)
    _evaluate_behavior(market_behavior, reasons)

    # Determine readiness flag based on reasons
    readiness_flag, summary = _determine_readiness(reasons)

    # Select expiry focus if READY
    expiry_focus = None
    if readiness_flag == ReadinessFlag.READY:
        expiry_focus = _select_expiry_focus(misalignment, price_prior.horizon_days)

    return CandidateState(
        symbol=price_prior.symbol,
        as_of=misalignment.as_of,
        readiness_flag=readiness_flag,
        reasons=reasons,
        expiry_focus=expiry_focus,
        summary=summary,
    )


def _evaluate_magnitude(misalignment: OptionsMisalignmentState, reasons: list[GatingReason]) -> None:
    """Evaluate magnitude alignment."""
    align = misalignment.magnitude_alignment

    if align.status == "misaligned":
        # Misaligned magnitude = potential opportunity (options underpricing the move)
        reasons.append(GatingReason(
            factor="magnitude",
            assessment="positive",
            description=f"Options underpricing move: {align.description}",
        ))
    elif align.status == "aligned":
        # Aligned = no edge on magnitude
        reasons.append(GatingReason(
            factor="magnitude",
            assessment="neutral",
            description=f"Options fairly pricing magnitude: {align.description}",
        ))
    else:
        reasons.append(GatingReason(
            factor="magnitude",
            assessment="neutral",
            description=f"Magnitude unclear: {align.description}",
        ))


def _evaluate_skew(misalignment: OptionsMisalignmentState, reasons: list[GatingReason]) -> None:
    """Evaluate skew alignment."""
    align = misalignment.skew_alignment

    if align.status == "misaligned":
        # Check if it's favorable misalignment (calls cheap when stock trends up)
        if align.key_metric is not None and align.key_metric < 0:
            reasons.append(GatingReason(
                factor="skew",
                assessment="positive",
                description=f"Favorable skew: {align.description}",
            ))
        else:
            reasons.append(GatingReason(
                factor="skew",
                assessment="negative",
                description=f"Unfavorable skew: {align.description}",
            ))
    elif align.status == "aligned":
        reasons.append(GatingReason(
            factor="skew",
            assessment="neutral",
            description=f"Skew consistent: {align.description}",
        ))
    else:
        reasons.append(GatingReason(
            factor="skew",
            assessment="neutral",
            description=f"Skew unclear: {align.description}",
        ))


def _evaluate_timing(misalignment: OptionsMisalignmentState, reasons: list[GatingReason]) -> None:
    """Evaluate timing alignment."""
    align = misalignment.timing_alignment

    if align.status == "misaligned":
        reasons.append(GatingReason(
            factor="timing",
            assessment="negative",
            description=f"Timing concern: {align.description}",
        ))
    elif align.status == "aligned":
        reasons.append(GatingReason(
            factor="timing",
            assessment="positive",
            description=f"Timing favorable: {align.description}",
        ))
    else:
        reasons.append(GatingReason(
            factor="timing",
            assessment="neutral",
            description=f"Timing unclear: {align.description}",
        ))


def _evaluate_path(misalignment: OptionsMisalignmentState, reasons: list[GatingReason]) -> None:
    """Evaluate path alignment."""
    align = misalignment.path_alignment

    if align.status == "misaligned":
        # Path misaligned = compression not priced = opportunity
        reasons.append(GatingReason(
            factor="path",
            assessment="positive",
            description=f"Path opportunity: {align.description}",
        ))
    elif align.status == "aligned":
        reasons.append(GatingReason(
            factor="path",
            assessment="neutral",
            description=f"Path consistent: {align.description}",
        ))
    else:
        reasons.append(GatingReason(
            factor="path",
            assessment="neutral",
            description=f"Path unclear: {align.description}",
        ))


def _evaluate_liquidity(misalignment: OptionsMisalignmentState, reasons: list[GatingReason]) -> None:
    """Evaluate liquidity from evidence traces."""
    # Find primary expiry evidence
    if not misalignment.evidence_traces:
        reasons.append(GatingReason(
            factor="liquidity",
            assessment="negative",
            description="No options data available",
        ))
        return

    primary = min(
        misalignment.evidence_traces,
        key=lambda e: abs(e.dte - misalignment.horizon_days)
    )

    # Check if we have path evidence with IV data (proxy for having liquid options)
    if primary.magnitude is None:
        reasons.append(GatingReason(
            factor="liquidity",
            assessment="negative",
            description="No pricing data for primary expiry",
        ))
    else:
        # Could add more sophisticated liquidity checks here
        reasons.append(GatingReason(
            factor="liquidity",
            assessment="neutral",
            description="Options data available for analysis",
        ))


def _evaluate_behavior(behavior: MarketBehaviorState, reasons: list[GatingReason]) -> None:
    """Evaluate market behavior flags."""
    flags = behavior.diagnostic_flags

    # Check for concerning flags
    high_vol_flags = [f for f in flags if "high_vol" in f]
    compression_flags = [f for f in flags if "compression" in f or "squeeze" in f]

    if compression_flags:
        reasons.append(GatingReason(
            factor="behavior",
            assessment="positive",
            description=f"Compression detected: {', '.join(compression_flags)}",
        ))

    if high_vol_flags:
        reasons.append(GatingReason(
            factor="behavior",
            assessment="neutral",
            description=f"Elevated volatility: {', '.join(high_vol_flags)}",
        ))


def _determine_readiness(reasons: list[GatingReason]) -> tuple[ReadinessFlag, str]:
    """Determine overall readiness based on reasons."""
    positive_count = sum(1 for r in reasons if r.assessment == "positive")
    negative_count = sum(1 for r in reasons if r.assessment == "negative")

    # Rule-based decision
    # READY: At least 2 positive factors, no more than 1 negative
    # REJECT: 2+ negative factors or critical negative (liquidity)
    # WATCH: Everything else

    liquidity_negative = any(
        r.factor == "liquidity" and r.assessment == "negative"
        for r in reasons
    )

    if liquidity_negative:
        return ReadinessFlag.REJECT, "Insufficient liquidity or data"

    if negative_count >= 2:
        return ReadinessFlag.REJECT, f"Multiple concerns: {negative_count} negative factors"

    if positive_count >= 2 and negative_count <= 1:
        positive_factors = [r.factor for r in reasons if r.assessment == "positive"]
        return ReadinessFlag.READY, f"Favorable setup: {', '.join(positive_factors)}"

    if positive_count >= 1:
        return ReadinessFlag.WATCH, f"Some positive signals but needs monitoring ({positive_count} positive, {negative_count} negative)"

    return ReadinessFlag.WATCH, "Insufficient conviction either direction"


def _select_expiry_focus(misalignment: OptionsMisalignmentState, horizon: int) -> date | None:
    """Select the recommended expiry to focus on."""
    if not misalignment.evidence_traces:
        return None

    # Prefer expiry slightly beyond horizon (10-30% buffer)
    target_dte_min = horizon
    target_dte_max = int(horizon * 1.3)

    candidates = [
        e for e in misalignment.evidence_traces
        if target_dte_min <= e.dte <= target_dte_max
    ]

    if candidates:
        # Pick the one closest to horizon + 20%
        target = int(horizon * 1.2)
        best = min(candidates, key=lambda e: abs(e.dte - target))
        return best.expiration

    # Fallback: closest to horizon
    best = min(misalignment.evidence_traces, key=lambda e: abs(e.dte - horizon))
    return best.expiration
