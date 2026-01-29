from datetime import date
from pydantic import BaseModel


class MagnitudeEvidence(BaseModel):
    """Evidence for magnitude alignment."""
    thesis_required_move_pct: float
    thesis_annualized_vol_equiv: float
    options_implied_move_pct: float  # from nearest expiry to horizon
    options_atm_iv: float
    realized_vol_20d: float
    realized_vol_60d: float
    # Ratios for comparison
    implied_vs_required: float  # options_implied / thesis_required
    implied_vs_realized_20d: float  # ATM IV / realized vol 20d
    implied_vs_realized_60d: float  # ATM IV / realized vol 60d


class SkewEvidence(BaseModel):
    """Evidence for skew alignment."""
    expiration: date
    target_strike: float
    target_strike_pct: float  # as % of spot
    call_skew_at_target: float | None  # IV_target - IV_ATM
    call_skew_at_10pct: float | None  # IV at spot+10% - IV_ATM
    call_skew_at_20pct: float | None  # IV at spot+20% - IV_ATM
    # Historical context
    historical_gap_directionality: float  # from path diagnostics
    historical_trend_ratio: float  # signed return ratio


class TimingEvidence(BaseModel):
    """Evidence for timing alignment."""
    horizon_days: int
    nearest_expiry: date
    nearest_expiry_dte: int
    # Term structure shape
    iv_near: float  # ATM IV at nearest relevant expiry
    iv_mid: float | None  # ATM IV at mid expiry
    iv_far: float | None  # ATM IV at far expiry
    term_structure_slope: float | None  # (iv_far - iv_near) / dte_diff
    # Catalyst alignment
    catalyst_count: int
    catalyst_before_horizon: int


class PathEvidence(BaseModel):
    """Evidence for path alignment."""
    # Compression signals
    atr_ratio_20_60: float | None  # current ATR20/ATR60
    bb_bandwidth: float | None  # current Bollinger bandwidth
    compression_detected: bool
    # Options response
    iv_percentile_estimate: float | None  # rough: current IV vs realized
    # Path characteristics
    mean_run_length: float
    choppy: bool  # run_length < 1.5


class MisalignmentEvidence(BaseModel):
    """All evidence traces for a single expiry."""
    expiration: date
    dte: int
    magnitude: MagnitudeEvidence | None
    skew: SkewEvidence | None
    timing: TimingEvidence | None
    path: PathEvidence | None


class AlignmentSummary(BaseModel):
    """Summary of alignment for one dimension."""
    dimension: str  # magnitude, skew, timing, path
    status: str  # "aligned", "misaligned", "unclear"
    description: str  # human-readable explanation
    key_metric: float | None  # the primary comparison value


class OptionsMisalignmentState(BaseModel):
    """Component C_b output: evidence of misalignment between thesis, behavior, and options."""
    symbol: str
    as_of: date
    horizon_days: int
    target_price: float
    spot_price: float

    # Summary per dimension (not a score, just status)
    magnitude_alignment: AlignmentSummary
    skew_alignment: AlignmentSummary
    timing_alignment: AlignmentSummary
    path_alignment: AlignmentSummary

    # Full evidence by expiry
    evidence_traces: list[MisalignmentEvidence]
