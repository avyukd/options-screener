from datetime import date
from enum import Enum
from pydantic import BaseModel


class ReadinessFlag(str, Enum):
    READY = "READY"
    WATCH = "WATCH"
    REJECT = "REJECT"


class GatingReason(BaseModel):
    """A single reason contributing to the gating decision."""
    factor: str  # e.g., "magnitude", "liquidity", "skew"
    assessment: str  # "positive", "negative", "neutral"
    description: str


class CandidateState(BaseModel):
    """Component D output: gating decision for a candidate."""
    symbol: str
    as_of: date
    readiness_flag: ReadinessFlag
    reasons: list[GatingReason]
    expiry_focus: date | None  # recommended expiry if READY
    summary: str  # one-line summary of decision
