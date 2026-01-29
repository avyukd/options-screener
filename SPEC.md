# Options Mispricing Research System — SPEC

## Objective
Build a research-first system to identify **asymmetric upside options mispricing** by detecting inconsistencies between:

- a human-supplied price prior
- observed market behavior
- options-implied pricing

The system emphasizes:
- transparency
- reproducibility
- inspectable intermediate outputs

It explicitly avoids:
- machine learning models
- black-box scoring
- automated trading logic (for now)

Current scope: **Components A–D only**.

---

## High-Level Pipeline

A → B → Cₐ → C_b → D

Each component:
- has a single responsibility
- consumes typed inputs
- emits structured, serializable outputs
- performs deterministic computation only
- does not embed logic from other components

---

## Component A — Price Prior

### Purpose
Encode human research into **price-space constraints** that define what outcomes are considered *plausible* over a given horizon.

This component does not express confidence, probabilities, or trade intent.

### Inputs
- `symbol`
- `target_price`
- `horizon_days`
- optional `catalyst_calendar`
  - date
  - expected_direction (positive / negative / neutral)
  - free-form comment

### Output
`price_prior` object containing:
- spot_price
- target_price
- horizon_days
- required_move_pct
- required_move_annualized_vol_equiv
- catalyst_dates
- validity_flags (sanity checks only)

### Notes
- No factor assumptions
- No volatility modeling
- No options logic

---

## Component B — Market Behavior Extractor

### Purpose
Describe how the underlying stock behaves relative to the market and its sector using historical price action only.

This component is descriptive, not predictive.

### Inputs
- `price_prior`
- symbol daily OHLCV
- factor daily OHLCV (SPY + relevant sector ETF)

### Output
`market_behavior_state` containing:
- relative strength metrics
- rolling beta and correlation time series
- realized volatility time series
- path diagnostics (compression, gaps, trend/chop)
- human-readable diagnostic flags

### Notes
- Preserve time series; do not collapse prematurely
- No options data
- No mispricing judgments

---

## Component Cₐ — Options Surface Representation

### Purpose
Describe **what the options market is pricing**, without interpretation or comparison.

### Inputs
- options chain snapshots (by expiry/strike)
- as-of timestamp

### Output
`options_surface_state` containing:
- implied moves by expiry
- call skew by strike and expiry
- term structure of IV
- local curvature near target strike
- surface dynamics over time
- liquidity diagnostics (spreads, OI, volume)
- optional tail probability estimates near target

### Notes
- No thesis comparison
- No scoring
- No trade construction

---

## Component C_b — Misalignment Comparator

### Purpose
Compare:
- price_prior (A)
- market_behavior_state (B)
- options_surface_state (Cₐ)

to surface **evidence of misalignment**, not decisions.

### Inputs
- price_prior
- market_behavior_state
- options_surface_state

### Output
`options_misalignment_state` containing:
- magnitude_alignment
- skew_alignment
- timing_alignment
- path_alignment
- evidence_traces (raw comparisons and diagnostics)

### Notes
- No aggregation into a single score
- All evidence must be inspectable
- No readiness decisions here

---

## Component D — Gating / Readiness

### Purpose
Decide whether a symbol is worth advancing for trade construction.

### Inputs
- price_prior
- market_behavior_state
- options_misalignment_state

### Output
`candidate_state` containing:
- readiness_flag (READY / WATCH / REJECT)
- reasons (human-readable)
- expiry_focus (if applicable)

### Notes
- Rule-based and transparent
- No trade structure or sizing
- No execution logic

