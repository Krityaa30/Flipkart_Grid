# Traffic Demand Prediction

A solution for predicting location- and time-level traffic demand to help cities understand travel patterns and plan congestion mitigation strategies. Scored on R² between predicted and actual demand.

## Problem Overview

Each record describes a location (geohash) at a point in time (day, timestamp), along with contextual attributes — road type, number of lanes, large vehicle permission, nearby landmarks, temperature, and weather. The target, `demand`, is normalized between 0 and 1.

- **Train set:** ~77,000 rows
- **Test set:** ~41,000 rows
- **Metric:** `R² = max(0, 100 * r2_score(actual, predicted))`

The training data covers an earlier block of days in full. The test data asks for demand over a later stretch of time, for the same set of locations, with only the very start of that stretch overlapping the training window. This makes the task a **forecasting problem**, not a one-shot regression: the goal is to use each location's past behavior to project its demand forward.

## Key Insight

Location is the dominant signal. Grouping by geohash and looking at average demand explains the large majority of variance — far more than any contextual column. Road type, weather, and temperature carry almost no independent signal once location is known.

This reframes the task: instead of predicting demand from instantaneous features, the real job is to estimate each location's **stable demand surface** — its typical demand at each time of day — and use that surface to forecast forward.

## Approach Evolution

### Stage 1 — Direct gradient-boosted models
Built LightGBM, XGBoost, and CatBoost models with features including a recent-demand lookup per location/time, location and hour aggregates, cyclic time encodings, decoded latitude/longitude, and label-encoded categoricals. These plateaued in a narrow score range. Calibration tricks (additive offsets, multiplicative scaling) gave inconsistent, marginal gains.

### Stage 2 — Finding the ceiling
Rather than continuing to tune features, the score ceiling was measured directly. The conclusion: a portion of demand is genuine noise that can't be recovered from a small slice of recent history alone. This is a data limitation, not a modeling one — no amount of feature engineering closes that gap.

### Stage 3 — Reframing as a forecast
The breakthrough was treating each location's demand as a stable daily rhythm with noise layered on top. Averaging a location's demand over many historical days cancels the noise and reveals the underlying pattern — and that pattern transfers to the future far more reliably than any single recent day's snapshot.

## Final Method

For every location and timestamp, four historical forecasts are computed and combined with a simple **equal-weighted average**:

1. **Recent short-window means** — averages over a few different look-back lengths
2. **All-history mean** — per location and time-of-day, using the full training history
3. **Same-weekday mean** — captures weekly seasonality
4. **Exponentially weighted mean** — gives more weight to more recent days

The plain average of these four outperformed every individual predictor and even a fitted stacking model — a simple average doesn't overfit to the quirks of one validation slice the way a learned blend can.

A **shrunk per-location adjustment** is layered on top, nudging the forecast using the most recently observed demand for that location. The shrinkage strength is tuned on held-out data to avoid leakage, and it contributes a small additional gain on top of the four-way average.

## Feature Engineering

**Time features:** hour, minute, hour as a fraction of the day, sine/cosine encoding of time-of-day (so day boundaries don't create artificial discontinuities), and coarse time-of-day buckets.

**Location features:** geohash decoded to latitude/longitude.

**Historical aggregates:** per-location and per-time-of-day means across several look-back windows, a weekday-aware mean, and an exponentially weighted recency mean.

**Calibration:** a shrunk per-location adjustment derived from the most recent observed demand, with shrinkage weight selected via held-out validation.

**Missing values:** filled with location mean, falling back to global mean — never zero, since zero would be read as genuine (very low) demand rather than an absence of data.

## Tools

- **pandas / numpy** — data handling and feature construction
- **scikit-learn** — metrics and validation
- **LightGBM / XGBoost / CatBoost** — used in the earlier gradient-boosting stage (Stage 1); not part of the final model

The final forecast is a transparent weighted average of historical estimators rather than a black-box model, making it straightforward to reproduce, audit, and explain.

## Takeaway

The core lesson: this problem is about estimating a stable demand surface across locations and times of day, and the most effective way to do that is to lean on as much history as possible rather than over-engineering features on a narrow recent window. Reframing from a one-shot regression into a forecasting task improved accuracy *and* simplified the method.
