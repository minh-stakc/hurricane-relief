"""
Demand spike detection and short-term demand forecasting.

Uses:
  - Exponential smoothing for baseline demand projection
  - Z-score anomaly detection for spike identification
  - Simple trend extrapolation for the forecast horizon
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DemandForecast:
    """Forecast result for a single (county, item) pair."""
    county_id: int
    item_id: int
    timestamps: List[datetime]
    predicted: List[float]
    lower_bound: List[float]
    upper_bound: List[float]
    is_spike_detected: bool = False
    spike_magnitude: float = 0.0


@dataclass
class SpikeAlert:
    """An alert for a detected demand spike."""
    county_id: int
    item_id: int
    detected_at: datetime
    current_demand: float
    baseline_demand: float
    z_score: float
    severity: str  # "moderate", "severe", "critical"


# ---------------------------------------------------------------------------
# Exponential smoothing
# ---------------------------------------------------------------------------

def exponential_smoothing(
    series: np.ndarray,
    alpha: float = config.DEMAND_SMOOTHING_ALPHA,
) -> np.ndarray:
    """
    Apply simple exponential smoothing to a 1-D array.

    Parameters
    ----------
    series : np.ndarray
        Observed demand values ordered by time.
    alpha : float
        Smoothing factor in (0, 1]. Higher values weight recent observations more.

    Returns
    -------
    np.ndarray
        Smoothed series of the same length.
    """
    if len(series) == 0:
        return np.array([])

    smoothed = np.zeros_like(series, dtype=float)
    smoothed[0] = series[0]
    for t in range(1, len(series)):
        smoothed[t] = alpha * series[t] + (1 - alpha) * smoothed[t - 1]
    return smoothed


def double_exponential_smoothing(
    series: np.ndarray,
    alpha: float = 0.3,
    beta: float = 0.1,
) -> Tuple[np.ndarray, float, float]:
    """
    Holt's double exponential smoothing (level + trend).

    Returns (smoothed_series, final_level, final_trend).
    """
    if len(series) < 2:
        return series.copy(), float(series[-1]) if len(series) else 0.0, 0.0

    level = np.zeros(len(series))
    trend = np.zeros(len(series))

    level[0] = series[0]
    trend[0] = series[1] - series[0]

    for t in range(1, len(series)):
        level[t] = alpha * series[t] + (1 - alpha) * (level[t - 1] + trend[t - 1])
        trend[t] = beta * (level[t] - level[t - 1]) + (1 - beta) * trend[t - 1]

    smoothed = level + trend
    return smoothed, float(level[-1]), float(trend[-1])


# ---------------------------------------------------------------------------
# Spike detection
# ---------------------------------------------------------------------------

def detect_spikes(
    series: np.ndarray,
    threshold_z: float = config.DEMAND_SPIKE_THRESHOLD_ZSCORE,
    min_samples: int = 10,
) -> List[int]:
    """
    Detect demand spikes using a rolling Z-score method.

    Parameters
    ----------
    series : np.ndarray
        Time-ordered demand observations.
    threshold_z : float
        Z-score threshold above which an observation is flagged as a spike.
    min_samples : int
        Minimum observations required before spike detection activates.

    Returns
    -------
    list of int
        Indices of detected spikes.
    """
    if len(series) < min_samples:
        return []

    spike_indices: List[int] = []
    window = max(min_samples, len(series) // 5)

    for i in range(min_samples, len(series)):
        start = max(0, i - window)
        window_data = series[start:i]
        mean = np.mean(window_data)
        std = np.std(window_data)
        if std < 1e-6:
            continue
        z = (series[i] - mean) / std
        if z > threshold_z:
            spike_indices.append(i)

    return spike_indices


def classify_spike_severity(z_score: float) -> str:
    """Classify spike severity based on Z-score magnitude."""
    if z_score >= 5.0:
        return "critical"
    elif z_score >= 3.5:
        return "severe"
    else:
        return "moderate"


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------

def forecast_demand(
    history: pd.DataFrame,
    county_id: int,
    item_id: int,
    horizon_hours: int = config.DEMAND_FORECAST_HORIZON_HOURS,
    freq_hours: int = 1,
) -> DemandForecast:
    """
    Produce a demand forecast for a (county, item) pair.

    Parameters
    ----------
    history : pd.DataFrame
        Must contain columns ``timestamp`` and ``quantity_needed``, filtered
        to the relevant county and item.
    county_id : int
        County identifier.
    item_id : int
        Supply-item identifier.
    horizon_hours : int
        How many hours into the future to forecast.
    freq_hours : int
        Forecast granularity in hours.

    Returns
    -------
    DemandForecast
    """
    if history.empty:
        now = datetime.now(timezone.utc)
        return DemandForecast(
            county_id=county_id,
            item_id=item_id,
            timestamps=[now + timedelta(hours=h) for h in range(0, horizon_hours, freq_hours)],
            predicted=[0.0] * (horizon_hours // freq_hours),
            lower_bound=[0.0] * (horizon_hours // freq_hours),
            upper_bound=[0.0] * (horizon_hours // freq_hours),
        )

    # Sort and resample to hourly
    df = history.sort_values("timestamp").copy()
    df = df.set_index("timestamp")
    hourly = df["quantity_needed"].resample("h").sum().fillna(0).values.astype(float)

    # Double exponential smoothing
    smoothed, final_level, final_trend = double_exponential_smoothing(hourly)

    # Spike detection on residuals
    residuals = hourly - smoothed
    spike_indices = detect_spikes(hourly)
    is_spike = len(spike_indices) > 0 and spike_indices[-1] >= len(hourly) - 3

    # Forecast
    steps = horizon_hours // freq_hours
    predicted = []
    for h in range(1, steps + 1):
        val = max(0.0, final_level + final_trend * h)
        predicted.append(round(val, 2))

    # Confidence bands (simple: +/- 1.96 * std of residuals)
    residual_std = float(np.std(residuals)) if len(residuals) > 1 else 0.0
    margin = 1.96 * residual_std
    lower = [max(0.0, p - margin) for p in predicted]
    upper = [p + margin for p in predicted]

    last_ts = df.index.max()
    if pd.isna(last_ts):
        last_ts = datetime.now(timezone.utc)
    else:
        last_ts = last_ts.to_pydatetime()
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)

    timestamps = [
        last_ts + timedelta(hours=h * freq_hours)
        for h in range(1, steps + 1)
    ]

    spike_mag = 0.0
    if is_spike and len(hourly) > 0:
        baseline = float(np.mean(smoothed[-min(24, len(smoothed)):]))
        spike_mag = float(hourly[-1]) - baseline if baseline > 0 else 0.0

    return DemandForecast(
        county_id=county_id,
        item_id=item_id,
        timestamps=timestamps,
        predicted=predicted,
        lower_bound=lower,
        upper_bound=upper,
        is_spike_detected=is_spike,
        spike_magnitude=spike_mag,
    )


# ---------------------------------------------------------------------------
# Batch spike detection across all counties / items
# ---------------------------------------------------------------------------

def scan_for_spikes(
    demand_df: pd.DataFrame,
    threshold_z: float = config.DEMAND_SPIKE_THRESHOLD_ZSCORE,
) -> List[SpikeAlert]:
    """
    Scan a full demand DataFrame for spikes across all (county, item) groups.

    Parameters
    ----------
    demand_df : pd.DataFrame
        Must contain columns: county_id, item_id, timestamp, quantity_needed.

    Returns
    -------
    list of SpikeAlert
    """
    alerts: List[SpikeAlert] = []

    if demand_df.empty:
        return alerts

    required = {"county_id", "item_id", "timestamp", "quantity_needed"}
    if not required.issubset(demand_df.columns):
        logger.warning("Missing columns for spike scan: %s", required - set(demand_df.columns))
        return alerts

    grouped = demand_df.sort_values("timestamp").groupby(["county_id", "item_id"])

    for (county_id, item_id), group in grouped:
        series = group["quantity_needed"].values.astype(float)
        if len(series) < 10:
            continue

        spike_idxs = detect_spikes(series, threshold_z=threshold_z)
        if not spike_idxs:
            continue

        # Report only the most recent spike
        idx = spike_idxs[-1]
        window_start = max(0, idx - len(series) // 5)
        window_data = series[window_start:idx]
        mean = float(np.mean(window_data))
        std = float(np.std(window_data))
        z = (series[idx] - mean) / std if std > 1e-6 else 0.0

        alerts.append(SpikeAlert(
            county_id=int(county_id),
            item_id=int(item_id),
            detected_at=group.iloc[idx]["timestamp"] if idx < len(group) else datetime.now(timezone.utc),
            current_demand=float(series[idx]),
            baseline_demand=round(mean, 2),
            z_score=round(z, 2),
            severity=classify_spike_severity(z),
        ))

    logger.info("Spike scan complete: %d alerts generated", len(alerts))
    return alerts
