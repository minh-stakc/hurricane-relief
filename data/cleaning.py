"""
Data cleaning pipeline for the Hurricane Relief system.

Handles:
  - Schema normalisation (column renames, type coercion)
  - Missing-value imputation (median, mode, forward-fill strategies)
  - Conflict resolution when NOAA, FEMA, and county sources disagree
  - Outlier detection and capping
  - Deduplication using record fingerprints
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from utils import record_fingerprint, safe_float

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pipeline result container
# ---------------------------------------------------------------------------

@dataclass
class CleaningReport:
    """Audit trail produced by a cleaning pipeline run."""

    rows_in: int = 0
    rows_out: int = 0
    nulls_filled: int = 0
    conflicts_resolved: int = 0
    duplicates_removed: int = 0
    outliers_capped: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def summary(self) -> Dict[str, Any]:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "nulls_filled": self.nulls_filled,
            "conflicts_resolved": self.conflicts_resolved,
            "duplicates_removed": self.duplicates_removed,
            "outliers_capped": self.outliers_capped,
            "errors": self.errors,
        }


# ---------------------------------------------------------------------------
# Individual cleaning steps
# ---------------------------------------------------------------------------

def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names, strip whitespace, replace spaces with underscores."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def coerce_types(
    df: pd.DataFrame,
    schema: Dict[str, str],
) -> pd.DataFrame:
    """
    Coerce columns to the types specified in *schema*.

    Parameters
    ----------
    schema : dict
        Mapping of column name -> target dtype string
        (e.g. ``{"population": "int", "latitude": "float", "timestamp": "datetime"}``).
    """
    df = df.copy()
    for col, target in schema.items():
        if col not in df.columns:
            continue
        try:
            if target == "datetime":
                df[col] = pd.to_datetime(df[col], errors="coerce")
            elif target == "float":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            elif target == "int":
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].where(df[col].isna(), df[col].round()).astype("Int64")
            elif target == "str":
                df[col] = df[col].astype(str).replace("nan", pd.NA)
            elif target == "bool":
                df[col] = df[col].astype(bool)
        except Exception as exc:
            logger.warning("Type coercion failed for column '%s': %s", col, exc)
    return df


def fill_missing(
    df: pd.DataFrame,
    strategies: Dict[str, str],
) -> Tuple[pd.DataFrame, int]:
    """
    Fill missing values using per-column strategies.

    Supported strategy strings:
      - ``"median"`` : numeric median
      - ``"mean"``   : numeric mean
      - ``"mode"``   : most frequent value
      - ``"ffill"``  : forward fill
      - ``"zero"``   : fill with 0
      - ``"unknown"`` : fill with the literal string ``"unknown"``
      - ``"drop"``   : drop rows with nulls in this column

    Returns the cleaned DataFrame and the count of filled values.
    """
    df = df.copy()
    total_filled = 0

    for col, strategy in strategies.items():
        if col not in df.columns:
            continue
        null_count = int(df[col].isna().sum())
        if null_count == 0:
            continue

        if strategy == "median":
            fill_val = df[col].median()
            df[col] = df[col].fillna(fill_val)
        elif strategy == "mean":
            fill_val = df[col].mean()
            df[col] = df[col].fillna(fill_val)
        elif strategy == "mode":
            mode_vals = df[col].mode()
            if len(mode_vals) > 0:
                df[col] = df[col].fillna(mode_vals.iloc[0])
        elif strategy == "ffill":
            df[col] = df[col].ffill()
        elif strategy == "zero":
            df[col] = df[col].fillna(0)
        elif strategy == "unknown":
            df[col] = df[col].fillna("unknown")
        elif strategy == "drop":
            before = len(df)
            df = df.dropna(subset=[col])
            null_count = before - len(df)
        else:
            logger.warning("Unknown fill strategy '%s' for column '%s'", strategy, col)
            continue

        total_filled += null_count
        logger.debug("Filled %d nulls in '%s' using '%s'", null_count, col, strategy)

    return df, total_filled


def resolve_conflicts(
    left: pd.DataFrame,
    right: pd.DataFrame,
    join_key: str,
    priority_source: str = "left",
    conflict_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Merge two DataFrames and resolve value conflicts.

    When both sources provide a value for the same (join_key, column) pair and
    the values differ, the *priority_source* wins.

    Returns the merged DataFrame and the number of conflicts resolved.
    """
    merged = pd.merge(left, right, on=join_key, how="outer", suffixes=("_left", "_right"))
    conflicts = 0

    cols = conflict_columns or [
        c.replace("_left", "")
        for c in merged.columns
        if c.endswith("_left") and c.replace("_left", "_right") in merged.columns
    ]

    for col in cols:
        left_col = f"{col}_left"
        right_col = f"{col}_right"
        if left_col not in merged.columns or right_col not in merged.columns:
            continue

        # Identify rows where both have values and they disagree
        both_present = merged[left_col].notna() & merged[right_col].notna()
        disagreement = both_present & (merged[left_col] != merged[right_col])
        n_conflicts = int(disagreement.sum())
        conflicts += n_conflicts

        if priority_source == "left":
            merged[col] = merged[left_col].fillna(merged[right_col])
        else:
            merged[col] = merged[right_col].fillna(merged[left_col])

        merged.drop(columns=[left_col, right_col], inplace=True)

        if n_conflicts:
            logger.info(
                "Resolved %d conflicts in '%s' (priority=%s)",
                n_conflicts,
                col,
                priority_source,
            )

    return merged, conflicts


def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[List[str]] = None,
    use_fingerprint: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """
    Remove duplicate rows.

    If *use_fingerprint* is True, a SHA-256 fingerprint of each row is used
    for dedup (handles floating-point fuzz better at scale).
    """
    before = len(df)

    if use_fingerprint:
        fps = df.apply(lambda row: record_fingerprint(row.to_dict()), axis=1)
        df = df.loc[~fps.duplicated(keep="first")]
    else:
        df = df.drop_duplicates(subset=subset, keep="first")

    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate rows", removed)
    return df, removed


def cap_outliers(
    df: pd.DataFrame,
    columns: List[str],
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> Tuple[pd.DataFrame, int]:
    """
    Cap numeric outliers at the given quantile bounds.

    Returns the cleaned DataFrame and count of capped values.
    """
    df = df.copy()
    total_capped = 0
    for col in columns:
        if col not in df.columns or not np.issubdtype(df[col].dtype, np.number):
            continue
        lo = df[col].quantile(lower_quantile)
        hi = df[col].quantile(upper_quantile)
        below = (df[col] < lo).sum()
        above = (df[col] > hi).sum()
        df[col] = df[col].clip(lower=lo, upper=hi)
        total_capped += int(below + above)
    return df, total_capped


# ---------------------------------------------------------------------------
# Pre-built cleaning pipelines
# ---------------------------------------------------------------------------

def clean_weather_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """End-to-end cleaning pipeline for NOAA weather event data."""
    report = CleaningReport(rows_in=len(df))

    df = normalise_columns(df)

    df = coerce_types(df, {
        "start_time": "datetime",
        "end_time": "datetime",
        "latitude": "float",
        "longitude": "float",
        "max_wind_mph": "float",
        "total_rainfall_inches": "float",
        "category": "int",
    })

    df, n_filled = fill_missing(df, {
        "max_wind_mph": "median",
        "total_rainfall_inches": "median",
        "latitude": "drop",
        "longitude": "drop",
        "event_type": "unknown",
    })
    report.nulls_filled = n_filled

    df, n_capped = cap_outliers(df, ["max_wind_mph", "total_rainfall_inches"])
    report.outliers_capped = n_capped

    df, n_dup = remove_duplicates(df, subset=["noaa_event_id"])
    report.duplicates_removed = n_dup

    report.rows_out = len(df)
    logger.info("Weather cleaning report: %s", report.summary)
    return df, report


def clean_demand_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """End-to-end cleaning pipeline for FEMA demand records."""
    report = CleaningReport(rows_in=len(df))

    df = normalise_columns(df)

    df = coerce_types(df, {
        "timestamp": "datetime",
        "quantity_needed": "float",
        "fips_code": "str",
    })

    df, n_filled = fill_missing(df, {
        "quantity_needed": "median",
        "item_name": "unknown",
        "fips_code": "drop",
    })
    report.nulls_filled = n_filled

    df, n_capped = cap_outliers(df, ["quantity_needed"])
    report.outliers_capped = n_capped

    df, n_dup = remove_duplicates(df, subset=["fips_code", "item_name", "timestamp"])
    report.duplicates_removed = n_dup

    report.rows_out = len(df)
    logger.info("Demand cleaning report: %s", report.summary)
    return df, report


def clean_infrastructure_data(
    infra: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, CleaningReport]]:
    """
    Clean all infrastructure DataFrames.

    Returns cleaned dict and per-entity cleaning reports.
    """
    reports: Dict[str, CleaningReport] = {}
    cleaned: Dict[str, pd.DataFrame] = {}

    for key, df in infra.items():
        rpt = CleaningReport(rows_in=len(df))
        df = normalise_columns(df)

        # Generic float coercion for coordinate columns
        for coord_col in ["latitude", "longitude"]:
            if coord_col in df.columns:
                df[coord_col] = pd.to_numeric(df[coord_col], errors="coerce")

        df, n_filled = fill_missing(df, {
            "latitude": "drop",
            "longitude": "drop",
            "population": "median",
            "capacity_persons": "median",
            "distance_km": "median",
            "travel_time_minutes": "median",
        })
        rpt.nulls_filled = n_filled

        df, n_dup = remove_duplicates(df)
        rpt.duplicates_removed = n_dup

        rpt.rows_out = len(df)
        cleaned[key] = df
        reports[key] = rpt

    logger.info(
        "Infrastructure cleaning done: %s",
        {k: v.summary for k, v in reports.items()},
    )
    return cleaned, reports
