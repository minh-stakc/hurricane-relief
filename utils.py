"""
Shared utility functions used across the Hurricane Relief system.
"""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> None:
    """Configure structured logging for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def utc_now() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(timezone.utc)


def timestamp_ms() -> int:
    """Return current time as milliseconds since epoch."""
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def record_fingerprint(record: Dict[str, Any]) -> str:
    """
    Compute a deterministic SHA-256 fingerprint for a data record.

    Used to detect duplicates across ingestion runs.
    """
    canonical = "|".join(
        f"{k}={v}" for k, v in sorted(record.items()) if v is not None
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def safe_float(value: Any, default: float = 0.0) -> float:
    """Attempt to cast *value* to float; return *default* on failure."""
    try:
        result = float(value)
        if np.isnan(result) or np.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """Attempt to cast *value* to int; return *default* on failure."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp *value* to the interval [lo, hi]."""
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# Geo helpers
# ---------------------------------------------------------------------------

def haversine_km(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """
    Compute the great-circle distance in kilometres between two points
    specified in decimal degrees using the Haversine formula.
    """
    R = 6371.0  # Earth radius in km
    lat1_r, lat2_r = np.radians(lat1), np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    )
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

def dataframe_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a lightweight summary dict for a DataFrame."""
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "null_counts": df.isnull().sum().to_dict(),
        "dtypes": {c: str(d) for c, d in df.dtypes.items()},
    }


def merge_on_fips(
    left: pd.DataFrame,
    right: pd.DataFrame,
    fips_col: str = "fips_code",
    how: str = "left",
) -> pd.DataFrame:
    """Convenience merge on FIPS county code with validation."""
    for df, name in [(left, "left"), (right, "right")]:
        if fips_col not in df.columns:
            raise KeyError(f"Column '{fips_col}' not found in {name} DataFrame")
    return pd.merge(left, right, on=fips_col, how=how, suffixes=("", "_dup"))


def batched(seq: Sequence, size: int) -> List[Sequence]:
    """Split *seq* into non-overlapping chunks of *size*."""
    return [seq[i : i + size] for i in range(0, len(seq), size)]
