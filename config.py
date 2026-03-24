"""
Configuration settings for the Hurricane Relief Supply Allocation System.

Settings can be overridden via environment variables.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "hurricane_relief.db"

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH}")

# ---------------------------------------------------------------------------
# External API keys
# ---------------------------------------------------------------------------
NOAA_API_KEY: str = os.getenv("NOAA_API_KEY", "")
NOAA_BASE_URL: str = "https://www.ncdc.noaa.gov/cdo-web/api/v2"

FEMA_API_KEY: str = os.getenv("FEMA_API_KEY", "")
FEMA_BASE_URL: str = "https://www.fema.gov/api/open/v2"

# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
INGEST_BATCH_SIZE: int = int(os.getenv("INGEST_BATCH_SIZE", "5000"))
INGEST_MAX_RETRIES: int = 3
INGEST_RETRY_DELAY_SECONDS: float = 2.0

# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
OPTIMIZER_TIME_LIMIT_SECONDS: int = int(
    os.getenv("OPTIMIZER_TIME_LIMIT", "120")
)
OPTIMIZER_GAP_TOLERANCE: float = 0.01  # 1% MIP gap

# Penalty weights in the objective function
PENALTY_UNMET_DEMAND: float = 100.0
PENALTY_DELIVERY_DELAY: float = 10.0
PENALTY_ROAD_CLOSURE_DETOUR: float = 5.0

# ---------------------------------------------------------------------------
# Demand forecasting
# ---------------------------------------------------------------------------
DEMAND_SPIKE_THRESHOLD_ZSCORE: float = 2.5
DEMAND_SMOOTHING_ALPHA: float = 0.3  # Exponential smoothing parameter
DEMAND_FORECAST_HORIZON_HOURS: int = 48

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
SIMULATION_DEFAULT_TIMESTEPS: int = 72  # hours
SIMULATION_SEED: int = 42

# ---------------------------------------------------------------------------
# Dashboard / Flask
# ---------------------------------------------------------------------------
FLASK_SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY", "change-me-in-production")
DASH_DEBUG: bool = os.getenv("DASH_DEBUG", "false").lower() == "true"
DASH_HOST: str = os.getenv("DASH_HOST", "0.0.0.0")
DASH_PORT: int = int(os.getenv("DASH_PORT", "8050"))

# Map defaults (Gulf Coast)
MAP_CENTER_LAT: float = 29.76
MAP_CENTER_LON: float = -95.37
MAP_DEFAULT_ZOOM: int = 7


# ---------------------------------------------------------------------------
# Convenience wrapper so ``from config import Config`` works
# ---------------------------------------------------------------------------
import sys as _sys

class _ConfigMeta(type):
    """Allow attribute access on the Config class to fall through to module globals."""

    def __getattr__(cls, name: str):
        _mod = _sys.modules[__name__]
        try:
            return getattr(_mod, name)
        except AttributeError:
            raise AttributeError(f"Config has no setting '{name}'") from None


class Config(metaclass=_ConfigMeta):
    """Namespace that mirrors every module-level setting in *config.py*.

    Usage::

        from config import Config
        print(Config.DATABASE_URL)
    """
    pass
