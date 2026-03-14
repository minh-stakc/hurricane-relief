"""
Flask/Dash application entry point for the Hurricane Relief Supply Allocation System.

Run with:
    python app.py

Then open http://localhost:8050 in your browser.
"""

from __future__ import annotations

import logging
import sys

import dash
import dash_bootstrap_components as dbc
from flask import Flask

import config
from dashboard.callbacks import register_callbacks
from dashboard.layout import build_layout
from utils import setup_logging

# ---------------------------------------------------------------------------
# Initialise logging
# ---------------------------------------------------------------------------
setup_logging(logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Create Flask + Dash app
# ---------------------------------------------------------------------------
server = Flask(__name__)
server.secret_key = config.FLASK_SECRET_KEY

app = dash.Dash(
    __name__,
    server=server,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Hurricane Relief Allocation",
    update_title="Loading...",
    suppress_callback_exceptions=True,
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
app.layout = build_layout()

# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
register_callbacks(app)

# ---------------------------------------------------------------------------
# Optional: run ingestion on first start
# ---------------------------------------------------------------------------

@server.route("/api/health")
def health():
    """Health-check endpoint for load balancers and monitoring."""
    return {"status": "ok"}


@server.route("/api/ingest", methods=["POST"])
def trigger_ingestion():
    """Trigger data ingestion pipeline (admin endpoint)."""
    from data.ingest import run_full_ingestion

    try:
        summary = run_full_ingestion(use_synthetic=True)
        return {"status": "success", "summary": summary}
    except Exception as exc:
        logger.exception("Ingestion failed")
        return {"status": "error", "message": str(exc)}, 500


@server.route("/api/scenarios")
def api_scenarios():
    """List available simulation scenarios."""
    from simulation.scenarios import list_scenarios

    return {"scenarios": list_scenarios()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info(
        "Starting Hurricane Relief Dashboard on %s:%d",
        config.DASH_HOST,
        config.DASH_PORT,
    )
    app.run(
        host=config.DASH_HOST,
        port=config.DASH_PORT,
        debug=config.DASH_DEBUG,
    )


if __name__ == "__main__":
    main()
