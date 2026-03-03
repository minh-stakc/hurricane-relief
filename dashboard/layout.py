"""
Dash dashboard layout for the Hurricane Relief Supply Allocation System.

Designed for field planners to operate without engineering support.
Provides:
  - KPI summary cards (shortages, delivery times, network status)
  - Interactive map of depots, shelters, and road closures
  - Supply allocation table with filtering
  - Demand forecast charts
  - Scenario selector and simulation controls
"""

from __future__ import annotations

from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

import config


# ---------------------------------------------------------------------------
# Reusable components
# ---------------------------------------------------------------------------

def kpi_card(title: str, value: str, color: str = "primary", card_id: str = "") -> dbc.Card:
    """Create a single KPI summary card."""
    return dbc.Card(
        dbc.CardBody([
            html.H6(title, className="card-title text-muted mb-1"),
            html.H3(value, id=card_id, className="card-text fw-bold"),
        ]),
        color=color,
        inverse=True,
        className="shadow-sm",
    )


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

def build_layout() -> dbc.Container:
    """Construct the full dashboard layout."""
    return dbc.Container(
        fluid=True,
        className="px-4 py-3",
        children=[
            # --- Header ---
            dbc.Row(
                dbc.Col(
                    html.Div([
                        html.H2(
                            "Hurricane Relief Supply Allocation",
                            className="mb-0",
                        ),
                        html.P(
                            "Real-time supply optimization dashboard for emergency planners",
                            className="text-muted mb-0",
                        ),
                    ]),
                    width=12,
                ),
                className="mb-3",
            ),

            # --- KPI Cards ---
            dbc.Row(
                [
                    dbc.Col(kpi_card("Total Demand", "0", "danger", "kpi-demand"), md=2),
                    dbc.Col(kpi_card("Shipped", "0", "success", "kpi-shipped"), md=2),
                    dbc.Col(kpi_card("Shortfall", "0%", "warning", "kpi-shortfall"), md=2),
                    dbc.Col(kpi_card("Avg Delivery Time", "0 h", "info", "kpi-delivery-time"), md=2),
                    dbc.Col(kpi_card("Road Closures", "0", "dark", "kpi-closures"), md=2),
                    dbc.Col(kpi_card("Network Health", "100%", "primary", "kpi-resilience"), md=2),
                ],
                className="mb-4 g-2",
            ),

            # --- Controls Row ---
            dbc.Row(
                [
                    dbc.Col([
                        html.Label("Scenario", className="fw-bold"),
                        dcc.Dropdown(
                            id="scenario-selector",
                            options=[
                                {"label": "Cat-3 Texas Coast", "value": "cat3_texas"},
                                {"label": "Cat-5 SW Florida", "value": "cat5_florida"},
                                {"label": "Cat-1 Louisiana Flood", "value": "cat1_louisiana"},
                                {"label": "Multi-State Cat-4", "value": "multi_state"},
                            ],
                            value="cat3_texas",
                            clearable=False,
                        ),
                    ], md=3),
                    dbc.Col([
                        html.Label("Supply Item Filter", className="fw-bold"),
                        dcc.Dropdown(
                            id="item-filter",
                            options=[
                                {"label": "All Items", "value": "all"},
                                {"label": "Water", "value": "water"},
                                {"label": "MREs", "value": "mre"},
                                {"label": "Tarps", "value": "tarps"},
                                {"label": "Medical Kits", "value": "medical_kits"},
                                {"label": "Blankets", "value": "blankets"},
                                {"label": "Generators", "value": "generators"},
                                {"label": "Fuel", "value": "fuel"},
                            ],
                            value="all",
                            clearable=False,
                        ),
                    ], md=3),
                    dbc.Col([
                        html.Label("Simulation Hour", className="fw-bold"),
                        dcc.Slider(
                            id="hour-slider",
                            min=0,
                            max=72,
                            step=1,
                            value=0,
                            marks={i: str(i) for i in range(0, 73, 12)},
                            tooltip={"placement": "bottom", "always_visible": True},
                        ),
                    ], md=4),
                    dbc.Col([
                        html.Label("\u00a0", className="fw-bold"),  # spacer
                        html.Div([
                            dbc.Button(
                                "Run Simulation",
                                id="btn-run-sim",
                                color="primary",
                                className="me-2",
                            ),
                            dbc.Button(
                                "Run Optimization",
                                id="btn-run-opt",
                                color="success",
                            ),
                        ]),
                    ], md=2),
                ],
                className="mb-4 align-items-end",
            ),

            # --- Map + Allocation Table ---
            dbc.Row(
                [
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Supply Network Map"),
                            dbc.CardBody(
                                dcc.Graph(
                                    id="network-map",
                                    config={"scrollZoom": True},
                                    style={"height": "500px"},
                                )
                            ),
                        ], className="shadow-sm"),
                    ], md=7),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Allocation Plan"),
                            dbc.CardBody([
                                html.Div(
                                    id="allocation-table",
                                    style={
                                        "maxHeight": "460px",
                                        "overflowY": "auto",
                                    },
                                ),
                            ]),
                        ], className="shadow-sm"),
                    ], md=5),
                ],
                className="mb-4",
            ),

            # --- Charts Row ---
            dbc.Row(
                [
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Demand vs Supply Over Time"),
                            dbc.CardBody(
                                dcc.Graph(id="demand-supply-chart", style={"height": "350px"})
                            ),
                        ], className="shadow-sm"),
                    ], md=6),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Shortfall by County"),
                            dbc.CardBody(
                                dcc.Graph(id="shortfall-chart", style={"height": "350px"})
                            ),
                        ], className="shadow-sm"),
                    ], md=6),
                ],
                className="mb-4",
            ),

            # --- Comparison Row ---
            dbc.Row(
                [
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Optimized vs Baseline Comparison"),
                            dbc.CardBody(
                                dcc.Graph(id="comparison-chart", style={"height": "350px"})
                            ),
                        ], className="shadow-sm"),
                    ], md=6),
                    dbc.Col([
                        dbc.Card([
                            dbc.CardHeader("Demand Spike Alerts"),
                            dbc.CardBody(
                                html.Div(id="spike-alerts-panel"),
                            ),
                        ], className="shadow-sm"),
                    ], md=6),
                ],
                className="mb-4",
            ),

            # --- Hidden stores ---
            dcc.Store(id="sim-results-store", storage_type="memory"),
            dcc.Store(id="opt-results-store", storage_type="memory"),

            # --- Footer ---
            dbc.Row(
                dbc.Col(
                    html.Hr(),
                    width=12,
                ),
            ),
            dbc.Row(
                dbc.Col(
                    html.P(
                        "Hurricane Relief Supply Allocation System | "
                        "Designed for emergency planners",
                        className="text-muted text-center small",
                    ),
                    width=12,
                ),
            ),
        ],
    )
