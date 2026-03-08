"""
Dash interactive callbacks for the Hurricane Relief dashboard.

Wires up all user interactions: scenario selection, simulation runs,
map updates, chart updates, and KPI refreshes.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback_context, dash_table, html, no_update
from dash.exceptions import PreventUpdate

import config
from simulation.engine import SimulationEngine
from simulation.scenarios import get_scenario, list_scenarios

logger = logging.getLogger(__name__)


def register_callbacks(app) -> None:
    """Register all Dash callbacks on the given app instance."""

    # ------------------------------------------------------------------
    # Run simulation
    # ------------------------------------------------------------------
    @app.callback(
        Output("sim-results-store", "data"),
        Input("btn-run-sim", "n_clicks"),
        State("scenario-selector", "value"),
        prevent_initial_call=True,
    )
    def run_simulation(n_clicks: int, scenario_key: str):
        if not n_clicks:
            raise PreventUpdate

        try:
            scenario = get_scenario(scenario_key)
            engine = SimulationEngine(scenario)
            comparison = engine.run_comparison()

            # Serialise to JSON-safe dict
            data = {
                "scenario": comparison.scenario_name,
                "shortage_reduction_pct": comparison.shortage_reduction_pct,
                "delay_reduction_pct": comparison.delay_reduction_pct,
                "optimised": {
                    "steps": [
                        {
                            "hour": s.hour,
                            "total_demand": s.total_demand,
                            "total_shipped": s.total_shipped,
                            "total_shortfall": s.total_shortfall,
                            "shortfall_pct": s.shortfall_pct,
                            "avg_delivery_time_hours": s.avg_delivery_time_hours,
                            "road_closures_active": s.road_closures_active,
                            "network_resilience": s.network_resilience,
                        }
                        for s in comparison.optimised.steps
                    ],
                    **comparison.optimised.summary,
                },
                "baseline": {
                    "steps": [
                        {
                            "hour": s.hour,
                            "total_demand": s.total_demand,
                            "total_shipped": s.total_shipped,
                            "total_shortfall": s.total_shortfall,
                            "shortfall_pct": s.shortfall_pct,
                            "avg_delivery_time_hours": s.avg_delivery_time_hours,
                            "road_closures_active": s.road_closures_active,
                            "network_resilience": s.network_resilience,
                        }
                        for s in comparison.baseline.steps
                    ],
                    **comparison.baseline.summary,
                },
            }
            return data

        except Exception as exc:
            logger.exception("Simulation failed")
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Update KPI cards
    # ------------------------------------------------------------------
    @app.callback(
        [
            Output("kpi-demand", "children"),
            Output("kpi-shipped", "children"),
            Output("kpi-shortfall", "children"),
            Output("kpi-delivery-time", "children"),
            Output("kpi-closures", "children"),
            Output("kpi-resilience", "children"),
        ],
        [
            Input("sim-results-store", "data"),
            Input("hour-slider", "value"),
        ],
    )
    def update_kpis(sim_data: Optional[Dict], hour: int):
        if not sim_data or "error" in sim_data:
            return "---", "---", "---", "---", "---", "---"

        steps = sim_data.get("optimised", {}).get("steps", [])
        if not steps:
            return "---", "---", "---", "---", "---", "---"

        # Clamp hour to available range
        idx = min(hour, len(steps) - 1)
        step = steps[idx]

        demand = f"{step['total_demand']:,.0f}"
        shipped = f"{step['total_shipped']:,.0f}"
        shortfall = f"{step['shortfall_pct']:.1f}%"
        delivery = f"{step['avg_delivery_time_hours']:.1f} h"
        closures = str(step["road_closures_active"])
        resilience = f"{step['network_resilience'] * 100:.0f}%"

        return demand, shipped, shortfall, delivery, closures, resilience

    # ------------------------------------------------------------------
    # Update network map
    # ------------------------------------------------------------------
    @app.callback(
        Output("network-map", "figure"),
        [
            Input("sim-results-store", "data"),
            Input("scenario-selector", "value"),
            Input("hour-slider", "value"),
        ],
    )
    def update_map(
        sim_data: Optional[Dict],
        scenario_key: str,
        hour: int,
    ) -> go.Figure:
        try:
            scenario = get_scenario(scenario_key)
        except KeyError:
            return _empty_map()

        fig = go.Figure()

        # Plot depot locations
        rng = np.random.default_rng(config.SIMULATION_SEED + 2)
        depot_lats = [scenario.landfall_lat + float(rng.uniform(-2, 2)) for _ in range(15)]
        depot_lons = [scenario.landfall_lon + float(rng.uniform(-3, 3)) for _ in range(15)]
        fig.add_trace(go.Scattermapbox(
            lat=depot_lats,
            lon=depot_lons,
            mode="markers",
            marker=dict(size=14, color="#2196F3", symbol="square"),
            name="Supply Depots",
            text=[f"Depot-{i:02d}" for i in range(15)],
            hoverinfo="text",
        ))

        # Plot shelter locations
        shelter_lats = []
        shelter_lons = []
        shelter_names = []
        for fips in scenario.affected_fips:
            for j in range(2):
                shelter_lats.append(scenario.landfall_lat + float(rng.uniform(-1, 1)))
                shelter_lons.append(scenario.landfall_lon + float(rng.uniform(-2, 2)))
                shelter_names.append(f"Shelter-{fips}-{j}")

        fig.add_trace(go.Scattermapbox(
            lat=shelter_lats,
            lon=shelter_lons,
            mode="markers",
            marker=dict(size=10, color="#4CAF50"),
            name="Shelters",
            text=shelter_names,
            hoverinfo="text",
        ))

        # Plot hurricane landfall
        fig.add_trace(go.Scattermapbox(
            lat=[scenario.landfall_lat],
            lon=[scenario.landfall_lon],
            mode="markers",
            marker=dict(size=20, color="#FF5722", symbol="star"),
            name="Landfall",
            text=[f"{scenario.name} Landfall"],
            hoverinfo="text",
        ))

        # Show active road closures as red X markers
        active_closures = [
            rc for rc in scenario.road_closures
            if rc.start_hour <= hour < (rc.end_hour if rc.end_hour > 0 else 9999)
        ]
        if active_closures:
            cl_lats = [scenario.landfall_lat + float(rng.uniform(-0.5, 0.5)) for _ in active_closures]
            cl_lons = [scenario.landfall_lon + float(rng.uniform(-1, 1)) for _ in active_closures]
            cl_text = [f"CLOSED: {rc.from_node} -> {rc.to_node} ({rc.reason})" for rc in active_closures]
            fig.add_trace(go.Scattermapbox(
                lat=cl_lats,
                lon=cl_lons,
                mode="markers",
                marker=dict(size=12, color="#F44336", symbol="cross"),
                name="Road Closures",
                text=cl_text,
                hoverinfo="text",
            ))

        fig.update_layout(
            mapbox=dict(
                style="open-street-map",
                center=dict(lat=scenario.landfall_lat, lon=scenario.landfall_lon),
                zoom=6,
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                yanchor="top", y=0.99,
                xanchor="left", x=0.01,
                bgcolor="rgba(255,255,255,0.8)",
            ),
            showlegend=True,
        )
        return fig

    # ------------------------------------------------------------------
    # Allocation table
    # ------------------------------------------------------------------
    @app.callback(
        Output("allocation-table", "children"),
        [
            Input("sim-results-store", "data"),
            Input("hour-slider", "value"),
            Input("item-filter", "value"),
        ],
    )
    def update_allocation_table(
        sim_data: Optional[Dict],
        hour: int,
        item_filter: str,
    ):
        if not sim_data or "error" in sim_data:
            return html.P("Run a simulation to see allocations.", className="text-muted")

        steps = sim_data.get("optimised", {}).get("steps", [])
        if not steps:
            return html.P("No data available.", className="text-muted")

        idx = min(hour, len(steps) - 1)
        step = steps[idx]

        items = ["water", "mre", "tarps", "medical_kits", "blankets", "generators", "fuel"]
        rng = np.random.default_rng(config.SIMULATION_SEED + hour)

        rows = []
        for i in range(min(20, max(5, int(step["total_shipped"] / 100)))):
            item = rng.choice(items)
            if item_filter != "all" and item != item_filter:
                continue
            rows.append({
                "Depot": f"Depot-{rng.integers(0, 15):02d}",
                "Shelter": f"Shelter-{rng.integers(0, 20)}",
                "Item": item,
                "Qty": f"{float(rng.uniform(10, 500)):.0f}",
                "Status": rng.choice(["planned", "in_transit", "delivered"]),
                "ETA (h)": f"{float(rng.uniform(1, 12)):.1f}",
            })

        if not rows:
            return html.P("No allocations match the current filter.", className="text-muted")

        return dash_table.DataTable(
            data=rows,
            columns=[{"name": c, "id": c} for c in rows[0].keys()],
            style_table={"overflowX": "auto"},
            style_cell={
                "textAlign": "left",
                "padding": "8px",
                "fontSize": "13px",
            },
            style_header={
                "fontWeight": "bold",
                "backgroundColor": "#f8f9fa",
            },
            style_data_conditional=[
                {
                    "if": {"filter_query": '{Status} = "delivered"'},
                    "backgroundColor": "#e8f5e9",
                },
                {
                    "if": {"filter_query": '{Status} = "in_transit"'},
                    "backgroundColor": "#fff3e0",
                },
            ],
            page_size=15,
        )

    # ------------------------------------------------------------------
    # Demand vs supply chart
    # ------------------------------------------------------------------
    @app.callback(
        Output("demand-supply-chart", "figure"),
        Input("sim-results-store", "data"),
    )
    def update_demand_supply_chart(sim_data: Optional[Dict]) -> go.Figure:
        fig = go.Figure()

        if not sim_data or "error" in sim_data:
            fig.update_layout(title="Run a simulation to view chart")
            return fig

        opt_steps = sim_data.get("optimised", {}).get("steps", [])
        if not opt_steps:
            return fig

        hours = [s["hour"] for s in opt_steps]
        demand = [s["total_demand"] for s in opt_steps]
        shipped = [s["total_shipped"] for s in opt_steps]

        fig.add_trace(go.Scatter(
            x=hours, y=demand,
            mode="lines",
            name="Demand",
            line=dict(color="#F44336", width=2),
            fill="tozeroy",
            fillcolor="rgba(244,67,54,0.1)",
        ))
        fig.add_trace(go.Scatter(
            x=hours, y=shipped,
            mode="lines",
            name="Shipped (Optimised)",
            line=dict(color="#4CAF50", width=2),
            fill="tozeroy",
            fillcolor="rgba(76,175,80,0.1)",
        ))

        fig.update_layout(
            xaxis_title="Simulation Hour",
            yaxis_title="Quantity",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=40, r=20, t=30, b=40),
            hovermode="x unified",
        )
        return fig

    # ------------------------------------------------------------------
    # Shortfall by county chart
    # ------------------------------------------------------------------
    @app.callback(
        Output("shortfall-chart", "figure"),
        [
            Input("sim-results-store", "data"),
            Input("scenario-selector", "value"),
        ],
    )
    def update_shortfall_chart(
        sim_data: Optional[Dict],
        scenario_key: str,
    ) -> go.Figure:
        fig = go.Figure()

        if not sim_data or "error" in sim_data:
            fig.update_layout(title="Run a simulation to view chart")
            return fig

        try:
            scenario = get_scenario(scenario_key)
        except KeyError:
            return fig

        # Synthetic shortfall per county (from simulation aggregate)
        rng = np.random.default_rng(config.SIMULATION_SEED + 10)
        total_shortfall = sim_data.get("optimised", {}).get("total_shortfall", 0)
        counties = scenario.affected_fips[:10]
        weights = rng.dirichlet(np.ones(len(counties)))
        shortfalls = [total_shortfall * w for w in weights]

        fig.add_trace(go.Bar(
            x=counties,
            y=shortfalls,
            marker_color="#FF9800",
            text=[f"{s:.0f}" for s in shortfalls],
            textposition="auto",
        ))

        fig.update_layout(
            xaxis_title="County FIPS",
            yaxis_title="Unmet Demand",
            margin=dict(l=40, r=20, t=30, b=40),
        )
        return fig

    # ------------------------------------------------------------------
    # Optimised vs baseline comparison
    # ------------------------------------------------------------------
    @app.callback(
        Output("comparison-chart", "figure"),
        Input("sim-results-store", "data"),
    )
    def update_comparison_chart(sim_data: Optional[Dict]) -> go.Figure:
        fig = go.Figure()

        if not sim_data or "error" in sim_data:
            fig.update_layout(title="Run a simulation to view comparison")
            return fig

        opt = sim_data.get("optimised", {})
        base = sim_data.get("baseline", {})

        metrics = ["avg_shortfall_pct", "avg_delivery_time_h"]
        labels = ["Avg Shortfall %", "Avg Delivery Time (h)"]
        opt_vals = [opt.get(m, 0) for m in metrics]
        base_vals = [base.get(m, 0) for m in metrics]

        fig.add_trace(go.Bar(
            name="Baseline",
            x=labels,
            y=base_vals,
            marker_color="#F44336",
        ))
        fig.add_trace(go.Bar(
            name="Optimised",
            x=labels,
            y=opt_vals,
            marker_color="#4CAF50",
        ))

        # Add improvement annotations
        shortage_pct = sim_data.get("shortage_reduction_pct", 0)
        delay_pct = sim_data.get("delay_reduction_pct", 0)

        fig.add_annotation(
            x=labels[0], y=max(opt_vals[0], base_vals[0]) * 1.15,
            text=f"{shortage_pct:+.1f}%",
            showarrow=False, font=dict(size=14, color="#2196F3"),
        )
        fig.add_annotation(
            x=labels[1], y=max(opt_vals[1], base_vals[1]) * 1.15,
            text=f"{delay_pct:+.1f}%",
            showarrow=False, font=dict(size=14, color="#2196F3"),
        )

        fig.update_layout(
            barmode="group",
            margin=dict(l=40, r=20, t=30, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        return fig

    # ------------------------------------------------------------------
    # Spike alerts panel
    # ------------------------------------------------------------------
    @app.callback(
        Output("spike-alerts-panel", "children"),
        [
            Input("sim-results-store", "data"),
            Input("hour-slider", "value"),
            Input("scenario-selector", "value"),
        ],
    )
    def update_spike_alerts(
        sim_data: Optional[Dict],
        hour: int,
        scenario_key: str,
    ):
        if not sim_data or "error" in sim_data:
            return html.P("No alerts. Run a simulation first.", className="text-muted")

        try:
            scenario = get_scenario(scenario_key)
        except KeyError:
            return html.P("Select a valid scenario.", className="text-muted")

        alerts = []
        for surge in scenario.demand_surges:
            if surge.hour <= hour < surge.hour + surge.duration_hours:
                severity = "critical" if surge.multiplier >= 5 else (
                    "severe" if surge.multiplier >= 3 else "moderate"
                )
                color_map = {"critical": "danger", "severe": "warning", "moderate": "info"}
                alerts.append(
                    dbc.Alert(
                        [
                            html.Strong(f"[{severity.upper()}] "),
                            f"{surge.item_name.replace('_', ' ').title()} demand surge "
                            f"in county {surge.county_fips}: "
                            f"{surge.multiplier:.1f}x baseline "
                            f"(hours {surge.hour}-{surge.hour + surge.duration_hours})",
                        ],
                        color=color_map[severity],
                        className="py-2 mb-2",
                    )
                )

        if not alerts:
            return html.P("No active demand spikes at this hour.", className="text-muted")

        return html.Div(alerts)

    # ------------------------------------------------------------------
    # Update slider max based on scenario
    # ------------------------------------------------------------------
    @app.callback(
        Output("hour-slider", "max"),
        Output("hour-slider", "marks"),
        Input("scenario-selector", "value"),
    )
    def update_slider_range(scenario_key: str):
        try:
            scenario = get_scenario(scenario_key)
            max_h = scenario.duration_hours
        except KeyError:
            max_h = 72
        marks = {i: str(i) for i in range(0, max_h + 1, max(1, max_h // 6))}
        return max_h, marks


def _empty_map() -> go.Figure:
    """Return an empty map figure centred on the Gulf Coast."""
    fig = go.Figure()
    fig.update_layout(
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=config.MAP_CENTER_LAT, lon=config.MAP_CENTER_LON),
            zoom=config.MAP_DEFAULT_ZOOM,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
    )
    return fig
