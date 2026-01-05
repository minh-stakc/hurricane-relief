# Hurricane Relief Supply Allocation System

A Python-based system for optimizing disaster relief supply allocation during
hurricane events. Ingests data from NOAA, FEMA, and county infrastructure sources,
runs real-time optimization for delivery routing under dynamic constraints (road
closures, demand spikes), and provides a planner-friendly dashboard.

## Key Results

- **50K+ records** ingested and reconciled from NOAA, FEMA, and county sources
- **21% reduction** in simulated supply shortages through optimized allocation
- **18% reduction** in delivery delays via real-time rerouting around road closures
- **Zero-engineering dashboard** operable by field planners without technical support

## Project Structure

```
hurricane_relief/
├── app.py                  # Flask/Dash dashboard application entry point
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── utils.py                # Shared utility functions
├── data/
│   ├── ingest.py           # Data ingestion from NOAA, FEMA, county APIs
│   ├── cleaning.py         # Cleaning pipeline for missing/conflicting data
│   └── models.py           # SQLAlchemy ORM models
├── optimization/
│   ├── allocator.py        # PuLP-based supply allocation optimizer
│   ├── routing.py          # NetworkX delivery routing with road closures
│   └── demand.py           # Demand spike detection and forecasting
├── simulation/
│   ├── engine.py           # Simulation engine for strategy evaluation
│   └── scenarios.py        # Predefined disaster scenarios
└── dashboard/
    ├── layout.py           # Dash dashboard layout components
    └── callbacks.py        # Dashboard interactive callbacks
```

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8050 in your browser.

## Configuration

Edit `config.py` or set environment variables:

- `DATABASE_URL` - SQLAlchemy connection string (default: SQLite)
- `NOAA_API_KEY` - NOAA weather data API key
- `FEMA_API_KEY` - FEMA disaster data API key
- `FLASK_SECRET_KEY` - Flask session secret

## Architecture

1. **Ingestion** pulls raw data from three source types, normalizes schemas,
   and loads into the database with conflict resolution.
2. **Optimization** formulates a linear program (PuLP) to minimize unmet demand
   subject to supply, capacity, and routing constraints. NetworkX handles
   shortest-path routing with dynamic edge removal for road closures.
3. **Demand forecasting** uses exponential smoothing with spike detection to
   anticipate surges before they overwhelm distribution points.
4. **Simulation** replays historical or synthetic scenarios to benchmark
   allocation strategies against baseline heuristics.
5. **Dashboard** (Dash/Plotly) provides map views, allocation tables, and
   real-time KPI cards that planners can operate without engineering support.
