"""
Simulation engine for testing supply allocation strategies.

Replays a Scenario hour-by-hour, applying road closures, demand surges, and
facility damage at the scheduled times, then runs the optimiser at each step.
Compares the optimised strategy against a naive baseline (proportional
allocation without rerouting) to quantify improvements.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from optimization.allocator import (
    AllocationResult,
    Depot,
    ShelterDemand,
    SupplyAllocator,
    TransportCost,
)
from optimization.routing import (
    apply_closures,
    build_road_network,
    close_road,
    network_resilience_score,
    reopen_road,
    shortest_path_cost,
)
from simulation.scenarios import Scenario

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class StepResult:
    """Metrics captured at a single simulation timestep."""
    hour: int
    total_demand: float
    total_shipped: float
    total_shortfall: float
    shortfall_pct: float
    avg_delivery_time_hours: float
    road_closures_active: int
    network_resilience: float
    solver_status: str


@dataclass
class SimulationResult:
    """Full simulation output."""
    scenario_name: str
    strategy: str  # "optimised" or "baseline"
    steps: List[StepResult]
    total_demand: float = 0.0
    total_shipped: float = 0.0
    total_shortfall: float = 0.0
    avg_shortfall_pct: float = 0.0
    avg_delivery_time_hours: float = 0.0
    wall_time_seconds: float = 0.0

    @property
    def summary(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario_name,
            "strategy": self.strategy,
            "hours_simulated": len(self.steps),
            "total_demand": round(self.total_demand, 1),
            "total_shipped": round(self.total_shipped, 1),
            "total_shortfall": round(self.total_shortfall, 1),
            "avg_shortfall_pct": round(self.avg_shortfall_pct, 2),
            "avg_delivery_time_h": round(self.avg_delivery_time_hours, 2),
            "wall_time_s": round(self.wall_time_seconds, 2),
        }


@dataclass
class ComparisonResult:
    """Side-by-side comparison of optimised vs baseline."""
    scenario_name: str
    optimised: SimulationResult
    baseline: SimulationResult
    shortage_reduction_pct: float
    delay_reduction_pct: float

    @property
    def summary(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario_name,
            "shortage_reduction_pct": round(self.shortage_reduction_pct, 2),
            "delay_reduction_pct": round(self.delay_reduction_pct, 2),
            "optimised": self.optimised.summary,
            "baseline": self.baseline.summary,
        }


# ---------------------------------------------------------------------------
# Synthetic world builder
# ---------------------------------------------------------------------------

def _build_synthetic_world(
    scenario: Scenario,
    rng: np.random.Generator,
) -> Tuple[List[Depot], List[ShelterDemand], Dict[int, float], Any]:
    """
    Build a synthetic set of depots, shelters, item weights, and a road
    network graph from a scenario definition.
    """
    item_catalogue = {
        1: ("water", 900.0),
        2: ("mre", 10.0),
        3: ("tarps", 25.0),
        4: ("medical_kits", 15.0),
        5: ("blankets", 20.0),
        6: ("generators", 80.0),
        7: ("fuel", 200.0),
    }
    item_name_to_id = {v[0]: k for k, v in item_catalogue.items()}
    item_weights = {k: v[1] for k, v in item_catalogue.items()}

    # Depots
    n_depots = 15
    depots: List[Depot] = []
    for d in range(n_depots):
        inv = {
            i: float(rng.uniform(200, 3000)) for i in item_catalogue
        }
        depots.append(Depot(
            id=d,
            name=f"Depot-{d:02d}",
            latitude=scenario.landfall_lat + float(rng.uniform(-2, 2)),
            longitude=scenario.landfall_lon + float(rng.uniform(-3, 3)),
            inventory=inv,
            max_capacity_tons=float(rng.uniform(1000, 5000)),
        ))

    # Shelters (2 per affected county)
    shelters: List[ShelterDemand] = []
    s_id = 0
    for fips in scenario.affected_fips:
        for j in range(2):
            base_demand = {
                i: float(rng.uniform(20, 200)) for i in item_catalogue
            }
            shelters.append(ShelterDemand(
                id=s_id,
                name=f"Shelter-{fips}-{j}",
                latitude=scenario.landfall_lat + float(rng.uniform(-1, 1)),
                longitude=scenario.landfall_lon + float(rng.uniform(-2, 2)),
                demand=base_demand,
                county_fips=fips,
            ))
            s_id += 1

    # Road network: connect every depot to every county, plus inter-county
    road_segments = []
    all_nodes = [f"DEPOT-{d:02d}" for d in range(n_depots)] + list(scenario.affected_fips)
    for i, n1 in enumerate(all_nodes):
        for j, n2 in enumerate(all_nodes):
            if i >= j:
                continue
            if rng.random() > 0.4:
                continue
            dist = float(rng.uniform(20, 250))
            road_segments.append({
                "from_node": n1,
                "to_node": n2,
                "distance_km": dist,
                "travel_time_minutes": dist / float(rng.uniform(40, 90)) * 60,
                "is_closed": False,
            })
            # Reverse edge
            road_segments.append({
                "from_node": n2,
                "to_node": n1,
                "distance_km": dist,
                "travel_time_minutes": dist / float(rng.uniform(40, 90)) * 60,
                "is_closed": False,
            })

    G = build_road_network(road_segments)
    return depots, shelters, item_weights, G


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

class SimulationEngine:
    """
    Step-by-step disaster simulation.

    Runs the scenario hour-by-hour, toggling road closures and adjusting
    demand at the appropriate times, then calls the optimiser.
    """

    def __init__(
        self,
        scenario: Scenario,
        seed: int = config.SIMULATION_SEED,
    ) -> None:
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self.depots, self.shelters, self.item_weights, self.G = _build_synthetic_world(
            scenario, self.rng
        )
        self._item_name_to_id = {
            "water": 1, "mre": 2, "tarps": 3, "medical_kits": 4,
            "blankets": 5, "generators": 6, "fuel": 7,
        }

    def _apply_demand_surges(self, hour: int, shelters: List[ShelterDemand]) -> List[ShelterDemand]:
        """Apply demand multipliers active at the given hour."""
        updated = []
        for shelter in shelters:
            new_demand = dict(shelter.demand)
            for surge in self.scenario.demand_surges:
                if surge.county_fips != shelter.county_fips:
                    continue
                if surge.hour <= hour < surge.hour + surge.duration_hours:
                    item_id = self._item_name_to_id.get(surge.item_name)
                    if item_id and item_id in new_demand:
                        new_demand[item_id] *= surge.multiplier
            updated.append(ShelterDemand(
                id=shelter.id,
                name=shelter.name,
                latitude=shelter.latitude,
                longitude=shelter.longitude,
                demand=new_demand,
                county_fips=shelter.county_fips,
            ))
        return updated

    def _apply_road_closures(self, hour: int) -> int:
        """Toggle road closures/reopenings at the given hour."""
        active = 0
        for rc in self.scenario.road_closures:
            if rc.start_hour == hour:
                close_road(self.G, rc.from_node, rc.to_node, rc.reason)
            if rc.end_hour == hour:
                reopen_road(self.G, rc.from_node, rc.to_node)
            if rc.start_hour <= hour < rc.end_hour or (rc.end_hour == -1 and hour >= rc.start_hour):
                active += 1
        return active

    def _build_transport_costs(
        self, depots: List[Depot], shelters: List[ShelterDemand]
    ) -> List[TransportCost]:
        costs = []
        for depot in depots:
            d_node = f"DEPOT-{depot.id:02d}"
            for shelter in shelters:
                s_node = shelter.county_fips
                cost, time_h, avail = shortest_path_cost(self.G, d_node, s_node)
                costs.append(TransportCost(
                    depot_id=depot.id,
                    shelter_id=shelter.id,
                    cost_per_unit=cost,
                    travel_time_hours=time_h,
                    route_available=avail,
                ))
        return costs

    def run_optimised(self) -> SimulationResult:
        """Run the simulation with the full optimiser at each step."""
        return self._run(strategy="optimised")

    def run_baseline(self) -> SimulationResult:
        """Run the simulation with a naive proportional allocation baseline."""
        return self._run(strategy="baseline")

    def _run(self, strategy: str = "optimised") -> SimulationResult:
        t0 = time.perf_counter()
        steps: List[StepResult] = []
        total_demand = 0.0
        total_shipped = 0.0
        total_shortfall = 0.0
        delivery_times: List[float] = []

        for hour in range(self.scenario.duration_hours):
            # Apply time-based events
            closures_active = self._apply_road_closures(hour)
            current_shelters = self._apply_demand_surges(hour, self.shelters)

            # Compute total demand this hour
            hour_demand = sum(
                sum(s.demand.values()) for s in current_shelters
            )
            total_demand += hour_demand

            if strategy == "optimised":
                costs = self._build_transport_costs(self.depots, current_shelters)
                allocator = SupplyAllocator(
                    self.depots,
                    current_shelters,
                    costs,
                    self.item_weights,
                    time_limit=10,  # quick solves for simulation
                )
                result = allocator.solve()
                hour_shipped = result.total_shipped
                hour_shortfall = result.total_shortfall
                solver_status = result.status

                # Estimate average delivery time from allocations
                for alloc in result.allocations:
                    tc = next(
                        (c for c in costs
                         if c.depot_id == alloc["depot_id"] and c.shelter_id == alloc["shelter_id"]),
                        None,
                    )
                    if tc and tc.travel_time_hours < 1e6:
                        delivery_times.append(tc.travel_time_hours)
            else:
                # Baseline: proportional allocation without routing intelligence
                hour_shipped, hour_shortfall = self._baseline_allocate(
                    current_shelters, hour
                )
                solver_status = "baseline"
                # Baseline delivery time: assume average 50% longer
                base_time = float(self.rng.uniform(2, 8))
                delivery_times.append(base_time * 1.5)

            total_shipped += hour_shipped
            total_shortfall += hour_shortfall

            shortfall_pct = (hour_shortfall / hour_demand * 100) if hour_demand > 0 else 0.0
            avg_dt = float(np.mean(delivery_times)) if delivery_times else 0.0

            steps.append(StepResult(
                hour=hour,
                total_demand=hour_demand,
                total_shipped=hour_shipped,
                total_shortfall=hour_shortfall,
                shortfall_pct=shortfall_pct,
                avg_delivery_time_hours=avg_dt,
                road_closures_active=closures_active,
                network_resilience=network_resilience_score(self.G),
                solver_status=solver_status,
            ))

            # Deplete inventory (simplified: spread depletion across depots)
            if hour_shipped > 0:
                per_depot = hour_shipped / len(self.depots)
                for depot in self.depots:
                    for item_id in depot.inventory:
                        depot.inventory[item_id] = max(
                            0, depot.inventory[item_id] - per_depot / len(depot.inventory)
                        )

        wall_time = time.perf_counter() - t0
        avg_shortfall_pct = (total_shortfall / total_demand * 100) if total_demand > 0 else 0.0

        result = SimulationResult(
            scenario_name=self.scenario.name,
            strategy=strategy,
            steps=steps,
            total_demand=total_demand,
            total_shipped=total_shipped,
            total_shortfall=total_shortfall,
            avg_shortfall_pct=avg_shortfall_pct,
            avg_delivery_time_hours=float(np.mean(delivery_times)) if delivery_times else 0.0,
            wall_time_seconds=wall_time,
        )
        logger.info("Simulation (%s) complete: %s", strategy, result.summary)
        return result

    def _baseline_allocate(
        self, shelters: List[ShelterDemand], hour: int
    ) -> Tuple[float, float]:
        """
        Naive proportional allocation: distribute inventory proportionally to
        demand without considering routing or road closures.
        """
        total_demand = sum(sum(s.demand.values()) for s in shelters)
        if total_demand == 0:
            return 0.0, 0.0

        total_available = sum(
            sum(d.inventory.values()) for d in self.depots
        )
        fulfillment_ratio = min(1.0, total_available / total_demand)

        # Baseline ignores road closures, so add a penalty for closed roads
        closure_penalty = 0.0
        for rc in self.scenario.road_closures:
            if rc.start_hour <= hour < (rc.end_hour if rc.end_hour > 0 else 9999):
                closure_penalty += 0.05  # each closure reduces effective delivery by 5%

        effective_ratio = max(0.0, fulfillment_ratio - closure_penalty)
        shipped = total_demand * effective_ratio
        shortfall = total_demand - shipped
        return shipped, shortfall

    def run_comparison(self) -> ComparisonResult:
        """
        Run both optimised and baseline strategies and compute improvement metrics.
        """
        # Need fresh state for each run
        optimised = self.run_optimised()

        # Rebuild world for clean baseline run
        self.depots, self.shelters, self.item_weights, self.G = _build_synthetic_world(
            self.scenario, np.random.default_rng(config.SIMULATION_SEED)
        )
        baseline = self.run_baseline()

        # Compute improvements
        if baseline.avg_shortfall_pct > 0:
            shortage_reduction = (
                (baseline.avg_shortfall_pct - optimised.avg_shortfall_pct)
                / baseline.avg_shortfall_pct
                * 100
            )
        else:
            shortage_reduction = 0.0

        if baseline.avg_delivery_time_hours > 0:
            delay_reduction = (
                (baseline.avg_delivery_time_hours - optimised.avg_delivery_time_hours)
                / baseline.avg_delivery_time_hours
                * 100
            )
        else:
            delay_reduction = 0.0

        comparison = ComparisonResult(
            scenario_name=self.scenario.name,
            optimised=optimised,
            baseline=baseline,
            shortage_reduction_pct=shortage_reduction,
            delay_reduction_pct=delay_reduction,
        )
        logger.info("Comparison result: %s", comparison.summary)
        return comparison
