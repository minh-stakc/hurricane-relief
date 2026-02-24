"""
Predefined disaster scenarios for simulation and benchmarking.

Each scenario defines:
  - Hurricane parameters (category, landfall location, affected area)
  - Road closures (edges to remove from the network)
  - Demand surge patterns (multipliers over time)
  - Infrastructure damage (shelter/depot capacity reductions)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class DemandSurge:
    """Time-varying demand multiplier for a county."""
    county_fips: str
    item_name: str
    hour: int  # simulation hour when the surge starts
    multiplier: float  # demand multiplied by this factor
    duration_hours: int = 6


@dataclass
class RoadClosure:
    """A road closure event during the scenario."""
    from_node: str
    to_node: str
    start_hour: int
    end_hour: int  # -1 means remains closed
    reason: str = "flooding"


@dataclass
class FacilityDamage:
    """Capacity reduction for a shelter or depot."""
    facility_type: str  # "shelter" or "depot"
    facility_name: str
    capacity_reduction_pct: float  # 0-100
    start_hour: int


@dataclass
class Scenario:
    """Complete disaster scenario specification."""
    name: str
    description: str
    category: int  # Hurricane category (1-5)
    landfall_lat: float
    landfall_lon: float
    duration_hours: int
    affected_fips: List[str]
    road_closures: List[RoadClosure] = field(default_factory=list)
    demand_surges: List[DemandSurge] = field(default_factory=list)
    facility_damage: List[FacilityDamage] = field(default_factory=list)
    wind_speed_mph: float = 0.0
    rainfall_inches: float = 0.0
    storm_surge_feet: float = 0.0

    @property
    def severity_label(self) -> str:
        if self.category >= 4:
            return "catastrophic"
        elif self.category >= 3:
            return "severe"
        elif self.category >= 2:
            return "significant"
        return "moderate"


# ---------------------------------------------------------------------------
# Pre-built scenarios
# ---------------------------------------------------------------------------

def scenario_category_3_texas_coast() -> Scenario:
    """Category 3 hurricane making landfall near Galveston, TX."""
    affected = [f"48{c:03d}" for c in [167, 201, 245, 39, 71, 157, 291, 321, 339, 473]]
    return Scenario(
        name="Cat-3 Texas Coast",
        description=(
            "Category 3 hurricane making landfall near Galveston with "
            "significant storm surge and inland flooding."
        ),
        category=3,
        landfall_lat=29.30,
        landfall_lon=-94.79,
        duration_hours=72,
        affected_fips=affected,
        wind_speed_mph=125,
        rainfall_inches=18.0,
        storm_surge_feet=12.0,
        road_closures=[
            RoadClosure("48167", "48201", 0, 48, "storm surge"),
            RoadClosure("48201", "48245", 2, 36, "flooding"),
            RoadClosure("48039", "48071", 4, 60, "debris"),
            RoadClosure("DEPOT-01", "48167", 0, 24, "storm surge"),
            RoadClosure("DEPOT-03", "48201", 6, 30, "flooding"),
        ],
        demand_surges=[
            DemandSurge("48201", "water", 0, 3.5, 24),
            DemandSurge("48201", "mre", 0, 2.8, 24),
            DemandSurge("48167", "water", 2, 4.0, 18),
            DemandSurge("48167", "tarps", 6, 5.0, 48),
            DemandSurge("48245", "medical_kits", 4, 3.0, 36),
            DemandSurge("48039", "generators", 8, 6.0, 72),
            DemandSurge("48071", "fuel", 12, 2.5, 48),
        ],
        facility_damage=[
            FacilityDamage("shelter", "Shelter-48167-0", 80.0, 0),
            FacilityDamage("shelter", "Shelter-48201-1", 50.0, 2),
            FacilityDamage("depot", "Depot-01", 30.0, 0),
        ],
    )


def scenario_category_5_florida() -> Scenario:
    """Category 5 hurricane hitting southwest Florida."""
    affected = [f"12{c:03d}" for c in [21, 71, 86, 87, 93, 15, 51, 99, 111, 115]]
    return Scenario(
        name="Cat-5 SW Florida",
        description=(
            "Catastrophic Category 5 hurricane making landfall near Fort Myers "
            "with extreme winds, storm surge exceeding 15 feet, and widespread "
            "infrastructure damage."
        ),
        category=5,
        landfall_lat=26.64,
        landfall_lon=-81.87,
        duration_hours=96,
        affected_fips=affected,
        wind_speed_mph=165,
        rainfall_inches=24.0,
        storm_surge_feet=18.0,
        road_closures=[
            RoadClosure("12071", "12021", 0, 72, "storm surge"),
            RoadClosure("12087", "12086", 0, 60, "extreme flooding"),
            RoadClosure("12093", "12015", 2, 48, "debris"),
            RoadClosure("12051", "12099", 0, 96, "bridge damage"),
            RoadClosure("DEPOT-05", "12071", 0, 48, "inaccessible"),
            RoadClosure("DEPOT-06", "12087", 0, 36, "flooding"),
            RoadClosure("DEPOT-07", "12021", 4, 60, "debris"),
        ],
        demand_surges=[
            DemandSurge("12071", "water", 0, 5.0, 48),
            DemandSurge("12071", "mre", 0, 4.5, 48),
            DemandSurge("12021", "water", 2, 4.0, 36),
            DemandSurge("12087", "medical_kits", 0, 6.0, 72),
            DemandSurge("12086", "tarps", 4, 7.0, 96),
            DemandSurge("12093", "generators", 6, 5.0, 72),
            DemandSurge("12015", "fuel", 8, 3.5, 60),
            DemandSurge("12051", "blankets", 0, 3.0, 48),
        ],
        facility_damage=[
            FacilityDamage("shelter", "Shelter-12071-0", 100.0, 0),
            FacilityDamage("shelter", "Shelter-12071-1", 90.0, 0),
            FacilityDamage("shelter", "Shelter-12021-0", 60.0, 2),
            FacilityDamage("depot", "Depot-05", 50.0, 0),
            FacilityDamage("depot", "Depot-06", 40.0, 2),
        ],
    )


def scenario_category_1_louisiana() -> Scenario:
    """Category 1 hurricane with extensive flooding in Louisiana."""
    affected = [f"22{c:03d}" for c in [51, 71, 87, 89, 95, 33, 57, 63, 77, 103]]
    return Scenario(
        name="Cat-1 Louisiana Flood",
        description=(
            "Category 1 hurricane with slow movement causing extreme rainfall "
            "and widespread flooding across southern Louisiana."
        ),
        category=1,
        landfall_lat=29.95,
        landfall_lon=-90.07,
        duration_hours=60,
        affected_fips=affected,
        wind_speed_mph=85,
        rainfall_inches=30.0,
        storm_surge_feet=6.0,
        road_closures=[
            RoadClosure("22051", "22071", 6, 48, "flooding"),
            RoadClosure("22087", "22089", 8, 40, "flooding"),
            RoadClosure("22095", "22033", 12, 36, "flooding"),
            RoadClosure("DEPOT-10", "22051", 6, 30, "flooded road"),
        ],
        demand_surges=[
            DemandSurge("22051", "water", 6, 2.5, 36),
            DemandSurge("22071", "mre", 8, 2.0, 24),
            DemandSurge("22087", "tarps", 12, 3.0, 48),
            DemandSurge("22089", "medical_kits", 10, 2.0, 30),
            DemandSurge("22095", "generators", 14, 4.0, 60),
        ],
        facility_damage=[
            FacilityDamage("shelter", "Shelter-22051-0", 40.0, 6),
            FacilityDamage("depot", "Depot-10", 20.0, 6),
        ],
    )


def scenario_multi_state_impact() -> Scenario:
    """Large hurricane affecting TX, LA, and FL simultaneously."""
    affected = (
        [f"48{c:03d}" for c in [201, 245, 167]]
        + [f"22{c:03d}" for c in [51, 71, 87]]
        + [f"12{c:03d}" for c in [21, 71, 86]]
    )
    return Scenario(
        name="Multi-State Cat-4",
        description=(
            "Category 4 hurricane with a wide wind field affecting the entire "
            "Gulf Coast from Texas to Florida. Stresses the entire supply chain."
        ),
        category=4,
        landfall_lat=29.5,
        landfall_lon=-91.0,
        duration_hours=96,
        affected_fips=affected,
        wind_speed_mph=145,
        rainfall_inches=20.0,
        storm_surge_feet=14.0,
        road_closures=[
            RoadClosure("48201", "48245", 0, 48, "storm surge"),
            RoadClosure("22051", "22071", 2, 60, "flooding"),
            RoadClosure("12071", "12021", 4, 72, "debris"),
            RoadClosure("DEPOT-01", "48201", 0, 36, "inaccessible"),
            RoadClosure("DEPOT-05", "22051", 2, 48, "flooding"),
            RoadClosure("DEPOT-10", "12071", 4, 60, "debris"),
        ],
        demand_surges=[
            DemandSurge("48201", "water", 0, 4.0, 36),
            DemandSurge("22051", "water", 2, 3.5, 36),
            DemandSurge("12071", "water", 4, 3.0, 36),
            DemandSurge("48201", "mre", 0, 3.0, 48),
            DemandSurge("22071", "medical_kits", 6, 4.0, 48),
            DemandSurge("12021", "tarps", 8, 5.0, 72),
        ],
        facility_damage=[
            FacilityDamage("shelter", "Shelter-48201-0", 70.0, 0),
            FacilityDamage("shelter", "Shelter-22051-0", 60.0, 2),
            FacilityDamage("shelter", "Shelter-12071-0", 50.0, 4),
            FacilityDamage("depot", "Depot-01", 40.0, 0),
            FacilityDamage("depot", "Depot-05", 35.0, 2),
        ],
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_SCENARIOS: Dict[str, callable] = {
    "cat3_texas": scenario_category_3_texas_coast,
    "cat5_florida": scenario_category_5_florida,
    "cat1_louisiana": scenario_category_1_louisiana,
    "multi_state": scenario_multi_state_impact,
}


def get_scenario(name: str) -> Scenario:
    """Look up a scenario by key. Raises KeyError if not found."""
    if name not in ALL_SCENARIOS:
        raise KeyError(
            f"Unknown scenario '{name}'. Available: {list(ALL_SCENARIOS.keys())}"
        )
    return ALL_SCENARIOS[name]()


def list_scenarios() -> List[Dict[str, Any]]:
    """Return summary metadata for all available scenarios."""
    result = []
    for key, factory in ALL_SCENARIOS.items():
        s = factory()
        result.append({
            "key": key,
            "name": s.name,
            "category": s.category,
            "severity": s.severity_label,
            "duration_hours": s.duration_hours,
            "affected_counties": len(s.affected_fips),
            "road_closures": len(s.road_closures),
            "demand_surges": len(s.demand_surges),
        })
    return result
