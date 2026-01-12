"""
SQLAlchemy ORM models for the Hurricane Relief Supply Allocation System.

Tables cover the full domain: counties, shelters, supply depots, supply items,
road segments, weather events, demand records, and allocation decisions.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

import config


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------

class County(Base):
    """A county (or parish) in the affected region."""

    __tablename__ = "counties"

    id = Column(Integer, primary_key=True, autoincrement=True)
    fips_code = Column(String(5), unique=True, nullable=False, index=True)
    name = Column(String(128), nullable=False)
    state = Column(String(2), nullable=False)
    population = Column(Integer, nullable=False, default=0)
    area_sq_miles = Column(Float, nullable=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

    shelters = relationship("Shelter", back_populates="county")
    demand_records = relationship("DemandRecord", back_populates="county")

    def __repr__(self) -> str:
        return f"<County {self.fips_code} {self.name}, {self.state}>"


class Shelter(Base):
    """An emergency shelter or distribution point."""

    __tablename__ = "shelters"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(256), nullable=False)
    county_id = Column(Integer, ForeignKey("counties.id"), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    capacity_persons = Column(Integer, nullable=False, default=0)
    is_active = Column(Boolean, nullable=False, default=True)

    county = relationship("County", back_populates="shelters")
    allocations = relationship("Allocation", back_populates="shelter")

    __table_args__ = (
        Index("ix_shelters_county", "county_id"),
    )

    def __repr__(self) -> str:
        return f"<Shelter {self.id} '{self.name}'>"


class SupplyDepot(Base):
    """A warehouse or staging area that holds relief supplies."""

    __tablename__ = "supply_depots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(256), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    max_capacity_tons = Column(Float, nullable=False, default=0.0)

    inventory = relationship("DepotInventory", back_populates="depot")
    allocations = relationship("Allocation", back_populates="depot")

    def __repr__(self) -> str:
        return f"<SupplyDepot {self.id} '{self.name}'>"


class SupplyItem(Base):
    """Catalogue entry for a type of relief supply (water, MREs, etc.)."""

    __tablename__ = "supply_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(128), nullable=False, unique=True)
    unit = Column(String(32), nullable=False)  # e.g. "pallets", "cases"
    weight_per_unit_kg = Column(Float, nullable=False, default=1.0)
    priority = Column(Integer, nullable=False, default=1)  # 1 = highest

    def __repr__(self) -> str:
        return f"<SupplyItem {self.id} '{self.name}'>"


class DepotInventory(Base):
    """Current inventory of a supply item at a depot."""

    __tablename__ = "depot_inventory"

    id = Column(Integer, primary_key=True, autoincrement=True)
    depot_id = Column(Integer, ForeignKey("supply_depots.id"), nullable=False)
    item_id = Column(Integer, ForeignKey("supply_items.id"), nullable=False)
    quantity_available = Column(Float, nullable=False, default=0.0)
    last_updated = Column(DateTime, nullable=False)

    depot = relationship("SupplyDepot", back_populates="inventory")
    item = relationship("SupplyItem")

    __table_args__ = (
        UniqueConstraint("depot_id", "item_id", name="uq_depot_item"),
    )


class RoadSegment(Base):
    """A segment of road in the transportation network."""

    __tablename__ = "road_segments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    from_node = Column(String(32), nullable=False, index=True)
    to_node = Column(String(32), nullable=False, index=True)
    distance_km = Column(Float, nullable=False)
    travel_time_minutes = Column(Float, nullable=False)
    capacity_vehicles_per_hour = Column(Integer, nullable=False, default=100)
    is_closed = Column(Boolean, nullable=False, default=False)
    closure_reason = Column(String(256), nullable=True)
    closure_start = Column(DateTime, nullable=True)
    closure_end = Column(DateTime, nullable=True)

    __table_args__ = (
        Index("ix_road_from_to", "from_node", "to_node"),
    )

    def __repr__(self) -> str:
        return (
            f"<RoadSegment {self.from_node}->{self.to_node} "
            f"{'CLOSED' if self.is_closed else 'open'}>"
        )


class WeatherEvent(Base):
    """A recorded or forecasted weather event from NOAA."""

    __tablename__ = "weather_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_type = Column(String(64), nullable=False)  # e.g. "hurricane", "flood"
    noaa_event_id = Column(String(64), unique=True, nullable=True)
    name = Column(String(128), nullable=True)
    category = Column(Integer, nullable=True)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime, nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    max_wind_mph = Column(Float, nullable=True)
    total_rainfall_inches = Column(Float, nullable=True)
    affected_fips = Column(Text, nullable=True)  # comma-separated FIPS codes

    def __repr__(self) -> str:
        return f"<WeatherEvent {self.event_type} '{self.name}'>"


class DemandRecord(Base):
    """Recorded or forecasted demand at a county for a supply item."""

    __tablename__ = "demand_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    county_id = Column(Integer, ForeignKey("counties.id"), nullable=False)
    item_id = Column(Integer, ForeignKey("supply_items.id"), nullable=False)
    timestamp = Column(DateTime, nullable=False, index=True)
    quantity_needed = Column(Float, nullable=False)
    quantity_fulfilled = Column(Float, nullable=False, default=0.0)
    is_spike = Column(Boolean, nullable=False, default=False)
    source = Column(String(32), nullable=False, default="fema")  # fema | county | forecast

    county = relationship("County", back_populates="demand_records")
    item = relationship("SupplyItem")

    __table_args__ = (
        Index("ix_demand_county_time", "county_id", "timestamp"),
    )


class Allocation(Base):
    """A planned or executed supply allocation from a depot to a shelter."""

    __tablename__ = "allocations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    depot_id = Column(Integer, ForeignKey("supply_depots.id"), nullable=False)
    shelter_id = Column(Integer, ForeignKey("shelters.id"), nullable=False)
    item_id = Column(Integer, ForeignKey("supply_items.id"), nullable=False)
    quantity = Column(Float, nullable=False)
    planned_departure = Column(DateTime, nullable=True)
    estimated_arrival = Column(DateTime, nullable=True)
    actual_arrival = Column(DateTime, nullable=True)
    status = Column(
        String(20),
        nullable=False,
        default="planned",
    )  # planned | in_transit | delivered | cancelled
    route_json = Column(Text, nullable=True)  # serialized route node list
    created_at = Column(DateTime, nullable=False)

    depot = relationship("SupplyDepot", back_populates="allocations")
    shelter = relationship("Shelter", back_populates="allocations")
    item = relationship("SupplyItem")

    __table_args__ = (
        Index("ix_alloc_status", "status"),
    )


# ---------------------------------------------------------------------------
# Engine / session factory
# ---------------------------------------------------------------------------

_engine = None
_SessionFactory = None


def get_engine():
    """Return (and lazily create) the global SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = create_engine(config.DATABASE_URL, echo=False, future=True)
    return _engine


def get_session() -> Session:
    """Return a new database session."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine())
    return _SessionFactory()


def init_db() -> None:
    """Create all tables if they do not exist."""
    Base.metadata.create_all(get_engine())
