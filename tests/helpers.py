"""Shared test utilities: synthetic corridors and an independent physics replay.

``replay_plan`` deliberately does NOT call ``src.simulation`` or any router
code. It recomputes battery level and trip time from first principles (road
miles, kWh, the vehicle's charge-time integral) so the tests can check what a
planner *claims* against what would actually happen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from src.geo import MILES_PER_DEG_LAT
from src.models import CCS, ChargingStation, EVVehicle, Location, get_vehicle
from src.oracle import ExhaustiveCorridorOracle
from src.routing_distance import HighwayDistanceModel

BASE_LAT, BASE_LON = 39.0, -100.0
ROAD = HighwayDistanceModel(circuity=1.18, speed_mph=65.0)
TOLERANCE_MIN = 1e-6


def point(east_miles: float, north_miles: float = 0.0) -> Tuple[float, float]:
    """Lat/lon roughly ``east_miles`` east and ``north_miles`` north of the base point."""
    lat = BASE_LAT + north_miles / MILES_PER_DEG_LAT
    lon = BASE_LON + east_miles / (MILES_PER_DEG_LAT * math.cos(math.radians(BASE_LAT)))
    return (lat, lon)


def place(name: str, east_miles: float, north_miles: float = 0.0) -> Location:
    lat, lon = point(east_miles, north_miles)
    return Location(name, lat, lon)


def station(
    station_id: int, east_miles: float, north_miles: float, power_kw: float,
    connectors: Tuple[str, ...] = (CCS,), ports: int = 4,
) -> ChargingStation:
    lat, lon = point(east_miles, north_miles)
    return ChargingStation(
        station_id=station_id,
        name=f"S{station_id} ({power_kw:.0f} kW)",
        city="Testville",
        state="KS",
        lat=lat,
        lon=lon,
        network="TestNet",
        dc_fast_ports=ports,
        power_kw=power_kw,
        connectors=connectors,
    )


@dataclass(frozen=True)
class Scenario:
    """A fully specified routing problem with the TRUE physics to judge it by."""

    name: str
    vehicle: EVVehicle
    origin: Location
    destination: Location
    stations: Tuple[ChargingStation, ...]
    start_soc_pct: float = 90.0
    min_reserve_soc_pct: float = 10.0
    soc_step_pct: float = 5.0
    road: HighwayDistanceModel = ROAD

    def oracle(self) -> ExhaustiveCorridorOracle:
        return ExhaustiveCorridorOracle(
            self.vehicle, self.road, self.soc_step_pct, self.min_reserve_soc_pct, max_stops=2
        )


@dataclass(frozen=True)
class Replay:
    """Result of independently replaying a charging plan."""

    total_minutes: float
    arrival_socs: Tuple[float, ...]

    @property
    def min_soc(self) -> float:
        return min(self.arrival_socs)


def replay_plan(scenario: Scenario, plan: Sequence[Tuple[ChargingStation, float]]) -> Replay:
    """Recompute time and arrival SoC of a plan from first principles."""
    vehicle, road = scenario.vehicle, scenario.road
    lat, lon, soc = scenario.origin.lat, scenario.origin.lon, scenario.start_soc_pct
    minutes = 0.0
    arrivals: List[float] = []
    waypoints = [(s.lat, s.lon, s, target) for s, target in plan]
    waypoints.append((scenario.destination.lat, scenario.destination.lon, None, None))
    for to_lat, to_lon, stop, target in waypoints:
        miles = road.circuity * _haversine(lat, lon, to_lat, to_lon)
        minutes += miles / road.speed_mph * 60.0
        soc -= miles / vehicle.efficiency_mi_per_kwh / vehicle.battery_kwh * 100.0
        arrivals.append(soc)
        if stop is not None:
            depart = max(soc, float(target))
            power = stop.usable_power_kw(vehicle.connectors)
            minutes += vehicle.plug_in_overhead_min
            minutes += vehicle.charging_time_minutes(min(100.0, max(0.0, soc)), min(100.0, depart), power)
            soc = depart
        lat, lon = to_lat, to_lon
    return Replay(minutes, tuple(arrivals))


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Local haversine so the replay does not depend on ``src.geo``."""
    r = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------
# Synthetic corridors (distances are great-circle miles east/north of a base
# point; road miles are 1.18x). The Ioniq 5 preset has a 232 road-mile range.
# --------------------------------------------------------------------------
IONIQ = get_vehicle("Ioniq 5")


def mixed_corridor() -> Scenario:
    """Mixed 50/350 kW chargers, on-route and detour, with a desert gap.

    * slow 50 kW units sit exactly on the route; fast 350 kW hubs need a
      10-15 mile detour;
    * nothing exists between mile 215 and mile 330 (the desert), so the last
      charge before it must be large.
    """
    stations = (
        station(1, 60, 0, 50),
        station(2, 110, 0, 50),
        station(3, 118, 12, 350),
        station(4, 150, 0, 150),
        station(5, 200, 0, 50),
        station(6, 212, -14, 350),
        station(7, 215, 0, 62.5),
        station(8, 330, 0, 350),
        station(9, 250, 70, 50),
        station(10, 90, -55, 350),
    )
    return Scenario("mixed 50/350 kW corridor with a desert gap", IONIQ, place("Origin", 0), place("Destination", 345), stations)


def slow_trap_corridor() -> Scenario:
    """Every on-route charger is 50 kW; the 350 kW hubs are a short detour away."""
    stations = (
        station(1, 100, 0, 50),
        station(2, 150, 0, 50),
        station(3, 200, 0, 50),
        station(4, 105, 14, 350),
        station(5, 205, -14, 350),
    )
    return Scenario("slow chargers on the direct line", IONIQ, place("Origin", 0), place("Destination", 300), stations)


def taper_corridor() -> Scenario:
    """One long charge into the taper is feasible, but two short ones are faster."""
    stations = (
        station(1, 127, 0, 350),
        station(2, 212, 0, 350),
    )
    return Scenario("taper: one deep charge vs two shallow ones", IONIQ, place("Origin", 0), place("Destination", 292), stations)


def rounding_corridor() -> Scenario:
    """A leg that needs 92 % of the battery when only 90 % is available.

    The honest route stops at the slow charger first. A planner that rounds
    consumption to the nearest 5 % bucket believes the direct leg costs 90 %
    and drives the battery below zero. Reserve is 0 % so "below 0 %" is the
    exact failure the falsification line names.
    """
    stations = (
        station(1, 50, 0, 50),
        station(2, 181.3, 0, 350),
    )
    return Scenario(
        "rounding: 92 % leg on a 90 % battery", IONIQ, place("Origin", 0), place("Destination", 320),
        stations, start_soc_pct=90.0, min_reserve_soc_pct=0.0,
    )


def dead_end_corridor() -> Scenario:
    """Station 2 is closest to the destination but leads nowhere.

    From the origin both station 1 and station 2 are reachable. Station 2 is
    closer to the destination as the crow flies, so greedy picks it - but the
    only onward charger (station 3) is out of range from there. The feasible
    route is origin -> 1 -> 3 -> destination.
    """
    stations = (
        station(1, 140, 0, 350),
        station(2, 150, -45, 350),
        station(3, 300, 60, 350),
    )
    return Scenario("dead-end spur", IONIQ, place("Origin", 0), place("Destination", 420), stations)


ALL_SCENARIOS = (mixed_corridor, slow_trap_corridor, taper_corridor, rounding_corridor, dead_end_corridor)
