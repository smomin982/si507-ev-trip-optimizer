"""Continuous state-of-charge physics for a charging plan.

A *plan* is the list of decisions that fully defines a trip:
``[(station, depart_soc_pct), ...]``. ``simulate_plan`` replays a plan with
exact (un-rounded) arithmetic and returns a ``TripItinerary``.

Every planner in this project (State-Space Dijkstra, greedy, exhaustive
oracle) produces a plan and then hands it to this one function, so reported
times and battery levels always come from the same physics regardless of
which algorithm chose the stops. A planner cannot make itself look good by
doing its own optimistic bookkeeping.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from src.models import SOC_EPS, ChargingStation, EVVehicle, Location, RouteLeg, TripItinerary
from src.routing_distance import HighwayDistanceModel

Plan = Sequence[Tuple[ChargingStation, float]]


def simulate_plan(
    vehicle: EVVehicle,
    road: HighwayDistanceModel,
    origin: Location,
    destination: Location,
    plan: Plan,
    start_soc_pct: float,
    min_reserve_soc_pct: float,
    connectors: Optional[Sequence[str]] = None,
    algorithm: str = "simulation",
    nodes_expanded: int = 0,
    planner_cost_minutes: Optional[float] = None,
    candidate_count: int = 0,
    stranded_reason: Optional[str] = None,
) -> TripItinerary:
    """Replay a charging plan and return the resulting itinerary.

    The trip is feasible iff every leg (including the final one into the
    destination) arrives with ``soc >= min_reserve_soc_pct`` and every stop
    has a connector the vehicle accepts. On the first violated leg the
    simulation stops and the itinerary is marked infeasible and stranded; the
    offending leg is kept so its (possibly negative) arrival SoC is visible.

    ``stranded_reason`` lets a planner report "I gave up after these stops":
    the stops are simulated, no final leg is added, and the itinerary is
    infeasible with that reason.
    """
    if not 0.0 <= start_soc_pct <= 100.0:
        raise ValueError("start_soc_pct must be within [0, 100]")
    if not 0.0 <= min_reserve_soc_pct < 100.0:
        raise ValueError("min_reserve_soc_pct must be within [0, 100)")
    accepted = tuple(connectors) if connectors is not None else vehicle.connectors

    legs: List[RouteLeg] = []
    failure: Optional[str] = None
    stranded = False
    here_name, here_lat, here_lon = origin.name, origin.lat, origin.lon
    soc = float(start_soc_pct)

    waypoints: List[Tuple[Optional[ChargingStation], Optional[float]]] = [(s, float(t)) for s, t in plan]
    if stranded_reason is None:
        waypoints.append((None, None))

    for station, target in waypoints:
        if station is None:
            to_name, to_lat, to_lon = destination.name, destination.lat, destination.lon
        else:
            to_name, to_lat, to_lon = station.label, station.lat, station.lon
        miles = road.road_miles(here_lat, here_lon, to_lat, to_lon)
        drive = float(road.drive_minutes(miles))
        arrive = soc - float(vehicle.soc_consumed_pct(miles))
        energy = float(vehicle.energy_needed_kwh(miles))
        common = dict(
            from_name=here_name,
            to_name=to_name,
            from_lat=here_lat,
            from_lon=here_lon,
            to_lat=to_lat,
            to_lon=to_lon,
            distance_miles=miles,
            drive_minutes=drive,
            depart_soc_pct=soc,
            arrive_soc_pct=arrive,
            energy_kwh=energy,
        )
        if arrive < min_reserve_soc_pct - SOC_EPS:
            legs.append(RouteLeg(**common))
            failure = (
                f"Leg {here_name} -> {to_name} ({miles:.0f} mi) would arrive at {arrive:.1f}% "
                f"state of charge, below the {min_reserve_soc_pct:.0f}% reserve."
            )
            stranded = True
            break
        if station is None:
            legs.append(RouteLeg(**common))
            break
        power = station.usable_power_kw(accepted)
        if power <= 0.0:
            legs.append(RouteLeg(**common))
            failure = f"{station.label} has no connector compatible with {vehicle.name}."
            stranded = True
            break
        charge_to = min(100.0, max(arrive, float(target)))  # type: ignore[arg-type]
        charge_minutes = vehicle.charging_time_minutes(max(0.0, arrive), charge_to, power)
        legs.append(
            RouteLeg(
                station=station,
                charger_power_kw=power,
                peak_charge_kw=min(power, vehicle.max_charge_kw),
                charge_to_soc_pct=charge_to,
                charge_minutes=charge_minutes,
                overhead_minutes=vehicle.plug_in_overhead_min,
                **common,
            )
        )
        here_name, here_lat, here_lon = station.label, station.lat, station.lon
        soc = charge_to

    if failure is None and stranded_reason is not None:
        failure, stranded = stranded_reason, True

    return TripItinerary(
        algorithm=algorithm,
        vehicle_name=vehicle.name,
        origin=origin,
        destination=destination,
        legs=tuple(legs),
        start_soc_pct=float(start_soc_pct),
        min_reserve_soc_pct=float(min_reserve_soc_pct),
        feasible=failure is None,
        failure_reason=failure,
        stranded=stranded,
        nodes_expanded=nodes_expanded,
        planner_cost_minutes=planner_cost_minutes,
        candidate_count=candidate_count,
    )


def infeasible_itinerary(
    vehicle: EVVehicle,
    origin: Location,
    destination: Location,
    start_soc_pct: float,
    min_reserve_soc_pct: float,
    algorithm: str,
    reason: str,
    nodes_expanded: int = 0,
    candidate_count: int = 0,
) -> TripItinerary:
    """An itinerary with no legs that records why no plan exists."""
    return TripItinerary(
        algorithm=algorithm,
        vehicle_name=vehicle.name,
        origin=origin,
        destination=destination,
        legs=(),
        start_soc_pct=float(start_soc_pct),
        min_reserve_soc_pct=float(min_reserve_soc_pct),
        feasible=False,
        failure_reason=reason,
        stranded=False,
        nodes_expanded=nodes_expanded,
        candidate_count=candidate_count,
    )
