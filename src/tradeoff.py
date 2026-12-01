"""Stop-level trade-off analysis (app Mode 3, Part A).

Two questions about one charging stop of an optimized trip:

* ``departure_soc_sweep`` - "what if I left this charger at a different state
  of charge?" For every SoC bucket the rest of the trip is *re-optimized* by
  the State-Space Dijkstra router, so the curve shows the true cost of
  over- or under-charging here, not a guess.
* ``nearby_alternatives`` - "what if I had used a different charger nearby?"
  Each alternative found by the KD-tree is swapped in while the neighbouring
  stops stay fixed, splitting its cost into detour driving and charging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

from src.models import SOC_EPS, ChargingStation, EVVehicle, Location, TripItinerary
from src.router import StateSpaceEVRouter, build_soc_grid
from src.routing_distance import HighwayDistanceModel
from src.spatial_index import LinearStationIndex, SpatialStationIndex

StationIndex = Union[SpatialStationIndex, LinearStationIndex]


@dataclass(frozen=True)
class SweepPoint:
    """Trip outcome if the car leaves the chosen stop at ``depart_soc_pct``.

    ``total_minutes`` is ``None`` when no feasible continuation exists from
    that state of charge.
    """

    depart_soc_pct: float
    charge_here_minutes: float
    rest_of_trip_minutes: Optional[float]
    total_minutes: Optional[float]
    downstream_stops: Optional[int]


def departure_soc_sweep(
    itinerary: TripItinerary,
    stop_index: int,
    vehicle: EVVehicle,
    road: HighwayDistanceModel,
    candidates: Sequence[ChargingStation],
    soc_step_pct: float = 5.0,
    connectors: Optional[Sequence[str]] = None,
) -> List[SweepPoint]:
    """Total trip time as a function of departure SoC at one stop.

    Everything before the stop is held fixed (same stops, same arrival SoC);
    everything after it is re-optimized for each candidate departure SoC.
    The minimum of the returned curve equals the itinerary's total time when
    the itinerary is optimal.
    """
    stops = itinerary.stops
    if not 0 <= stop_index < len(stops):
        raise IndexError("stop_index out of range")
    leg = stops[stop_index]
    leg_position = itinerary.legs.index(leg)
    station = leg.station
    assert station is not None
    accepted = tuple(connectors) if connectors is not None else vehicle.connectors
    power = station.usable_power_kw(accepted)
    elapsed = sum(l.drive_minutes + l.charge_minutes + l.overhead_minutes for l in itinerary.legs[:leg_position])
    elapsed += leg.drive_minutes + leg.overhead_minutes
    arrive = leg.arrive_soc_pct
    here = Location(station.label, station.lat, station.lon)
    others = [c for c in candidates if c.station_id != station.station_id]
    router = StateSpaceEVRouter(vehicle, road, soc_step_pct, itinerary.min_reserve_soc_pct)

    points: List[SweepPoint] = []
    for soc in build_soc_grid(soc_step_pct).tolist():
        if soc < arrive - SOC_EPS:
            continue
        charge_here = vehicle.charging_time_minutes(max(0.0, min(arrive, soc)), soc, power)
        rest = router.route(here, itinerary.destination, others, soc, accepted)
        if rest.feasible:
            points.append(
                SweepPoint(soc, charge_here, rest.total_minutes, elapsed + charge_here + rest.total_minutes, rest.num_stops)
            )
        else:
            points.append(SweepPoint(soc, charge_here, None, None, None))
    return points


@dataclass(frozen=True)
class StopAlternative:
    """Cost of using ``station`` instead of the chosen stop, neighbours fixed.

    ``stop_minutes`` = drive (previous point -> station -> next point)
    + plug-in overhead + charging, with the charge sized so the car reaches
    the next point with the same SoC as in the original plan.
    """

    station: ChargingStation
    usable_power_kw: float
    is_chosen: bool
    feasible: bool
    reason: str
    extra_miles: float
    drive_minutes: float
    charge_minutes: float
    overhead_minutes: float
    arrive_soc_pct: float
    depart_soc_pct: float
    stop_minutes: float
    delta_vs_chosen_minutes: float


def nearby_alternatives(
    itinerary: TripItinerary,
    stop_index: int,
    vehicle: EVVehicle,
    road: HighwayDistanceModel,
    index: StationIndex,
    radius_miles: float = 25.0,
    connectors: Optional[Sequence[str]] = None,
) -> List[StopAlternative]:
    """Compare the chosen stop with every compatible charger within ``radius_miles``.

    The previous departure SoC and the next arrival SoC are held fixed, so the
    comparison isolates this one decision: extra detour driving versus slower
    or faster charging. Results are sorted by total stop time; infeasible
    swaps come last. Departure SoCs here are not snapped to the bucket grid,
    so sub-minute differences are discretization noise, not better plans.
    """
    stops = itinerary.stops
    if not 0 <= stop_index < len(stops):
        raise IndexError("stop_index out of range")
    leg = stops[stop_index]
    position = itinerary.legs.index(leg)
    next_leg = itinerary.legs[position + 1]
    chosen = leg.station
    assert chosen is not None
    accepted = tuple(connectors) if connectors is not None else vehicle.connectors
    reserve = itinerary.min_reserve_soc_pct
    depart_prev = leg.depart_soc_pct
    arrive_next = next_leg.arrive_soc_pct
    base_miles = leg.distance_miles + next_leg.distance_miles

    nearby = {s.station_id: s for s in index.query_radius(chosen.lat, chosen.lon, radius_miles)}
    nearby[chosen.station_id] = chosen
    rows: List[StopAlternative] = []
    for station in nearby.values():
        power = station.usable_power_kw(accepted)
        if power <= 0.0:
            continue
        miles_in = road.road_miles(leg.from_lat, leg.from_lon, station.lat, station.lon)
        miles_out = road.road_miles(station.lat, station.lon, next_leg.to_lat, next_leg.to_lon)
        arrive = depart_prev - float(vehicle.soc_consumed_pct(miles_in))
        depart = arrive_next + float(vehicle.soc_consumed_pct(miles_out))
        drive = float(road.drive_minutes(miles_in + miles_out))
        feasible, reason = True, ""
        if arrive < reserve - SOC_EPS:
            feasible, reason = False, f"would arrive at {arrive:.0f}% (below reserve)"
        elif depart > 100.0 + SOC_EPS:
            feasible, reason = False, f"next leg needs {depart:.0f}% (more than a full battery)"
        charge = 0.0
        if feasible:
            charge = vehicle.charging_time_minutes(max(0.0, arrive), min(100.0, max(arrive, depart)), power)
        overhead = vehicle.plug_in_overhead_min
        rows.append(
            StopAlternative(
                station=station,
                usable_power_kw=min(power, vehicle.max_charge_kw),
                is_chosen=station.station_id == chosen.station_id,
                feasible=feasible,
                reason=reason,
                extra_miles=miles_in + miles_out - base_miles,
                drive_minutes=drive,
                charge_minutes=charge,
                overhead_minutes=overhead,
                arrive_soc_pct=arrive,
                depart_soc_pct=depart,
                stop_minutes=drive + charge + overhead,
                delta_vs_chosen_minutes=0.0,
            )
        )
    chosen_total = next(r.stop_minutes for r in rows if r.is_chosen)
    rows = [
        StopAlternative(**{**r.__dict__, "delta_vs_chosen_minutes": r.stop_minutes - chosen_total}) for r in rows
    ]
    rows.sort(key=lambda r: (not r.feasible, r.stop_minutes, r.station.station_id))
    return rows
