"""Exhaustive search oracle used to falsify the router.

``ExhaustiveCorridorOracle`` enumerates *every* feasible itinerary with at
most two charging stops on a small corridor: every ordered choice of stations
and every departure SoC on the bucket grid. It shares no search code with
``StateSpaceEVRouter`` - no heap, no tables, no vectorisation - just nested
loops over ``EVVehicle.charging_time_minutes`` and the road model. If the
router ever returns a slower trip than the oracle's best, the routing contract
in ``SPEC.md`` section 4 is broken.

Cost: O(N^2 * B^2) plans for N stations and B buckets, which is why it is
restricted to small test corridors.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Tuple

from src.models import SOC_EPS, ChargingStation, EVVehicle, Location, TripItinerary
from src.routing_distance import HighwayDistanceModel
from src.router import build_soc_grid
from src.simulation import infeasible_itinerary, simulate_plan

PlanTuple = Tuple[Tuple[ChargingStation, float], ...]


class ExhaustiveCorridorOracle:
    """Brute-force ground truth for trips with 0, 1 or 2 charging stops.

    Invariants:
        * every yielded plan is feasible (each arrival SoC >= reserve) and
          uses at most ``max_stops`` distinct stations;
        * departure SoCs are grid values not below the arrival SoC;
        * ``best_itinerary`` returns the minimum total time over all yielded
          plans (ties: fewer stops, then lower station ids).
    """

    name = "Exhaustive oracle"
    MAX_STATIONS = 30

    def __init__(
        self,
        vehicle: EVVehicle,
        road: Optional[HighwayDistanceModel] = None,
        soc_step_pct: float = 5.0,
        min_reserve_soc_pct: float = 10.0,
        max_stops: int = 2,
    ) -> None:
        if max_stops < 0:
            raise ValueError("max_stops must be >= 0")
        self.vehicle = vehicle
        self.road = road or HighwayDistanceModel()
        self.min_reserve_soc_pct = float(min_reserve_soc_pct)
        self.max_stops = int(max_stops)
        self.soc_grid: List[float] = build_soc_grid(soc_step_pct).tolist()

    def enumerate_plans(
        self,
        origin: Location,
        destination: Location,
        stations: Sequence[ChargingStation],
        start_soc_pct: float = 90.0,
        connectors: Optional[Sequence[str]] = None,
    ) -> Iterator[Tuple[float, PlanTuple]]:
        """Yield ``(total_minutes, plan)`` for every feasible plan."""
        vehicle, road = self.vehicle, self.road
        accepted = tuple(connectors) if connectors is not None else vehicle.connectors
        usable = [(s, s.usable_power_kw(accepted)) for s in stations]
        usable = [(s, p) for s, p in usable if p > 0.0]
        if len(usable) > self.MAX_STATIONS:
            raise ValueError(
                f"the exhaustive oracle is limited to {self.MAX_STATIONS} stations, got {len(usable)}"
            )
        floor = self.min_reserve_soc_pct - SOC_EPS
        overhead = vehicle.plug_in_overhead_min

        def extend(
            lat: float, lon: float, soc: float, elapsed: float, plan: PlanTuple, stops_left: int
        ) -> Iterator[Tuple[float, PlanTuple]]:
            final_miles = road.road_miles(lat, lon, destination.lat, destination.lon)
            if soc - vehicle.soc_consumed_pct(final_miles) >= floor:
                yield (elapsed + road.drive_minutes(final_miles), plan)
            if stops_left == 0:
                return
            used = {s.station_id for s, _ in plan}
            for station, power in usable:
                if station.station_id in used:
                    continue
                miles = road.road_miles(lat, lon, station.lat, station.lon)
                arrive = soc - vehicle.soc_consumed_pct(miles)
                if arrive < floor:
                    continue
                arrived_at = elapsed + road.drive_minutes(miles) + overhead
                for target in self.soc_grid:
                    if target < arrive - SOC_EPS:
                        continue
                    charge = vehicle.charging_time_minutes(max(0.0, min(arrive, target)), target, power)
                    yield from extend(
                        station.lat,
                        station.lon,
                        target,
                        arrived_at + charge,
                        plan + ((station, target),),
                        stops_left - 1,
                    )

        yield from extend(origin.lat, origin.lon, float(start_soc_pct), 0.0, (), self.max_stops)

    def best_itinerary(
        self,
        origin: Location,
        destination: Location,
        stations: Sequence[ChargingStation],
        start_soc_pct: float = 90.0,
        connectors: Optional[Sequence[str]] = None,
    ) -> TripItinerary:
        """Fastest feasible plan with at most ``max_stops`` stops (or infeasible)."""
        best_key = None
        best_plan: Optional[PlanTuple] = None
        checked = 0
        for minutes, plan in self.enumerate_plans(origin, destination, stations, start_soc_pct, connectors):
            checked += 1
            key = (minutes, len(plan), tuple(s.station_id for s, _ in plan), tuple(t for _, t in plan))
            if best_key is None or key < best_key:
                best_key, best_plan = key, plan
        algorithm = f"{self.name} (<= {self.max_stops} stops)"
        accepted = tuple(connectors) if connectors is not None else self.vehicle.connectors
        if best_plan is None:
            return infeasible_itinerary(
                self.vehicle,
                origin,
                destination,
                start_soc_pct,
                self.min_reserve_soc_pct,
                algorithm,
                f"No feasible plan with at most {self.max_stops} stops exists on this corridor.",
                nodes_expanded=checked,
                candidate_count=len(stations),
            )
        return simulate_plan(
            self.vehicle,
            self.road,
            origin,
            destination,
            best_plan,
            start_soc_pct,
            self.min_reserve_soc_pct,
            connectors=accepted,
            algorithm=algorithm,
            nodes_expanded=checked,
            planner_cost_minutes=best_key[0] if best_key else None,
            candidate_count=len(stations),
        )
