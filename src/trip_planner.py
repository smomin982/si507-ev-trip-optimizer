"""End-to-end trip planning: corridor query -> pruning -> optimizer vs greedy.

This is the glue the app and the benchmarks call. It owns the two steps that
turn ~16,000 national stations into a graph small enough for an exact search:

1. **Corridor query** (``SpatialStationIndex.query_corridor``): keep stations
   within ``buffer_miles`` of the origin-destination geodesic.
2. **Dominance pruning** (``prune_dominated``): overlay a square grid and keep
   only the best station(s) per cell, ranked by usable power, then port count.
   A metro area with 200 chargers inside a few miles collapses to a handful of
   candidates, because for trip-time purposes a slower charger in the same
   cell is (almost) never preferable.

Pruning is a heuristic reduction of the *input*: the router is exactly optimal
over the candidates it is given, not over all 16,000 stations. The benchmark
suite measures how much time the pruning actually costs.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

from src.geo import MILES_PER_DEG_LAT
from src.models import ChargingStation, EVVehicle, Location, TripItinerary
from src.router import GreedyEVRouter, StateSpaceEVRouter
from src.routing_distance import HighwayDistanceModel
from src.spatial_index import LinearStationIndex, SpatialStationIndex

StationIndex = Union[SpatialStationIndex, LinearStationIndex]

DEFAULT_BUFFER_MILES: float = 30.0
DEFAULT_CELL_MILES: float = 10.0
DEFAULT_MAX_CANDIDATES: int = 400


def prune_dominated(
    stations: Sequence[ChargingStation],
    accepted: Optional[Sequence[str]],
    cell_miles: float = DEFAULT_CELL_MILES,
    keep_per_cell: int = 1,
) -> List[ChargingStation]:
    """Keep the top ``keep_per_cell`` stations in each ``cell_miles`` grid cell.

    Ranking inside a cell: usable power (descending), DC port count
    (descending), station id (ascending, for determinism). ``cell_miles <= 0``
    disables pruning. The result is sorted by station id.
    """
    if keep_per_cell < 1:
        raise ValueError("keep_per_cell must be >= 1")
    if cell_miles <= 0 or not stations:
        return sorted(stations, key=lambda s: s.station_id)
    mid_lat = sum(s.lat for s in stations) / len(stations)
    miles_per_deg_lon = MILES_PER_DEG_LAT * math.cos(math.radians(mid_lat))
    cells: Dict[Tuple[int, int], List[ChargingStation]] = {}
    for station in stations:
        key = (
            int(math.floor(station.lat * MILES_PER_DEG_LAT / cell_miles)),
            int(math.floor(station.lon * miles_per_deg_lon / cell_miles)),
        )
        cells.setdefault(key, []).append(station)
    kept: List[ChargingStation] = []
    for members in cells.values():
        members.sort(key=lambda s: (-s.usable_power_kw(accepted), -s.dc_fast_ports, s.station_id))
        kept.extend(members[:keep_per_cell])
    return sorted(kept, key=lambda s: s.station_id)


@dataclass(frozen=True)
class CandidateSet:
    """Stations considered for one trip, before and after pruning.

    Invariant: ``candidates`` is a subset of ``corridor``; every station in
    both is compatible with the accepted connectors and meets ``min_power_kw``.
    """

    corridor: Tuple[ChargingStation, ...]
    candidates: Tuple[ChargingStation, ...]
    buffer_miles: float
    cell_miles: float
    corridor_total: int  # stations in the corridor before connector/power filters


def select_candidates(
    index: StationIndex,
    origin: Location,
    destination: Location,
    accepted: Optional[Sequence[str]],
    buffer_miles: float = DEFAULT_BUFFER_MILES,
    min_power_kw: float = 0.0,
    networks: Optional[Sequence[str]] = None,
    cell_miles: float = DEFAULT_CELL_MILES,
    keep_per_cell: int = 1,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> CandidateSet:
    """Corridor query + filters + dominance pruning for one trip.

    If pruning still leaves more than ``max_candidates`` stations the cell
    size is grown by 1.5x until it fits, keeping the search fast on
    coast-to-coast corridors.
    """
    in_corridor = index.query_corridor(origin, destination, buffer_miles)
    allowed_networks = set(networks) if networks else None
    compatible = [
        s
        for s in in_corridor
        if s.usable_power_kw(accepted) >= max(min_power_kw, 1e-9)
        and (allowed_networks is None or s.network in allowed_networks)
    ]
    cell = float(cell_miles)
    candidates = prune_dominated(compatible, accepted, cell, keep_per_cell)
    while cell > 0 and len(candidates) > max_candidates:
        cell *= 1.5
        candidates = prune_dominated(compatible, accepted, cell, keep_per_cell)
    return CandidateSet(
        corridor=tuple(sorted(compatible, key=lambda s: s.station_id)),
        candidates=tuple(candidates),
        buffer_miles=float(buffer_miles),
        cell_miles=cell,
        corridor_total=len(in_corridor),
    )


@dataclass(frozen=True)
class TripComparison:
    """Optimizer and greedy results for the same trip on the same candidates."""

    optimal: TripItinerary
    greedy: TripItinerary
    candidate_set: CandidateSet
    optimal_runtime_ms: float
    greedy_runtime_ms: float
    corridor_query_ms: float
    buffers_tried: Tuple[float, ...]

    @property
    def time_saved_minutes(self) -> Optional[float]:
        """Greedy minus optimal total time, when both are feasible."""
        if self.optimal.feasible and self.greedy.feasible:
            return self.greedy.total_minutes - self.optimal.total_minutes
        return None


class TripPlanner:
    """Plans a trip with both algorithms over a shared candidate set.

    Invariants: both planners receive the *same* candidate stations, vehicle,
    reserve and SoC grid, so any difference between their itineraries is due
    to the algorithm alone.
    """

    def __init__(self, index: StationIndex, road: Optional[HighwayDistanceModel] = None) -> None:
        self.index = index
        self.road = road or HighwayDistanceModel()

    def compare(
        self,
        origin: Location,
        destination: Location,
        vehicle: EVVehicle,
        start_soc_pct: float = 90.0,
        min_reserve_soc_pct: float = 10.0,
        connectors: Optional[Sequence[str]] = None,
        buffer_miles: float = DEFAULT_BUFFER_MILES,
        min_power_kw: float = 0.0,
        networks: Optional[Sequence[str]] = None,
        soc_step_pct: float = 5.0,
        cell_miles: float = DEFAULT_CELL_MILES,
        keep_per_cell: int = 1,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
        greedy_target_soc_pct: float = 80.0,
        greedy_trim_final_charge: bool = False,
        auto_widen: bool = True,
    ) -> TripComparison:
        """Run State-Space Dijkstra and the greedy heuristic on one trip.

        With ``auto_widen`` the corridor buffer is doubled (up to twice) when
        the optimizer finds no feasible plan, because real highways can stray
        further from the geodesic than the initial buffer.
        """
        accepted = tuple(connectors) if connectors is not None else vehicle.connectors
        optimizer = StateSpaceEVRouter(vehicle, self.road, soc_step_pct, min_reserve_soc_pct)
        greedy_router = GreedyEVRouter(
            vehicle,
            self.road,
            min_reserve_soc_pct,
            max(greedy_target_soc_pct, min_reserve_soc_pct + 1.0),
            greedy_trim_final_charge,
            soc_step_pct,
        )
        buffers = [float(buffer_miles)]
        if auto_widen:
            buffers += [float(buffer_miles) * 2.0, float(buffer_miles) * 4.0]
        tried: List[float] = []
        for buffer in buffers:
            tried.append(buffer)
            t0 = time.perf_counter()
            candidate_set = select_candidates(
                self.index, origin, destination, accepted, buffer, min_power_kw, networks,
                cell_miles, keep_per_cell, max_candidates,
            )
            t1 = time.perf_counter()
            optimal = optimizer.route(origin, destination, candidate_set.candidates, start_soc_pct, accepted)
            t2 = time.perf_counter()
            if optimal.feasible:
                break
        greedy = greedy_router.route(origin, destination, candidate_set.candidates, start_soc_pct, accepted)
        t3 = time.perf_counter()
        return TripComparison(
            optimal=optimal,
            greedy=greedy,
            candidate_set=candidate_set,
            optimal_runtime_ms=(t2 - t1) * 1000.0,
            greedy_runtime_ms=(t3 - t2) * 1000.0,
            corridor_query_ms=(t1 - t0) * 1000.0,
            buffers_tried=tuple(tried),
        )
