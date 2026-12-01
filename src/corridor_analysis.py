"""Charger-desert and corridor-resilience analytics (app Mode 2).

Given a corridor and a vehicle this module answers four questions:

1. How dense are chargers along the route, and how fast are they?
2. What is the largest gap between consecutive chargers?
3. Which gaps are *charger deserts* - longer than the vehicle can safely hop?
4. Which stations are *single points of failure* - remove that one station
   and the destination is no longer reachable?

Questions 1-3 project each station onto the route (1-D "mile marker").
Question 4 uses true pairwise road distances: a graph where two points are
connected when they are within one safe hop, searched with breadth-first
search. Stations come from ``SpatialStationIndex.query_corridor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.afdc_cleaning import POWER_TIERS, power_tier
from src.geo import GreatCircleSegment
from src.models import ChargingStation, EVVehicle, Location
from src.routing_distance import HighwayDistanceModel
from src.spatial_index import LinearStationIndex, SpatialStationIndex

StationIndex = Union[SpatialStationIndex, LinearStationIndex]


@dataclass(frozen=True)
class CorridorStation:
    """A station positioned relative to the route.

    ``mile_marker`` is the modelled road distance from the origin to the
    point of the route nearest the station; ``offset_miles`` is the
    great-circle distance from the station to the route.
    """

    station: ChargingStation
    mile_marker: float
    offset_miles: float
    usable_power_kw: float

    @property
    def tier(self) -> str:
        return power_tier(self.usable_power_kw)


@dataclass(frozen=True)
class CorridorGap:
    """A stretch of route with no charger between two consecutive points."""

    start_mile: float
    end_mile: float
    from_label: str
    to_label: str
    is_desert: bool

    @property
    def length_miles(self) -> float:
        return self.end_mile - self.start_mile


@dataclass(frozen=True)
class CorridorReport:
    """Everything Mode 2 displays for one corridor.

    Invariants:
        * ``stations`` are sorted by ``mile_marker`` within ``[0, route_miles]``;
        * ``gaps`` tile the route exactly: they are contiguous, start at 0 and
          end at ``route_miles``;
        * ``deserts`` are exactly the gaps longer than ``hop_range_miles``;
        * ``single_points_of_failure`` is empty when ``traversable`` is False
          (there is no connection left to break).
    """

    origin: Location
    destination: Location
    vehicle_name: str
    route_miles: float
    buffer_miles: float
    min_power_kw: float
    hop_range_miles: float
    stations: Tuple[CorridorStation, ...]
    gaps: Tuple[CorridorGap, ...]
    traversable: bool
    min_hops: Optional[int]
    hop_path: Tuple[ChargingStation, ...]
    single_points_of_failure: Tuple[ChargingStation, ...]
    bin_miles: float
    density_bins: Tuple[Tuple[float, Dict[str, int]], ...]

    @property
    def largest_gap(self) -> Optional[CorridorGap]:
        return max(self.gaps, key=lambda g: g.length_miles) if self.gaps else None

    @property
    def deserts(self) -> List[CorridorGap]:
        return [g for g in self.gaps if g.is_desert]

    @property
    def tier_counts(self) -> Dict[str, int]:
        counts = {tier: 0 for tier in POWER_TIERS}
        for cs in self.stations:
            counts[cs.tier] += 1
        return counts

    @property
    def stations_per_100_miles(self) -> float:
        return 100.0 * len(self.stations) / self.route_miles if self.route_miles > 0 else 0.0


def _bfs_path(adjacency: np.ndarray, source: int, target: int, removed: int = -1) -> Optional[List[int]]:
    """Fewest-hop path from source to target (optionally with one node removed)."""
    n = adjacency.shape[0]
    visited = np.zeros(n, dtype=bool)
    if removed >= 0:
        visited[removed] = True
    parent = np.full(n, -1, dtype=np.int64)
    visited[source] = True
    frontier = [source]
    while frontier and not visited[target]:
        next_frontier: List[int] = []
        for u in frontier:
            fresh = adjacency[u] & ~visited
            if fresh.any():
                idx = np.nonzero(fresh)[0]
                visited[idx] = True
                parent[idx] = u
                next_frontier.extend(idx.tolist())
        frontier = next_frontier
    if not visited[target]:
        return None
    path = [target]
    while path[-1] != source:
        path.append(int(parent[path[-1]]))
    path.reverse()
    return path


class CorridorAnalyzer:
    """Computes a ``CorridorReport`` using the spatial index for the corridor query."""

    def __init__(self, index: StationIndex, road: Optional[HighwayDistanceModel] = None) -> None:
        self.index = index
        self.road = road or HighwayDistanceModel()

    def hop_range_miles(self, vehicle: EVVehicle, charge_to_pct: float, reserve_pct: float) -> float:
        """Road miles covered between leaving at ``charge_to_pct`` and hitting the reserve."""
        if not 0.0 <= reserve_pct < charge_to_pct <= 100.0:
            raise ValueError("need 0 <= reserve_pct < charge_to_pct <= 100")
        return vehicle.max_range_miles() * (charge_to_pct - reserve_pct) / 100.0

    def analyze(
        self,
        origin: Location,
        destination: Location,
        vehicle: EVVehicle,
        buffer_miles: float = 30.0,
        min_power_kw: float = 0.0,
        connectors: Optional[Sequence[str]] = None,
        charge_to_pct: float = 90.0,
        reserve_pct: float = 10.0,
        bin_miles: float = 25.0,
    ) -> CorridorReport:
        """Analyze charger coverage along the origin-destination corridor."""
        if bin_miles <= 0:
            raise ValueError("bin_miles must be > 0")
        accepted = tuple(connectors) if connectors is not None else vehicle.connectors
        road = self.road
        segment = GreatCircleSegment(origin.lat, origin.lon, destination.lat, destination.lon)
        route_miles = road.circuity * segment.length_miles
        hop = self.hop_range_miles(vehicle, charge_to_pct, reserve_pct)

        placed: List[CorridorStation] = []
        for station in self.index.query_corridor(origin, destination, buffer_miles):
            power = station.usable_power_kw(accepted)
            if power <= 0.0 or power < min_power_kw:
                continue
            offset, along = segment.project(station.lat, station.lon)
            placed.append(CorridorStation(station, road.circuity * along, offset, power))
        placed.sort(key=lambda cs: (cs.mile_marker, cs.station.station_id))

        # 1-D gaps between consecutive mile markers (origin and destination included).
        markers: List[Tuple[float, str]] = [(0.0, origin.name)]
        markers += [(cs.mile_marker, cs.station.label) for cs in placed]
        markers.append((route_miles, destination.name))
        gaps: List[CorridorGap] = []
        for (m1, label1), (m2, label2) in zip(markers, markers[1:]):
            if m2 - m1 > 1e-9:
                gaps.append(CorridorGap(m1, m2, label1, label2, (m2 - m1) > hop + 1e-9))
        if not gaps:
            gaps.append(CorridorGap(0.0, route_miles, origin.name, destination.name, route_miles > hop + 1e-9))

        # Reachability graph on true pairwise distances: node 0 = origin,
        # 1..n = stations, n+1 = destination.
        n = len(placed)
        lats = np.array([origin.lat] + [cs.station.lat for cs in placed] + [destination.lat])
        lons = np.array([origin.lon] + [cs.station.lon for cs in placed] + [destination.lon])
        adjacency = road.road_miles_matrix(lats, lons) <= hop + 1e-9
        np.fill_diagonal(adjacency, False)
        path = _bfs_path(adjacency, 0, n + 1)
        spof: List[ChargingStation] = []
        hop_path: List[ChargingStation] = []
        if path is not None:
            for node in path[1:-1]:
                hop_path.append(placed[node - 1].station)
                # A station is a single point of failure iff it lies on every
                # origin->destination path; it must then lie on this one too.
                if _bfs_path(adjacency, 0, n + 1, removed=node) is None:
                    spof.append(placed[node - 1].station)

        bins: List[Tuple[float, Dict[str, int]]] = []
        bin_count = max(1, int(np.ceil(route_miles / bin_miles)))
        for b in range(bin_count):
            bins.append((b * bin_miles, {tier: 0 for tier in POWER_TIERS}))
        for cs in placed:
            b = min(bin_count - 1, int(cs.mile_marker // bin_miles))
            bins[b][1][cs.tier] += 1

        return CorridorReport(
            origin=origin,
            destination=destination,
            vehicle_name=vehicle.name,
            route_miles=route_miles,
            buffer_miles=float(buffer_miles),
            min_power_kw=float(min_power_kw),
            hop_range_miles=hop,
            stations=tuple(placed),
            gaps=tuple(gaps),
            traversable=path is not None,
            min_hops=(len(path) - 1) if path is not None else None,
            hop_path=tuple(hop_path),
            single_points_of_failure=tuple(spof),
            bin_miles=float(bin_miles),
            density_bins=tuple(bins),
        )
