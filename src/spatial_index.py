"""Spatial indexes over charging stations: a custom 2-D KD-tree and a baseline.

Two classes with one interface:

* ``SpatialStationIndex`` (alias ``KDTreeStationIndex``) - a hand-written 2-D
  KD-tree over (latitude, longitude). Queries prune whole subtrees with
  *conservative* lat/lon bounding boxes and then apply the exact great-circle
  test from ``src.geo`` to the surviving points.
* ``LinearStationIndex`` - the straightforward alternative: apply the same
  exact test to every station, O(N) per query.

Because both use the same exact-distance functions, they must return identical
result sets; the KD-tree is only allowed to *skip* stations that a rigorous
bound proves are out of range. ``tests/test_spatial_index.py`` checks that
equality on the real dataset.

Scope: continental U.S. coordinates (no antimeridian / pole wrap-around).
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.geo import (
    EARTH_RADIUS_MILES,
    MILES_PER_DEG_LAT,
    GreatCircleSegment,
    haversine_miles,
    lat_halfwidth_deg,
    lon_halfwidth_deg,
)
from src.models import ChargingStation, Location

#: Tiny pad (degrees) added to pruning boxes so float rounding can never drop
#: a station that sits exactly on a query boundary.
_BOX_PAD_DEG: float = 1e-7
#: Corridor queries cut the route into pieces at most this long before boxing.
_CORRIDOR_PIECE_MILES: float = 25.0
#: Extra slack (miles) covering the bulge of a great-circle arc beyond the
#: lat/lon box of its endpoints (< 0.03 mi for a 25-mile piece below 50 N).
_CORRIDOR_BULGE_MILES: float = 0.25


def _validate_radius(radius_miles: float) -> None:
    if radius_miles is None or not math.isfinite(radius_miles) or radius_miles < 0:
        raise ValueError(f"radius/buffer must be a finite number >= 0, got {radius_miles!r}")


class LinearStationIndex:
    """Brute-force baseline: every query scans all N stations.

    Invariants: results contain exactly the stations whose exact great-circle
    distance satisfies the query; the index never mutates after construction.
    """

    def __init__(self, stations: Sequence[ChargingStation]) -> None:
        self._stations: Tuple[ChargingStation, ...] = tuple(stations)

    def __len__(self) -> int:
        return len(self._stations)

    @property
    def stations(self) -> Tuple[ChargingStation, ...]:
        return self._stations

    def query_radius(self, lat: float, lon: float, radius_miles: float) -> List[ChargingStation]:
        """All stations within ``radius_miles`` (inclusive) of a point. O(N)."""
        _validate_radius(radius_miles)
        return [s for s in self._stations if haversine_miles(lat, lon, s.lat, s.lon) <= radius_miles]

    def query_corridor(
        self, origin: Location, destination: Location, buffer_miles: float
    ) -> List[ChargingStation]:
        """All stations within ``buffer_miles`` of the origin-destination geodesic. O(N)."""
        _validate_radius(buffer_miles)
        segment = GreatCircleSegment(origin.lat, origin.lon, destination.lat, destination.lon)
        return [s for s in self._stations if segment.distance_miles(s.lat, s.lon) <= buffer_miles]

    def nearest_k(self, lat: float, lon: float, k: int) -> List[ChargingStation]:
        """The ``k`` nearest stations, ordered by (distance, station_id). O(N log N)."""
        if k < 0:
            raise ValueError("k must be >= 0")
        ranked = sorted(
            ((haversine_miles(lat, lon, s.lat, s.lon), s.station_id, i) for i, s in enumerate(self._stations))
        )
        return [self._stations[i] for _, _, i in ranked[:k]]


class SpatialStationIndex:
    """Custom 2-D KD-tree over station (latitude, longitude).

    Structure: a balanced binary tree built by median splits on the axis with
    the larger spread; leaves hold up to ``leaf_size`` stations. Nodes live in
    flat Python lists (no per-node objects) and points are stored in tree
    order so a leaf is a contiguous slice.

    Invariants:
        * every station appears in exactly one leaf;
        * for an internal node split on ``axis`` at ``value``, every point in
          the left subtree has ``coord[axis] <= value`` and every point in the
          right subtree has ``coord[axis] >= value``;
        * query results equal ``LinearStationIndex`` results exactly (pruning
          bounds are conservative; the final test is the same exact function).
    """

    def __init__(self, stations: Sequence[ChargingStation], leaf_size: int = 16) -> None:
        if leaf_size < 1:
            raise ValueError("leaf_size must be >= 1")
        self._stations: Tuple[ChargingStation, ...] = tuple(stations)
        self._leaf_size = leaf_size
        n = len(self._stations)
        lat = np.array([s.lat for s in self._stations], dtype=float)
        lon = np.array([s.lon for s in self._stations], dtype=float)
        # Node storage. Internal node: axis in {0, 1}; leaf: axis == -1 and
        # (left, right) hold the [start, end) slice into the ordered arrays.
        self._axis: List[int] = []
        self._split: List[float] = []
        self._left: List[int] = []
        self._right: List[int] = []
        order = np.arange(n)
        self._build(order, lat, lon, 0, n)
        self._order: List[int] = order.tolist()
        self._lat: List[float] = lat[order].tolist()
        self._lon: List[float] = lon[order].tolist()
        self._ids: List[int] = [self._stations[i].station_id for i in self._order]

    # ----- construction ---------------------------------------------------
    def _new_node(self) -> int:
        self._axis.append(-1)
        self._split.append(0.0)
        self._left.append(0)
        self._right.append(0)
        return len(self._axis) - 1

    def _build(self, order: np.ndarray, lat: np.ndarray, lon: np.ndarray, start: int, end: int) -> int:
        """Build the subtree for ``order[start:end]`` in place; return its node id."""
        node = self._new_node()
        count = end - start
        if count <= self._leaf_size:
            self._left[node], self._right[node] = start, end
            return node
        idx = order[start:end]
        lat_span = float(np.ptp(lat[idx]))
        lon_span = float(np.ptp(lon[idx]))
        axis = 0 if lat_span >= lon_span else 1
        keys = lat[idx] if axis == 0 else lon[idx]
        mid = count // 2
        part = np.argpartition(keys, mid)
        order[start:end] = idx[part]
        self._axis[node] = axis
        self._split[node] = float(keys[part[mid]])
        left = self._build(order, lat, lon, start, start + mid)
        right = self._build(order, lat, lon, start + mid, end)
        self._left[node], self._right[node] = left, right
        return node

    def __len__(self) -> int:
        return len(self._stations)

    @property
    def stations(self) -> Tuple[ChargingStation, ...]:
        return self._stations

    @property
    def node_count(self) -> int:
        return len(self._axis)

    def depth(self) -> int:
        """Height of the tree (1 for a single leaf, 0 if empty)."""
        if not self._stations:
            return 0
        best, stack = 0, [(0, 1)]
        while stack:
            node, level = stack.pop()
            if self._axis[node] == -1:
                best = max(best, level)
            else:
                stack.append((self._left[node], level + 1))
                stack.append((self._right[node], level + 1))
        return best

    # ----- box traversal --------------------------------------------------
    def _positions_in_box(
        self, lat_lo: float, lat_hi: float, lon_lo: float, lon_hi: float, out: List[int]
    ) -> None:
        """Append tree-order positions of all points inside a lat/lon box."""
        if not self._stations:
            return
        axis_l, split_l, left_l, right_l = self._axis, self._split, self._left, self._right
        lat_l, lon_l = self._lat, self._lon
        stack = [0]
        while stack:
            node = stack.pop()
            axis = axis_l[node]
            if axis == -1:
                for pos in range(left_l[node], right_l[node]):
                    if lat_lo <= lat_l[pos] <= lat_hi and lon_lo <= lon_l[pos] <= lon_hi:
                        out.append(pos)
                continue
            split = split_l[node]
            lo, hi = (lat_lo, lat_hi) if axis == 0 else (lon_lo, lon_hi)
            if lo <= split:
                stack.append(left_l[node])
            if hi >= split:
                stack.append(right_l[node])

    # ----- public queries -------------------------------------------------
    def query_radius(self, lat: float, lon: float, radius_miles: float) -> List[ChargingStation]:
        """All stations within ``radius_miles`` (inclusive) of a point.

        The spherical cap is enclosed in an exact lat/lon bounding box; only
        subtrees overlapping the box are visited, then each candidate gets the
        exact haversine test. O(sqrt(N) + m) node visits for m candidates.
        """
        _validate_radius(radius_miles)
        dlat = lat_halfwidth_deg(radius_miles) + _BOX_PAD_DEG
        dlon = lon_halfwidth_deg(lat, radius_miles) + _BOX_PAD_DEG
        positions: List[int] = []
        self._positions_in_box(lat - dlat, lat + dlat, lon - dlon, lon + dlon, positions)
        lat_l, lon_l, order, stations = self._lat, self._lon, self._order, self._stations
        return [
            stations[order[pos]]
            for pos in positions
            if haversine_miles(lat, lon, lat_l[pos], lon_l[pos]) <= radius_miles
        ]

    def query_corridor(
        self, origin: Location, destination: Location, buffer_miles: float
    ) -> List[ChargingStation]:
        """All stations within ``buffer_miles`` of the origin-destination geodesic.

        The route is cut into pieces of at most 25 miles. Each piece is
        enclosed in a lat/lon box padded by the buffer; the union of those
        boxes is a superset of the true corridor, so the exact
        point-to-segment test applied afterwards loses nothing.
        """
        _validate_radius(buffer_miles)
        segment = GreatCircleSegment(origin.lat, origin.lon, destination.lat, destination.lon)
        samples = segment.sample(_CORRIDOR_PIECE_MILES)
        if len(samples) == 1:
            samples = samples * 2
        pad_miles = buffer_miles + _CORRIDOR_BULGE_MILES
        dlat = lat_halfwidth_deg(pad_miles) + _BOX_PAD_DEG
        seen: set = set()
        for (lat1, lon1), (lat2, lon2) in zip(samples, samples[1:]):
            lat_lo, lat_hi = min(lat1, lat2), max(lat1, lat2)
            lon_lo, lon_hi = min(lon1, lon2), max(lon1, lon2)
            widest_lat = max(abs(lat_lo - dlat), abs(lat_hi + dlat))
            dlon = lon_halfwidth_deg(min(widest_lat, 89.0), pad_miles) + _BOX_PAD_DEG
            found: List[int] = []
            self._positions_in_box(lat_lo - dlat, lat_hi + dlat, lon_lo - dlon, lon_hi + dlon, found)
            seen.update(found)
        lat_l, lon_l, order, stations = self._lat, self._lon, self._order, self._stations
        distance = segment.distance_miles
        return [
            stations[order[pos]] for pos in seen if distance(lat_l[pos], lon_l[pos]) <= buffer_miles
        ]

    def nearest_k(self, lat: float, lon: float, k: int) -> List[ChargingStation]:
        """The ``k`` nearest stations, ordered by (distance, station_id).

        Depth-first branch-and-bound: a subtree is skipped when a rigorous
        lower bound on its distance (to the split parallel or meridian)
        already exceeds the current k-th best. Average O(log N + k).
        """
        if k < 0:
            raise ValueError("k must be >= 0")
        if k == 0 or not self._stations:
            return []
        cos_lat = math.cos(math.radians(lat))
        # Max-heap of the best k as (-distance, -station_id, position).
        best: List[Tuple[float, int, int]] = []
        axis_l, split_l, left_l, right_l = self._axis, self._split, self._left, self._right
        lat_l, lon_l, ids = self._lat, self._lon, self._ids
        stack: List[Tuple[float, int]] = [(0.0, 0)]
        while stack:
            bound, node = stack.pop()
            if len(best) == k and bound > -best[0][0]:
                continue
            axis = axis_l[node]
            if axis == -1:
                for pos in range(left_l[node], right_l[node]):
                    item = (-haversine_miles(lat, lon, lat_l[pos], lon_l[pos]), -ids[pos], pos)
                    if len(best) < k:
                        heapq.heappush(best, item)
                    elif item > best[0]:
                        heapq.heapreplace(best, item)
                continue
            split = split_l[node]
            if axis == 0:
                gap = MILES_PER_DEG_LAT * abs(lat - split)
                near, far = (left_l[node], right_l[node]) if lat <= split else (right_l[node], left_l[node])
            else:
                dlon = math.radians(min(abs(lon - split), 90.0))
                gap = EARTH_RADIUS_MILES * math.asin(min(1.0, cos_lat * math.sin(dlon)))
                near, far = (left_l[node], right_l[node]) if lon <= split else (right_l[node], left_l[node])
            # Push far first so the near child is explored first (LIFO).
            stack.append((max(bound, gap * (1.0 - 1e-12)), far))
            stack.append((bound, near))
        ranked = sorted((-d, -sid, pos) for d, sid, pos in best)
        return [self._stations[self._order[pos]] for _, _, pos in ranked]


#: Descriptive alias: the KD-tree *is* the project's ``SpatialStationIndex``.
KDTreeStationIndex = SpatialStationIndex


def build_index(stations: Sequence[ChargingStation], kind: str = "kdtree") -> "SpatialStationIndex | LinearStationIndex":
    """Factory: ``kind`` is ``"kdtree"`` or ``"linear"``."""
    if kind == "kdtree":
        return SpatialStationIndex(stations)
    if kind == "linear":
        return LinearStationIndex(stations)
    raise ValueError(f"unknown index kind {kind!r}")
