"""KD-tree correctness: it must return exactly what the brute-force scan returns."""

from __future__ import annotations

import math
import random
from typing import List

import pytest

from src.cities import CITIES, get_city
from src.geo import GreatCircleSegment, haversine_miles, lat_halfwidth_deg
from src.models import ChargingStation, Location
from src.spatial_index import LinearStationIndex, SpatialStationIndex, build_index
from tests.helpers import station


def ids(stations: List[ChargingStation]) -> set:
    return {s.station_id for s in stations}


# ------------------------------------------------------------- real-data equality
def test_radius_queries_match_linear_scan_on_real_data(kd_index, linear_index, real_stations) -> None:
    rng = random.Random(1)
    non_empty = 0
    for _ in range(150):
        anchor = rng.choice(real_stations)
        lat = anchor.lat + rng.uniform(-0.5, 0.5)
        lon = anchor.lon + rng.uniform(-0.5, 0.5)
        radius = rng.choice([0.5, 2, 10, 25, 60, 150])
        expected = linear_index.query_radius(lat, lon, radius)
        got = kd_index.query_radius(lat, lon, radius)
        assert ids(got) == ids(expected)
        assert len(got) == len(expected)  # no duplicates
        non_empty += bool(expected)
    assert non_empty >= 80, "most queries should have something to compare"


def test_corridor_queries_match_linear_scan_on_real_data(kd_index, linear_index) -> None:
    rng = random.Random(2)
    names = sorted(CITIES)
    total = 0
    for _ in range(40):
        a, b = rng.sample(names, 2)
        buffer = rng.choice([0, 5, 15, 30, 75])
        expected = linear_index.query_corridor(CITIES[a], CITIES[b], buffer)
        got = kd_index.query_corridor(CITIES[a], CITIES[b], buffer)
        assert ids(got) == ids(expected), f"{a} -> {b} buffer {buffer}"
        assert len(got) == len(expected)
        total += len(expected)
    assert total > 5000


def test_nearest_k_matches_linear_scan_on_real_data(kd_index, linear_index, real_stations) -> None:
    rng = random.Random(3)
    for _ in range(60):
        lat, lon = rng.uniform(25, 49), rng.uniform(-124, -67)
        k = rng.choice([1, 3, 10, 40])
        expected = [s.station_id for s in linear_index.nearest_k(lat, lon, k)]
        got = [s.station_id for s in kd_index.nearest_k(lat, lon, k)]
        assert got == expected  # same stations in the same (distance, id) order


def test_corridor_membership_is_distance_to_segment_not_to_infinite_line(kd_index) -> None:
    """Stations beyond the endpoints must be excluded even if they lie 'on the line'."""
    a, b = get_city("Ann Arbor, MI"), get_city("Cleveland, OH")
    segment = GreatCircleSegment(a.lat, a.lon, b.lat, b.lon)
    found = kd_index.query_corridor(a, b, 20)
    assert found
    assert all(segment.distance_miles(s.lat, s.lon) <= 20 for s in found)
    assert all(min(haversine_miles(s.lat, s.lon, a.lat, a.lon), haversine_miles(s.lat, s.lon, b.lat, b.lon)) <= segment.length_miles + 20 for s in found)


# --------------------------------------------------------- discriminating variant
class FlatEarthKDTree(SpatialStationIndex):
    """Plausible bug: the pruning box ignores that longitude degrees shrink with latitude."""

    def query_radius(self, lat: float, lon: float, radius_miles: float):
        d = lat_halfwidth_deg(radius_miles)
        positions: List[int] = []
        self._positions_in_box(lat - d, lat + d, lon - d, lon + d, positions)
        return [
            self._stations[self._order[p]]
            for p in positions
            if haversine_miles(lat, lon, self._lat[p], self._lon[p]) <= radius_miles
        ]


def test_equality_check_catches_a_flat_earth_kd_tree(real_stations, linear_index) -> None:
    """The real-data equality test is strong enough to expose a projection bug."""
    broken = FlatEarthKDTree(real_stations)
    seattle = get_city("Seattle, WA")
    expected = ids(linear_index.query_radius(seattle.lat, seattle.lon, 60))
    got = ids(broken.query_radius(seattle.lat, seattle.lon, 60))
    assert got < expected, "the flat-earth tree should silently miss east/west stations"


# ------------------------------------------------------------------- edge cases
@pytest.mark.parametrize("kind", ["kdtree", "linear"])
def test_empty_index(kind: str) -> None:
    index = build_index([], kind)
    assert len(index) == 0
    assert index.query_radius(40, -100, 50) == []
    assert index.query_corridor(Location("a", 40, -100), Location("b", 41, -99), 50) == []
    assert index.nearest_k(40, -100, 3) == []


@pytest.mark.parametrize("kind", ["kdtree", "linear"])
def test_radius_zero_returns_only_exact_coordinate_matches(kind: str) -> None:
    stations = [station(1, 0, 0, 50), station(2, 0.5, 0, 50), station(3, 10, 0, 50)]
    index = build_index(stations, kind)
    assert ids(index.query_radius(stations[0].lat, stations[0].lon, 0.0)) == {1}
    assert index.query_radius(stations[0].lat + 0.2, stations[0].lon, 0.0) == []


@pytest.mark.parametrize("kind", ["kdtree", "linear"])
def test_empty_result_far_from_all_stations(kind: str) -> None:
    index = build_index([station(i, i * 5.0, 0, 50) for i in range(1, 30)], kind)
    assert index.query_radius(25.0, -70.0, 100.0) == []


@pytest.mark.parametrize("leaf_size", [1, 2, 16])
def test_duplicate_coordinates_are_all_returned(leaf_size: int) -> None:
    """Co-located stations (same site, different networks) must not be lost or loop forever."""
    dupes = [station(i, 100, 0, 150) for i in range(1, 41)]
    others = [station(100 + i, i * 7.0, 3, 50) for i in range(30)]
    kd = SpatialStationIndex(dupes + others, leaf_size=leaf_size)
    lin = LinearStationIndex(dupes + others)
    lat, lon = dupes[0].lat, dupes[0].lon
    assert ids(kd.query_radius(lat, lon, 0.0)) == {s.station_id for s in dupes}
    assert ids(kd.query_radius(lat, lon, 10.0)) == ids(lin.query_radius(lat, lon, 10.0))
    assert [s.station_id for s in kd.nearest_k(lat, lon, 5)] == [1, 2, 3, 4, 5]  # ties -> lowest id
    assert [s.station_id for s in kd.nearest_k(lat, lon, 45)] == [s.station_id for s in lin.nearest_k(lat, lon, 45)]


def test_boundary_station_is_included_inclusive_radius() -> None:
    a, b = station(1, 0, 0, 50), station(2, 30, 0, 50)
    exact = haversine_miles(a.lat, a.lon, b.lat, b.lon)
    for index in (SpatialStationIndex([a, b]), LinearStationIndex([a, b])):
        assert ids(index.query_radius(a.lat, a.lon, exact)) == {1, 2}
        assert ids(index.query_radius(a.lat, a.lon, exact * (1 - 1e-12))) == {1}


@pytest.mark.parametrize("kind", ["kdtree", "linear"])
def test_invalid_arguments_raise(kind: str) -> None:
    index = build_index([station(1, 0, 0, 50)], kind)
    with pytest.raises(ValueError):
        index.query_radius(40, -100, -1)
    with pytest.raises(ValueError):
        index.query_radius(40, -100, math.nan)
    with pytest.raises(ValueError):
        index.query_corridor(Location("a", 40, -100), Location("b", 41, -99), -5)
    with pytest.raises(ValueError):
        index.nearest_k(40, -100, -1)


def test_k_larger_than_n_and_k_zero() -> None:
    stations = [station(i, i * 3.0, 0, 50) for i in range(1, 6)]
    kd = SpatialStationIndex(stations)
    assert len(kd.nearest_k(39, -100, 99)) == 5
    assert kd.nearest_k(39, -100, 0) == []


def test_degenerate_corridor_equals_radius_query(kd_index, linear_index) -> None:
    """Origin == destination: the corridor is a disc."""
    city = get_city("Denver, CO")
    corridor = ids(kd_index.query_corridor(city, city, 15))
    assert corridor == ids(linear_index.query_radius(city.lat, city.lon, 15))
    assert corridor


# ---------------------------------------------------------------- tree structure
def test_tree_is_balanced_and_partitions_every_station(real_stations) -> None:
    kd = SpatialStationIndex(real_stations, leaf_size=16)
    n = len(real_stations)
    assert sorted(kd._order) == list(range(n)), "every station appears in exactly one leaf slot"
    assert kd.depth() <= math.ceil(math.log2(n / 16)) + 2
    # Split invariant on every internal node.
    stack = [0]
    while stack:
        node = stack.pop()
        axis = kd._axis[node]
        if axis == -1:
            continue
        coords = kd._lat if axis == 0 else kd._lon

        def span(child: int):
            lo, hi, todo = math.inf, -math.inf, [child]
            while todo:
                c = todo.pop()
                if kd._axis[c] == -1:
                    part = coords[kd._left[c]:kd._right[c]]
                    lo, hi = min(lo, min(part)), max(hi, max(part))
                else:
                    todo += [kd._left[c], kd._right[c]]
            return lo, hi

        if node < 64:  # checking the top of the tree keeps this test fast
            assert span(kd._left[node])[1] <= kd._split[node] <= span(kd._right[node])[0]
        stack += [kd._left[node], kd._right[node]]


def test_invalid_leaf_size_and_kind() -> None:
    with pytest.raises(ValueError):
        SpatialStationIndex([], leaf_size=0)
    with pytest.raises(ValueError):
        build_index([], "quadtree")
