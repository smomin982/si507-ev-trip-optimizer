"""Corridor resilience analytics, geometry, the road model and the OSRM fallback."""

from __future__ import annotations

import math

import pytest

from src.cities import CITIES, SHOWCASE_CORRIDORS, city_names, get_city
from src.corridor_analysis import CorridorAnalyzer
from src.geo import GreatCircleSegment, haversine_miles, interpolate_great_circle, lon_halfwidth_deg
from src.models import get_vehicle
from src.routing_distance import (
    HighwayDistanceModel,
    OSRMClient,
    great_circle_path,
    route_geometry,
)
from src.spatial_index import SpatialStationIndex
from tests.helpers import IONIQ, ROAD, place, station


# ------------------------------------------------------------------ geometry
def test_haversine_known_distance_and_symmetry() -> None:
    aa, ny = get_city("Ann Arbor, MI"), get_city("New York, NY")
    d = haversine_miles(aa.lat, aa.lon, ny.lat, ny.lon)
    assert 505 < d < 525  # ~515 statute miles
    assert d == pytest.approx(haversine_miles(ny.lat, ny.lon, aa.lat, aa.lon))
    assert haversine_miles(aa.lat, aa.lon, aa.lat, aa.lon) == 0.0
    assert haversine_miles(0, 0, 0, 1) == pytest.approx(69.09, abs=0.05)  # one degree at the equator


def test_point_to_segment_distance_cases() -> None:
    seg = GreatCircleSegment(40.0, -100.0, 40.0, -98.0)
    mid_lat, mid_lon = interpolate_great_circle(40.0, -100.0, 40.0, -98.0, 0.5)
    assert seg.distance_miles(mid_lat, mid_lon) == pytest.approx(0.0, abs=1e-6)
    assert seg.along_track_miles(mid_lat, mid_lon) == pytest.approx(seg.length_miles / 2, abs=1e-6)
    # Beyond an endpoint the distance is to the endpoint, not to the infinite great circle.
    assert seg.distance_miles(40.0, -101.0) == pytest.approx(haversine_miles(40.0, -101.0, 40.0, -100.0))
    assert seg.along_track_miles(40.0, -101.0) == 0.0
    assert seg.along_track_miles(40.0, -97.0) == pytest.approx(seg.length_miles)
    # A point due north of the middle is about its latitude offset away.
    assert seg.distance_miles(mid_lat + 0.5, mid_lon) == pytest.approx(0.5 * 69.09, rel=0.01)
    degenerate = GreatCircleSegment(40.0, -100.0, 40.0, -100.0)
    assert degenerate.length_miles == 0.0
    assert degenerate.distance_miles(41.0, -100.0) == pytest.approx(69.09, abs=0.05)
    with pytest.raises(ValueError):
        seg.sample(0)


def test_longitude_halfwidth_grows_with_latitude() -> None:
    assert lon_halfwidth_deg(0.0, 69.09) == pytest.approx(1.0, abs=0.01)
    assert lon_halfwidth_deg(45.0, 69.09) > 1.4 * lon_halfwidth_deg(0.0, 69.09)
    assert lon_halfwidth_deg(89.9, 500.0) == 180.0


# ---------------------------------------------------------------- road model
def test_road_model_invariants_and_triangle_inequality() -> None:
    with pytest.raises(ValueError):
        HighwayDistanceModel(circuity=0.9)
    with pytest.raises(ValueError):
        HighwayDistanceModel(speed_mph=0.0)
    a, b, c = get_city("Chicago, IL"), get_city("St. Louis, MO"), get_city("Austin, TX")
    ab = ROAD.road_miles(a.lat, a.lon, b.lat, b.lon)
    bc = ROAD.road_miles(b.lat, b.lon, c.lat, c.lon)
    ac = ROAD.road_miles(a.lat, a.lon, c.lat, c.lon)
    assert ac <= ab + bc
    assert ab == pytest.approx(1.18 * haversine_miles(a.lat, a.lon, b.lat, b.lon))
    assert ROAD.drive_minutes(65.0) == 60.0


def test_city_catalog() -> None:
    assert len(CITIES) >= 40
    for required in ("Ann Arbor, MI", "Chicago, IL", "New York, NY", "Miami, FL", "Denver, CO",
                     "Los Angeles, CA", "Seattle, WA", "Austin, TX", "Bozeman, MT", "Salt Lake City, UT"):
        assert required in CITIES
    assert city_names() == sorted(city_names())
    assert all(24 <= c.lat <= 50 and -125 <= c.lon <= -66 for c in CITIES.values())
    assert all(o in CITIES and d in CITIES for o, d in SHOWCASE_CORRIDORS) and len(SHOWCASE_CORRIDORS) >= 5
    with pytest.raises(KeyError):
        get_city("Atlantis")


# ------------------------------------------------------------------ OSRM client
def _fake_payload(url: str, timeout: float) -> dict:
    return {
        "code": "Ok",
        "routes": [{
            "distance": 160934.4,  # 100 miles
            "duration": 5400.0,  # 90 minutes
            "geometry": {"coordinates": [[-100.0, 40.0], [-99.5, 40.1], [-99.0, 40.0]]},
        }],
    }


def test_osrm_client_parses_route_and_caches() -> None:
    calls = []

    def fetch(url: str, timeout: float) -> dict:
        calls.append(url)
        return _fake_payload(url, timeout)

    client = OSRMClient(fetch_json=fetch)
    points = [(40.0, -100.0), (40.0, -99.0)]
    route = client.route(points)
    assert route.distance_miles == pytest.approx(100.0)
    assert route.duration_minutes == pytest.approx(90.0)
    assert route.geometry[1] == (40.1, -99.5)  # converted from OSRM's lon,lat order
    assert client.route(points) is route and len(calls) == 1  # cached
    assert calls[0].endswith("/-100.00000,40.00000;-99.00000,40.00000?overview=full&geometries=geojson")


@pytest.mark.parametrize(
    "fetch",
    [
        lambda url, timeout: (_ for _ in ()).throw(TimeoutError("offline")),
        lambda url, timeout: {"code": "NoRoute", "routes": []},
        lambda url, timeout: {"unexpected": "shape"},
        lambda url, timeout: {"code": "Ok", "routes": [{"distance": "x"}]},
    ],
    ids=["network-error", "no-route", "bad-payload", "malformed-route"],
)
def test_osrm_failure_falls_back_to_great_circle(fetch) -> None:
    client = OSRMClient(fetch_json=fetch)
    points = [(40.0, -100.0), (40.0, -98.0), (41.0, -97.0)]
    assert client.route(points) is None
    path, source, osrm = route_geometry(points, client)
    assert source == "great-circle" and osrm is None
    assert path[0] == pytest.approx(points[0]) and path[-1] == pytest.approx(points[-1])
    assert len(path) > len(points)  # densified


def test_route_geometry_uses_osrm_when_available_and_offline_by_default() -> None:
    points = [(40.0, -100.0), (40.0, -99.0)]
    path, source, osrm = route_geometry(points, OSRMClient(fetch_json=_fake_payload))
    assert source == "osrm" and len(path) == 3 and osrm.distance_miles == pytest.approx(100.0)
    path, source, _ = route_geometry(points)  # no client -> never touches the network
    assert source == "great-circle"
    assert great_circle_path([]) == [] and great_circle_path([points[0]]) == [points[0]]


def test_default_osrm_fetch_is_blocked_in_tests_and_fails_gracefully() -> None:
    """With the network blocked (conftest), the real client must return None, not raise."""
    assert OSRMClient(timeout_s=1.0).route([(40.0, -100.0), (40.0, -99.0)]) is None


# -------------------------------------------------------- corridor resilience
def _analyzer(stations) -> CorridorAnalyzer:
    return CorridorAnalyzer(SpatialStationIndex(stations), ROAD)


def test_gaps_tile_the_route_and_largest_gap_is_found() -> None:
    stations = [station(1, 50, 0, 150), station(2, 80, 5, 350), station(3, 200, -3, 50)]
    origin, destination = place("O", 0), place("D", 300)
    report = _analyzer(stations).analyze(origin, destination, IONIQ, buffer_miles=20)
    assert [cs.station.station_id for cs in report.stations] == [1, 2, 3]
    assert report.gaps[0].start_mile == 0.0 and report.gaps[-1].end_mile == pytest.approx(report.route_miles)
    assert sum(g.length_miles for g in report.gaps) == pytest.approx(report.route_miles)
    for g1, g2 in zip(report.gaps, report.gaps[1:]):
        assert g1.end_mile == pytest.approx(g2.start_mile)
    largest = report.largest_gap
    assert (largest.from_label.startswith("S2"), largest.to_label.startswith("S3")) == (True, True)
    assert largest.length_miles == pytest.approx(1.18 * 120, rel=0.01)
    assert report.route_miles == pytest.approx(1.18 * 300, rel=0.001)
    assert report.stations_per_100_miles == pytest.approx(300 / report.route_miles)
    assert report.tier_counts == {"<50 kW": 0, "50-149 kW": 1, "150-249 kW": 1, "250-349 kW": 0, "350+ kW": 1}
    assert sum(sum(b.values()) for _, b in report.density_bins) == 3


def test_desert_is_flagged_when_gap_exceeds_hop_range() -> None:
    stations = [station(1, 60, 0, 150), station(2, 260, 0, 150)]  # 200 gc-mile hole
    report = _analyzer(stations).analyze(place("O", 0), place("D", 320), IONIQ, buffer_miles=10)
    assert report.hop_range_miles == pytest.approx(IONIQ.max_range_miles() * 0.8)
    assert [g.is_desert for g in report.gaps] == [False, True, False]
    assert len(report.deserts) == 1 and report.deserts[0].length_miles > report.hop_range_miles
    assert not report.traversable and report.min_hops is None
    assert report.single_points_of_failure == ()  # nothing left to break
    # The 236 road-mile hole is also too wide for a Rivian hopping 90% -> 10% (227 mi)...
    rivian = get_vehicle("R1T")
    assert not _analyzer(stations).analyze(place("O", 0), place("D", 320), rivian, buffer_miles=10).traversable
    # ...but not when it leaves each charger full (255 mi per hop).
    full = _analyzer(stations).analyze(place("O", 0), place("D", 320), rivian, buffer_miles=10, charge_to_pct=100)
    assert full.traversable and full.deserts == [] and full.min_hops == 3


def test_single_point_of_failure_detection() -> None:
    # Chain O -1- A -2- {B1,B2} -3- C -4- D : A and C are critical, the B twins are redundant.
    stations = [
        station(1, 120, 0, 150),  # A
        station(2, 240, 4, 150),  # B1
        station(3, 240, -4, 350),  # B2
        station(4, 360, 0, 150),  # C
    ]
    report = _analyzer(stations).analyze(place("O", 0), place("D", 480), IONIQ, buffer_miles=15)
    assert report.traversable and report.min_hops == 4
    assert {s.station_id for s in report.single_points_of_failure} == {1, 4}
    assert len(report.hop_path) == 3
    # Remove one twin: the survivor becomes critical too.
    report = _analyzer(stations[:2] + stations[3:]).analyze(place("O", 0), place("D", 480), IONIQ, buffer_miles=15)
    assert {s.station_id for s in report.single_points_of_failure} == {1, 2, 4}


def test_min_power_filter_creates_deserts_on_a_real_corridor(kd_index) -> None:
    analyzer = CorridorAnalyzer(kd_index, ROAD)
    a, b = get_city("Seattle, WA"), get_city("Bozeman, MT")
    everything = analyzer.analyze(a, b, IONIQ, buffer_miles=40)
    fast_only = analyzer.analyze(a, b, IONIQ, buffer_miles=40, min_power_kw=350)
    assert len(fast_only.stations) < len(everything.stations)
    assert all(cs.usable_power_kw >= 350 for cs in fast_only.stations)
    assert fast_only.largest_gap.length_miles >= everything.largest_gap.length_miles
    assert all(0.0 <= cs.mile_marker <= everything.route_miles + 1e-6 for cs in everything.stations)
    assert all(cs.offset_miles <= 40.0 + 1e-9 for cs in everything.stations)
    mile_markers = [cs.mile_marker for cs in everything.stations]
    assert mile_markers == sorted(mile_markers)


def test_analyzer_argument_validation() -> None:
    analyzer = _analyzer([station(1, 50, 0, 150)])
    with pytest.raises(ValueError):
        analyzer.analyze(place("O", 0), place("D", 100), IONIQ, bin_miles=0)
    with pytest.raises(ValueError):
        analyzer.hop_range_miles(IONIQ, charge_to_pct=10, reserve_pct=20)
    assert math.isclose(analyzer.hop_range_miles(IONIQ, 100, 0), IONIQ.max_range_miles())
