"""Headless smoke tests of the Streamlit app and the chart builders.

``streamlit.testing`` runs ``app.py`` in-process (no browser, no server, no
network), which is enough to prove every mode renders without an exception
on the committed dataset.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src import charts
from src.cities import get_city
from src.corridor_analysis import CorridorAnalyzer
from src.models import get_vehicle
from src.tradeoff import departure_soc_sweep, nearby_alternatives
from src.trip_planner import TripPlanner
from tests.helpers import ROAD

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def denver_trip(kd_index):
    return TripPlanner(kd_index, ROAD).compare(
        get_city("Denver, CO"), get_city("Salt Lake City, UT"), get_vehicle("Ioniq 5")
    )


# ----------------------------------------------------------------- trade-offs
def test_departure_sweep_minimum_is_the_optimal_plan(denver_trip) -> None:
    """Re-optimizing downstream from each departure SoC can never beat the optimal trip."""
    trip, vehicle = denver_trip.optimal, get_vehicle("Ioniq 5")
    for stop_index, leg in enumerate(trip.stops):
        sweep = departure_soc_sweep(trip, stop_index, vehicle, ROAD, denver_trip.candidate_set.candidates)
        feasible = [p for p in sweep if p.total_minutes is not None]
        assert len(feasible) >= 3
        assert min(p.total_minutes for p in feasible) == pytest.approx(trip.total_minutes, abs=1e-6)
        chosen = next(p for p in sweep if abs(p.depart_soc_pct - leg.charge_to_soc_pct) < 1e-9)
        assert chosen.total_minutes == pytest.approx(trip.total_minutes, abs=1e-6)
        assert chosen.charge_here_minutes == pytest.approx(leg.charge_minutes, abs=1e-9)
        assert all(p.depart_soc_pct >= leg.arrive_soc_pct - 1e-9 for p in sweep)
        charge_times = [p.charge_here_minutes for p in sweep]
        assert charge_times == sorted(charge_times)
    with pytest.raises(IndexError):
        departure_soc_sweep(trip, 99, vehicle, ROAD, denver_trip.candidate_set.candidates)


def test_nearby_alternatives_reproduce_the_chosen_stop(denver_trip, kd_index) -> None:
    trip, vehicle = denver_trip.optimal, get_vehicle("Ioniq 5")
    leg = trip.stops[0]
    next_leg = trip.legs[trip.legs.index(leg) + 1]
    rows = nearby_alternatives(trip, 0, vehicle, ROAD, kd_index, radius_miles=30.0)
    chosen = [r for r in rows if r.is_chosen]
    assert len(chosen) == 1 and chosen[0].feasible
    assert chosen[0].delta_vs_chosen_minutes == 0.0 and chosen[0].extra_miles == pytest.approx(0.0, abs=1e-9)
    assert chosen[0].depart_soc_pct == pytest.approx(leg.charge_to_soc_pct, abs=1e-6)
    assert chosen[0].charge_minutes == pytest.approx(leg.charge_minutes, abs=1e-6)
    assert chosen[0].drive_minutes == pytest.approx(leg.drive_minutes + next_leg.drive_minutes)
    assert len(rows) > 1
    feasible = [r for r in rows if r.feasible]
    assert [r.stop_minutes for r in feasible] == sorted(r.stop_minutes for r in feasible)
    assert all(r.reason for r in rows if not r.feasible)
    assert all(r.station.usable_power_kw(vehicle.connectors) > 0 for r in rows)


# --------------------------------------------------------------------- charts
@pytest.mark.parametrize("pal", [charts.LIGHT, charts.DARK], ids=["light", "dark"])
def test_every_chart_builds(denver_trip, kd_index, pal) -> None:
    trip, greedy, vehicle = denver_trip.optimal, denver_trip.greedy, get_vehicle("Ioniq 5")
    figure = charts.trip_map(trip, greedy, pal, candidates=denver_trip.candidate_set.candidates)
    names = [t.name for t in figure.data if t.name]
    assert "State-Space Dijkstra" in names and "Greedy heuristic" in names
    assert any(n.startswith("Stop: ") for n in names)
    soc = charts.soc_profile_chart(trip, greedy, vehicle, pal)
    assert len(soc.data) == 2 and max(soc.data[1].y) <= 100
    assert len(charts.time_breakdown_chart(trip, greedy, pal).data) == 3
    report = CorridorAnalyzer(kd_index, ROAD).analyze(trip.origin, trip.destination, get_vehicle("Bolt"), min_power_kw=150)
    for build in (charts.corridor_map, charts.density_chart, charts.power_histogram, charts.gap_chart):
        assert build(report, pal).data
    sweep = departure_soc_sweep(trip, 0, vehicle, ROAD, denver_trip.candidate_set.candidates)
    assert charts.departure_sweep_chart(sweep, trip.stops[0].charge_to_soc_pct, pal).data
    leg = trip.stops[0]
    assert charts.charge_curve_chart(vehicle, leg.charger_power_kw, leg.arrive_soc_pct, leg.charge_to_soc_pct, pal).data
    alternatives = nearby_alternatives(trip, 0, vehicle, ROAD, kd_index)
    assert len(charts.alternatives_chart(alternatives, pal).data) == 3
    rows = [{"n": 500, "radius_kd_us": 4.0, "radius_linear_us": 200.0, "radius_numpy_linear_us": 9.0,
             "corridor_kd_us": 200.0, "corridor_linear_us": 760.0},
            {"n": 5000, "radius_kd_us": 17.0, "radius_linear_us": 2100.0, "radius_numpy_linear_us": 55.0,
             "corridor_kd_us": 670.0, "corridor_linear_us": 7800.0}]
    assert len(charts.index_scaling_chart(rows, "radius", pal).data) == 3
    assert len(charts.index_scaling_chart(rows, "corridor", pal).data) == 2
    with pytest.raises(ValueError):
        charts.index_scaling_chart(rows, "nearest", pal)
    saved = [{"corridor": "A -> B", "vehicle": "Car (1 kWh)", "saved_vs_greedy_min": 12.0, "optimal_min": 100.0, "greedy_min": 112.0},
             {"corridor": "A -> C", "vehicle": "Car (1 kWh)", "saved_vs_greedy_min": None, "optimal_min": 90.0, "greedy_min": None}]
    assert len(charts.savings_chart(saved, pal).data[0].x) == 1


def test_tier_palette_is_ordered_and_distinct() -> None:
    for pal in (charts.LIGHT, charts.DARK):
        assert len(set(pal.tiers)) == 5
        assert pal.optimal != pal.greedy
        assert pal.tier_color("350+ kW") == pal.tiers[-1]


# ------------------------------------------------------------------- app modes
def _run_app(mode: str):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    app.sidebar.radio(key="mode").set_value(mode)
    app.run()
    assert not app.exception, app.exception
    return app


def test_app_mode_1_trip_optimizer_renders() -> None:
    app = _run_app("1 · Trip Optimizer")
    labels = [m.label for m in app.metric]
    assert "Time saved by the optimizer" in labels and "Total time" in labels
    assert any("Ann Arbor, MI → New York, NY" in h.value for h in app.subheader)
    # Change the vehicle to the Leaf on Chicago -> Austin: the correctness win must show.
    app.sidebar.selectbox(key="m1_preset").set_value("Chicago, IL → Austin, TX")
    app.sidebar.selectbox(key="m1_vehicle").set_value("Nissan Leaf (40 kWh)")
    app.run()
    assert not app.exception, app.exception
    assert any("Stranded" in e.value for e in app.error)
    assert "Correctness win" in [m.label for m in app.metric]


def test_app_mode_2_charger_deserts_renders() -> None:
    app = _run_app("2 · Charger Deserts")
    labels = [m.label for m in app.metric]
    assert "Largest gap" in labels and "Single points of failure" in labels
    app.sidebar.selectbox(key="m2_minkw").set_value("≥ 350 kW")
    app.run()
    assert not app.exception, app.exception


def test_app_mode_3_lab_renders() -> None:
    app = _run_app("3 · Trade-Off & DS&A Lab")
    labels = [m.label for m in app.metric]
    assert "Optimizer leaves at" in labels
    assert "Trips benchmarked" in labels and "Result sets identical" in labels
