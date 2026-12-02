"""Headless smoke tests of the Streamlit app and the chart builders.

``streamlit.testing`` runs ``app.py`` in-process (no browser, no server, no
network), which is enough to prove every mode renders without an exception
on the committed dataset.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src import charts, ui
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


def _page_text(app) -> str:
    return "\n".join(str(m.value) for m in app.markdown)


def test_app_trip_optimizer_renders() -> None:
    app = _run_app("Trip optimizer")
    assert app.title[0].value == "Ann Arbor, MI to New York, NY"
    text = _page_text(app)
    assert "The optimizer arrives 33 min sooner." in text
    assert 'class="ev-compare"' in text and "Arrives" in text
    assert "compatible chargers lie within 30 miles" in text
    # Chicago -> Austin in a Nissan Leaf: the correctness win must be stated in words.
    app.sidebar.selectbox(key="m1_preset").set_value("Chicago, IL → Austin, TX")
    app.sidebar.selectbox(key="m1_vehicle").set_value("Nissan Leaf (40 kWh)")
    app.run()
    assert not app.exception, app.exception
    text = _page_text(app)
    assert "Greedy strands the car." in text and "Stranded" in text
    assert "the corridor was widened to 120 miles" in text


def test_app_charger_deserts_renders() -> None:
    app = _run_app("Charger deserts")
    labels = [m.label for m in app.metric]
    assert "Largest gap" in labels and "Charger deserts" in labels
    assert "cannot be crossed" in _page_text(app)  # Seattle -> Bozeman, Bolt, 30-mile corridor
    app.sidebar.selectbox(key="m2_minkw").set_value("350 kW or more")
    app.sidebar.slider(key="m2_buffer").set_value(100)
    app.run()
    assert not app.exception, app.exception


def test_app_trade_off_lab_renders() -> None:
    app = _run_app("Trade-off lab")
    text = _page_text(app)
    assert "Leave at 65%, after 10 minutes on the charger." in text
    assert "times faster than a linear scan" in text
    assert "Trips only the optimizer finished" in [m.label for m in app.metric]


# -------------------------------------------------------------- visual identity
def test_verdict_states_the_result_in_plain_words(denver_trip) -> None:
    headline, explanation, bad = ui.verdict(denver_trip.optimal, denver_trip.greedy)
    assert headline == "The optimizer arrives 1 h 17 min sooner."
    assert "250 and 350 kW chargers where greedy uses 50 and 62 kW" in explanation
    assert "never charging past 75%" in explanation and "3.5 extra miles" in explanation
    assert bad is False


def test_verdict_covers_stranded_tie_and_no_route() -> None:
    from src.router import GreedyEVRouter, StateSpaceEVRouter
    from tests.helpers import dead_end_corridor, place

    sc = dead_end_corridor()
    optimal = StateSpaceEVRouter(sc.vehicle, sc.road).route(sc.origin, sc.destination, sc.stations, 90.0)
    greedy = GreedyEVRouter(sc.vehicle, sc.road).route(sc.origin, sc.destination, sc.stations, 90.0)
    headline, explanation, bad = ui.verdict(optimal, greedy)
    assert headline.startswith("Greedy strands the car. The optimizer arrives in") and not bad
    assert "S2 (350 kW)" in explanation
    table = ui.comparison_table_html([("Optimal", "#2a78d6", optimal, 1.0), ("Greedy", "#eb6834", greedy, 0.1)])
    assert table.count("<tr>") == 3 and "&#10005; Stranded" in table and "&#10003; Arrives" in table
    # A trip short enough to need no charging is a tie.
    short = (StateSpaceEVRouter(sc.vehicle, sc.road).route(sc.origin, place("Near", 60), sc.stations, 90.0),
             GreedyEVRouter(sc.vehicle, sc.road).route(sc.origin, place("Near", 60), sc.stations, 90.0))
    assert ui.verdict(*short)[0] == "Both plans take the same time on this trip."
    # No chargers at all and a destination out of range: neither planner has a route.
    none = (StateSpaceEVRouter(sc.vehicle, sc.road).route(sc.origin, sc.destination, [], 90.0),
            GreedyEVRouter(sc.vehicle, sc.road).route(sc.origin, sc.destination, [], 90.0))
    headline, _, bad = ui.verdict(*none)
    assert headline == "No route keeps this car above its reserve." and bad
    assert "No route" in ui.comparison_table_html([("Optimal", "#000", none[0], 0.0)])


def test_html_builders_escape_untrusted_text() -> None:
    """Station and city names come from an external dataset, so they must never be injected as markup."""
    assert "<script>" not in ui.section_html("<script>alert(1)</script>", "a < b")
    assert "&lt;script&gt;" in ui.section_html("<script>alert(1)</script>")
    assert "&amp;" in ui.sign_html("Tom & Jerry", "x") and "&lt;" in ui.note_html("<b>") and "&lt;" in ui.lede_html("<i>")
    assert "\n    " not in ui.section_html("Title", "Note"), "indented HTML would render as a Markdown code block"


def test_stylesheet_and_theme_config_agree() -> None:
    """The colours named in src/ui.py are the ones the Streamlit theme file uses."""
    config = (Path(APP).parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert f'primaryColor = "{ui.SIGN_GREEN}"' in config and f'backgroundColor = "{ui.PAPER}"' in config
    assert f'textColor = "{ui.INK}"' in config and f'primaryColor = "{ui.SIGN_YELLOW}"' in config
    assert 'base = "light"' in config and "Overpass" in config
    assert charts.LIGHT.surface == ui.PAPER and charts.LIGHT.text == ui.INK
    assert ui.APP_CSS.count("{") == ui.APP_CSS.count("}")


def test_strip_map_places_every_stop(denver_trip) -> None:
    figure = charts.strip_map(denver_trip.optimal, denver_trip.greedy, charts.LIGHT)
    stops = [t for t in figure.data if t.name and t.name.startswith("Charger ")]
    assert sum(len(t.x) for t in stops) == denver_trip.optimal.num_stops + denver_trip.greedy.num_stops
    assert all(0 < x < denver_trip.greedy.total_distance_miles + 10 for t in stops for x in t.x)
