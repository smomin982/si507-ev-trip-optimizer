"""Streamlit front end: EV Cross-Country Trip & Fast-Charger Optimizer.

Run with:  streamlit run app.py

Three exploration modes, all on the committed real AFDC dataset (no network
needed unless the optional live OSRM road geometry is switched on):

1. Trip optimizer   - State-Space Dijkstra vs greedy for one trip.
2. Charger deserts  - corridor coverage, gaps and single points of failure.
3. Trade-off lab    - why a stop was chosen, plus live benchmarks.

Visual identity (colours, type, stylesheet) lives in ``src/ui.py`` and
``.streamlit/config.toml``; figures are built in ``src/charts.py``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src import charts, ui
from src.benchmarks import RESULTS_PATH, benchmark_spatial_index
from src.cities import CITIES, SHOWCASE_CORRIDORS, city_names
from src.corridor_analysis import CorridorAnalyzer, CorridorReport
from src.data_loader import load_metadata, load_stations, summarize
from src.models import (
    CCS,
    CHADEMO,
    CONNECTOR_LABELS,
    NACS,
    PRESET_VEHICLES,
    ChargingStation,
    EVVehicle,
    Location,
    TripItinerary,
    format_minutes,
)
from src.routing_distance import (
    DEFAULT_CIRCUITY,
    DEFAULT_SPEED_MPH,
    HighwayDistanceModel,
    OSRMClient,
    route_geometry,
)
from src.spatial_index import SpatialStationIndex
from src.tradeoff import departure_soc_sweep, nearby_alternatives
from src.trip_planner import TripComparison, TripPlanner

st.set_page_config(page_title="EV Trip Optimizer", page_icon="⚡", layout="wide")
st.markdown(ui.APP_CSS, unsafe_allow_html=True)

PALETTE = charts.LIGHT  # the app ships one fixed light theme (.streamlit/config.toml)
CUSTOM = "Custom latitude and longitude"
CONNECTOR_CHOICES: Dict[str, Optional[Tuple[str, ...]]] = {
    "Vehicle default": None,
    "CCS only": (CCS,),
    "NACS (Tesla) only": (NACS,),
    "CCS and NACS (with adapter)": (CCS, NACS),
    "CHAdeMO only": (CHADEMO,),
}
MIN_POWER_CHOICES: Dict[str, float] = {
    "All DC fast chargers": 0.0, "50 kW or more": 50.0, "150 kW or more": 150.0, "250 kW or more": 250.0,
    "350 kW or more": 350.0,
}
VEHICLES: Dict[str, EVVehicle] = {v.name: v for v in PRESET_VEHICLES}


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Loading 15,995 real charging stations")
def get_stations() -> List[ChargingStation]:
    return load_stations()


@st.cache_resource(show_spinner="Building the KD-tree")
def get_index() -> SpatialStationIndex:
    return SpatialStationIndex(get_stations())


@st.cache_resource
def get_osrm() -> OSRMClient:
    return OSRMClient(timeout_s=8.0)


@st.cache_resource(max_entries=64, show_spinner=False)
def run_comparison(
    origin: Location, destination: Location, vehicle_name: str, start_soc: float, reserve: float,
    connectors: Optional[Tuple[str, ...]], buffer_miles: float, min_power_kw: float, networks: Tuple[str, ...],
    trim: bool, circuity: float, speed: float,
) -> TripComparison:
    planner = TripPlanner(get_index(), HighwayDistanceModel(circuity, speed))
    return planner.compare(
        origin, destination, VEHICLES[vehicle_name], start_soc, reserve, connectors, buffer_miles,
        min_power_kw, list(networks) or None, greedy_trim_final_charge=trim,
    )


@st.cache_resource(max_entries=64, show_spinner=False)
def run_corridor_report(
    origin: Location, destination: Location, vehicle_name: str, buffer_miles: float, min_power_kw: float,
    connectors: Optional[Tuple[str, ...]], charge_to: float, reserve: float, circuity: float, speed: float,
) -> CorridorReport:
    analyzer = CorridorAnalyzer(get_index(), HighwayDistanceModel(circuity, speed))
    return analyzer.analyze(origin, destination, VEHICLES[vehicle_name], buffer_miles, min_power_kw, connectors,
                            charge_to, reserve)


@st.cache_resource(max_entries=64, show_spinner=False)
def run_sweep(_result: TripComparison, trip_key: str, stop_index: int, vehicle_name: str, circuity: float,
              speed: float) -> List[Any]:
    """Departure-charge sweep for one stop. ``_result`` is not hashed, so ``trip_key`` identifies the trip."""
    return departure_soc_sweep(_result.optimal, stop_index, VEHICLES[vehicle_name],
                               HighwayDistanceModel(circuity, speed), _result.candidate_set.candidates)


@st.cache_data(show_spinner=False)
def load_benchmark_results() -> Optional[Dict[str, Any]]:
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------- small helpers
def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def section(title: str, note: Optional[str] = None) -> None:
    html(ui.section_html(title, note))


def show(fig: Any, key: str) -> None:
    # scrollZoom off: scrolling the page must not zoom a map the cursor happens to cross.
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False, "scrollZoom": False})


def table(rows: List[Dict[str, Any]]) -> None:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def endpoint_picker(label: str, default_city: str, key: str) -> Location:
    names = city_names() + [CUSTOM]
    choice = st.selectbox(label, names, index=names.index(default_city), key=f"{key}_city")
    if choice != CUSTOM:
        return CITIES[choice]
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude", 24.0, 50.0, 42.2808, format="%.4f", key=f"{key}_lat")
    lon = c2.number_input("Longitude", -125.0, -66.0, -83.7430, format="%.4f", key=f"{key}_lon")
    return Location(f"({lat:.3f}, {lon:.3f})", lat, lon)


def corridor_picker(key: str, default: int = 0) -> Tuple[Location, Location]:
    presets = ["Choose my own cities"] + [f"{o} → {d}" for o, d in SHOWCASE_CORRIDORS]
    preset = st.selectbox("Route", presets, index=default + 1, key=f"{key}_preset")
    if preset != presets[0]:
        o, d = SHOWCASE_CORRIDORS[presets.index(preset) - 1]
        return CITIES[o], CITIES[d]
    return endpoint_picker("From", "Ann Arbor, MI", f"{key}_o"), endpoint_picker("To", "New York, NY", f"{key}_d")


def model_settings() -> Tuple[float, float]:
    with st.sidebar.expander("Road model"):
        st.caption(
            "Road miles are straight-line miles times a circuity factor. On 24 real OSRM routes the measured "
            "average is 1.156."
        )
        circuity = st.slider("Circuity factor", 1.00, 1.50, DEFAULT_CIRCUITY, 0.01)
        speed = st.slider("Highway speed (mph)", 50.0, 80.0, DEFAULT_SPEED_MPH, 1.0)
    return circuity, speed


def itinerary_rows(itinerary: TripItinerary) -> List[Dict[str, Any]]:
    rows = []
    for n, leg in enumerate(itinerary.legs, start=1):
        at_station = leg.station is not None
        rows.append({
            "Leg": n,
            "From": leg.from_name,
            "To": leg.to_name,
            "Miles": round(leg.distance_miles, 1),
            "Drive (min)": round(leg.drive_minutes),
            "Depart %": round(leg.depart_soc_pct, 1),
            "Arrive %": round(leg.arrive_soc_pct, 1),
            "Energy (kWh)": round(leg.energy_kwh, 1),
            "Network": leg.station.network if at_station else "",
            "Charger kW": round(leg.charger_power_kw) if at_station else None,
            "Charge to %": round(leg.charge_to_soc_pct, 1) if at_station else None,
            "Charge (min)": round(leg.charge_minutes, 1) if at_station else None,
            "Plug-in (min)": leg.overhead_minutes if at_station else None,
        })
    return rows


# ====================================================================== Mode 1
def mode_trip_optimizer(circuity: float, speed: float) -> None:
    with st.sidebar:
        origin, destination = corridor_picker("m1")
        vehicle_name = st.selectbox("Vehicle", list(VEHICLES), key="m1_vehicle")
        vehicle = VEHICLES[vehicle_name]
        start_soc = st.slider("Starting charge (%)", 20, 100, 90, 1, key="m1_start")
        reserve = st.slider("Never drop below (%)", 0, 25, 10, 1, key="m1_reserve")
        connector_choice = st.selectbox("Connectors", list(CONNECTOR_CHOICES), key="m1_conn")
        connectors = CONNECTOR_CHOICES[connector_choice]
        accepted = connectors or vehicle.connectors
        st.caption("Accepting " + ", ".join(CONNECTOR_LABELS[c] for c in accepted))
        all_networks = sorted({s.network for s in get_stations()})
        networks = tuple(st.multiselect("Networks", all_networks, key="m1_net", placeholder="All networks"))
        with st.expander("More options"):
            buffer_miles = st.slider("Corridor half-width (miles)", 10, 100, 30, 5, key="m1_buffer")
            min_power = MIN_POWER_CHOICES[st.selectbox("Charger power", list(MIN_POWER_CHOICES), key="m1_minkw")]
            trim = st.checkbox("Give greedy a smarter final charge", False, key="m1_trim",
                               help="At its last stop greedy charges only what the final leg needs.")
            show_candidates = st.checkbox("Show candidate chargers on the map", True, key="m1_cands")
            use_osrm = st.checkbox("Draw real roads with OSRM (needs internet)", False, key="m1_osrm")

    st.title(f"{origin.name} to {destination.name}")
    html(ui.lede_html(f"{vehicle.name}, leaving at {start_soc}% and never dropping below {reserve}%."))
    if start_soc <= reserve:
        st.warning("Set the starting charge above the reserve to plan a trip.")
        return
    if origin == destination:
        st.info("Choose two different places to plan a trip.")
        return

    result = run_comparison(origin, destination, vehicle_name, float(start_soc), float(reserve), connectors,
                            float(buffer_miles), min_power, networks, trim, circuity, speed)
    optimal, greedy = result.optimal, result.greedy
    cs = result.candidate_set

    html(ui.verdict_html(optimal, greedy))
    if optimal.legs or greedy.legs:
        show(charts.strip_map(optimal, greedy, PALETTE), "m1_strip")
    html(ui.comparison_table_html([
        ("State-Space Dijkstra", PALETTE.optimal, optimal, result.optimal_runtime_ms),
        (greedy.algorithm, PALETTE.greedy, greedy, result.greedy_runtime_ms),
    ]))
    note = (
        f"{len(cs.corridor):,} compatible chargers lie within {cs.buffer_miles:.0f} miles of the direct line. "
        f"The optimizer searched the fastest one in each {cs.cell_miles:.0f}-mile cell ({len(cs.candidates):,} "
        f"chargers, {optimal.nodes_expanded:,} battery states) in {result.optimal_runtime_ms:.0f} ms; greedy took "
        f"{result.greedy_runtime_ms:.1f} ms."
    )
    if len(result.buffers_tried) > 1:
        note += (f" No route fits within {result.buffers_tried[0]:.0f} miles of the direct line, so the corridor "
                 f"was widened to {cs.buffer_miles:.0f} miles; real highways bend away from it.")
    html(ui.note_html(note))
    if not optimal.legs and not greedy.legs:
        return

    # Geometry: optional live OSRM, always with a great-circle fallback.
    paths: Dict[str, Optional[List[Tuple[float, float]]]] = {"optimal": None, "greedy": None}
    osrm_notes: List[str] = []
    for key, it in (("optimal", optimal), ("greedy", greedy)):
        if not it.legs:
            continue
        points = [(it.origin.lat, it.origin.lon)] + [(leg.to_lat, leg.to_lon) for leg in it.legs]
        path, _source, osrm = route_geometry(points, get_osrm() if use_osrm else None)
        paths[key] = path
        if use_osrm:
            if osrm is not None:
                diff = 100 * (it.total_distance_miles - osrm.distance_miles) / osrm.distance_miles
                osrm_notes.append(f"{it.algorithm}: OSRM measures {osrm.distance_miles:.0f} road miles; the model "
                                  f"says {it.total_distance_miles:.0f} ({diff:+.1f}%).")
            else:
                osrm_notes.append(f"{it.algorithm}: OSRM did not answer, so straight segments are drawn.")

    map_col, side_col = st.columns([1.6, 1])
    with map_col:
        section("Route map", "Stops are shaded by charger speed: pale is slow, dark is fast.")
        show(charts.trip_map(optimal, greedy, PALETTE, paths["optimal"], paths["greedy"],
                             cs.candidates if show_candidates else ()), "m1_map")
        for line in osrm_notes:
            html(ui.note_html(line))
    with side_col:
        section("Where the time goes")
        show(charts.time_breakdown_chart(optimal, greedy, PALETTE), "m1_breakdown")
        if optimal.feasible and optimal.stops:
            avg_opt = sum(l.charger_power_kw for l in optimal.stops) / len(optimal.stops)
            line = (f"The optimizer's chargers average {avg_opt:.0f} kW and its highest charge target is "
                    f"{max(l.charge_to_soc_pct for l in optimal.stops):.0f}%.")
            if greedy.stops:
                avg_gr = sum(l.charger_power_kw for l in greedy.stops) / len(greedy.stops)
                line += (f" Greedy's average {avg_gr:.0f} kW and it charges as high as "
                         f"{max(l.charge_to_soc_pct for l in greedy.stops):.0f}%.")
            html(ui.note_html(line))

    section("Battery along the trip",
            "Each vertical jump is a charging stop. The shaded band is where this car accepts its peak power.")
    show(charts.soc_profile_chart(optimal, greedy, vehicle, PALETTE), "m1_soc")

    section("Stop by stop")
    tabs = st.tabs(["State-Space Dijkstra", greedy.algorithm])
    for tab, it in zip(tabs, (optimal, greedy)):
        with tab:
            if it.legs:
                table(itinerary_rows(it))
            if not it.feasible:
                st.caption(it.failure_reason)


# ====================================================================== Mode 2
def mode_charger_deserts(circuity: float, speed: float) -> None:
    with st.sidebar:
        origin, destination = corridor_picker("m2", default=4)
        vehicle_name = st.selectbox("Vehicle", list(VEHICLES), index=3, key="m2_vehicle")
        vehicle = VEHICLES[vehicle_name]
        min_power = MIN_POWER_CHOICES[st.selectbox("Charger power", list(MIN_POWER_CHOICES), key="m2_minkw")]
        buffer_miles = st.slider("Corridor half-width (miles)", 5, 100, 30, 5, key="m2_buffer")
        connectors = CONNECTOR_CHOICES[st.selectbox("Connectors", list(CONNECTOR_CHOICES), key="m2_conn")]
        charge_to, reserve = 90, 10
        with st.expander("What counts as a safe hop"):
            charge_to = st.slider("Leave each charger at (%)", 50, 100, 90, 5, key="m2_to")
            reserve = st.slider("Arrive with at least (%)", 0, 30, 10, 5, key="m2_res")

    st.title(f"Charger coverage, {origin.name} to {destination.name}")
    html(ui.lede_html(
        f"{vehicle.name}. Every charger within {buffer_miles} miles of the direct line, found with the KD-tree, "
        "then checked for gaps this car cannot cross and for stations the route cannot afford to lose."
    ))
    if origin == destination:
        st.info("Choose two different places to analyse a corridor.")
        return
    if charge_to <= reserve:
        st.warning("Set the departure charge above the arrival reserve.")
        return
    report = run_corridor_report(origin, destination, vehicle_name, float(buffer_miles), min_power, connectors,
                                 float(charge_to), float(reserve), circuity, speed)

    if not report.traversable:
        headline = "This corridor cannot be crossed at this charger power."
        detail = (
            f"Hopping at most {report.hop_range_miles:.0f} road miles at a time ({charge_to}% down to {reserve}%), "
            f"no chain of chargers connects {origin.name} to {destination.name}. The corridor follows the direct "
            "line, so widen it first: the highway may simply bend away."
        )
        html(f'<div class="ev-verdict ev-bad"><h2>{headline}</h2><p>{detail}</p></div>')
    elif report.single_points_of_failure:
        n = len(report.single_points_of_failure)
        headline = f"Crossable in {report.min_hops} hops, but {n} station{'s' if n != 1 else ''} cannot fail."
        detail = "Losing any one of them leaves no chain of chargers within range. They are marked on the map."
        html(f'<div class="ev-verdict"><h2>{headline}</h2><p>{detail}</p></div>')
    else:
        headline = f"Crossable in {report.min_hops} hops, with a backup for every station."
        detail = "No single charger outage would cut the route for this car."
        html(f'<div class="ev-verdict"><h2>{headline}</h2><p>{detail}</p></div>')

    largest = report.largest_gap
    k = st.columns(5)
    k[0].metric("Chargers in corridor", f"{len(report.stations):,}")
    k[1].metric("Per 100 route miles", f"{report.stations_per_100_miles:.1f}")
    k[2].metric("Largest gap", f"{largest.length_miles:.0f} mi" if largest else "none")
    k[3].metric("Safe hop for this car", f"{report.hop_range_miles:.0f} mi")
    k[4].metric("Charger deserts", len(report.deserts))

    map_col, hist_col = st.columns([1.6, 1])
    with map_col:
        section("Corridor map", "Red stretches are deserts; yellow markers are stations the route cannot lose.")
        show(charts.corridor_map(report, PALETTE), "m2_map")
    with hist_col:
        section("Charger speeds")
        show(charts.power_histogram(report, PALETTE), "m2_hist")
        if report.stations:
            fast = sum(1 for c in report.stations if c.usable_power_kw >= 150)
            html(ui.note_html(
                f"{100 * fast / len(report.stations):.0f}% of these chargers deliver 150 kW or more to this car's "
                "connector."
            ))

    section("Chargers along the route", f"Counted per {report.bin_miles:.0f} road miles, stacked by speed.")
    show(charts.density_chart(report, PALETTE), "m2_density")
    section("Distance to the next charger",
            "Mile markers place each charger on the direct line. Deserts use these gaps; crossability and "
            "stations that cannot fail use true charger-to-charger distances.")
    show(charts.gap_chart(report, PALETTE), "m2_gaps")

    c1, c2 = st.columns(2)
    with c1:
        section("Longest gaps")
        top = sorted(report.gaps, key=lambda g: -g.length_miles)[:8]
        table([{
            "From": g.from_label, "To": g.to_label, "Start mile": round(g.start_mile),
            "Gap (mi)": round(g.length_miles, 1), "Desert": "yes" if g.is_desert else "",
        } for g in top])
    with c2:
        section("Stations that cannot fail")
        if report.single_points_of_failure:
            table([{
                "Station": s.name, "City": f"{s.city}, {s.state}", "Network": s.network,
                "kW": round(s.usable_power_kw(connectors or vehicle.connectors)), "DC ports": s.dc_fast_ports,
            } for s in report.single_points_of_failure])
        elif report.traversable:
            st.caption("None. Every station on the shortest chain has a backup within range.")
        else:
            st.caption("Not applicable: the corridor is already cut.")


# ====================================================================== Mode 3
def lab_tradeoff(circuity: float, speed: float) -> None:
    road = HighwayDistanceModel(circuity, speed)
    c = st.columns([1.3, 1.3, 1, 1])
    presets = [f"{o} → {d}" for o, d in SHOWCASE_CORRIDORS]
    o_name, d_name = SHOWCASE_CORRIDORS[presets.index(c[0].selectbox("Trip", presets, index=1, key="m3_trip"))]
    vehicle_name = c[1].selectbox("Vehicle", list(VEHICLES), key="m3_vehicle")
    start_soc = c[2].slider("Starting charge (%)", 20, 100, 90, 5, key="m3_start")
    radius = c[3].slider("Compare chargers within (miles)", 5, 60, 25, 5, key="m3_radius")
    vehicle = VEHICLES[vehicle_name]
    result = run_comparison(CITIES[o_name], CITIES[d_name], vehicle_name, float(start_soc), 10.0, None, 30.0,
                            0.0, (), False, circuity, speed)
    trip = result.optimal
    if not trip.feasible or not trip.stops:
        st.info("This trip needs no charging stop, or has no feasible route. Choose another trip or vehicle.")
        return
    labels = [
        f"Stop {n}: {leg.station.name}, {leg.station.city} {leg.station.state} "
        f"({leg.charger_power_kw:.0f} kW, {leg.arrive_soc_pct:.0f}% to {leg.charge_to_soc_pct:.0f}%)"
        for n, leg in enumerate(trip.stops, start=1)
    ]
    stop_index = labels.index(st.selectbox("Charging stop to explain", labels, key="m3_stop"))
    leg = trip.stops[stop_index]
    with st.spinner("Re-planning the rest of the trip for every departure charge"):
        sweep = run_sweep(result, f"{o_name}|{d_name}|{start_soc}", stop_index, vehicle_name, circuity, speed)
        alternatives = nearby_alternatives(trip, stop_index, vehicle, road, get_index(), float(radius))
    feasible_points = [p for p in sweep if p.total_minutes is not None]
    best = min(feasible_points, key=lambda p: p.total_minutes)
    worst = max(feasible_points, key=lambda p: p.total_minutes)
    others = [a for a in alternatives if not a.is_chosen]
    better = [a for a in others if a.feasible and a.delta_vs_chosen_minutes < -1.0]

    html(
        '<div class="ev-verdict"><h2>'
        f"Leave at {leg.charge_to_soc_pct:.0f}%, after {leg.charge_minutes:.0f} minutes on the charger.</h2><p>"
        f"Charging to {worst.depart_soc_pct:.0f}% here instead would make the whole trip "
        f"{worst.total_minutes - best.total_minutes:.0f} minutes longer. Of {len(others)} other "
        f"charger{'s' if len(others) != 1 else ''} within {radius} miles, {len(better)} would be more than a minute "
        "faster.</p></div>"
    )

    left, right = st.columns(2)
    with left:
        section("Trip time by departure charge",
                "Everything before this stop is fixed; the rest of the trip is re-solved for each charge level. "
                "Leave too early and an extra stop is needed; too late and the charging is slow.")
        show(charts.departure_sweep_chart(sweep, leg.charge_to_soc_pct, PALETTE), "m3_sweep")
    with right:
        section("Minutes on this charger by charge target",
                "Vertical lines mark where the car's accepted power steps down. Steeper means slower.")
        show(charts.charge_curve_chart(vehicle, leg.charger_power_kw, leg.arrive_soc_pct, leg.charge_to_soc_pct,
                                       PALETTE), "m3_curve")

    section(f"This stop against chargers within {radius} miles",
            "The star marks the optimizer's choice. Each bar is what the stop costs: extra driving, the fixed "
            "plug-in time, and charging the same energy at that charger's power. Neighbouring stops are held fixed.")
    show(charts.alternatives_chart(alternatives, PALETTE), "m3_alts")
    table([{
        "": "★" if a.is_chosen else "",
        "Station": a.station.name, "Network": a.station.network, "kW for this car": round(a.usable_power_kw),
        "Extra miles": round(a.extra_miles, 1), "Charge (min)": round(a.charge_minutes, 1) if a.feasible else None,
        "Stop total (min)": round(a.stop_minutes, 1) if a.feasible else None,
        "Against chosen (min)": round(a.delta_vs_chosen_minutes, 1) if a.feasible else None,
        "Note": a.reason,
    } for a in alternatives[:25]])
    html(ui.note_html(
        "Alternatives are not snapped to the 5% charge grid, so differences under a minute are rounding. The "
        "optimizer also considers only the fastest station in each 10-mile cell."
    ))


def lab_benchmarks() -> None:
    results = load_benchmark_results()
    if results is None:
        st.warning("No saved benchmark results yet. Run `python -m src.benchmarks --update-evidence` to create them.")
    else:
        env = results["environment"]
        sp = results["spatial_index"]
        rows = sp["rows"]
        last = rows[-1]
        growth = sp.get("growth_exponent", {})
        identical = all(r["results_identical"] for r in rows)
        html(
            '<div class="ev-verdict"><h2>'
            f"The KD-tree answers a radius query {last['radius_speedup']:.0f} times faster than a linear scan.</h2><p>"
            f"At {last['n']:,} stations it takes {last['radius_kd_us']:.0f} microseconds against "
            f"{last['radius_linear_us'] / 1000:.1f} milliseconds, and returns "
            f"{'exactly the same stations' if identical else 'DIFFERENT stations'} at every size. Its time grows as "
            f"N to the {growth.get('radius_kd', float('nan')):.2f}; the scan's as N to the "
            f"{growth.get('radius_linear', float('nan')):.2f}.</p></div>"
        )
        html(ui.note_html(
            f"Saved run from {results['generated_at_utc'][:10]} on Python {env['python']} ({env['machine']}), "
            f"{results['dataset_stations']:,} real stations."
        ))
        c1, c2 = st.columns(2)
        with c1:
            section(f"Radius query, {sp['radius_miles']:.0f} miles", "Microseconds per query as the dataset grows.")
            show(charts.index_scaling_chart(rows, "radius", PALETTE), "m3_radius_chart")
        with c2:
            section(f"Corridor query, {sp['buffer_miles']:.0f}-mile buffer",
                    "Smaller gain: a corridor returns hundreds of stations either way.")
            show(charts.index_scaling_chart(rows, "corridor", PALETTE), "m3_corridor_chart")
        table([{
            "Stations": r["n"], "KD build (ms)": r["kd_build_ms"], "Radius, KD-tree (µs)": r["radius_kd_us"],
            "Radius, linear (µs)": r["radius_linear_us"], "Radius, NumPy linear (µs)": r["radius_numpy_linear_us"],
            "Speed-up": f"{r['radius_speedup']}×", "Corridor, KD-tree (µs)": r["corridor_kd_us"],
            "Corridor, linear (µs)": r["corridor_linear_us"], "Speed-up ": f"{r['corridor_speedup']}×",
            "Same results": "yes" if r["results_identical"] else "NO",
        } for r in rows])

    section("Run it on this machine", "Times the KD-tree against the brute-force scan on the real stations.")
    lc = st.columns([2, 1, 1], vertical_alignment="bottom")
    sizes = lc[0].multiselect("Dataset sizes", [500, 1000, 2500, 5000, 10000, len(get_stations())],
                              default=[500, 2500, 10000], key="m3_sizes")
    n_queries = lc[1].slider("Radius queries", 50, 500, 100, 50, key="m3_nq")
    if lc[2].button("Run benchmark", type="primary", key="m3_run", width="stretch") and sizes:
        with st.spinner("Timing both indexes"):
            st.session_state["live_bench"] = benchmark_spatial_index(
                get_stations(), sizes, n_queries, max(10, n_queries // 5), repeats=1, include_full=False
            )
    live = st.session_state.get("live_bench")
    if live:
        l1, l2 = st.columns(2)
        with l1:
            show(charts.index_scaling_chart(live["rows"], "radius", PALETTE), "m3_live_radius")
        with l2:
            show(charts.index_scaling_chart(live["rows"], "corridor", PALETTE), "m3_live_corridor")
        same = all(r["results_identical"] for r in live["rows"])
        html(ui.note_html("Every KD-tree answer in this run was compared with the linear scan: "
                          + ("all identical." if same else "MISMATCH FOUND.")))

    if results is not None:
        rt = results["routing"]
        s = rt["summary"]
        section("State-Space Dijkstra against greedy on real routes",
                f"{s['trips']} trips: every showcase corridor with every vehicle, both planners on the same chargers.")
        k = st.columns(4)
        k[0].metric("Average time saved", f"{s['mean_saved_min']:.0f} min")
        k[1].metric("Largest saving", format_minutes(s["max_saved_min"]))
        k[2].metric("Trips only the optimizer finished", s["greedy_stranded_where_optimal_succeeds"])
        k[3].metric("Slowest optimizer solve", f"{s['max_optimal_runtime_ms']:.0f} ms")
        show(charts.savings_chart(rt["rows"], PALETTE), "m3_savings")
        table([{
            "Corridor": r["corridor"].replace(" -> ", " → "), "Vehicle": r["vehicle"], "Candidates": r["candidates"],
            "Optimal (min)": r["optimal_min"], "Stops": r["optimal_stops"], "Solve (ms)": r["optimal_runtime_ms"],
            "Greedy (min)": str(r["greedy_min"]) if r["greedy_feasible"] else "stranded",
            "Saved (min)": r["saved_vs_greedy_min"], "Greedy with trim (min)": r["greedy_trim_min"],
            "Saved against trim (min)": r["saved_vs_greedy_trim_min"],
        } for r in rt["rows"]])
        with st.expander("Pruning cost and router scaling"):
            st.caption("Dominance pruning: extra trip minutes against the unpruned corridor, and solve time.")
            table([{"Cell (mi)": float(c), **v} for c, v in results["pruning"]["by_cell"].items()])
            sc = results["router_scaling"]
            st.caption(f"Router scaling on {sc['corridor'].replace(' -> ', ' → ')} ({sc['vehicle']}).")
            table(sc["by_candidates"])
            table(sc["by_soc_step"])


def mode_lab(circuity: float, speed: float) -> None:
    st.title("Stop trade-offs and search benchmarks")
    html(ui.lede_html(
        "Why the optimizer chose a particular charger and charge level, and how the data structures behind it "
        "perform on the real dataset."
    ))
    part_a, part_b = st.tabs(["Why this stop", "Benchmarks"])
    with part_a:
        lab_tradeoff(circuity, speed)
    with part_b:
        lab_benchmarks()


# ======================================================================== main
MODES = {
    "Trip optimizer": mode_trip_optimizer,
    "Charger deserts": mode_charger_deserts,
    "Trade-off lab": mode_lab,
}


def main() -> None:
    with st.sidebar:
        html(ui.sign_html("EV Trip Optimizer", "Fastest route across 15,995 real U.S. fast chargers"))
        mode = st.radio("View", list(MODES), key="mode")
        st.divider()
    circuity, speed = model_settings()
    MODES[mode](circuity, speed)
    with st.sidebar:
        st.divider()
        meta = load_metadata()
        summary = summarize(get_stations())
        html(
            '<p class="ev-side-note">'
            f"{summary['stations']:,} public, available DC fast-charging stations from the U.S. Alternative Fuels "
            f"Data Center, fetched {meta['fetched_at_utc'][:10]}. Charger power was estimated for "
            f"{summary['imputed_count']} of them. Distances are modelled, not turn-by-turn.</p>"
        )


main()
