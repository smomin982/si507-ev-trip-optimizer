"""Streamlit front end: EV Cross-Country Trip & Fast-Charger Optimizer.

Run with:  streamlit run app.py

Three exploration modes, all on the committed real AFDC dataset (no network
needed unless the optional live OSRM road geometry is switched on):

1. Trip Optimizer      - State-Space Dijkstra vs greedy for one trip.
2. Charger Deserts     - corridor coverage, gaps and single points of failure.
3. Trade-Off & DS&A Lab - why a stop was chosen, plus live benchmarks.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st

from src import charts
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
    format_minutes_compact,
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

st.set_page_config(page_title="EV Trip & Fast-Charger Optimizer", page_icon="⚡", layout="wide")

# Streamlit's bundled Plotly does not ship MapLibre's stylesheet, which leaves
# the map attribution unpositioned below the map. These few rules restore it.
st.markdown(
    """
    <style>
    .maplibregl-ctrl-bottom-right{position:absolute;right:0;bottom:0;z-index:2;pointer-events:none}
    .maplibregl-ctrl-bottom-left,.maplibregl-ctrl-top-left,.maplibregl-ctrl-top-right{position:absolute;pointer-events:none}
    .maplibregl-ctrl-attrib{font-size:10px;line-height:1.5;padding:1px 6px;background:rgba(255,255,255,.7);
        color:#333;border-radius:4px 0 0 0;pointer-events:auto}
    .maplibregl-ctrl-attrib a{color:#333;text-decoration:none}
    .maplibregl-ctrl-attrib-button{display:none}
    </style>
    """,
    unsafe_allow_html=True,
)

CUSTOM = "Custom latitude / longitude…"
CONNECTOR_CHOICES: Dict[str, Optional[Tuple[str, ...]]] = {
    "Vehicle default": None,
    "CCS only": (CCS,),
    "NACS (Tesla) only": (NACS,),
    "CCS + NACS (with adapter)": (CCS, NACS),
    "CHAdeMO only": (CHADEMO,),
}
MIN_POWER_CHOICES: Dict[str, float] = {
    "All DC fast": 0.0, "≥ 50 kW": 50.0, "≥ 150 kW": 150.0, "≥ 250 kW": 250.0, "≥ 350 kW": 350.0,
}
VEHICLES: Dict[str, EVVehicle] = {v.name: v for v in PRESET_VEHICLES}


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Loading 15,995 real charging stations…")
def get_stations() -> List[ChargingStation]:
    return load_stations()


@st.cache_resource(show_spinner="Building the KD-tree…")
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


def palette() -> charts.Palette:
    try:
        return charts.palette_for(st.context.theme.type == "dark")
    except Exception:  # noqa: BLE001 - older Streamlit or no theme info
        return charts.LIGHT


def show(fig: Any, key: str) -> None:
    # scrollZoom off: scrolling the page must not zoom a map the cursor happens to cross.
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False, "scrollZoom": False})


# -------------------------------------------------------------------- widgets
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
    presets = ["Pick my own cities"] + [f"{o} → {d}" for o, d in SHOWCASE_CORRIDORS]
    preset = st.selectbox("Corridor", presets, index=default + 1, key=f"{key}_preset")
    if preset != presets[0]:
        o, d = SHOWCASE_CORRIDORS[presets.index(preset) - 1]
        return CITIES[o], CITIES[d]
    return endpoint_picker("Origin", "Ann Arbor, MI", f"{key}_o"), endpoint_picker("Destination", "New York, NY", f"{key}_d")


def model_settings() -> Tuple[float, float]:
    with st.sidebar.expander("Road model (advanced)"):
        st.caption(
            "Road miles = great-circle miles × circuity. Calibrated on 24 real OSRM routes "
            "(measured mean circuity 1.156; see data/circuity_validation.json)."
        )
        circuity = st.slider("Circuity factor", 1.00, 1.50, DEFAULT_CIRCUITY, 0.01)
        speed = st.slider("Highway speed (mph)", 50.0, 80.0, DEFAULT_SPEED_MPH, 1.0)
    return circuity, speed


def kpi_card(title: str, itinerary: TripItinerary, runtime_ms: float, accent: str) -> None:
    with st.container(border=True):
        st.markdown(f"<span style='color:{accent};font-size:1.4rem'>●</span> **{title}**", unsafe_allow_html=True)
        if not itinerary.feasible and not itinerary.legs:
            st.error("No feasible route", icon="⛔")
            st.caption(itinerary.failure_reason)
            return
        c = st.columns([1.25, 1.1, 1.1, 0.7])
        if itinerary.feasible:
            c[0].metric("Total time", format_minutes_compact(itinerary.total_minutes))
            c[1].metric("Driving", format_minutes_compact(itinerary.drive_minutes))
            c[2].metric("Charging + plug-in", format_minutes_compact(itinerary.charge_minutes + itinerary.overhead_minutes))
            c[3].metric("Stops", itinerary.num_stops)
            st.success(
                f"Feasible · lowest battery {itinerary.min_arrival_soc_pct:.0f}% · "
                f"{itinerary.total_distance_miles:.0f} road miles", icon="✅",
            )
        else:
            c[0].metric("Total time", "—")
            c[1].metric("Driven", f"{itinerary.total_distance_miles:.0f} mi")
            c[2].metric("Time spent", format_minutes_compact(itinerary.total_minutes))
            c[3].metric("Stops", itinerary.num_stops)
            st.error("Stranded — " + (itinerary.failure_reason or ""), icon="⛔")
        st.caption(f"Computed in {runtime_ms:.1f} ms · {itinerary.nodes_expanded:,} search states / candidates examined")


def itinerary_table(itinerary: TripItinerary) -> pd.DataFrame:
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
    return pd.DataFrame(rows)


# ====================================================================== Mode 1
def mode_trip_optimizer(circuity: float, speed: float) -> None:
    st.title("⚡ City-to-City EV Trip Optimizer")
    st.caption(
        "Minimises total trip time — driving + non-linear charging + plug-in overhead — with Dijkstra over "
        "(station, state-of-charge) states, and compares it with the classic “drive as far as you can, "
        "charge to 80%” heuristic on the same real chargers."
    )
    with st.sidebar:
        st.subheader("Trip")
        origin, destination = corridor_picker("m1")
        vehicle_name = st.selectbox("Vehicle", list(VEHICLES), key="m1_vehicle")
        vehicle = VEHICLES[vehicle_name]
        start_soc = st.slider("Starting charge (%)", 20, 100, 90, 1, key="m1_start")
        reserve = st.slider("Minimum arrival reserve (%)", 0, 25, 10, 1, key="m1_reserve")
        connector_choice = st.selectbox("Connector filter", list(CONNECTOR_CHOICES), key="m1_conn")
        connectors = CONNECTOR_CHOICES[connector_choice]
        accepted = connectors or vehicle.connectors
        st.caption("Accepting: " + ", ".join(CONNECTOR_LABELS[c] for c in accepted))
        all_networks = sorted({s.network for s in get_stations()})
        networks = tuple(st.multiselect("Networks (empty = all)", all_networks, key="m1_net"))
        with st.expander("More options"):
            buffer_miles = st.slider("Corridor half-width (miles)", 10, 100, 30, 5, key="m1_buffer")
            min_power = MIN_POWER_CHOICES[st.selectbox("Minimum charger power", list(MIN_POWER_CHOICES), key="m1_minkw")]
            trim = st.checkbox("Give greedy a smarter final charge", False, key="m1_trim",
                               help="At its last stop greedy charges only what the final leg needs.")
            show_candidates = st.checkbox("Show candidate chargers on the map", True, key="m1_cands")
            use_osrm = st.checkbox("Draw real roads with live OSRM (needs internet)", False, key="m1_osrm")

    if start_soc <= reserve:
        st.warning("Starting charge must be above the arrival reserve.")
        return
    if origin == destination:
        st.info("Pick two different places.")
        return
    result = run_comparison(origin, destination, vehicle_name, float(start_soc), float(reserve), connectors,
                            float(buffer_miles), min_power, networks, trim, circuity, speed)
    optimal, greedy = result.optimal, result.greedy
    pal = palette()
    cs = result.candidate_set

    st.subheader(f"{origin.name} → {destination.name} · {vehicle.name}")
    saved = result.time_saved_minutes
    headline = st.columns([1.1, 1, 1, 1])
    if saved is not None:
        headline[0].metric("Time saved by the optimizer", format_minutes(saved),
                           f"{100 * saved / greedy.total_minutes:.1f}% faster than greedy" if greedy.total_minutes else None)
        headline[1].metric("Charging time saved",
                           format_minutes(max(0.0, (greedy.charge_minutes + greedy.overhead_minutes)
                                              - (optimal.charge_minutes + optimal.overhead_minutes))))
    elif optimal.feasible and not greedy.feasible:
        headline[0].metric("Correctness win", "Greedy stranded", "optimizer arrives", delta_color="normal")
        headline[1].metric("Optimizer total time", format_minutes(optimal.total_minutes))
    else:
        headline[0].metric("Result", "No feasible route")
    headline[2].metric("Chargers in corridor", f"{len(cs.corridor):,}", f"of {cs.corridor_total:,} before filters",
                       delta_color="off")
    headline[3].metric("Candidates after pruning", f"{len(cs.candidates):,}",
                       f"{cs.cell_miles:.0f}-mile cells, {cs.buffer_miles:.0f}-mile buffer", delta_color="off")
    if len(result.buffers_tried) > 1:
        st.info(
            f"No route fits inside a {result.buffers_tried[0]:.0f}-mile corridor around the straight line, so the "
            f"corridor was widened to {cs.buffer_miles:.0f} miles (real highways bend away from the geodesic).",
            icon="↔️",
        )

    left, right = st.columns(2)
    with left:
        kpi_card("State-Space Dijkstra (optimal)", optimal, result.optimal_runtime_ms, pal.optimal)
    with right:
        kpi_card(greedy.algorithm, greedy, result.greedy_runtime_ms, pal.greedy)

    if not optimal.legs and not greedy.legs:
        return

    # Geometry: optional live OSRM, always with a great-circle fallback.
    paths: Dict[str, Optional[List[Tuple[float, float]]]] = {"optimal": None, "greedy": None}
    osrm_notes: List[str] = []
    for key, it in (("optimal", optimal), ("greedy", greedy)):
        if not it.legs:
            continue
        points = [(it.origin.lat, it.origin.lon)] + [(leg.to_lat, leg.to_lon) for leg in it.legs]
        path, source, osrm = route_geometry(points, get_osrm() if use_osrm else None)
        paths[key] = path
        if use_osrm:
            if osrm is not None:
                diff = 100 * (it.total_distance_miles - osrm.distance_miles) / osrm.distance_miles
                osrm_notes.append(f"{it.algorithm}: OSRM road distance {osrm.distance_miles:.0f} mi vs model "
                                  f"{it.total_distance_miles:.0f} mi ({diff:+.1f}%)")
            else:
                osrm_notes.append(f"{it.algorithm}: OSRM unavailable — showing great-circle segments")

    map_col, side_col = st.columns([1.55, 1])
    with map_col:
        st.markdown("**Route map** — stops coloured by charger speed (light = slow, dark = fast)"
                    if not pal.dark else "**Route map** — stops coloured by charger speed (dim = slow, bright = fast)")
        show(charts.trip_map(optimal, greedy, pal, paths["optimal"], paths["greedy"],
                             cs.candidates if show_candidates else ()), "m1_map")
        for note in osrm_notes:
            st.caption(note)
    with side_col:
        st.markdown("**Where the time goes**")
        show(charts.time_breakdown_chart(optimal, greedy, pal), "m1_breakdown")
        if optimal.feasible and optimal.stops:
            avg_opt = sum(l.charger_power_kw for l in optimal.stops) / len(optimal.stops)
            line = (f"Optimizer: {optimal.num_stops} stops, average charger {avg_opt:.0f} kW, "
                    f"highest charge target {max(l.charge_to_soc_pct for l in optimal.stops):.0f}%.")
            if greedy.stops:
                avg_gr = sum(l.charger_power_kw for l in greedy.stops) / len(greedy.stops)
                line += (f" Greedy: {greedy.num_stops} stops, average charger {avg_gr:.0f} kW, "
                         f"highest charge target {max(l.charge_to_soc_pct for l in greedy.stops):.0f}%.")
            st.caption(line)

    st.markdown("**Battery state of charge along the trip**")
    show(charts.soc_profile_chart(optimal, greedy, vehicle, pal), "m1_soc")
    st.caption(
        "Each vertical jump is a charging stop. The optimizer keeps its charges inside the band where the car "
        "accepts peak power and leaves as soon as the next leg is covered; greedy fills to 80% (or 100%) regardless."
    )

    st.markdown("**Stop-by-stop itinerary**")
    tabs = st.tabs(["State-Space Dijkstra", greedy.algorithm])
    for tab, it in zip(tabs, (optimal, greedy)):
        with tab:
            if it.legs:
                st.dataframe(itinerary_table(it), hide_index=True, use_container_width=True)
            if not it.feasible:
                st.caption(it.failure_reason)


# ====================================================================== Mode 2
def mode_charger_deserts(circuity: float, speed: float) -> None:
    st.title("🏜️ Charger Deserts & Corridor Resilience")
    st.caption(
        "Uses the spatial KD-tree to pull every charger near a highway corridor, then measures density, the "
        "largest gap, gaps a vehicle cannot safely cross, and stations whose loss would cut the corridor."
    )
    with st.sidebar:
        st.subheader("Corridor")
        origin, destination = corridor_picker("m2", default=4)
        vehicle_name = st.selectbox("Vehicle (sets range)", list(VEHICLES), index=3, key="m2_vehicle")
        vehicle = VEHICLES[vehicle_name]
        min_power = MIN_POWER_CHOICES[st.selectbox("Minimum charger power", list(MIN_POWER_CHOICES), key="m2_minkw")]
        buffer_miles = st.slider("Corridor half-width (miles)", 5, 100, 30, 5, key="m2_buffer")
        connectors = CONNECTOR_CHOICES[st.selectbox("Connector filter", list(CONNECTOR_CHOICES), key="m2_conn")]
        charge_to, reserve = 90, 10
        with st.expander("Safe hop definition"):
            charge_to = st.slider("Leave each charger at (%)", 50, 100, 90, 5, key="m2_to")
            reserve = st.slider("Arrive with at least (%)", 0, 30, 10, 5, key="m2_res")
    if origin == destination:
        st.info("Pick two different places.")
        return
    if charge_to <= reserve:
        st.warning("The departure charge must be above the arrival reserve.")
        return
    report = run_corridor_report(origin, destination, vehicle_name, float(buffer_miles), min_power, connectors,
                                 float(charge_to), float(reserve), circuity, speed)
    pal = palette()
    st.subheader(f"{origin.name} → {destination.name} · {vehicle.name}")
    largest = report.largest_gap
    k = st.columns(6)
    k[0].metric("Chargers in corridor", f"{len(report.stations):,}")
    k[1].metric("Per 100 route miles", f"{report.stations_per_100_miles:.1f}")
    k[2].metric("Largest gap", f"{largest.length_miles:.0f} mi" if largest else "—")
    k[3].metric("Safe hop range", f"{report.hop_range_miles:.0f} mi", f"{charge_to}% → {reserve}%", delta_color="off")
    k[4].metric("Charger deserts", len(report.deserts))
    k[5].metric("Single points of failure", len(report.single_points_of_failure) if report.traversable else "—")

    if not report.traversable:
        st.error(
            f"Not traversable: with hops of at most {report.hop_range_miles:.0f} road miles there is no chain of "
            f"chargers from {origin.name} to {destination.name} inside this corridor at this power threshold. "
            "The corridor follows the straight line between the cities, so first widen it: the highway may "
            "simply bend away from that line.",
            icon="⛔",
        )
    elif report.single_points_of_failure:
        st.warning(
            f"Traversable in {report.min_hops} hops, but fragile: losing any one of "
            f"{len(report.single_points_of_failure)} station(s) breaks the chain.", icon="⚠️",
        )
    else:
        st.success(f"Traversable in as few as {report.min_hops} hops, with no single point of failure.", icon="✅")

    map_col, hist_col = st.columns([1.6, 1])
    with map_col:
        st.markdown("**Corridor map**")
        show(charts.corridor_map(report, pal), "m2_map")
    with hist_col:
        st.markdown("**Charger-speed distribution**")
        show(charts.power_histogram(report, pal), "m2_hist")
        if report.stations:
            fast = sum(1 for c in report.stations if c.usable_power_kw >= 150)
            st.caption(f"{100 * fast / len(report.stations):.0f}% of corridor chargers deliver 150 kW or more to this vehicle's connector.")

    st.markdown(f"**Charger density along the route** (per {report.bin_miles:.0f} road miles)")
    show(charts.density_chart(report, pal), "m2_density")
    st.markdown("**Gap to the next charger**")
    show(charts.gap_chart(report, pal), "m2_gaps")
    st.caption(
        "Mile markers project each charger onto the straight-line route (× circuity). Deserts use those "
        "1-D gaps; traversability and single points of failure use true pairwise distances between chargers."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Longest gaps**")
        top = sorted(report.gaps, key=lambda g: -g.length_miles)[:8]
        st.dataframe(pd.DataFrame([{
            "From": g.from_label, "To": g.to_label, "Start mile": round(g.start_mile), "Gap (mi)": round(g.length_miles, 1),
            "Desert": "yes" if g.is_desert else "",
        } for g in top]), hide_index=True, use_container_width=True)
    with c2:
        st.markdown("**Single points of failure**")
        if report.single_points_of_failure:
            st.dataframe(pd.DataFrame([{
                "Station": s.name, "City": f"{s.city}, {s.state}", "Network": s.network,
                "kW": round(s.usable_power_kw(connectors or vehicle.connectors)), "DC ports": s.dc_fast_ports,
            } for s in report.single_points_of_failure]), hide_index=True, use_container_width=True)
        elif report.traversable:
            st.caption("None: every station on the shortest chain has a backup within range.")
        else:
            st.caption("Not applicable: the corridor is already cut.")


# ====================================================================== Mode 3
@st.cache_data(show_spinner=False)
def load_benchmark_results() -> Optional[Dict[str, Any]]:
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def mode_lab(circuity: float, speed: float) -> None:
    st.title("🔬 Stop Trade-Off & DS&A Benchmark Lab")
    part_a, part_b = st.tabs(["A · Why this stop? Charge time vs detour", "B · DS&A benchmark explorer"])
    pal = palette()
    road = HighwayDistanceModel(circuity, speed)

    with part_a:
        c = st.columns([1.3, 1.3, 1, 1])
        presets = [f"{o} → {d}" for o, d in SHOWCASE_CORRIDORS]
        o_name, d_name = SHOWCASE_CORRIDORS[presets.index(c[0].selectbox("Trip", presets, index=1, key="m3_trip"))]
        vehicle_name = c[1].selectbox("Vehicle", list(VEHICLES), key="m3_vehicle")
        start_soc = c[2].slider("Starting charge (%)", 20, 100, 90, 5, key="m3_start")
        radius = c[3].slider("Alternatives within (miles)", 5, 60, 25, 5, key="m3_radius")
        vehicle = VEHICLES[vehicle_name]
        result = run_comparison(CITIES[o_name], CITIES[d_name], vehicle_name, float(start_soc), 10.0, None, 30.0,
                                0.0, (), False, circuity, speed)
        trip = result.optimal
        if not trip.feasible or not trip.stops:
            st.info("This trip has no charging stops to analyse (or no feasible route). Try another combination.")
        else:
            labels = [
                f"Stop {n}: {leg.station.name} — {leg.station.city}, {leg.station.state} "
                f"({leg.charger_power_kw:.0f} kW, {leg.arrive_soc_pct:.0f}% → {leg.charge_to_soc_pct:.0f}%)"
                for n, leg in enumerate(trip.stops, start=1)
            ]
            stop_index = labels.index(st.selectbox("Charging stop to explain", labels, key="m3_stop"))
            leg = trip.stops[stop_index]
            with st.spinner("Re-optimizing the rest of the trip for every departure charge…"):
                sweep = _cached_sweep(result, f"{o_name}|{d_name}|{start_soc}", stop_index, vehicle_name, circuity, speed)
                alternatives = nearby_alternatives(trip, stop_index, vehicle, road, get_index(), float(radius))
            feasible_points = [p for p in sweep if p.total_minutes is not None]
            best = min(feasible_points, key=lambda p: p.total_minutes)
            worst = max(feasible_points, key=lambda p: p.total_minutes)
            m = st.columns(4)
            m[0].metric("Optimizer leaves at", f"{leg.charge_to_soc_pct:.0f}%", f"after {leg.charge_minutes:.0f} min", delta_color="off")
            m[1].metric("Best total trip time", format_minutes(best.total_minutes))
            m[2].metric(f"If it charged to {worst.depart_soc_pct:.0f}% instead", format_minutes(worst.total_minutes),
                        f"+{worst.total_minutes - best.total_minutes:.0f} min", delta_color="inverse")
            better = [a for a in alternatives if a.feasible and not a.is_chosen and a.delta_vs_chosen_minutes < -1.0]
            m[3].metric("Nearby chargers compared", len([a for a in alternatives if not a.is_chosen]),
                        f"{len(better)} faster by > 1 min", delta_color="off")

            left, right = st.columns(2)
            with left:
                st.markdown("**Total trip time vs. departure charge at this stop**")
                show(charts.departure_sweep_chart(sweep, leg.charge_to_soc_pct, pal), "m3_sweep")
                st.caption(
                    "Everything before this stop is fixed; for each departure charge the remaining trip is "
                    "re-solved by the State-Space Dijkstra router. Leaving too early forces an extra stop; "
                    "leaving too late pays for slow, tapered charging."
                )
            with right:
                st.markdown("**The knee: minutes on this charger vs. charge target**")
                show(charts.charge_curve_chart(vehicle, leg.charger_power_kw, leg.arrive_soc_pct, leg.charge_to_soc_pct, pal), "m3_curve")
                st.caption("Vertical lines mark where the car's accepted power steps down. The slope is minutes per percent — steeper means slower.")

            st.markdown(f"**This stop vs. chargers within {radius} miles** (neighbouring stops held fixed)")
            show(charts.alternatives_chart(alternatives, pal), "m3_alts")
            st.caption(
                "★ = the optimizer's choice. Each bar is what the stop costs: detour driving beyond the shortest "
                "option, the fixed plug-in overhead, and charging the same energy at that charger's power. "
                "Alternatives are not snapped to the 5% charge grid, so sub-minute differences are rounding; the "
                "optimizer also only considers the fastest station per 10-mile cell."
            )
            st.dataframe(pd.DataFrame([{
                "": "★" if a.is_chosen else "",
                "Station": a.station.name, "Network": a.station.network, "kW for this car": round(a.usable_power_kw),
                "Extra miles": round(a.extra_miles, 1), "Charge (min)": round(a.charge_minutes, 1) if a.feasible else None,
                "Stop total (min)": round(a.stop_minutes, 1) if a.feasible else None,
                "vs chosen (min)": round(a.delta_vs_chosen_minutes, 1) if a.feasible else None,
                "Note": a.reason,
            } for a in alternatives[:25]]), hide_index=True, use_container_width=True)

    with part_b:
        results = load_benchmark_results()
        if results is None:
            st.warning("No saved benchmark results. Run `python -m src.benchmarks` to create data/benchmark_results.json.")
        else:
            env = results["environment"]
            st.caption(
                f"Saved run of `python -m src.benchmarks` — {results['generated_at_utc']}, Python {env['python']}, "
                f"{env['machine']}, {results['dataset_stations']:,} real stations."
            )
            sp = results["spatial_index"]
            rows = sp["rows"]
            last = rows[-1]
            k = st.columns(4)
            k[0].metric(f"Radius query at N={last['n']:,}", f"{last['radius_kd_us']:.0f} µs", f"{last['radius_speedup']:.0f}× faster than linear")
            k[1].metric(f"Corridor query at N={last['n']:,}", f"{last['corridor_kd_us'] / 1000:.1f} ms", f"{last['corridor_speedup']:.0f}× faster than linear")
            growth = sp.get("growth_exponent", {})
            k[2].metric("Measured growth, KD-tree radius", f"N^{growth.get('radius_kd', float('nan')):.2f}", "linear scan: N^%.2f" % growth.get("radius_linear", float("nan")), delta_color="off")
            k[3].metric("Result sets identical", "yes" if all(r["results_identical"] for r in rows) else "NO")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Radius query ({sp['radius_miles']:.0f} mi) latency vs. dataset size**")
                show(charts.index_scaling_chart(rows, "radius", pal), "m3_radius_chart")
            with c2:
                st.markdown(f"**Corridor query ({sp['buffer_miles']:.0f} mi buffer) latency vs. dataset size**")
                show(charts.index_scaling_chart(rows, "corridor", pal), "m3_corridor_chart")
            st.dataframe(pd.DataFrame([{
                "N": r["n"], "KD build (ms)": r["kd_build_ms"], "Radius KD (µs)": r["radius_kd_us"],
                "Radius linear (µs)": r["radius_linear_us"], "Radius NumPy linear (µs)": r["radius_numpy_linear_us"],
                "Speed-up": f"{r['radius_speedup']}×", "Corridor KD (µs)": r["corridor_kd_us"],
                "Corridor linear (µs)": r["corridor_linear_us"], "Speed-up ": f"{r['corridor_speedup']}×",
                "Identical results": "yes" if r["results_identical"] else "NO",
            } for r in rows]), hide_index=True, use_container_width=True)

        st.markdown("**Run it live on this machine**")
        lc = st.columns([2, 1, 1])
        sizes = lc[0].multiselect("Dataset sizes N", [500, 1000, 2500, 5000, 10000, len(get_stations())],
                                  default=[500, 2500, 10000], key="m3_sizes")
        n_queries = lc[1].slider("Radius queries", 50, 500, 100, 50, key="m3_nq")
        if lc[2].button("Run live benchmark", type="primary", key="m3_run") and sizes:
            with st.spinner("Timing KD-tree vs brute-force linear scan on real stations…"):
                st.session_state["live_bench"] = benchmark_spatial_index(
                    get_stations(), sizes, n_queries, max(10, n_queries // 5), repeats=1, include_full=False
                )
        live = st.session_state.get("live_bench")
        if live:
            l1, l2 = st.columns(2)
            with l1:
                show(charts.index_scaling_chart(live["rows"], "radius", pal), "m3_live_radius")
            with l2:
                show(charts.index_scaling_chart(live["rows"], "corridor", pal), "m3_live_corridor")
            st.caption("Live run: every KD-tree answer was compared with the linear scan — identical: "
                       + ("yes" if all(r["results_identical"] for r in live["rows"]) else "NO") + ".")

        if results is not None:
            rt = results["routing"]
            s = rt["summary"]
            st.markdown("**State-Space Dijkstra vs. greedy across showcase routes**")
            k = st.columns(4)
            k[0].metric("Trips benchmarked", s["trips"])
            k[1].metric("Mean time saved", f"{s['mean_saved_min']:.0f} min", f"max {s['max_saved_min']:.0f} min", delta_color="off")
            k[2].metric("Greedy stranded, optimizer arrived", s["greedy_stranded_where_optimal_succeeds"])
            k[3].metric("Slowest optimizer run", f"{s['max_optimal_runtime_ms']:.0f} ms")
            show(charts.savings_chart(rt["rows"], pal), "m3_savings")
            st.dataframe(pd.DataFrame([{
                "Corridor": r["corridor"].replace(" -> ", " → "), "Vehicle": r["vehicle"], "Candidates": r["candidates"],
                "Optimal (min)": r["optimal_min"], "Stops": r["optimal_stops"], "Solve (ms)": r["optimal_runtime_ms"],
                "Greedy (min)": r["greedy_min"] if r["greedy_feasible"] else "STRANDED",
                "Saved (min)": r["saved_vs_greedy_min"], "Greedy+trim (min)": r["greedy_trim_min"],
                "Saved vs trim (min)": r["saved_vs_greedy_trim_min"],
            } for r in rt["rows"]]).astype({"Greedy (min)": str}), hide_index=True, use_container_width=True)
            with st.expander("Pruning cost and router scaling"):
                st.markdown("Dominance pruning: extra trip minutes vs. the unpruned corridor, and solve time.")
                st.dataframe(pd.DataFrame([{"Cell (mi)": float(c), **v} for c, v in results["pruning"]["by_cell"].items()]),
                             hide_index=True, use_container_width=True)
                sc = results["router_scaling"]
                st.markdown(f"Router scaling on {sc['corridor'].replace(' -> ', ' → ')} ({sc['vehicle']}).")
                st.dataframe(pd.DataFrame(sc["by_candidates"]), hide_index=True, use_container_width=True)
                st.dataframe(pd.DataFrame(sc["by_soc_step"]), hide_index=True, use_container_width=True)


@st.cache_resource(max_entries=64, show_spinner=False)
def _cached_sweep(_result: TripComparison, trip_key: str, stop_index: int, vehicle_name: str, circuity: float,
                  speed: float) -> List[Any]:
    """Sweep for one stop. ``_result`` is not hashed, so ``trip_key`` identifies the trip."""
    return departure_soc_sweep(_result.optimal, stop_index, VEHICLES[vehicle_name], HighwayDistanceModel(circuity, speed),
                               _result.candidate_set.candidates)


# ======================================================================== main
MODES = {
    "1 · Trip Optimizer": mode_trip_optimizer,
    "2 · Charger Deserts": mode_charger_deserts,
    "3 · Trade-Off & DS&A Lab": mode_lab,
}


def main() -> None:
    with st.sidebar:
        st.markdown("## ⚡ EV Trip Optimizer")
        mode = st.radio("Mode", list(MODES), key="mode", label_visibility="collapsed")
        st.divider()
    circuity, speed = model_settings()
    MODES[mode](circuity, speed)
    with st.sidebar:
        st.divider()
        meta = load_metadata()
        summary = summarize(get_stations())
        st.caption(
            f"**Data:** {summary['stations']:,} public, available U.S. DC fast-charging stations "
            f"({summary['dc_fast_ports']:,} ports, {summary['networks']} networks) from the AFDC API, "
            f"snapshot {meta['fetched_at_utc'][:10]}. Charger power was imputed for "
            f"{summary['imputed_count']} stations ({summary['imputed_pct']:.2f}%). "
            "Routing uses a circuity-adjusted distance model, not turn-by-turn roads."
        )


main()
