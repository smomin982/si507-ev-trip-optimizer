"""Plotly figure builders for the Streamlit app.

Kept free of any Streamlit import so every figure can be built and inspected
in a test. Colour does one job per chart:

* **identity** (which algorithm) - two fixed categorical hues, blue for the
  optimizer and orange for greedy, never reassigned;
* **magnitude** (charger speed) - one blue ramp, light = slow, dark = fast
  (inverted on a dark background so "fast" is still the most prominent);
* **status** (desert, single point of failure) - reserved red/amber/green.

Text always uses the theme's text colour, never a series colour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import plotly.graph_objects as go

from src.afdc_cleaning import POWER_TIERS, power_tier
from src.corridor_analysis import CorridorReport
from src.geo import interpolate_great_circle
from src.models import EVVehicle, TripItinerary, format_minutes
from src.tradeoff import StopAlternative, SweepPoint

LatLon = Tuple[float, float]


@dataclass(frozen=True)
class Palette:
    """All colours a chart may use, for one background mode."""

    dark: bool
    optimal: str
    greedy: str
    third: str
    tiers: Tuple[str, ...]
    good: str
    warning: str
    critical: str
    surface: str
    grid: str
    text: str
    muted: str
    map_style: str

    def tier_color(self, tier: str) -> str:
        return self.tiers[POWER_TIERS.index(tier)]


LIGHT = Palette(
    dark=False, optimal="#2a78d6", greedy="#eb6834", third="#1baf7a",
    tiers=("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"),
    good="#0ca30c", warning="#fab219", critical="#d03b3b",
    surface="#F6F7F4", grid="#D8DDD7", text="#1B2420", muted="#5E6964", map_style="carto-positron",
)
DARK = Palette(
    dark=True, optimal="#3987e5", greedy="#d95926", third="#199e70",
    tiers=("#184f95", "#256abf", "#3987e5", "#86b6ef", "#cde2fb"),
    good="#0ca30c", warning="#fab219", critical="#e66767",
    surface="#0e1117", grid="#2f3136", text="#f0efec", muted="#a3a29b", map_style="carto-darkmatter",
)


def palette_for(dark: bool) -> Palette:
    return DARK if dark else LIGHT


def _style(fig: go.Figure, pal: Palette, height: int = 380, legend: bool = True) -> go.Figure:
    """Shared quiet styling: top legend, tight margins, transparent background.

    Text, axis and grid colours are deliberately left unset: Streamlit's
    Plotly theme fills them in to match the page (light or dark), so labels
    stay legible even if the page theme is not what the palette assumed.
    """
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=56 if legend else 20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13, family="Overpass, sans-serif"),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(font_size=13),
        barcornerradius=4,
    )
    return fig


def _map_view(lats: Sequence[float], lons: Sequence[float]) -> Dict[str, Any]:
    """Centre and zoom that fit all points.

    MapLibre shows ``360 / (512 * 2**zoom)`` degrees of longitude per pixel,
    so a span of S degrees fits a ~560 px wide map at ``log2(560*360/(512*S))``.
    Latitude is weighted for the map's aspect ratio and Mercator stretching.
    """
    lat_lo, lat_hi, lon_lo, lon_hi = min(lats), max(lats), min(lons), max(lons)
    span = max(lon_hi - lon_lo, (lat_hi - lat_lo) * 2.0, 0.4) * 1.3
    zoom = max(2.0, min(10.0, math.log2(560.0 * 360.0 / (512.0 * span))))
    return dict(center=dict(lat=(lat_lo + lat_hi) / 2, lon=(lon_lo + lon_hi) / 2), zoom=zoom)


def _map_layout(fig: go.Figure, pal: Palette, lats: Sequence[float], lons: Sequence[float], height: int) -> go.Figure:
    fig.update_layout(
        map=dict(style=pal.map_style, **_map_view(lats, lons)),
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal.text, size=13, family="Overpass, sans-serif"),
        legend=dict(
            orientation="v", yanchor="top", y=0.99, xanchor="left", x=0.01,
            bgcolor="rgba(20,20,20,0.82)" if pal.dark else "rgba(255,255,255,0.9)", font=dict(color=pal.text, size=11),
        ),
        hoverlabel=dict(font_size=13),
    )
    return fig


# --------------------------------------------------------------------- Mode 1
def strip_map(optimal: TripItinerary, greedy: TripItinerary, pal: Palette, height: int = 250) -> go.Figure:
    """Both plans as straight-line strip maps: where each one stops, and at what charger speed.

    One horizontal track per plan, distance from the origin on the x-axis.
    Stops sit at their mile marker, coloured by charger speed tier and
    labelled with the charger's kW (labels are dropped when there are too
    many stops to read).
    """
    rows = [("Greedy heuristic", greedy, pal.greedy), ("State-Space Dijkstra", optimal, pal.optimal)]
    fig = go.Figure()
    stop_rows: List[Tuple[str, float, Any]] = []
    for name, it, color in rows:
        if not it.legs:
            continue
        miles = 0.0
        for leg in it.legs:
            miles += leg.distance_miles
            if leg.station is not None:
                stop_rows.append((name, miles, leg))
        fig.add_trace(go.Scatter(x=[0, miles], y=[name, name], mode="lines", line=dict(color=color, width=5),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[0], y=[name], mode="markers", marker=dict(size=11, color=pal.text),
                                 hovertext=[it.origin.name], hoverinfo="text", showlegend=False))
        if it.feasible:
            fig.add_trace(go.Scatter(x=[miles], y=[name], mode="markers",
                                     marker=dict(size=12, color=pal.text, symbol="square"),
                                     hovertext=[f"{it.destination.name}: arrive with {it.legs[-1].arrive_soc_pct:.0f}%"],
                                     hoverinfo="text", showlegend=False))
    label_stops = len(stop_rows) <= 14
    for tier in POWER_TIERS:
        tier_rows = [r for r in stop_rows if power_tier(r[2].charger_power_kw) == tier]
        if not tier_rows:
            continue
        fig.add_trace(go.Scatter(
            x=[m for _, m, _ in tier_rows], y=[n for n, _, _ in tier_rows],
            mode="markers+text" if label_stops else "markers",
            marker=dict(size=17, color=pal.tier_color(tier), line=dict(color=pal.surface, width=2.5)),
            text=[f"{leg.charger_power_kw:.0f} kW" for _, _, leg in tier_rows], textposition="top center",
            name=f"Charger {tier}",
            customdata=[[leg.station.label, leg.station.network, leg.charger_power_kw, leg.arrive_soc_pct,
                         leg.charge_to_soc_pct, leg.charge_minutes] for _, _, leg in tier_rows],
            hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]}, %{customdata[2]:.0f} kW<br>"
                           "mile %{x:.0f}: charge %{customdata[3]:.0f}% → %{customdata[4]:.0f}% in "
                           "%{customdata[5]:.0f} min<extra></extra>"),
        ))
    for name, it, _ in rows:
        if it.legs and not it.feasible:
            fig.add_trace(go.Scatter(
                x=[it.total_distance_miles], y=[name], mode="markers+text",
                marker=dict(size=17, color=pal.critical, symbol="x", line=dict(color=pal.surface, width=1.5)),
                text=["stranded"], textposition="middle right", name="Stranded",
                hovertext=[it.failure_reason], hoverinfo="text",
            ))
    longest = max((it.total_distance_miles for _, it, _ in rows if it.legs), default=1.0)
    fig.update_xaxes(title_text="Road miles from the origin", range=[-0.03 * longest, 1.07 * longest],
                     showgrid=False, zeroline=False)
    fig.update_yaxes(categoryorder="array", categoryarray=[name for name, _, _ in rows], showgrid=False,
                     range=[-0.6, 1.75])
    return _style(fig, pal, height)


def trip_map(
    optimal: TripItinerary,
    greedy: TripItinerary,
    pal: Palette,
    optimal_path: Optional[Sequence[LatLon]] = None,
    greedy_path: Optional[Sequence[LatLon]] = None,
    candidates: Sequence[Any] = (),
    height: int = 520,
) -> go.Figure:
    """Both routes on a map; charging stops coloured by charger speed tier."""
    fig = go.Figure()
    all_lats: List[float] = [optimal.origin.lat, optimal.destination.lat]
    all_lons: List[float] = [optimal.origin.lon, optimal.destination.lon]

    if candidates:
        fig.add_trace(go.Scattermap(
            lat=[s.lat for s in candidates], lon=[s.lon for s in candidates], mode="markers",
            marker=dict(size=5, color=pal.muted, opacity=0.45), name=f"Candidate chargers ({len(candidates)})",
            hoverinfo="skip",
        ))

    def waypoints(it: TripItinerary) -> List[LatLon]:
        pts = [(it.origin.lat, it.origin.lon)]
        pts += [(leg.to_lat, leg.to_lon) for leg in it.legs]
        return pts

    for it, path, color, label, width in (
        (greedy, greedy_path, pal.greedy, "Greedy heuristic", 3),
        (optimal, optimal_path, pal.optimal, "State-Space Dijkstra", 4),
    ):
        if not it.legs:
            continue
        pts = list(path) if path else waypoints(it)
        suffix = "" if it.feasible else " (stranded)"
        fig.add_trace(go.Scattermap(
            lat=[p[0] for p in pts], lon=[p[1] for p in pts], mode="lines",
            line=dict(color=color, width=width), name=label + suffix, hoverinfo="skip",
        ))
        all_lats += [p[0] for p in pts]
        all_lons += [p[1] for p in pts]

    # Stops: a surface-coloured ring under a tier-coloured dot.
    stop_rows = []
    for it, label in ((greedy, "Greedy"), (optimal, "Optimal")):
        for n, leg in enumerate(it.stops, start=1):
            stop_rows.append((leg, f"{label} stop {n}"))
    if stop_rows:
        fig.add_trace(go.Scattermap(
            lat=[leg.to_lat for leg, _ in stop_rows], lon=[leg.to_lon for leg, _ in stop_rows], mode="markers",
            marker=dict(size=19, color=pal.surface), hoverinfo="skip", showlegend=False,
        ))
    for tier in POWER_TIERS:
        rows = [(leg, who) for leg, who in stop_rows if power_tier(leg.charger_power_kw) == tier]
        if not rows:
            continue
        fig.add_trace(go.Scattermap(
            lat=[leg.to_lat for leg, _ in rows], lon=[leg.to_lon for leg, _ in rows], mode="markers",
            marker=dict(size=13, color=pal.tier_color(tier)), name=f"Stop: {tier}",
            customdata=[[who, leg.station.label, leg.station.network, leg.charger_power_kw, leg.arrive_soc_pct,
                         leg.charge_to_soc_pct, leg.charge_minutes] for leg, who in rows],
            hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]} · "
                           "%{customdata[3]:.0f} kW charger<br>Charge %{customdata[4]:.0f}% → %{customdata[5]:.0f}% "
                           "in %{customdata[6]:.0f} min<extra></extra>"),
        ))
    ends = [optimal.origin, optimal.destination]
    fig.add_trace(go.Scattermap(
        lat=[p.lat for p in ends], lon=[p.lon for p in ends], mode="markers+text",
        marker=dict(size=14, color=pal.text), text=[p.name for p in ends], textposition="top right",
        textfont=dict(color=pal.text, size=13), name="Origin / destination", hoverinfo="text", showlegend=False,
    ))
    if not greedy.feasible and greedy.legs:
        last = greedy.legs[-1]
        fig.add_trace(go.Scattermap(
            lat=[last.to_lat], lon=[last.to_lon], mode="markers", marker=dict(size=16, color=pal.critical),
            name="Greedy stranded here", hovertext=[greedy.failure_reason], hoverinfo="text",
        ))
    return _map_layout(fig, pal, all_lats, all_lons, height)


def soc_profile_chart(
    optimal: TripItinerary, greedy: TripItinerary, vehicle: EVVehicle, pal: Palette, height: int = 380
) -> go.Figure:
    """Battery sawtooth: state of charge versus distance for both algorithms."""
    fig = go.Figure()
    peak = max(frac for _, _, frac in vehicle.charge_curve)
    band = [(lo, hi) for lo, hi, frac in vehicle.charge_curve if frac == peak]
    band_lo, band_hi = band[0][0], band[-1][1]
    fig.add_hrect(y0=band_lo, y1=band_hi, fillcolor=pal.good, opacity=0.08, line_width=0,
                  annotation_text=f"peak charging power: {band_lo:.0f}–{band_hi:.0f}%",
                  annotation_position="top left", annotation_font=dict(size=12))
    for it, color, label in ((greedy, pal.greedy, "Greedy heuristic"), (optimal, pal.optimal, "State-Space Dijkstra")):
        profile = it.soc_profile()
        if not profile:
            continue
        fig.add_trace(go.Scatter(
            x=[p[0] for p in profile], y=[p[1] for p in profile], mode="lines+markers",
            line=dict(color=color, width=2), marker=dict(size=7, color=color, line=dict(color=pal.surface, width=1.5)),
            name=label + ("" if it.feasible else " (stranded)"),
            hovertemplate="mile %{x:.0f}: %{y:.0f}%<extra>" + label + "</extra>",
        ))
    fig.add_hline(y=optimal.min_reserve_soc_pct, line=dict(color=pal.critical, width=1),
                  annotation_text=f"reserve {optimal.min_reserve_soc_pct:.0f}%", annotation_position="bottom right",
                  annotation_font=dict(size=12))
    fig.update_xaxes(title_text="Distance driven (road miles)", rangemode="tozero")
    fig.update_yaxes(title_text="Battery state of charge (%)", range=[min(0, optimal.min_arrival_soc_pct, greedy.min_arrival_soc_pct) - 2, 104])
    fig.update_layout(hovermode="closest")
    return _style(fig, pal, height)


def time_breakdown_chart(optimal: TripItinerary, greedy: TripItinerary, pal: Palette, height: int = 210) -> go.Figure:
    """Where the minutes go: driving vs charging vs plug-in overhead, per algorithm."""
    rows = [("State-Space Dijkstra", optimal), ("Greedy heuristic", greedy)]
    rows = [(name, it) for name, it in rows if it.feasible]
    parts = (("Driving", "drive_minutes", pal.tiers[2]), ("Charging", "charge_minutes", pal.greedy),
             ("Plug-in overhead", "overhead_minutes", pal.muted))
    fig = go.Figure()
    for label, attr, color in parts:
        fig.add_trace(go.Bar(
            y=[name for name, _ in rows], x=[getattr(it, attr) for _, it in rows], orientation="h", name=label,
            marker=dict(color=color, line=dict(color=pal.surface, width=2)), width=0.45,
            hovertemplate="%{y}: %{x:.0f} min " + label.lower() + "<extra></extra>",
        ))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Minutes")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, pal, height)


# --------------------------------------------------------------------- Mode 2
def corridor_map(report: CorridorReport, pal: Palette, height: int = 500) -> go.Figure:
    """Corridor chargers by speed tier, desert segments and single points of failure."""
    o, d = report.origin, report.destination

    def at(mile: float) -> LatLon:
        fraction = 0.0 if report.route_miles <= 0 else max(0.0, min(1.0, mile / report.route_miles))
        return interpolate_great_circle(o.lat, o.lon, d.lat, d.lon, fraction)

    def segment(start: float, end: float) -> List[LatLon]:
        steps = max(2, int((end - start) // 20) + 2)
        return [at(start + (end - start) * i / (steps - 1)) for i in range(steps)]

    fig = go.Figure()
    route = segment(0.0, report.route_miles)
    fig.add_trace(go.Scattermap(lat=[p[0] for p in route], lon=[p[1] for p in route], mode="lines",
                                line=dict(color=pal.muted, width=2), name="Route (geodesic)", hoverinfo="skip"))
    deserts = report.deserts
    if deserts:
        lats: List[Optional[float]] = []
        lons: List[Optional[float]] = []
        for gap in deserts:
            pts = segment(gap.start_mile, gap.end_mile)
            lats += [p[0] for p in pts] + [None]
            lons += [p[1] for p in pts] + [None]
        fig.add_trace(go.Scattermap(lat=lats, lon=lons, mode="lines", line=dict(color=pal.critical, width=7),
                                    name=f"Charger desert ({len(deserts)})", hoverinfo="skip"))
    for tier in POWER_TIERS:
        rows = [cs for cs in report.stations if cs.tier == tier]
        if not rows:
            continue
        fig.add_trace(go.Scattermap(
            lat=[cs.station.lat for cs in rows], lon=[cs.station.lon for cs in rows], mode="markers",
            marker=dict(size=8, color=pal.tier_color(tier), opacity=0.9), name=f"{tier} ({len(rows)})",
            customdata=[[cs.station.label, cs.station.network, cs.usable_power_kw, cs.mile_marker, cs.station.dc_fast_ports]
                        for cs in rows],
            hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]:.0f} kW · "
                           "%{customdata[4]} DC ports<br>mile %{customdata[3]:.0f}<extra></extra>"),
        ))
    spof = report.single_points_of_failure
    if spof:
        fig.add_trace(go.Scattermap(lat=[s.lat for s in spof], lon=[s.lon for s in spof], mode="markers",
                                    marker=dict(size=22, color=pal.surface), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattermap(
            lat=[s.lat for s in spof], lon=[s.lon for s in spof], mode="markers",
            marker=dict(size=15, color=pal.warning), name=f"Single point of failure ({len(spof)})",
            hovertext=[f"<b>Single point of failure</b><br>{s.label}<br>{s.network}" for s in spof], hoverinfo="text",
        ))
    fig.add_trace(go.Scattermap(lat=[o.lat, d.lat], lon=[o.lon, d.lon], mode="markers+text",
                                marker=dict(size=14, color=pal.text), text=[o.name, d.name], textposition="top right",
                                textfont=dict(color=pal.text, size=13), hoverinfo="text", showlegend=False))
    lats_all = [o.lat, d.lat] + [cs.station.lat for cs in report.stations]
    lons_all = [o.lon, d.lon] + [cs.station.lon for cs in report.stations]
    return _map_layout(fig, pal, lats_all, lons_all, height)


def density_chart(report: CorridorReport, pal: Palette, height: int = 340) -> go.Figure:
    """Chargers per stretch of route, stacked by speed tier; deserts shaded."""
    fig = go.Figure()
    centers = [start + report.bin_miles / 2 for start, _ in report.density_bins]
    for tier in POWER_TIERS:
        counts = [counts[tier] for _, counts in report.density_bins]
        if not any(counts):
            continue
        fig.add_trace(go.Bar(
            x=centers, y=counts, name=tier, marker=dict(color=pal.tier_color(tier), line=dict(color=pal.surface, width=1)),
            hovertemplate="mile %{x:.0f} ± " + f"{report.bin_miles / 2:.0f}" + ": %{y} × " + tier + "<extra></extra>",
        ))
    for gap in report.deserts:
        fig.add_vrect(x0=gap.start_mile, x1=gap.end_mile, fillcolor=pal.critical, opacity=0.14, line_width=0)
    if report.deserts:
        fig.add_annotation(x=report.deserts[0].start_mile, y=1.0, yref="paper", xanchor="left", showarrow=False,
                           text="shaded = charger desert", font=dict(size=12))
    fig.update_layout(barmode="stack", bargap=0.15)
    fig.update_xaxes(title_text="Mile marker along the route (road miles)", range=[0, max(report.route_miles, report.bin_miles)])
    fig.update_yaxes(title_text=f"Chargers per {report.bin_miles:.0f} miles", rangemode="tozero")
    return _style(fig, pal, height)


def power_histogram(report: CorridorReport, pal: Palette, height: int = 340) -> go.Figure:
    """Charger-speed distribution across the corridor (one bar per tier)."""
    counts = report.tier_counts
    total = max(1, sum(counts.values()))
    fig = go.Figure(go.Bar(
        x=list(POWER_TIERS), y=[counts[t] for t in POWER_TIERS], marker=dict(color=list(pal.tiers)), width=0.55,
        text=[f"{counts[t]}" for t in POWER_TIERS], textposition="outside",
        customdata=[100.0 * counts[t] / total for t in POWER_TIERS],
        hovertemplate="%{x}: %{y} stations (%{customdata:.0f}%)<extra></extra>", cliponaxis=False,
    ))
    fig.update_xaxes(title_text="Charger power available to this car (kW)", tickangle=0, tickmode="array",
                     tickvals=list(POWER_TIERS), ticktext=[t.replace(" kW", "").replace("-", "–") for t in POWER_TIERS])
    fig.update_yaxes(title_text="Stations in corridor", rangemode="tozero")
    return _style(fig, pal, height, legend=False)


def gap_chart(report: CorridorReport, pal: Palette, height: int = 300) -> go.Figure:
    """Every inter-charger gap along the route against the safe hop range."""
    gaps = [g for g in report.gaps if g.length_miles > 0.5]
    fig = go.Figure(go.Bar(
        x=[(g.start_mile + g.end_mile) / 2 for g in gaps], y=[g.length_miles for g in gaps],
        width=[max(g.length_miles * 0.9, 1.5) for g in gaps],
        marker=dict(color=[pal.critical if g.is_desert else pal.tiers[2] for g in gaps]),
        customdata=[[g.from_label, g.to_label] for g in gaps],
        hovertemplate="%{y:.0f} mi with no charger<br>%{customdata[0]} → %{customdata[1]}<extra></extra>",
    ))
    fig.add_hline(y=report.hop_range_miles, line=dict(color=pal.critical, width=1),
                  annotation_text=f"safe hop range {report.hop_range_miles:.0f} mi", annotation_position="top left",
                  annotation_font=dict(size=12))
    fig.update_xaxes(title_text="Mile marker along the route (road miles)", range=[0, report.route_miles])
    fig.update_yaxes(title_text="Gap to next charger (mi)", rangemode="tozero")
    return _style(fig, pal, height, legend=False)


# --------------------------------------------------------------------- Mode 3
def departure_sweep_chart(points: Sequence[SweepPoint], chosen_soc: float, pal: Palette, height: int = 360) -> go.Figure:
    """Total trip time versus the SoC at which the car leaves the selected stop."""
    ok = [p for p in points if p.total_minutes is not None]
    fig = go.Figure()
    if ok:
        fig.add_trace(go.Scatter(
            x=[p.depart_soc_pct for p in ok], y=[p.total_minutes for p in ok], mode="lines+markers",
            line=dict(color=pal.optimal, width=2), marker=dict(size=8, color=pal.optimal, line=dict(color=pal.surface, width=2)),
            name="Total trip time (rest of trip re-optimized)",
            customdata=[[format_minutes(p.total_minutes), p.charge_here_minutes, p.downstream_stops] for p in ok],
            hovertemplate=("Leave at %{x:.0f}%: <b>%{customdata[0]}</b><br>%{customdata[1]:.0f} min charging here, "
                           "%{customdata[2]} more stop(s)<extra></extra>"),
        ))
        best = min(ok, key=lambda p: (p.total_minutes, p.depart_soc_pct))
        picked = next((p for p in ok if abs(p.depart_soc_pct - chosen_soc) < 1e-6), best)
        fig.add_trace(go.Scatter(
            x=[picked.depart_soc_pct], y=[picked.total_minutes], mode="markers+text",
            marker=dict(size=15, color=pal.greedy, line=dict(color=pal.surface, width=2)),
            text=[f"optimizer leaves at {picked.depart_soc_pct:.0f}%"], textposition="bottom right",
            name="Optimizer's choice", hoverinfo="skip",
        ))
    infeasible = [p.depart_soc_pct for p in points if p.total_minutes is None]
    if infeasible:
        fig.add_vrect(x0=min(infeasible) - 2.5, x1=max(infeasible) + 2.5, fillcolor=pal.critical, opacity=0.10, line_width=0,
                      annotation_text="cannot continue", annotation_position="top left",
                      annotation_font=dict(size=12))
    fig.update_xaxes(title_text="State of charge when leaving this stop (%)", dtick=10)
    fig.update_yaxes(title_text="Total trip time (min)")
    return _style(fig, pal, height)


def charge_curve_chart(vehicle: EVVehicle, power_kw: float, arrive_soc: float, chosen_soc: float, pal: Palette,
                       height: int = 360) -> go.Figure:
    """Minutes on the charger versus target SoC: the knee of the charging curve."""
    start = max(0.0, arrive_soc)
    xs = [start + (100.0 - start) * i / 200 for i in range(201)]
    ys = [vehicle.charging_time_minutes(start, x, power_kw) for x in xs]
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="lines", line=dict(color=pal.optimal, width=2), fill="tozeroy",
        fillcolor="rgba(42,120,214,0.10)", name="Charging time",
        hovertemplate="to %{x:.0f}%: %{y:.0f} min<extra></extra>",
    ))
    target = min(100.0, max(start, chosen_soc))
    fig.add_trace(go.Scatter(
        x=[target], y=[vehicle.charging_time_minutes(start, target, power_kw)], mode="markers",
        marker=dict(size=14, color=pal.greedy, line=dict(color=pal.surface, width=2)), name="Optimizer's choice",
        hovertemplate="optimizer stops at %{x:.0f}% after %{y:.0f} min<extra></extra>",
    ))
    for edge in vehicle.charge_breakpoints()[1:-1]:
        if edge > start:
            fig.add_vline(x=edge, line=dict(color=pal.muted, width=1), opacity=0.35)
    fig.update_xaxes(title_text="Charge target (%)", range=[start, 100])
    fig.update_yaxes(title_text=f"Minutes charging from {start:.0f}% at {min(power_kw, vehicle.max_charge_kw):.0f} kW",
                     rangemode="tozero")
    return _style(fig, pal, height)


def alternatives_chart(rows: Sequence[StopAlternative], pal: Palette, limit: int = 10) -> go.Figure:
    """Chosen stop versus nearby chargers: detour driving + plug-in + charging."""
    feasible = [r for r in rows if r.feasible]
    shown = feasible[:limit]
    chosen = next((r for r in feasible if r.is_chosen), None)
    if chosen is not None and chosen not in shown:
        shown = shown[:-1] + [chosen]
    base_drive = min((r.drive_minutes for r in shown), default=0.0)
    labels = [("★ " if r.is_chosen else "") + f"{r.station.name[:34]} · {r.usable_power_kw:.0f} kW" for r in shown]
    fig = go.Figure()
    series = (
        ("Extra driving (detour)", [r.drive_minutes - base_drive for r in shown], pal.tiers[2]),
        ("Plug-in overhead", [r.overhead_minutes for r in shown], pal.muted),
        ("Charging", [r.charge_minutes for r in shown], pal.greedy),
    )
    for name, values, color in series:
        fig.add_trace(go.Bar(
            y=labels, x=values, orientation="h", name=name, width=0.55,
            marker=dict(color=color, line=dict(color=pal.surface, width=2)),
            hovertemplate="%{y}<br>" + name + ": %{x:.1f} min<extra></extra>",
        ))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="Minutes this stop costs (driving beyond the shortest option + plug-in + charging)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, pal, 120 + 40 * max(1, len(shown)))


def index_scaling_chart(rows: Sequence[Dict[str, Any]], kind: str, pal: Palette, height: int = 380) -> go.Figure:
    """Query latency versus dataset size (log-log) for KD-tree and linear scan."""
    if kind not in ("radius", "corridor"):
        raise ValueError("kind must be 'radius' or 'corridor'")
    ns = [r["n"] for r in rows]
    series = [("KD-tree (custom)", f"{kind}_kd_us", pal.optimal), ("Linear scan (brute force)", f"{kind}_linear_us", pal.greedy)]
    if kind == "radius" and all("radius_numpy_linear_us" in r for r in rows):
        series.append(("Linear scan, NumPy-vectorised", "radius_numpy_linear_us", pal.third))
    fig = go.Figure()
    for name, key, color in series:
        fig.add_trace(go.Scatter(
            x=ns, y=[r[key] for r in rows], mode="lines+markers", name=name, line=dict(color=color, width=2),
            marker=dict(size=8, color=color, line=dict(color=pal.surface, width=2)),
            hovertemplate="N=%{x:,}: %{y:,.1f} µs/query<extra>" + name + "</extra>",
        ))
    fig.update_xaxes(title_text="Stations in the index (N, log scale)", type="log")
    fig.update_yaxes(title_text="Microseconds per query (log scale)", type="log")
    return _style(fig, pal, height)


def savings_chart(rows: Sequence[Dict[str, Any]], pal: Palette, height: int = 520) -> go.Figure:
    """Minutes saved by the optimizer over greedy for every benchmark trip."""
    ok = [r for r in rows if r.get("saved_vs_greedy_min") is not None]
    ok.sort(key=lambda r: r["saved_vs_greedy_min"], reverse=True)
    labels = [f"{r['corridor'].replace(' -> ', ' → ')} · {r['vehicle'].split(' (')[0]}" for r in ok]
    fig = go.Figure(go.Bar(
        y=labels, x=[r["saved_vs_greedy_min"] for r in ok], orientation="h", marker=dict(color=pal.optimal), width=0.7,
        customdata=[[r["optimal_min"], r["greedy_min"]] for r in ok],
        hovertemplate="%{y}<br>saved %{x:.0f} min (optimal %{customdata[0]:.0f} vs greedy %{customdata[1]:.0f})<extra></extra>",
    ))
    fig.update_xaxes(title_text="Minutes saved vs greedy heuristic")
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    return _style(fig, pal, max(height, 40 + 17 * len(ok)), legend=False)
