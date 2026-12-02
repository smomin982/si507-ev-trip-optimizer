"""Visual identity for the Streamlit app: stylesheet and small HTML builders.

The look borrows from the subject itself. U.S. highway guide signs are white
lettering on green with a white inset border, set in Highway Gothic; the
sidebar is treated as that sign and the whole app is set in Overpass, the
open-source descendant of Highway Gothic. The main area is quiet paper with
ruled rows instead of boxed cards, so the charts carry the colour.

Colour roles (chrome only; chart colours live in ``src/charts.py``):

* sign green ``#0B5A43`` - sidebar ground, primary controls;
* sign yellow ``#F6C700`` - the one accent inside the sidebar;
* paper ``#F6F7F4`` / surface ``#FFFFFF`` - page and tables;
* ink ``#1B2420``, muted ``#5E6964``, rule ``#D8DDD7``.

Everything here returns plain strings and never imports Streamlit, so it can
be unit tested. All dynamic text is HTML-escaped. HTML is emitted without
leading indentation because Markdown would treat indented lines as code.
"""

from __future__ import annotations

from html import escape
from typing import List, Optional, Sequence, Tuple

from src.models import TripItinerary, format_minutes

SIGN_GREEN = "#0B5A43"
SIGN_YELLOW = "#F6C700"
PAPER = "#F6F7F4"
SURFACE = "#FFFFFF"
INK = "#1B2420"
MUTED = "#5E6964"
RULE = "#D8DDD7"
GOOD = "#0B6B3A"
BAD = "#B3261E"

APP_CSS = f"""
<style>
:root {{
  --ev-green: {SIGN_GREEN}; --ev-yellow: {SIGN_YELLOW}; --ev-paper: {PAPER}; --ev-surface: {SURFACE};
  --ev-ink: {INK}; --ev-muted: {MUTED}; --ev-rule: {RULE}; --ev-good: {GOOD}; --ev-bad: {BAD};
}}

/* Type: Overpass everywhere, with a system sans-serif behind it when Google Fonts is unreachable.
   Icon glyphs are spans with their own font and are deliberately not matched here. */
html, body, .stApp, [data-testid="stSidebar"], .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li,
.stApp label, .stApp button, .stApp input, .stApp textarea, .stApp table,
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="popover"] li {{
  font-family: "Overpass", system-ui, -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}}

/* Page frame: a readable measure, no Streamlit chrome band. */
[data-testid="stMainBlockContainer"] {{ max-width: 1240px; padding-top: 2.5rem; padding-bottom: 5rem; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMain"] h1 {{ letter-spacing: -0.015em; line-height: 1.08; padding-bottom: 0.15rem; }}
.ev-lede {{ color: var(--ev-muted); font-size: 1.05rem; margin: 0 0 1.4rem; max-width: 46rem; }}

/* The verdict: one sentence that states the result, then why. */
.ev-verdict {{ border-left: 6px solid var(--ev-green); padding: 0.2rem 0 0.2rem 1.1rem; margin: 0.4rem 0 1.2rem; }}
.ev-verdict.ev-bad {{ border-left-color: var(--ev-bad); }}
.ev-verdict h2 {{ font-size: 1.7rem; font-weight: 800; line-height: 1.15; margin: 0 0 0.35rem; padding: 0;
  letter-spacing: -0.01em; }}
.ev-verdict p {{ margin: 0; max-width: 52rem; color: var(--ev-ink); font-size: 1.02rem; line-height: 1.5; }}

/* Section headings: a rule above, a plain-language note beside. */
.ev-section {{ border-top: 1px solid var(--ev-rule); margin-top: 1.6rem; padding-top: 0.9rem; }}
.ev-section h3 {{ font-size: 1.15rem; font-weight: 700; margin: 0; padding: 0; }}
.ev-section p {{ color: var(--ev-muted); font-size: 0.92rem; margin: 0.15rem 0 0; max-width: 52rem; }}

/* Plan comparison: a ruled table, numbers aligned for scanning down a column. */
.ev-compare {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; background: var(--ev-surface);
  border: 1px solid var(--ev-rule); border-radius: 6px; overflow: hidden; }}
[data-testid="stMarkdownContainer"] table.ev-compare th,
[data-testid="stMarkdownContainer"] table.ev-compare td {{ border-left: none; border-right: none; border-top: none; }}
.ev-compare th {{ text-align: right; font-weight: 600; font-size: 0.82rem; color: var(--ev-muted);
  padding: 0.6rem 0.9rem; border-bottom: 1px solid var(--ev-rule); white-space: nowrap; }}
.ev-compare th:first-child, .ev-compare td:first-child {{ text-align: left; }}
.ev-compare th:last-child, .ev-compare td:last-child {{ text-align: left; }}
.ev-compare td {{ text-align: right; padding: 0.75rem 0.9rem; font-size: 1.02rem; border-bottom: 1px solid var(--ev-rule);
  white-space: nowrap; }}
.ev-compare tr:last-child td {{ border-bottom: none; }}
.ev-compare td.ev-total {{ font-size: 1.35rem; font-weight: 800; }}
.ev-compare td.ev-plan {{ font-weight: 700; }}
.ev-compare td.ev-outcome {{ white-space: normal; font-size: 0.92rem; min-width: 14rem; }}
.ev-swatch {{ display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 50%; margin-right: 0.5rem;
  vertical-align: baseline; }}
.ev-ok {{ color: var(--ev-good); font-weight: 700; }}
.ev-fail {{ color: var(--ev-bad); font-weight: 700; }}
.ev-note {{ color: var(--ev-muted); font-size: 0.88rem; margin: 0.5rem 0 0; }}

/* Stats as ruled figures rather than boxed cards. */
[data-testid="stMetric"] {{ border-top: 2px solid var(--ev-ink); padding-top: 0.5rem; }}
[data-testid="stMetricLabel"] p {{ font-size: 0.85rem; color: var(--ev-muted); }}
[data-testid="stMetricValue"] {{ font-weight: 800; font-variant-numeric: tabular-nums; font-size: 1.85rem;
  line-height: 1.15; }}

/* Sidebar as a highway guide sign. */
[data-testid="stSidebar"] {{ border-right: none; }}
.ev-sign {{ border: 2.5px solid #FFFFFF; border-radius: 12px; padding: 0.85rem 1rem 0.8rem; margin: 0 0 1.1rem; }}
.ev-sign .ev-sign-name {{ color: #FFFFFF; font-weight: 800; font-size: 1.4rem; line-height: 1.08;
  letter-spacing: 0.005em; margin: 0; }}
.ev-sign .ev-sign-sub {{ color: #D5E8E0; font-size: 0.84rem; line-height: 1.35; margin: 0.35rem 0 0; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ font-weight: 600; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.28); }}
.ev-side-note {{ color: #D5E8E0; font-size: 0.8rem; line-height: 1.45; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: #D5E8E0; opacity: 1; }}

/* Tabs and tables: slightly heavier labels, no shouting. */
[data-baseweb="tab"] p {{ font-weight: 600; font-size: 0.98rem; }}

/* Plotly maps: Streamlit does not ship MapLibre's stylesheet, so restore the attribution's placement. */
.maplibregl-ctrl-bottom-right {{ position: absolute; right: 0; bottom: 0; z-index: 2; pointer-events: none; }}
.maplibregl-ctrl-bottom-left, .maplibregl-ctrl-top-left, .maplibregl-ctrl-top-right {{ position: absolute;
  pointer-events: none; }}
.maplibregl-ctrl-attrib {{ font-size: 10px; line-height: 1.5; padding: 1px 6px; background: rgba(255,255,255,.75);
  color: #333; border-radius: 4px 0 0 0; pointer-events: auto; }}
.maplibregl-ctrl-attrib a {{ color: #333; text-decoration: none; }}
.maplibregl-ctrl-attrib-button {{ display: none; }}

@media (max-width: 760px) {{
  .ev-compare {{ display: block; overflow-x: auto; }}
  .ev-verdict h2 {{ font-size: 1.35rem; }}
}}
</style>
"""


def sign_html(name: str, subtitle: str) -> str:
    """The app name set as a guide-sign panel at the top of the sidebar."""
    return (
        f'<div class="ev-sign"><p class="ev-sign-name">{escape(name)}</p>'
        f'<p class="ev-sign-sub">{escape(subtitle)}</p></div>'
    )


def lede_html(text: str) -> str:
    """One muted line under the page title."""
    return f'<p class="ev-lede">{escape(text)}</p>'


def section_html(title: str, note: Optional[str] = None) -> str:
    """A ruled section heading with an optional plain-language note."""
    body = f"<h3>{escape(title)}</h3>"
    if note:
        body += f"<p>{escape(note)}</p>"
    return f'<div class="ev-section">{body}</div>'


def _join_powers(itinerary: TripItinerary) -> str:
    powers = sorted({round(leg.charger_power_kw) for leg in itinerary.stops})
    if not powers:
        return ""
    if len(powers) == 1:
        return f"{powers[0]} kW"
    if len(powers) == 2:
        return f"{powers[0]} and {powers[1]} kW"
    return f"{powers[0]} to {powers[-1]} kW"


def verdict(optimal: TripItinerary, greedy: TripItinerary) -> Tuple[str, str, bool]:
    """``(headline, explanation, is_bad)`` describing the comparison in plain words."""
    if not optimal.feasible:
        return (
            "No route keeps this car above its reserve.",
            "Neither planner can reach the destination with these chargers. Try a wider corridor, a lower "
            "reserve, more connector types, or a longer-range vehicle.",
            True,
        )
    if not greedy.feasible:
        where = greedy.legs[-1].to_name if greedy.legs else greedy.origin.name
        return (
            f"Greedy strands the car. The optimizer arrives in {format_minutes(optimal.total_minutes)}.",
            f"Driving as far as possible each leg leads to {where}, where no charger closer to "
            f"{greedy.destination.name} is within range even on a full battery. The optimizer plans every stop "
            f"together and gets there in {optimal.num_stops} stops.",
            False,
        )
    saved = greedy.total_minutes - optimal.total_minutes
    if saved < 0.5:
        return (
            "Both plans take the same time on this trip.",
            "With these chargers the simple rule happens to be as good as the optimal plan.",
            False,
        )
    charge_opt = optimal.charge_minutes + optimal.overhead_minutes
    charge_greedy = greedy.charge_minutes + greedy.overhead_minutes
    parts: List[str] = []
    if optimal.stops and greedy.stops:
        parts.append(
            f"It spends {format_minutes(charge_opt)} at chargers instead of {format_minutes(charge_greedy)}"
        )
        opt_avg = sum(l.charger_power_kw for l in optimal.stops) / len(optimal.stops)
        greedy_avg = sum(l.charger_power_kw for l in greedy.stops) / len(greedy.stops)
        if opt_avg > greedy_avg * 1.15:
            parts.append(f"by using {_join_powers(optimal)} chargers where greedy uses {_join_powers(greedy)}")
        opt_top = max(l.charge_to_soc_pct for l in optimal.stops)
        greedy_top = max(l.charge_to_soc_pct for l in greedy.stops)
        if opt_top < greedy_top - 1:
            parts.append(f"and by never charging past {opt_top:.0f}%")
    extra_miles = optimal.total_distance_miles - greedy.total_distance_miles
    explanation = " ".join(parts) + "." if parts else ""
    if extra_miles >= 0.5:
        shown = f"{extra_miles:.1f}" if extra_miles < 10 else f"{extra_miles:.0f}"
        explanation += f" That costs {shown} extra miles of driving."
    return (f"The optimizer arrives {format_minutes(saved)} sooner.", explanation.strip(), False)


def verdict_html(optimal: TripItinerary, greedy: TripItinerary) -> str:
    """The verdict as a headline and one explanatory sentence."""
    headline, explanation, bad = verdict(optimal, greedy)
    cls = "ev-verdict ev-bad" if bad else "ev-verdict"
    return f'<div class="{cls}"><h2>{escape(headline)}</h2><p>{escape(explanation)}</p></div>'


def _plan_row(name: str, color: str, itinerary: TripItinerary, runtime_ms: float, best_total: Optional[float]) -> str:
    swatch = f'<span class="ev-swatch" style="background:{escape(color)}"></span>'
    plan = f'<td class="ev-plan">{swatch}{escape(name)}</td>'
    if not itinerary.feasible and not itinerary.legs:
        blank = "<td>&ndash;</td>" * 6
        return f'<tr>{plan}{blank}<td class="ev-outcome"><span class="ev-fail">&#10005; No route</span></td></tr>'
    charging = itinerary.charge_minutes + itinerary.overhead_minutes
    if itinerary.feasible:
        total = f'<td class="ev-total">{escape(format_minutes(itinerary.total_minutes))}</td>'
        outcome = f'<span class="ev-ok">&#10003; Arrives</span> with {itinerary.legs[-1].arrive_soc_pct:.0f}% left'
    else:
        total = '<td class="ev-total">&ndash;</td>'
        where = itinerary.legs[-1].to_name if itinerary.legs else itinerary.origin.name
        outcome = f'<span class="ev-fail">&#10005; Stranded</span> at {escape(where)}'
    cells = (
        f"<td>{escape(format_minutes(itinerary.drive_minutes))}</td>"
        f"<td>{escape(format_minutes(charging))}</td>"
        f"<td>{itinerary.num_stops}</td>"
        f"<td>{itinerary.total_distance_miles:,.0f} mi</td>"
        f"<td>{itinerary.min_arrival_soc_pct:.0f}%</td>"
    )
    return f'<tr>{plan}{total}{cells}<td class="ev-outcome">{outcome}</td></tr>'


def comparison_table_html(
    rows: Sequence[Tuple[str, str, TripItinerary, float]],
) -> str:
    """Side-by-side plan comparison. ``rows`` are ``(name, swatch_colour, itinerary, runtime_ms)``."""
    feasible = [it.total_minutes for _, _, it, _ in rows if it.feasible]
    best = min(feasible) if feasible else None
    head = (
        "<tr><th>Plan</th><th>Total time</th><th>Driving</th><th>Charging and plug-in</th><th>Stops</th>"
        "<th>Distance</th><th>Lowest battery</th><th>Outcome</th></tr>"
    )
    body = "".join(_plan_row(name, color, it, ms, best) for name, color, it, ms in rows)
    return f'<table class="ev-compare"><thead>{head}</thead><tbody>{body}</tbody></table>'


def note_html(text: str) -> str:
    """A small muted line of supporting detail."""
    return f'<p class="ev-note">{escape(text)}</p>'
