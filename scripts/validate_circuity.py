#!/usr/bin/env python3
"""Calibrate the highway circuity factor and speed against real OSRM routes.

For a fixed list of city pairs this asks the public OSRM demo server for the
real driving route and compares it with the great-circle distance:

    circuity = OSRM road miles / great-circle miles
    speed    = OSRM road miles / OSRM hours

Results are written to ``data/circuity_validation.json`` and quoted in
``SPEC.md``. This script needs the internet; nothing else in the project does.

    python scripts/validate_circuity.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cities import get_city  # noqa: E402
from src.geo import haversine_miles  # noqa: E402
from src.routing_distance import DEFAULT_CIRCUITY, DEFAULT_SPEED_MPH, OSRMClient  # noqa: E402

PAIRS = [
    ("Ann Arbor, MI", "New York, NY"),
    ("Ann Arbor, MI", "Chicago, IL"),
    ("Denver, CO", "Salt Lake City, UT"),
    ("Chicago, IL", "Austin, TX"),
    ("Los Angeles, CA", "Phoenix, AZ"),
    ("Seattle, WA", "Bozeman, MT"),
    ("Atlanta, GA", "Miami, FL"),
    ("Minneapolis, MN", "Billings, MT"),
    ("Boston, MA", "Washington, DC"),
    ("Dallas, TX", "Denver, CO"),
    ("San Francisco, CA", "Los Angeles, CA"),
    ("Portland, OR", "Boise, ID"),
    ("Nashville, TN", "Atlanta, GA"),
    ("Kansas City, MO", "Denver, CO"),
    ("Houston, TX", "New Orleans, LA"),
    ("Las Vegas, NV", "Salt Lake City, UT"),
    ("Chicago, IL", "Minneapolis, MN"),
    ("Pittsburgh, PA", "Philadelphia, PA"),
    ("St. Louis, MO", "Oklahoma City, OK"),
    ("Charlotte, NC", "Jacksonville, FL"),
    ("Cleveland, OH", "Boston, MA"),
    ("El Paso, TX", "San Antonio, TX"),
    ("Sacramento, CA", "Portland, OR"),
    ("Omaha, NE", "Chicago, IL"),
]


def main() -> int:
    client = OSRMClient(timeout_s=30.0)
    rows = []
    for origin_name, dest_name in PAIRS:
        a, b = get_city(origin_name), get_city(dest_name)
        route = client.route([(a.lat, a.lon), (b.lat, b.lon)])
        time.sleep(1.1)  # the demo server asks for at most ~1 request/second
        if route is None:
            print(f"  {origin_name} -> {dest_name}: OSRM unavailable, skipped")
            continue
        gc = haversine_miles(a.lat, a.lon, b.lat, b.lon)
        row = {
            "origin": origin_name,
            "destination": dest_name,
            "great_circle_miles": round(gc, 1),
            "osrm_road_miles": round(route.distance_miles, 1),
            "osrm_drive_minutes": round(route.duration_minutes, 1),
            "circuity": round(route.distance_miles / gc, 4),
            "avg_speed_mph": round(route.distance_miles / (route.duration_minutes / 60.0), 1),
        }
        rows.append(row)
        print(f"  {origin_name:>18} -> {dest_name:<18} gc={gc:7.1f}  road={row['osrm_road_miles']:7.1f}  "
              f"circuity={row['circuity']:.3f}  speed={row['avg_speed_mph']:.1f} mph")
    if len(rows) < 5:
        print("Too few OSRM responses to calibrate; leaving the existing file untouched.")
        return 1
    circ = [r["circuity"] for r in rows]
    speed = [r["avg_speed_mph"] for r in rows]
    model_err = [abs(DEFAULT_CIRCUITY * r["great_circle_miles"] - r["osrm_road_miles"]) / r["osrm_road_miles"] for r in rows]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "OSRM public demo server (router.project-osrm.org), driving profile",
        "pairs": len(rows),
        "circuity_mean": round(statistics.mean(circ), 4),
        "circuity_median": round(statistics.median(circ), 4),
        "circuity_min": min(circ),
        "circuity_max": max(circ),
        "speed_mean_mph": round(statistics.mean(speed), 1),
        "speed_median_mph": round(statistics.median(speed), 1),
        "model_circuity": DEFAULT_CIRCUITY,
        "model_speed_mph": DEFAULT_SPEED_MPH,
        "model_distance_abs_error_mean_pct": round(100 * statistics.mean(model_err), 2),
        "model_distance_abs_error_max_pct": round(100 * max(model_err), 2),
        "routes": rows,
    }
    out = REPO_ROOT / "data" / "circuity_validation.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(rows)} routes: circuity mean {summary['circuity_mean']} (median {summary['circuity_median']}, "
          f"range {summary['circuity_min']}-{summary['circuity_max']}); speed mean {summary['speed_mean_mph']} mph")
    print(f"Model (x{DEFAULT_CIRCUITY}) distance error: mean {summary['model_distance_abs_error_mean_pct']}%, "
          f"max {summary['model_distance_abs_error_max_pct']}%")
    print(f"Wrote {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
