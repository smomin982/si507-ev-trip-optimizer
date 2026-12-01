"""Curated catalog of major U.S. cities used as trip endpoints.

Coordinates are city-centre points in decimal degrees (WGS84). Custom
latitude/longitude endpoints are supported everywhere via ``Location``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from src.models import Location

_CITY_ROWS: Tuple[Tuple[str, float, float], ...] = (
    ("Albuquerque, NM", 35.0844, -106.6504),
    ("Ann Arbor, MI", 42.2808, -83.7430),
    ("Atlanta, GA", 33.7490, -84.3880),
    ("Austin, TX", 30.2672, -97.7431),
    ("Billings, MT", 45.7833, -108.5007),
    ("Boise, ID", 43.6150, -116.2023),
    ("Boston, MA", 42.3601, -71.0589),
    ("Bozeman, MT", 45.6770, -111.0429),
    ("Charlotte, NC", 35.2271, -80.8431),
    ("Chicago, IL", 41.8781, -87.6298),
    ("Cincinnati, OH", 39.1031, -84.5120),
    ("Cleveland, OH", 41.4993, -81.6944),
    ("Columbus, OH", 39.9612, -82.9988),
    ("Dallas, TX", 32.7767, -96.7970),
    ("Denver, CO", 39.7392, -104.9903),
    ("Detroit, MI", 42.3314, -83.0458),
    ("El Paso, TX", 31.7619, -106.4850),
    ("Houston, TX", 29.7604, -95.3698),
    ("Indianapolis, IN", 39.7684, -86.1581),
    ("Jacksonville, FL", 30.3322, -81.6557),
    ("Kansas City, MO", 39.0997, -94.5786),
    ("Las Vegas, NV", 36.1699, -115.1398),
    ("Los Angeles, CA", 34.0522, -118.2437),
    ("Louisville, KY", 38.2527, -85.7585),
    ("Memphis, TN", 35.1495, -90.0490),
    ("Miami, FL", 25.7617, -80.1918),
    ("Milwaukee, WI", 43.0389, -87.9065),
    ("Minneapolis, MN", 44.9778, -93.2650),
    ("Nashville, TN", 36.1627, -86.7816),
    ("New Orleans, LA", 29.9511, -90.0715),
    ("New York, NY", 40.7128, -74.0060),
    ("Oklahoma City, OK", 35.4676, -97.5164),
    ("Omaha, NE", 41.2565, -95.9345),
    ("Orlando, FL", 28.5383, -81.3792),
    ("Philadelphia, PA", 39.9526, -75.1652),
    ("Phoenix, AZ", 33.4484, -112.0740),
    ("Pittsburgh, PA", 40.4406, -79.9959),
    ("Portland, OR", 45.5152, -122.6784),
    ("Raleigh, NC", 35.7796, -78.6382),
    ("Sacramento, CA", 38.5816, -121.4944),
    ("Salt Lake City, UT", 40.7608, -111.8910),
    ("San Antonio, TX", 29.4241, -98.4936),
    ("San Diego, CA", 32.7157, -117.1611),
    ("San Francisco, CA", 37.7749, -122.4194),
    ("Seattle, WA", 47.6062, -122.3321),
    ("St. Louis, MO", 38.6270, -90.1994),
    ("Tampa, FL", 27.9506, -82.4572),
    ("Washington, DC", 38.9072, -77.0369),
)

CITIES: Dict[str, Location] = {name: Location(name, lat, lon) for name, lat, lon in _CITY_ROWS}

#: Showcase corridors used by the benchmark suite and the app presets.
SHOWCASE_CORRIDORS: Tuple[Tuple[str, str], ...] = (
    ("Ann Arbor, MI", "New York, NY"),
    ("Denver, CO", "Salt Lake City, UT"),
    ("Chicago, IL", "Austin, TX"),
    ("Los Angeles, CA", "Phoenix, AZ"),
    ("Seattle, WA", "Bozeman, MT"),
    ("Atlanta, GA", "Miami, FL"),
    ("Minneapolis, MN", "Billings, MT"),
)


def city_names() -> List[str]:
    """All catalog city names in alphabetical order."""
    return sorted(CITIES)


def get_city(name: str) -> Location:
    """Look up a city by its exact catalog name (``KeyError`` if unknown)."""
    try:
        return CITIES[name]
    except KeyError:
        raise KeyError(f"Unknown city {name!r}; see src.cities.city_names()") from None
