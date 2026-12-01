"""Road distance and driving-time model, plus optional live OSRM refinement.

Two layers, deliberately separated:

* ``HighwayDistanceModel`` - what the optimizer plans with. Road miles are
  great-circle miles times a circuity factor; driving time is road miles at a
  constant highway speed. It is pure arithmetic, so building a corridor graph
  over hundreds of stations takes milliseconds and never touches the network.
  The default factors are calibrated against real OSRM routes by
  ``scripts/validate_circuity.py`` (results in ``data/circuity_validation.json``).

* ``OSRMClient`` - optional, display-only. The Streamlit app can ask the public
  OSRM demo server for real road geometry of the *winning* itinerary. Every
  failure (offline, timeout, throttling, bad payload) returns ``None`` and the
  caller falls back to great-circle segments. Tests never call it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.geo import GreatCircleSegment, haversine_miles, haversine_miles_vec, pairwise_haversine_miles

DEFAULT_CIRCUITY: float = 1.18
DEFAULT_SPEED_MPH: float = 65.0
OSRM_BASE_URL: str = "https://router.project-osrm.org/route/v1/driving"
METERS_PER_MILE: float = 1609.344

LatLon = Tuple[float, float]


@dataclass(frozen=True)
class HighwayDistanceModel:
    """Circuity-adjusted great-circle road model.

    Invariants (enforced):
        * ``circuity >= 1`` (a road is never shorter than the geodesic).
        * ``speed_mph > 0``.
        * ``road_miles`` is symmetric, zero for identical points, and obeys
          the triangle inequality (it is a constant multiple of a metric), so
          a detour through a third point never shortens a trip.
    """

    circuity: float = DEFAULT_CIRCUITY
    speed_mph: float = DEFAULT_SPEED_MPH

    def __post_init__(self) -> None:
        if not self.circuity >= 1.0:
            raise ValueError(f"circuity must be >= 1, got {self.circuity}")
        if not self.speed_mph > 0.0:
            raise ValueError(f"speed_mph must be > 0, got {self.speed_mph}")

    def road_miles(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Modelled road distance between two points (miles)."""
        return self.circuity * haversine_miles(lat1, lon1, lat2, lon2)

    def road_miles_from(self, lat: float, lon: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Modelled road distance from one point to many (vectorised)."""
        return self.circuity * haversine_miles_vec(lat, lon, lats, lons)

    def road_miles_matrix(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Full pairwise modelled road-distance matrix."""
        return self.circuity * pairwise_haversine_miles(lats, lons)

    def drive_minutes(self, road_miles):  # type: ignore[no-untyped-def]
        """Driving time in minutes for a road distance (float or array)."""
        return road_miles / self.speed_mph * 60.0


@dataclass(frozen=True)
class OSRMRoute:
    """A road route returned by OSRM (display / validation only)."""

    distance_miles: float
    duration_minutes: float
    geometry: Tuple[LatLon, ...]


class OSRMClient:
    """Tiny cached client for the public OSRM route API with graceful failure.

    ``fetch_json`` can be injected (tests pass a fake) so no test ever needs
    the network. Results, including failures, are cached per coordinate list.
    """

    def __init__(
        self,
        base_url: str = OSRM_BASE_URL,
        timeout_s: float = 8.0,
        fetch_json: Optional[Callable[[str, float], dict]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._fetch_json = fetch_json or self._default_fetch
        self._cache: Dict[Tuple[LatLon, ...], Optional[OSRMRoute]] = {}

    @staticmethod
    def _default_fetch(url: str, timeout_s: float) -> dict:
        """HTTP GET returning parsed JSON.

        Uses ``requests``. If the TLS handshake itself fails - which happens
        with the LibreSSL 2.8 build behind macOS's stock Python 3.9, too old
        for the OSRM demo server - it retries once through the system ``curl``
        binary. The URL contains only the fixed base URL and formatted
        coordinates, and curl is invoked without a shell.
        """
        import requests

        agent = "si507-ev-trip-optimizer (educational project)"
        try:
            response = requests.get(url, timeout=timeout_s, headers={"User-Agent": agent})
            response.raise_for_status()
            return response.json()
        except requests.exceptions.SSLError:
            import json
            import shutil
            import subprocess

            curl = shutil.which("curl")
            if curl is None:
                raise
            completed = subprocess.run(
                [curl, "-sS", "--fail", "--max-time", str(int(max(1, timeout_s))), "-A", agent, url],
                capture_output=True,
                check=True,
                timeout=timeout_s + 5,
            )
            return json.loads(completed.stdout.decode("utf-8"))

    def build_url(self, points: Sequence[LatLon]) -> str:
        """OSRM URL for a multi-waypoint route (note OSRM wants lon,lat order)."""
        coords = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in points)
        return f"{self.base_url}/{coords}?overview=full&geometries=geojson"

    def route(self, points: Sequence[LatLon]) -> Optional[OSRMRoute]:
        """Road route through ``points`` or ``None`` if OSRM is unavailable."""
        key = tuple((round(lat, 5), round(lon, 5)) for lat, lon in points)
        if len(key) < 2:
            return None
        if key in self._cache:
            return self._cache[key]
        result: Optional[OSRMRoute] = None
        try:
            payload = self._fetch_json(self.build_url(key), self.timeout_s)
            if payload.get("code") == "Ok" and payload.get("routes"):
                best = payload["routes"][0]
                coords = best["geometry"]["coordinates"]
                result = OSRMRoute(
                    distance_miles=float(best["distance"]) / METERS_PER_MILE,
                    duration_minutes=float(best["duration"]) / 60.0,
                    geometry=tuple((float(lat), float(lon)) for lon, lat in coords),
                )
        except Exception:  # noqa: BLE001 - any failure means "fall back"
            result = None
        self._cache[key] = result
        return result


def great_circle_path(points: Sequence[LatLon], max_step_miles: float = 25.0) -> List[LatLon]:
    """Densified great-circle polyline through ``points`` (the offline fallback)."""
    path: List[LatLon] = []
    for (lat1, lon1), (lat2, lon2) in zip(points, points[1:]):
        samples = GreatCircleSegment(lat1, lon1, lat2, lon2).sample(max_step_miles)
        path.extend(samples if not path else samples[1:])
    if not path and points:
        path = [points[0]]
    return path


def route_geometry(
    points: Sequence[LatLon], client: Optional[OSRMClient] = None
) -> Tuple[List[LatLon], str, Optional[OSRMRoute]]:
    """Polyline for a list of waypoints: OSRM if available, else great circle.

    Returns ``(path, source, osrm_route)`` where ``source`` is ``"osrm"`` or
    ``"great-circle"``.
    """
    if client is not None:
        osrm = client.route(points)
        if osrm is not None and len(osrm.geometry) >= 2:
            return (list(osrm.geometry), "osrm", osrm)
    return (great_circle_path(points), "great-circle", None)
