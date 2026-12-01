"""Great-circle geometry primitives shared by every spatial component.

Everything here is a pure function of latitude/longitude in decimal degrees on a
spherical Earth. Both spatial indexes (KD-tree and brute force) call the *same*
exact-distance functions from this module, so the two can only differ in which
candidates they examine, never in how a candidate is judged. That is what makes
"KD-tree returns exactly the brute-force result set" a testable claim.

Assumptions: spherical Earth (radius 3958.7613 mi), inputs inside the
continental U.S. (no pole or antimeridian handling is attempted).
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

EARTH_RADIUS_MILES: float = 3958.7613
MILES_PER_DEG_LAT: float = EARTH_RADIUS_MILES * math.pi / 180.0

Vec3 = Tuple[float, float, float]


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two points (haversine formula)."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * math.asin(min(1.0, math.sqrt(a)))


def haversine_miles_vec(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Vectorised haversine from one point to arrays of points (miles)."""
    p1 = math.radians(lat)
    p2 = np.radians(lats)
    dphi = p2 - p1
    dlmb = np.radians(lons - lon)
    a = np.sin(dphi / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def pairwise_haversine_miles(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Full N x N great-circle distance matrix in miles (zero diagonal)."""
    p = np.radians(np.asarray(lats, dtype=float))
    l = np.radians(np.asarray(lons, dtype=float))
    dphi = p[:, None] - p[None, :]
    dlmb = l[:, None] - l[None, :]
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p)[:, None] * np.cos(p)[None, :] * np.sin(dlmb / 2.0) ** 2
    out = 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    np.fill_diagonal(out, 0.0)
    return out


def to_unit_vector(lat: float, lon: float) -> Vec3:
    """Convert a lat/lon to a 3-D unit vector on the sphere."""
    phi = math.radians(lat)
    lmb = math.radians(lon)
    c = math.cos(phi)
    return (c * math.cos(lmb), c * math.sin(lmb), math.sin(phi))


def lat_halfwidth_deg(radius_miles: float) -> float:
    """Latitude half-extent (degrees) of a spherical cap of the given radius."""
    return radius_miles / MILES_PER_DEG_LAT


def lon_halfwidth_deg(lat: float, radius_miles: float) -> float:
    """Longitude half-extent (degrees) of a spherical cap centred at ``lat``.

    Exact for a sphere: ``asin(sin(delta) / cos(lat))``. Returns 180 when the
    cap reaches a pole. This bound is what lets the KD-tree turn a radius query
    into a conservative lat/lon box without ever dropping a true match.
    """
    delta = radius_miles / EARTH_RADIUS_MILES
    cos_lat = math.cos(math.radians(lat))
    s = math.sin(min(delta, math.pi / 2.0))
    if cos_lat <= s:
        return 180.0
    return math.degrees(math.asin(s / cos_lat))


def interpolate_great_circle(
    lat1: float, lon1: float, lat2: float, lon2: float, fraction: float
) -> Tuple[float, float]:
    """Point a given fraction (0..1) of the way along the great-circle arc."""
    a = to_unit_vector(lat1, lon1)
    b = to_unit_vector(lat2, lon2)
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    omega = math.acos(dot)
    if omega < 1e-12:
        return (lat1, lon1)
    s = math.sin(omega)
    wa = math.sin((1.0 - fraction) * omega) / s
    wb = math.sin(fraction * omega) / s
    x = wa * a[0] + wb * b[0]
    y = wa * a[1] + wb * b[1]
    z = wa * a[2] + wb * b[2]
    return (math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x)))


class GreatCircleSegment:
    """A geodesic segment A->B with fast exact point-to-segment queries.

    Invariants:
        * ``length_miles >= 0``.
        * ``distance_miles(p) >= 0`` and equals the distance to the nearest
          point *on the arc* (endpoints included), never to the infinite great
          circle.
        * ``along_track_miles(p)`` is clamped to ``[0, length_miles]``.
    """

    __slots__ = ("a_lat", "a_lon", "b_lat", "b_lon", "_a", "_b", "_n", "length_miles", "_degenerate")

    def __init__(self, a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> None:
        self.a_lat, self.a_lon, self.b_lat, self.b_lon = a_lat, a_lon, b_lat, b_lon
        self._a = to_unit_vector(a_lat, a_lon)
        self._b = to_unit_vector(b_lat, b_lon)
        self.length_miles = haversine_miles(a_lat, a_lon, b_lat, b_lon)
        ax, ay, az = self._a
        bx, by, bz = self._b
        nx, ny, nz = (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
        norm = math.sqrt(nx * nx + ny * ny + nz * nz)
        self._degenerate = norm < 1e-12
        self._n = (0.0, 0.0, 0.0) if self._degenerate else (nx / norm, ny / norm, nz / norm)

    def _project(self, lat: float, lon: float) -> Tuple[float, float]:
        """Return ``(distance_miles, along_track_miles)`` for one point."""
        d_a = haversine_miles(lat, lon, self.a_lat, self.a_lon)
        if self._degenerate:
            return (d_a, 0.0)
        px, py, pz = to_unit_vector(lat, lon)
        nx, ny, nz = self._n
        sin_xt = px * nx + py * ny + pz * nz
        # Foot of the perpendicular on the great circle (unnormalised).
        fx, fy, fz = (px - sin_xt * nx, py - sin_xt * ny, pz - sin_xt * nz)
        ax, ay, az = self._a
        bx, by, bz = self._b
        # The foot lies on the arc iff it is "after A" and "before B" going A->B.
        after_a = (ay * fz - az * fy) * nx + (az * fx - ax * fz) * ny + (ax * fy - ay * fx) * nz
        before_b = (fy * bz - fz * by) * nx + (fz * bx - fx * bz) * ny + (fx * by - fy * bx) * nz
        if after_a >= 0.0 and before_b >= 0.0:
            cross_track = abs(math.asin(max(-1.0, min(1.0, sin_xt)))) * EARTH_RADIUS_MILES
            fnorm = math.sqrt(fx * fx + fy * fy + fz * fz)
            if fnorm < 1e-12:
                return (cross_track, 0.0)
            cos_at = max(-1.0, min(1.0, (ax * fx + ay * fy + az * fz) / fnorm))
            along = math.acos(cos_at) * EARTH_RADIUS_MILES
            return (cross_track, min(along, self.length_miles))
        d_b = haversine_miles(lat, lon, self.b_lat, self.b_lon)
        if d_a <= d_b:
            return (d_a, 0.0)
        return (d_b, self.length_miles)

    def distance_miles(self, lat: float, lon: float) -> float:
        """Exact great-circle distance from a point to the segment (miles)."""
        return self._project(lat, lon)[0]

    def along_track_miles(self, lat: float, lon: float) -> float:
        """Position of the point's nearest arc point, in miles from A."""
        return self._project(lat, lon)[1]

    def project(self, lat: float, lon: float) -> Tuple[float, float]:
        """``(cross_distance_miles, along_track_miles)`` in one call."""
        return self._project(lat, lon)

    def sample(self, max_step_miles: float) -> list:
        """Points along the arc spaced at most ``max_step_miles`` apart."""
        if max_step_miles <= 0:
            raise ValueError("max_step_miles must be positive")
        pieces = max(1, int(math.ceil(self.length_miles / max_step_miles)))
        return [
            interpolate_great_circle(self.a_lat, self.a_lon, self.b_lat, self.b_lon, i / pieces)
            for i in range(pieces + 1)
        ]
