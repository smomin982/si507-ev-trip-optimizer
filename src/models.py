"""Domain models for the EV trip optimizer.

Every class here states its invariants in the docstring and enforces them in
``__post_init__`` so that an invalid object cannot exist: a station with a
non-positive power rating or a vehicle with a broken charge curve raises
``ValueError`` at construction time instead of silently corrupting a route.

Connector codes follow the AFDC vocabulary: ``J1772COMBO`` (CCS1), ``TESLA``
(NACS / J3400) and ``CHADEMO``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]

CCS = "J1772COMBO"
NACS = "TESLA"
CHADEMO = "CHADEMO"
DC_CONNECTORS: Tuple[str, ...] = (CCS, NACS, CHADEMO)
CONNECTOR_LABELS: Dict[str, str] = {CCS: "CCS", NACS: "NACS (Tesla)", CHADEMO: "CHAdeMO"}

#: Tolerance used everywhere a state-of-charge is compared with a threshold.
SOC_EPS: float = 1e-9


def _require_finite(name: str, value: float) -> None:
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


def _check_lat_lon(lat: float, lon: float) -> None:
    _require_finite("lat", lat)
    _require_finite("lon", lon)
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"lat must be within [-90, 90], got {lat}")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"lon must be within [-180, 180], got {lon}")


@dataclass(frozen=True)
class Location:
    """A named point on the map (trip origin or destination).

    Invariants: ``-90 <= lat <= 90`` and ``-180 <= lon <= 180``.
    """

    name: str
    lat: float
    lon: float

    def __post_init__(self) -> None:
        _check_lat_lon(self.lat, self.lon)


@dataclass(frozen=True)
class ChargingStation:
    """One public DC fast charging site from the AFDC dataset.

    Invariants (enforced, ``ValueError`` on violation):
        * ``-90 <= lat <= 90`` and ``-180 <= lon <= 180``.
        * ``power_kw > 0`` (the site's maximum DC power across connectors).
        * ``dc_fast_ports >= 1``.
        * every per-connector power in ``connector_power_kw`` is ``> 0`` and
          refers to a connector listed in ``connectors``.

    ``power_kw_is_imputed`` is True when AFDC published no usable DC power for
    the site and the documented fallback rule supplied ``power_kw``.
    """

    station_id: int
    name: str
    city: str
    state: str
    lat: float
    lon: float
    network: str
    dc_fast_ports: int
    power_kw: float
    connectors: Tuple[str, ...] = (CCS,)
    power_kw_is_imputed: bool = False
    connector_power_kw: Tuple[Tuple[str, float], ...] = ()
    street_address: str = ""
    zip_code: str = ""

    def __post_init__(self) -> None:
        _check_lat_lon(self.lat, self.lon)
        _require_finite("power_kw", self.power_kw)
        if self.power_kw <= 0:
            raise ValueError(f"power_kw must be > 0, got {self.power_kw}")
        if isinstance(self.dc_fast_ports, bool) or int(self.dc_fast_ports) != self.dc_fast_ports:
            raise ValueError(f"dc_fast_ports must be an integer, got {self.dc_fast_ports!r}")
        if self.dc_fast_ports < 1:
            raise ValueError(f"dc_fast_ports must be >= 1, got {self.dc_fast_ports}")
        object.__setattr__(self, "connectors", tuple(self.connectors))
        object.__setattr__(self, "connector_power_kw", tuple(tuple(p) for p in self.connector_power_kw))
        for connector, kw in self.connector_power_kw:
            if connector not in self.connectors:
                raise ValueError(f"connector_power_kw lists {connector!r} which is not in connectors")
            _require_finite(f"connector_power_kw[{connector}]", kw)
            if kw <= 0:
                raise ValueError(f"connector power must be > 0, got {kw} for {connector}")

    def usable_power_kw(self, accepted: Optional[Iterable[str]] = None) -> float:
        """Max DC power this site offers a vehicle accepting ``accepted`` connectors.

        Returns ``0.0`` when the site has no compatible connector. ``None``
        means "any connector" and returns the site maximum. When a compatible
        connector has no published per-connector power, the site-level
        ``power_kw`` is used for it.
        """
        if accepted is None:
            return float(self.power_kw)
        per_connector = dict(self.connector_power_kw)
        best = 0.0
        for connector in accepted:
            if connector in self.connectors:
                best = max(best, float(per_connector.get(connector, self.power_kw)))
        return best

    @property
    def label(self) -> str:
        """Human-readable label: the name plus ``(City, ST)`` unless the name already says it."""
        place = f"{self.city}, {self.state}"
        return self.name if place in self.name else f"{self.name} ({place})"


#: Generic DC fast-charge taper: (soc_low_pct, soc_high_pct, fraction_of_peak_kw).
DEFAULT_CHARGE_CURVE: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 10.0, 0.70),
    (10.0, 60.0, 1.00),
    (60.0, 80.0, 0.65),
    (80.0, 90.0, 0.30),
    (90.0, 100.0, 0.15),
)


@dataclass(frozen=True)
class EVVehicle:
    """An electric vehicle with a non-linear DC fast-charging curve.

    The charge curve is a list of contiguous SoC bands, each with a fraction of
    the vehicle's peak charge power. Power is constant inside a band, so
    SoC-versus-time is piecewise linear and charging time can be integrated
    exactly (no numerical quadrature). The instantaneous charge rate at SoC
    ``s`` on a station rated ``P`` kW is::

        rate(s, P) = min(max_charge_kw * fraction(s), P)

    i.e. the car's taper and the station's rating each cap the power.

    Invariants (enforced, ``ValueError`` on violation):
        * ``battery_kwh > 0``, ``efficiency_mi_per_kwh > 0``, ``max_charge_kw > 0``.
        * ``plug_in_overhead_min >= 0``.
        * ``charge_curve`` bands are contiguous, start at 0 %, end at 100 %,
          and every fraction is in ``(0, 1]``.
        * ``charging_time_minutes(a, b, P)`` is ``0.0`` when ``b <= a`` and is
          strictly increasing in ``b`` for ``b > a`` (every band has a
          positive rate, so more energy always takes more time).
    """

    name: str
    battery_kwh: float
    efficiency_mi_per_kwh: float
    max_charge_kw: float
    charge_curve: Tuple[Tuple[float, float, float], ...] = DEFAULT_CHARGE_CURVE
    plug_in_overhead_min: float = 5.0
    connectors: Tuple[str, ...] = (CCS,)

    def __post_init__(self) -> None:
        for attr in ("battery_kwh", "efficiency_mi_per_kwh", "max_charge_kw"):
            value = getattr(self, attr)
            _require_finite(attr, value)
            if value <= 0:
                raise ValueError(f"{attr} must be > 0, got {value}")
        _require_finite("plug_in_overhead_min", self.plug_in_overhead_min)
        if self.plug_in_overhead_min < 0:
            raise ValueError("plug_in_overhead_min must be >= 0")
        curve = tuple((float(lo), float(hi), float(frac)) for lo, hi, frac in self.charge_curve)
        if not curve:
            raise ValueError("charge_curve must contain at least one band")
        if abs(curve[0][0]) > 1e-12 or abs(curve[-1][1] - 100.0) > 1e-12:
            raise ValueError("charge_curve must span exactly 0% to 100%")
        previous_hi = 0.0
        for lo, hi, frac in curve:
            if abs(lo - previous_hi) > 1e-12 or hi <= lo:
                raise ValueError("charge_curve bands must be contiguous and increasing")
            if not 0.0 < frac <= 1.0:
                raise ValueError(f"charge_curve fraction must be in (0, 1], got {frac}")
            previous_hi = hi
        object.__setattr__(self, "charge_curve", curve)
        object.__setattr__(self, "connectors", tuple(self.connectors))

    # ----- energy / range -------------------------------------------------
    def max_range_miles(self) -> float:
        """Range from 100 % to 0 % at the modelled highway efficiency."""
        return self.battery_kwh * self.efficiency_mi_per_kwh

    def energy_needed_kwh(self, distance_miles: ArrayLike) -> ArrayLike:
        """Energy (kWh) consumed driving ``distance_miles``."""
        return distance_miles / self.efficiency_mi_per_kwh

    def soc_consumed_pct(self, distance_miles: ArrayLike) -> ArrayLike:
        """Battery percentage points consumed driving ``distance_miles``.

        Accepts a float or a NumPy array (the router calls it on whole
        distance matrices).
        """
        return self.energy_needed_kwh(distance_miles) / self.battery_kwh * 100.0

    # ----- charging -------------------------------------------------------
    def charge_rate_kw(self, soc_pct: float, station_power_kw: float) -> float:
        """Instantaneous charge power (kW) at ``soc_pct`` on a given station."""
        if station_power_kw <= 0:
            raise ValueError("station_power_kw must be > 0")
        if not 0.0 <= soc_pct <= 100.0:
            raise ValueError("soc_pct must be within [0, 100]")
        for lo, hi, frac in self.charge_curve:
            if soc_pct < hi or hi >= 100.0:
                return min(self.max_charge_kw * frac, station_power_kw)
        raise AssertionError("unreachable: charge_curve spans 0..100")

    def charging_time_minutes(
        self, start_soc_pct: float, end_soc_pct: float, station_power_kw: float
    ) -> float:
        """Minutes to charge from ``start_soc_pct`` to ``end_soc_pct``.

        Exact piecewise integration over the charge curve; excludes plug-in
        overhead. Returns ``0.0`` when ``end_soc_pct <= start_soc_pct``.
        """
        if station_power_kw <= 0:
            raise ValueError("station_power_kw must be > 0")
        if not (0.0 <= start_soc_pct <= 100.0 and 0.0 <= end_soc_pct <= 100.0):
            raise ValueError("SoC values must be within [0, 100]")
        if end_soc_pct <= start_soc_pct:
            return 0.0
        minutes = 0.0
        for lo, hi, frac in self.charge_curve:
            span = min(end_soc_pct, hi) - max(start_soc_pct, lo)
            if span <= 0.0:
                continue
            energy_kwh = span / 100.0 * self.battery_kwh
            rate_kw = min(self.max_charge_kw * frac, station_power_kw)
            minutes += energy_kwh / rate_kw * 60.0
        return minutes

    def charge_breakpoints(self) -> Tuple[float, ...]:
        """SoC values where the charge rate may change (band edges)."""
        return (0.0,) + tuple(hi for _, hi, _ in self.charge_curve)

    def with_overrides(self, **changes: object) -> "EVVehicle":
        """Copy of this vehicle with some fields replaced (re-validated)."""
        return replace(self, **changes)


# Highway efficiencies below are deliberately conservative ~65-70 mph figures
# (lower than EPA combined). They are modelling assumptions, not measurements.
_TESLA_CURVE: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 10.0, 0.85),
    (10.0, 40.0, 1.00),
    (40.0, 60.0, 0.60),
    (60.0, 80.0, 0.40),
    (80.0, 90.0, 0.22),
    (90.0, 100.0, 0.10),
)
_BOLT_CURVE: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 50.0, 1.00),
    (50.0, 70.0, 0.70),
    (70.0, 85.0, 0.45),
    (85.0, 100.0, 0.20),
)
_LEAF_CURVE: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 60.0, 1.00),
    (60.0, 80.0, 0.60),
    (80.0, 100.0, 0.25),
)

PRESET_VEHICLES: Tuple[EVVehicle, ...] = (
    EVVehicle("Hyundai Ioniq 5 (77.4 kWh)", 77.4, 3.0, 235.0, DEFAULT_CHARGE_CURVE, 5.0, (CCS,)),
    EVVehicle("Tesla Model 3 Long Range (82 kWh)", 82.0, 3.8, 250.0, _TESLA_CURVE, 5.0, (NACS,)),
    EVVehicle("Rivian R1T Large (135 kWh)", 135.0, 2.1, 220.0, DEFAULT_CHARGE_CURVE, 5.0, (CCS,)),
    EVVehicle("Chevy Bolt EUV (65 kWh)", 65.0, 3.4, 55.0, _BOLT_CURVE, 5.0, (CCS,)),
    EVVehicle("Ford Mustang Mach-E Extended (91 kWh)", 91.0, 3.0, 150.0, DEFAULT_CHARGE_CURVE, 5.0, (CCS,)),
    EVVehicle("Nissan Leaf (40 kWh)", 40.0, 3.3, 50.0, _LEAF_CURVE, 5.0, (CHADEMO,)),
)


def get_vehicle(name: str) -> EVVehicle:
    """Look up a preset vehicle by exact name or unique case-insensitive substring."""
    for vehicle in PRESET_VEHICLES:
        if vehicle.name == name:
            return vehicle
    matches = [v for v in PRESET_VEHICLES if name.lower() in v.name.lower()]
    if len(matches) != 1:
        raise KeyError(f"No unique preset vehicle matches {name!r}")
    return matches[0]


@dataclass(frozen=True)
class RouteLeg:
    """One driving leg, plus the charging session at its end (if any).

    A leg runs from the previous point (origin or a station) to ``to_name``.
    When the leg ends at a charging station, ``station`` is set and the
    ``charge_*`` fields describe the session there; the final leg into the
    destination has ``station is None`` and zero charging.

    Invariants (enforced):
        * ``distance_miles >= 0``, ``drive_minutes >= 0``, ``energy_kwh >= 0``.
        * ``arrive_soc_pct <= depart_soc_pct <= 100``.
        * ``charge_minutes >= 0``, ``overhead_minutes >= 0``.
        * with a station: ``charge_to_soc_pct >= arrive_soc_pct`` and
          ``0 < peak_charge_kw <= charger_power_kw``;
          without one: no charging time and no overhead.
    """

    from_name: str
    to_name: str
    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    distance_miles: float
    drive_minutes: float
    depart_soc_pct: float
    arrive_soc_pct: float
    energy_kwh: float
    station: Optional[ChargingStation] = None
    charger_power_kw: float = 0.0  # what the station offers this vehicle's connector
    peak_charge_kw: float = 0.0  # min(charger_power_kw, vehicle.max_charge_kw)
    charge_to_soc_pct: Optional[float] = None
    charge_minutes: float = 0.0
    overhead_minutes: float = 0.0

    def __post_init__(self) -> None:
        if self.distance_miles < 0 or self.drive_minutes < 0 or self.energy_kwh < 0:
            raise ValueError("distance, drive time and energy must be non-negative")
        if self.depart_soc_pct > 100.0 + SOC_EPS:
            raise ValueError("depart_soc_pct cannot exceed 100")
        if self.arrive_soc_pct > self.depart_soc_pct + SOC_EPS:
            raise ValueError("arrive_soc_pct cannot exceed depart_soc_pct (driving never adds charge)")
        if self.charge_minutes < 0 or self.overhead_minutes < 0:
            raise ValueError("charge and overhead minutes must be non-negative")
        if self.station is None:
            if self.charge_minutes or self.overhead_minutes or self.charge_to_soc_pct is not None:
                raise ValueError("a leg without a station cannot have a charging session")
        else:
            if self.charge_to_soc_pct is None:
                raise ValueError("a leg ending at a station must set charge_to_soc_pct")
            if self.charge_to_soc_pct < self.arrive_soc_pct - SOC_EPS:
                raise ValueError("charge_to_soc_pct cannot be below arrive_soc_pct")
            if self.charge_to_soc_pct > 100.0 + SOC_EPS:
                raise ValueError("charge_to_soc_pct cannot exceed 100")
            if not 0.0 < self.peak_charge_kw <= self.charger_power_kw:
                raise ValueError("need 0 < peak_charge_kw <= charger_power_kw at a charging stop")

    @property
    def soc_added_pct(self) -> float:
        """Battery percentage points added by the session at the end of this leg."""
        if self.station is None or self.charge_to_soc_pct is None:
            return 0.0
        return max(0.0, self.charge_to_soc_pct - self.arrive_soc_pct)


@dataclass(frozen=True)
class TripItinerary:
    """The full result of planning one trip with one algorithm.

    Invariants (enforced):
        * ``total_minutes == drive_minutes + charge_minutes + overhead_minutes``
          and each equals the sum over ``legs`` (within 1e-6).
        * ``total_distance_miles`` equals the sum of leg distances.
        * ``feasible`` implies ``failure_reason is None`` and ``not stranded``;
          an infeasible itinerary always carries a ``failure_reason``.
        * ``nodes_expanded >= 0``.

    ``planner_cost_minutes`` is the objective value the search itself computed
    (when the algorithm has one); tests assert it equals the independently
    simulated ``total_minutes``.
    """

    algorithm: str
    vehicle_name: str
    origin: Location
    destination: Location
    legs: Tuple[RouteLeg, ...]
    start_soc_pct: float
    min_reserve_soc_pct: float
    feasible: bool
    failure_reason: Optional[str] = None
    stranded: bool = False
    nodes_expanded: int = 0
    planner_cost_minutes: Optional[float] = None
    candidate_count: int = 0
    total_distance_miles: float = field(init=False)
    drive_minutes: float = field(init=False)
    charge_minutes: float = field(init=False)
    overhead_minutes: float = field(init=False)
    total_minutes: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "legs", tuple(self.legs))
        if self.nodes_expanded < 0:
            raise ValueError("nodes_expanded must be >= 0")
        if self.feasible and (self.failure_reason is not None or self.stranded):
            raise ValueError("a feasible itinerary cannot have a failure_reason or be stranded")
        if not self.feasible and not self.failure_reason:
            raise ValueError("an infeasible itinerary must explain why (failure_reason)")
        object.__setattr__(self, "total_distance_miles", math.fsum(l.distance_miles for l in self.legs))
        object.__setattr__(self, "drive_minutes", math.fsum(l.drive_minutes for l in self.legs))
        object.__setattr__(self, "charge_minutes", math.fsum(l.charge_minutes for l in self.legs))
        object.__setattr__(self, "overhead_minutes", math.fsum(l.overhead_minutes for l in self.legs))
        object.__setattr__(
            self, "total_minutes", self.drive_minutes + self.charge_minutes + self.overhead_minutes
        )

    @property
    def stops(self) -> List[RouteLeg]:
        """Legs that end with a charging session, in travel order."""
        return [leg for leg in self.legs if leg.station is not None]

    @property
    def num_stops(self) -> int:
        return len(self.stops)

    @property
    def min_arrival_soc_pct(self) -> float:
        """Lowest simulated state of charge reached on any leg (100 if no legs)."""
        return min((leg.arrive_soc_pct for leg in self.legs), default=100.0)

    @property
    def charging_plan(self) -> List[Tuple[ChargingStation, float]]:
        """The decisions that define the trip: ``[(station, depart_soc_pct), ...]``."""
        return [(leg.station, float(leg.charge_to_soc_pct)) for leg in self.stops]  # type: ignore[arg-type]

    def soc_profile(self) -> List[Tuple[float, float]]:
        """``(cumulative_miles, soc_pct)`` vertices of the battery sawtooth."""
        points: List[Tuple[float, float]] = []
        miles = 0.0
        for leg in self.legs:
            points.append((miles, leg.depart_soc_pct))
            miles += leg.distance_miles
            points.append((miles, leg.arrive_soc_pct))
            if leg.station is not None and leg.charge_to_soc_pct is not None:
                points.append((miles, leg.charge_to_soc_pct))
        return points


def format_minutes(minutes: float) -> str:
    """Render minutes as ``"7 h 42 min"`` (or ``"38 min"``)."""
    total = int(round(minutes))
    hours, mins = divmod(total, 60)
    return f"{hours} h {mins:02d} min" if hours else f"{mins} min"


def format_minutes_compact(minutes: float) -> str:
    """Render minutes as ``"7h 42m"`` for tight spaces such as KPI tiles."""
    total = int(round(minutes))
    hours, mins = divmod(total, 60)
    return f"{hours}h {mins:02d}m" if hours else f"{mins}m"


def connector_set(choice: Sequence[str]) -> Tuple[str, ...]:
    """Validate and normalise a connector selection."""
    out = tuple(dict.fromkeys(choice))
    unknown = [c for c in out if c not in DC_CONNECTORS]
    if unknown:
        raise ValueError(f"Unknown connector codes: {unknown}")
    return out
