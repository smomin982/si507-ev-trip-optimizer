"""Cleaning rules that turn raw AFDC API records into the committed snapshot.

This module is the executable form of the data contract in ``SPEC.md``
section 2. It is pure (no network, no file I/O) so the rules can be unit
tested offline against hand-written raw records.

Pipeline, in order:

1. keep only ``fuel_type_code == ELEC``, ``status_code == E``,
   ``access_code == public``, ``country == US`` records;
2. require ``ev_dc_fast_num >= 1``;
3. require at least one passenger-car DC connector (CCS / NACS / CHAdeMO);
4. drop null coordinates and anything outside the continental-U.S. box;
5. deduplicate on ``id`` (first occurrence wins);
6. derive ``power_kw`` (max published DC power) or impute it, and record
   which happened in ``power_kw_is_imputed``.

Imputation (deterministic, two rules):

* **Rule A - nothing published:** use the median published power of the same
  ``ev_network`` if that network has at least ``MIN_NETWORK_SAMPLE`` stations
  with published power, otherwise ``DEFAULT_IMPUTED_KW`` (50 kW).
* **Rule B - implausibly low value published** (< ``MIN_PLAUSIBLE_DC_KW``):
  use ``DEFAULT_IMPUTED_KW``. The publisher signalled a slow unit, so the
  station is never upgraded to its network's (possibly much higher) median.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from src.models import CCS, CHADEMO, DC_CONNECTORS, NACS

LAT_MIN, LAT_MAX = 24.0, 50.0
LON_MIN, LON_MAX = -125.0, -66.0

#: Published DC power below this is treated as a data error (it is an AC
#: Level-2 figure attached to a DC port) and replaced by the imputation rule.
MIN_PLAUSIBLE_DC_KW: float = 20.0
#: Fallback when the station's network has too few stations to trust a median.
DEFAULT_IMPUTED_KW: float = 50.0
#: A network needs at least this many stations with published power before
#: its median is used for imputation.
MIN_NETWORK_SAMPLE: int = 20

CSV_COLUMNS: Tuple[str, ...] = (
    "id",
    "station_name",
    "street_address",
    "city",
    "state",
    "zip",
    "latitude",
    "longitude",
    "ev_network",
    "ev_dc_fast_num",
    "ev_connector_types",
    "power_kw",
    "power_kw_is_imputed",
    "power_kw_ccs",
    "power_kw_nacs",
    "power_kw_chademo",
)

_CONNECTOR_COLUMN = {CCS: "power_kw_ccs", NACS: "power_kw_nacs", CHADEMO: "power_kw_chademo"}


def normalize_network(value: Any) -> str:
    """Map a missing / blank ``ev_network`` to ``"Non-Networked"``."""
    if value is None:
        return "Non-Networked"
    text = str(value).strip()
    return text if text else "Non-Networked"


def extract_connector_power(record: Mapping[str, Any]) -> Dict[str, float]:
    """Max published DC power per passenger connector type for one station.

    Only ``ev_charging_units`` whose ``charging_level`` is ``dc_fast`` are
    read, and only connectors with ``port_count > 0`` and a positive
    ``power_kw``. Values below ``MIN_PLAUSIBLE_DC_KW`` are ignored.
    """
    best: Dict[str, float] = {}
    for unit in record.get("ev_charging_units") or []:
        if unit.get("charging_level") != "dc_fast":
            continue
        for connector, info in (unit.get("connectors") or {}).items():
            if connector not in DC_CONNECTORS or not info:
                continue
            kw = info.get("power_kw")
            ports = info.get("port_count") or 0
            if kw is None or ports <= 0:
                continue
            kw = float(kw)
            if kw < MIN_PLAUSIBLE_DC_KW:
                continue  # handled by published_low_power() / imputation Rule B
            if kw > best.get(connector, 0.0):
                best[connector] = kw
    return best


def published_low_power(record: Mapping[str, Any]) -> bool:
    """True if a DC connector publishes a positive power below the plausible floor."""
    for unit in record.get("ev_charging_units") or []:
        if unit.get("charging_level") != "dc_fast":
            continue
        for connector, info in (unit.get("connectors") or {}).items():
            if connector in DC_CONNECTORS and info and (info.get("port_count") or 0) > 0:
                kw = info.get("power_kw")
                if kw is not None and 0 < float(kw) < MIN_PLAUSIBLE_DC_KW:
                    return True
    return False


def _passes_filters(record: Mapping[str, Any]) -> Optional[str]:
    """Return ``None`` if the record is kept, else the name of the drop rule."""
    if record.get("fuel_type_code") != "ELEC":
        return "not_electric"
    if record.get("status_code") != "E":
        return "not_available_status"
    if record.get("access_code") != "public":
        return "not_public"
    if record.get("country") != "US":
        return "not_us"
    try:
        ports = int(record.get("ev_dc_fast_num") or 0)
    except (TypeError, ValueError):
        ports = 0
    if ports < 1:
        return "no_dc_fast_ports"
    connectors = [c for c in (record.get("ev_connector_types") or []) if c in DC_CONNECTORS]
    if not connectors:
        return "no_passenger_dc_connector"
    lat, lon = record.get("latitude"), record.get("longitude")
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return "null_coordinates"
    if lat != lat or lon != lon:  # NaN
        return "null_coordinates"
    if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
        return "outside_conus_bbox"
    return None


def clean_records(raw_records: Iterable[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply the full data contract to raw AFDC ``fuel_stations`` records.

    Returns ``(rows, report)`` where ``rows`` are dicts keyed by
    ``CSV_COLUMNS`` sorted by ``id`` and ``report`` holds the audit counts
    that ``SPEC.md`` quotes (drops per rule, imputation table and rate).
    """
    drops: Counter = Counter()
    seen: set = set()
    kept: List[Tuple[Mapping[str, Any], Dict[str, float]]] = []
    raw_count = 0
    for record in raw_records:
        raw_count += 1
        reason = _passes_filters(record)
        if reason is not None:
            drops[reason] += 1
            continue
        station_id = int(record["id"])
        if station_id in seen:
            drops["duplicate_id"] += 1
            continue
        seen.add(station_id)
        kept.append((record, extract_connector_power(record)))

    # Imputation table: median published power per network (deterministic).
    observed: Dict[str, List[float]] = defaultdict(list)
    for record, power in kept:
        if power:
            observed[normalize_network(record.get("ev_network"))].append(max(power.values()))
    network_median = {
        network: float(statistics.median(values))
        for network, values in observed.items()
        if len(values) >= MIN_NETWORK_SAMPLE
    }

    rows: List[Dict[str, Any]] = []
    imputed_by_rule: Counter = Counter()
    imputed_by_network: Counter = Counter()
    median_networks: set = set()
    for record, power in kept:
        network = normalize_network(record.get("ev_network"))
        connectors = sorted(c for c in set(record.get("ev_connector_types") or []) if c in DC_CONNECTORS)
        if power:
            power_kw, imputed = max(power.values()), False
        else:
            imputed = True
            if published_low_power(record):
                power_kw = DEFAULT_IMPUTED_KW
                imputed_by_rule["rule_b_implausibly_low_default_50kw"] += 1
            elif network in network_median:
                power_kw = network_median[network]
                imputed_by_rule["rule_a_network_median"] += 1
                median_networks.add(network)
            else:
                power_kw = DEFAULT_IMPUTED_KW
                imputed_by_rule["rule_a_default_50kw"] += 1
            imputed_by_network[network] += 1
        row: Dict[str, Any] = {
            "id": int(record["id"]),
            "station_name": str(record.get("station_name") or "").strip(),
            "street_address": str(record.get("street_address") or "").strip(),
            "city": str(record.get("city") or "").strip(),
            "state": str(record.get("state") or "").strip(),
            "zip": str(record.get("zip") or "").strip(),
            "latitude": round(float(record["latitude"]), 6),
            "longitude": round(float(record["longitude"]), 6),
            "ev_network": network,
            "ev_dc_fast_num": int(record["ev_dc_fast_num"]),
            "ev_connector_types": "|".join(connectors),
            "power_kw": round(float(power_kw), 1),
            "power_kw_is_imputed": bool(imputed),
            "power_kw_ccs": "",
            "power_kw_nacs": "",
            "power_kw_chademo": "",
        }
        for connector, kw in power.items():
            if connector in connectors:
                row[_CONNECTOR_COLUMN[connector]] = round(float(kw), 1)
        rows.append(row)
    rows.sort(key=lambda r: r["id"])

    imputed_total = sum(imputed_by_rule.values())
    report: Dict[str, Any] = {
        "raw_records": raw_count,
        "clean_records": len(rows),
        "dropped": dict(sorted(drops.items())),
        "imputed_count": imputed_total,
        "imputed_pct": round(100.0 * imputed_total / len(rows), 3) if rows else 0.0,
        "imputed_by_rule": dict(sorted(imputed_by_rule.items())),
        "imputed_by_network": dict(sorted(imputed_by_network.items())),
        "network_median_kw_used": {n: network_median[n] for n in sorted(median_networks)},
        "power_tiers": power_tier_counts(r["power_kw"] for r in rows),
        "states": len({r["state"] for r in rows}),
        "networks": len({r["ev_network"] for r in rows}),
    }
    return rows, report


def power_tier(power_kw: float) -> str:
    """Bucket a power rating into the tiers used across the app."""
    if power_kw < 50:
        return "<50 kW"
    if power_kw < 150:
        return "50-149 kW"
    if power_kw < 250:
        return "150-249 kW"
    if power_kw < 350:
        return "250-349 kW"
    return "350+ kW"


POWER_TIERS: Tuple[str, ...] = ("<50 kW", "50-149 kW", "150-249 kW", "250-349 kW", "350+ kW")


def power_tier_counts(powers: Iterable[float]) -> Dict[str, int]:
    """Count stations per power tier, in ascending tier order."""
    counts = Counter(power_tier(float(p)) for p in powers)
    return {tier: int(counts.get(tier, 0)) for tier in POWER_TIERS}
