"""Load the committed AFDC snapshot into validated domain objects.

The app and the tests never touch the network: they read
``data/us_dc_fast_chargers.csv`` (written by ``scripts/fetch_data.py``).
Loading re-validates every row through ``ChargingStation.__post_init__`` and
through explicit schema checks, so a hand-edited or truncated CSV fails loudly.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.afdc_cleaning import (
    CSV_COLUMNS,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    power_tier_counts,
)
from src.models import CCS, CHADEMO, DC_CONNECTORS, NACS, ChargingStation

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = REPO_ROOT / "data"
DEFAULT_CSV: Path = DATA_DIR / "us_dc_fast_chargers.csv"
DEFAULT_METADATA: Path = DATA_DIR / "dataset_metadata.json"

_CONNECTOR_COLUMNS: Tuple[Tuple[str, str], ...] = (
    (CCS, "power_kw_ccs"),
    (NACS, "power_kw_nacs"),
    (CHADEMO, "power_kw_chademo"),
)


class DataContractError(ValueError):
    """Raised when the snapshot violates the data contract in SPEC.md."""


def _parse_bool(text: str) -> bool:
    value = text.strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise DataContractError(f"power_kw_is_imputed must be True/False, got {text!r}")


def row_to_station(row: Dict[str, str]) -> ChargingStation:
    """Convert one CSV row to a ``ChargingStation`` (raises on bad data)."""
    connectors = tuple(c for c in row["ev_connector_types"].split("|") if c)
    if not connectors or any(c not in DC_CONNECTORS for c in connectors):
        raise DataContractError(f"station {row['id']}: invalid connector list {row['ev_connector_types']!r}")
    per_connector = tuple(
        (connector, float(row[column])) for connector, column in _CONNECTOR_COLUMNS if row.get(column, "") != ""
    )
    lat, lon = float(row["latitude"]), float(row["longitude"])
    if not (LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX):
        raise DataContractError(f"station {row['id']}: coordinates outside the continental-U.S. box")
    return ChargingStation(
        station_id=int(row["id"]),
        name=row["station_name"],
        city=row["city"],
        state=row["state"],
        lat=lat,
        lon=lon,
        network=row["ev_network"],
        dc_fast_ports=int(row["ev_dc_fast_num"]),
        power_kw=float(row["power_kw"]),
        connectors=connectors,
        power_kw_is_imputed=_parse_bool(row["power_kw_is_imputed"]),
        connector_power_kw=per_connector,
        street_address=row["street_address"],
        zip_code=row["zip"],
    )


def load_stations(path: Optional[Path] = None) -> List[ChargingStation]:
    """Read the snapshot CSV and return validated stations sorted by id.

    Raises ``DataContractError`` on a wrong header, a duplicate id, an empty
    network name, or any row that violates a ``ChargingStation`` invariant.
    """
    csv_path = Path(path) if path is not None else DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python scripts/fetch_data.py` to create it."
        )
    stations: List[ChargingStation] = []
    seen: set = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise DataContractError(
                f"unexpected CSV header {reader.fieldnames}; expected {list(CSV_COLUMNS)}"
            )
        for row in reader:
            try:
                station = row_to_station(row)
            except DataContractError:
                raise
            except (ValueError, KeyError) as exc:
                raise DataContractError(f"station {row.get('id')}: {exc}") from exc
            if station.station_id in seen:
                raise DataContractError(f"duplicate station id {station.station_id}")
            if not station.network:
                raise DataContractError(f"station {station.station_id}: empty network")
            seen.add(station.station_id)
            stations.append(station)
    stations.sort(key=lambda s: s.station_id)
    return stations


def load_metadata(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read the provenance / audit metadata written next to the snapshot."""
    meta_path = Path(path) if path is not None else DEFAULT_METADATA
    with meta_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, used to prove the committed CSV is unmodified."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(stations: Sequence[ChargingStation]) -> Dict[str, Any]:
    """Headline counts for a list of stations (used by the app and README)."""
    imputed = sum(1 for s in stations if s.power_kw_is_imputed)
    connector_counts = {c: sum(1 for s in stations if c in s.connectors) for c in DC_CONNECTORS}
    return {
        "stations": len(stations),
        "dc_fast_ports": sum(s.dc_fast_ports for s in stations),
        "states": len({s.state for s in stations}),
        "networks": len({s.network for s in stations}),
        "imputed_count": imputed,
        "imputed_pct": round(100.0 * imputed / len(stations), 3) if stations else 0.0,
        "power_tiers": power_tier_counts(s.power_kw for s in stations),
        "connector_counts": connector_counts,
    }
