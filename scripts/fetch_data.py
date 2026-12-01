#!/usr/bin/env python3
"""Fetch, clean and snapshot U.S. public DC fast chargers from the AFDC API.

Source: Alternative Fuels Data Center "Alternative Fuel Stations" API, hosted
at https://developer.nlr.gov (the former developer.nrel.gov host no longer
resolves).

Usage (run from the repository root)::

    python scripts/fetch_data.py                 # live fetch -> data/
    python scripts/fetch_data.py --verify        # offline: check committed CSV
    python scripts/fetch_data.py --from-raw raw.json   # re-clean a saved response
    python scripts/fetch_data.py --save-raw raw.json   # also keep the raw JSON

Set ``AFDC_API_KEY`` to your own free key (https://developer.nlr.gov/signup/)
for higher rate limits; otherwise the shared ``DEMO_KEY`` is used, which this
host limits to roughly 10 requests per hour. One national request is enough.
If that request fails, the script falls back to one request per state.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.afdc_cleaning import CSV_COLUMNS, clean_records  # noqa: E402
from src.data_loader import (  # noqa: E402
    DEFAULT_CSV,
    DEFAULT_METADATA,
    file_sha256,
    load_metadata,
    load_stations,
    summarize,
)

API_URL = "https://developer.nlr.gov/api/alt-fuel-stations/v1.json"
BASE_PARAMS: Dict[str, str] = {
    "fuel_type": "ELEC",
    "country": "US",
    "access": "public",
    "status": "E",
    "ev_charging_level": "dc_fast",
    "limit": "all",
}
CONUS_STATES = (
    "AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
    "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
).split()


def _get_json(params: Dict[str, str], api_key: str, retries: int = 4, timeout: int = 300) -> Dict[str, Any]:
    """GET with polite exponential backoff on 429 / 5xx / network errors."""
    import requests

    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            response = requests.get(
                API_URL,
                params=dict(params, api_key=api_key),
                headers={"User-Agent": "si507-ev-trip-optimizer (educational project)"},
                timeout=timeout,
            )
            if response.status_code == 200:
                remaining = response.headers.get("x-ratelimit-remaining")
                if remaining is not None:
                    print(f"  rate limit remaining this hour: {remaining}")
                return response.json()
            if response.status_code in (429, 500, 502, 503, 504):
                wait = int(response.headers.get("retry-after", 0)) or 15 * (2 ** attempt)
                print(f"  HTTP {response.status_code}; retrying in {wait}s")
                time.sleep(wait)
                last_error = RuntimeError(f"HTTP {response.status_code}")
                continue
            raise RuntimeError(f"AFDC API returned HTTP {response.status_code}: {response.text[:200]}")
        except requests.RequestException as exc:  # network problem
            last_error = exc
            wait = 5 * (2 ** attempt)
            print(f"  network error ({exc.__class__.__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"AFDC request failed after {retries} attempts: {last_error}")


def fetch_raw(api_key: str) -> List[Dict[str, Any]]:
    """Download raw station records: one national call, else per-state batches."""
    print(f"Requesting {API_URL} (national, limit=all)")
    try:
        payload = _get_json(BASE_PARAMS, api_key)
        records = payload.get("fuel_stations", [])
        print(f"  received {len(records):,} records (API total_results={payload.get('total_results')})")
        if records:
            return records
    except RuntimeError as exc:
        print(f"  national request failed: {exc}")
    print("Falling back to one request per state (needs a personal AFDC_API_KEY for the rate limit)")
    records = []
    for state in CONUS_STATES:
        payload = _get_json(dict(BASE_PARAMS, state=state), api_key)
        batch = payload.get("fuel_stations", [])
        print(f"  {state}: {len(batch):,}")
        records.extend(batch)
        time.sleep(1.0)
    return records


def write_snapshot(rows: List[Dict[str, Any]], report: Dict[str, Any], source: str) -> None:
    """Write the cleaned CSV and its provenance metadata into ``data/``."""
    DEFAULT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source": "AFDC Alternative Fuel Stations API v1",
        "api_url": API_URL,
        "query_params": BASE_PARAMS,
        "fetched_from": source,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "csv_file": DEFAULT_CSV.name,
        "csv_sha256": file_sha256(DEFAULT_CSV),
        "columns": list(CSV_COLUMNS),
        **report,
    }
    with DEFAULT_METADATA.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")


def print_report(report: Dict[str, Any]) -> None:
    print("\n=== Cleaning report ===")
    print(f"raw records received : {report['raw_records']:,}")
    print(f"clean records kept   : {report['clean_records']:,}")
    for rule, count in report["dropped"].items():
        print(f"  dropped ({rule}): {count:,}")
    print(f"power_kw imputed     : {report['imputed_count']:,} ({report['imputed_pct']}%)")
    for rule, count in report["imputed_by_rule"].items():
        print(f"  via {rule}: {count:,}")
    print(f"states (incl. DC)    : {report['states']}   networks: {report['networks']}")
    print("power distribution   :")
    for tier, count in report["power_tiers"].items():
        print(f"  {tier:>11}: {count:>6,} ({100.0 * count / report['clean_records']:.1f}%)")


def verify() -> int:
    """Offline check that the committed CSV matches its metadata and contract."""
    stations = load_stations()
    metadata = load_metadata()
    summary = summarize(stations)
    problems = []
    if file_sha256(DEFAULT_CSV) != metadata["csv_sha256"]:
        problems.append("CSV sha256 differs from dataset_metadata.json (file was modified)")
    if summary["stations"] != metadata["clean_records"]:
        problems.append("row count differs from dataset_metadata.json")
    if summary["imputed_count"] != metadata["imputed_count"]:
        problems.append("imputed count differs from dataset_metadata.json")
    print(f"Loaded {summary['stations']:,} stations ({summary['dc_fast_ports']:,} DC fast ports) "
          f"across {summary['states']} states/DC and {summary['networks']} networks.")
    print(f"Imputed power: {summary['imputed_count']} ({summary['imputed_pct']}%). "
          f"Snapshot fetched {metadata['fetched_at_utc']}.")
    for tier, count in summary["power_tiers"].items():
        print(f"  {tier:>11}: {count:>6,}")
    if problems:
        for problem in problems:
            print(f"FAILED: {problem}")
        return 1
    print("OK: committed snapshot matches its metadata and passes every schema/invariant check.")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify", action="store_true", help="validate the committed CSV offline and exit")
    parser.add_argument("--from-raw", type=Path, help="clean a previously saved raw API response (JSON)")
    parser.add_argument("--save-raw", type=Path, help="also save the raw API response to this path")
    args = parser.parse_args(argv)

    if args.verify:
        return verify()

    if args.from_raw:
        with args.from_raw.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        raw = payload["fuel_stations"] if isinstance(payload, dict) else payload
        source = f"saved raw response ({args.from_raw.name})"
    else:
        api_key = os.environ.get("AFDC_API_KEY", "DEMO_KEY")
        print(f"Using API key: {'DEMO_KEY (shared, rate-limited)' if api_key == 'DEMO_KEY' else 'AFDC_API_KEY from environment'}")
        raw = fetch_raw(api_key)
        source = "live API"
        if args.save_raw:
            with args.save_raw.open("w", encoding="utf-8") as handle:
                json.dump({"fuel_stations": raw}, handle)
            print(f"Saved raw response to {args.save_raw}")

    rows, report = clean_records(raw)
    if report["clean_records"] < 1000:
        print(f"Refusing to overwrite the snapshot: only {report['clean_records']} clean records.")
        return 1
    write_snapshot(rows, report, source)
    print_report(report)
    print(f"\nWrote {DEFAULT_CSV.relative_to(REPO_ROOT)} and {DEFAULT_METADATA.relative_to(REPO_ROOT)}")
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
