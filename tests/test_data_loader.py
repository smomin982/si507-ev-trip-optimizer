"""The committed real dataset and the cleaning rules that produced it."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.afdc_cleaning import (
    CSV_COLUMNS,
    DEFAULT_IMPUTED_KW,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    clean_records,
    extract_connector_power,
    normalize_network,
    power_tier,
)
from src.data_loader import (
    DEFAULT_CSV,
    DataContractError,
    file_sha256,
    load_metadata,
    load_stations,
    summarize,
)
from src.models import CCS, CHADEMO, DC_CONNECTORS, NACS


# ------------------------------------------------------------ committed snapshot
def test_snapshot_loads_with_expected_counts(real_stations) -> None:
    metadata = load_metadata()
    assert len(real_stations) == metadata["clean_records"] == 15995
    assert metadata["raw_records"] == 16069
    assert metadata["dropped"] == {"outside_conus_bbox": 74}
    summary = summarize(real_stations)
    assert summary["states"] == 49  # 48 contiguous states + DC
    assert summary["power_tiers"] == metadata["power_tiers"]
    assert sum(summary["power_tiers"].values()) == len(real_stations)


def test_snapshot_file_is_unmodified() -> None:
    """The CSV on disk is byte-for-byte the one the fetch script wrote."""
    assert file_sha256(DEFAULT_CSV) == load_metadata()["csv_sha256"]


def test_snapshot_has_no_duplicate_ids_and_is_sorted(real_stations) -> None:
    ids = [s.station_id for s in real_stations]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)


def test_snapshot_rows_satisfy_every_contract_rule(real_stations) -> None:
    for s in real_stations:
        assert LAT_MIN <= s.lat <= LAT_MAX and LON_MIN <= s.lon <= LON_MAX
        assert s.power_kw >= 20.0, "sub-20 kW values must have been imputed away"
        assert s.dc_fast_ports >= 1
        assert s.network, "network is never empty (missing -> Non-Networked)"
        assert s.connectors and set(s.connectors) <= set(DC_CONNECTORS)
        assert s.name and s.state and len(s.state) == 2
        for connector, kw in s.connector_power_kw:
            assert connector in s.connectors and 20.0 <= kw <= s.power_kw
    assert not any(s.state in ("AK", "HI", "PR") for s in real_stations)


def test_snapshot_imputation_matches_documented_rate(real_stations) -> None:
    metadata = load_metadata()
    imputed = [s for s in real_stations if s.power_kw_is_imputed]
    assert len(imputed) == metadata["imputed_count"] == 63
    assert metadata["imputed_pct"] == pytest.approx(100 * 63 / 15995, abs=0.001)
    assert metadata["imputed_by_rule"] == {
        "rule_a_network_median": 43,
        "rule_b_implausibly_low_default_50kw": 20,
    }
    # Imputed stations carry no per-connector power (nothing was published).
    assert all(s.connector_power_kw == () for s in imputed)
    assert sum(1 for s in imputed if s.power_kw == DEFAULT_IMPUTED_KW) >= 20


def test_snapshot_covers_the_country_and_all_speed_classes(real_stations) -> None:
    summary = summarize(real_stations)
    assert summary["power_tiers"]["350+ kW"] > 2000
    assert summary["power_tiers"]["50-149 kW"] > 5000
    assert summary["connector_counts"][CCS] > 10000
    assert summary["connector_counts"][NACS] > 4000
    assert summary["connector_counts"][CHADEMO] > 4000
    assert summary["networks"] >= 50
    by_state = {}
    for s in real_stations:
        by_state[s.state] = by_state.get(s.state, 0) + 1
    assert by_state["CA"] > by_state["WY"] > 10
    assert by_state["MI"] > 100


# ------------------------------------------------------------------ cleaning rules
def _raw(**overrides):
    record = {
        "id": 1,
        "fuel_type_code": "ELEC",
        "status_code": "E",
        "access_code": "public",
        "country": "US",
        "station_name": " Test Plaza ",
        "street_address": "1 Main St",
        "city": "Ann Arbor",
        "state": "MI",
        "zip": "48104",
        "latitude": 42.28,
        "longitude": -83.74,
        "ev_network": "Electrify America",
        "ev_dc_fast_num": 4,
        "ev_connector_types": ["J1772COMBO", "CHADEMO", "J1772"],
        "ev_charging_units": [
            {"charging_level": "dc_fast", "connectors": {
                "J1772COMBO": {"power_kw": 350.0, "port_count": 2},
                "CHADEMO": {"power_kw": 50.0, "port_count": 1},
                "TESLA": {"power_kw": None, "port_count": 0},
            }},
            {"charging_level": "dc_fast", "connectors": {"J1772COMBO": {"power_kw": 150.0, "port_count": 2}}},
            {"charging_level": "2", "connectors": {"J1772": {"power_kw": 7.2, "port_count": 2}}},
        ],
    }
    record.update(overrides)
    return record


def test_clean_extracts_max_dc_power_per_connector() -> None:
    rows, report = clean_records([_raw()])
    assert report["clean_records"] == 1 and report["imputed_count"] == 0
    row = rows[0]
    assert tuple(row) == CSV_COLUMNS
    assert row["power_kw"] == 350.0 and row["power_kw_is_imputed"] is False
    assert row["power_kw_ccs"] == 350.0 and row["power_kw_chademo"] == 50.0 and row["power_kw_nacs"] == ""
    assert row["ev_connector_types"] == "CHADEMO|J1772COMBO"  # AC J1772 is not a DC connector
    assert row["station_name"] == "Test Plaza"
    assert extract_connector_power(_raw()) == {CCS: 350.0, CHADEMO: 50.0}


@pytest.mark.parametrize(
    "overrides,rule",
    [
        ({"status_code": "P"}, "not_available_status"),
        ({"status_code": "T"}, "not_available_status"),
        ({"access_code": "private"}, "not_public"),
        ({"country": "CA"}, "not_us"),
        ({"fuel_type_code": "CNG"}, "not_electric"),
        ({"ev_dc_fast_num": None}, "no_dc_fast_ports"),
        ({"ev_dc_fast_num": 0}, "no_dc_fast_ports"),
        ({"ev_connector_types": ["J1772"]}, "no_passenger_dc_connector"),
        ({"latitude": None}, "null_coordinates"),
        ({"latitude": 21.3, "longitude": -157.8}, "outside_conus_bbox"),  # Honolulu
        ({"latitude": 61.2, "longitude": -149.9}, "outside_conus_bbox"),  # Anchorage
    ],
)
def test_clean_drops_records_that_break_a_rule(overrides, rule) -> None:
    rows, report = clean_records([_raw(**overrides)])
    assert rows == [] and report["dropped"] == {rule: 1}


def test_clean_deduplicates_by_id_and_sorts() -> None:
    rows, report = clean_records([_raw(id=9), _raw(id=3), _raw(id=9, station_name="dup")])
    assert [r["id"] for r in rows] == [3, 9]
    assert report["dropped"] == {"duplicate_id": 1}
    assert rows[1]["station_name"] == "Test Plaza"  # first occurrence wins


def test_clean_normalizes_missing_network() -> None:
    rows, _ = clean_records([_raw(ev_network=None), _raw(id=2, ev_network="  ")])
    assert [r["ev_network"] for r in rows] == ["Non-Networked", "Non-Networked"]
    assert normalize_network("Tesla") == "Tesla"


def _no_power(station_id: int, network: str):
    return _raw(id=station_id, ev_network=network, ev_charging_units=[
        {"charging_level": "dc_fast", "connectors": {"J1772COMBO": {"power_kw": None, "port_count": 2}}}
    ])


def test_imputation_rule_a_uses_network_median_when_sample_is_large_enough() -> None:
    published = [
        _raw(id=i, ev_network="BigNet", ev_charging_units=[
            {"charging_level": "dc_fast", "connectors": {"J1772COMBO": {"power_kw": kw, "port_count": 1}}}
        ])
        for i, kw in enumerate([150.0] * 12 + [350.0] * 8, start=1)
    ]
    rows, report = clean_records(published + [_no_power(100, "BigNet"), _no_power(101, "TinyNet")])
    by_id = {r["id"]: r for r in rows}
    assert by_id[100]["power_kw"] == 150.0 and by_id[100]["power_kw_is_imputed"] is True  # median of 20
    assert by_id[101]["power_kw"] == 50.0 and by_id[101]["power_kw_is_imputed"] is True  # unknown network
    assert by_id[100]["power_kw_ccs"] == ""
    assert report["imputed_by_rule"] == {"rule_a_default_50kw": 1, "rule_a_network_median": 1}
    assert report["imputed_pct"] == pytest.approx(100 * 2 / 22, abs=0.001)


def test_imputation_rule_b_never_upgrades_an_implausibly_low_station() -> None:
    published = [
        _raw(id=i, ev_network="BigNet", ev_charging_units=[
            {"charging_level": "dc_fast", "connectors": {"J1772COMBO": {"power_kw": 350.0, "port_count": 1}}}
        ])
        for i in range(1, 26)
    ]
    low = _raw(id=200, ev_network="BigNet", ev_charging_units=[
        {"charging_level": "dc_fast", "connectors": {"J1772COMBO": {"power_kw": 9.6, "port_count": 1}}}
    ])
    rows, report = clean_records(published + [low])
    row = {r["id"]: r for r in rows}[200]
    assert row["power_kw"] == 50.0 and row["power_kw_is_imputed"] is True  # not the 350 kW median
    assert report["imputed_by_rule"] == {"rule_b_implausibly_low_default_50kw": 1}


def test_level2_units_never_set_dc_power() -> None:
    record = _raw(ev_charging_units=[
        {"charging_level": "2", "connectors": {"J1772COMBO": {"power_kw": 400.0, "port_count": 2}}}
    ])
    assert extract_connector_power(record) == {}


def test_power_tier_boundaries() -> None:
    assert [power_tier(kw) for kw in (49.9, 50, 149.9, 150, 249.9, 250, 349.9, 350, 1200)] == [
        "<50 kW", "50-149 kW", "50-149 kW", "150-249 kW", "150-249 kW", "250-349 kW", "250-349 kW", "350+ kW", "350+ kW",
    ]


# ------------------------------------------------------- loader rejects bad files
def _write_csv(path: Path, rows, header=CSV_COLUMNS) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


GOOD_ROW = [7, "Plaza", "1 Main", "Ann Arbor", "MI", "48104", 42.28, -83.74, "Tesla", 8, "TESLA", 250.0, "False", "", 250.0, ""]


def test_loader_round_trips_a_valid_file(tmp_path: Path) -> None:
    stations = load_stations(_write_csv(tmp_path / "ok.csv", [GOOD_ROW]))
    assert len(stations) == 1
    s = stations[0]
    assert (s.station_id, s.network, s.dc_fast_ports, s.power_kw) == (7, "Tesla", 8, 250.0)
    assert s.connectors == (NACS,) and s.connector_power_kw == ((NACS, 250.0),)
    assert s.power_kw_is_imputed is False and s.zip_code == "48104"


@pytest.mark.parametrize(
    "mutation,message",
    [
        ({11: -5.0}, "power_kw must be > 0"),
        ({9: 0}, "dc_fast_ports must be >= 1"),
        ({6: 61.0}, "outside the continental-U.S. box"),
        ({10: "TYPE2"}, "invalid connector list"),
        ({10: ""}, "invalid connector list"),
        ({12: "maybe"}, "power_kw_is_imputed must be True/False"),
        ({8: ""}, "empty network"),
        ({11: "fast"}, "could not convert"),
    ],
)
def test_loader_rejects_rows_that_violate_the_contract(tmp_path: Path, mutation, message) -> None:
    row = list(GOOD_ROW)
    for index, value in mutation.items():
        row[index] = value
    with pytest.raises(DataContractError, match=message):
        load_stations(_write_csv(tmp_path / "bad.csv", [row]))


def test_loader_rejects_duplicate_ids_and_wrong_header(tmp_path: Path) -> None:
    with pytest.raises(DataContractError, match="duplicate station id 7"):
        load_stations(_write_csv(tmp_path / "dup.csv", [GOOD_ROW, GOOD_ROW]))
    with pytest.raises(DataContractError, match="unexpected CSV header"):
        load_stations(_write_csv(tmp_path / "hdr.csv", [GOOD_ROW[:-1]], header=CSV_COLUMNS[:-1]))
    with pytest.raises(FileNotFoundError):
        load_stations(tmp_path / "missing.csv")
