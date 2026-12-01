"""The benchmark harness itself: small, fast runs that check structure and honesty."""

from __future__ import annotations

import json

import pytest

from src.benchmarks import (
    RESULTS_PATH,
    NumpyLinearScan,
    benchmark_pruning,
    benchmark_router_scaling,
    benchmark_routing,
    benchmark_spatial_index,
    loglog_slope,
)
from src.models import get_vehicle
from src.spatial_index import LinearStationIndex


def test_loglog_slope_recovers_known_exponents() -> None:
    xs = [100, 1000, 10000]
    assert loglog_slope(xs, [x * 3.0 for x in xs]) == pytest.approx(1.0)
    assert loglog_slope(xs, [x ** 0.5 for x in xs]) == pytest.approx(0.5)
    assert loglog_slope(xs, [7.0, 7.0, 7.0]) == pytest.approx(0.0)


def test_spatial_benchmark_verifies_results_and_shows_kd_tree_winning(real_stations) -> None:
    out = benchmark_spatial_index(real_stations, sizes=(500, 4000), n_radius_queries=40,
                                  n_corridor_queries=8, repeats=1, include_full=False)
    rows = out["rows"]
    assert [r["n"] for r in rows] == [500, 4000]
    assert all(r["results_identical"] for r in rows)
    big = rows[-1]
    assert big["radius_kd_us"] < big["radius_linear_us"] / 5, "KD-tree should be far faster at N=4000"
    assert big["corridor_kd_us"] < big["corridor_linear_us"]
    assert rows[1]["radius_linear_us"] > 3 * rows[0]["radius_linear_us"], "linear scan grows ~linearly"


def test_numpy_reference_scan_agrees_with_linear_index(real_stations) -> None:
    subset = real_stations[:3000]
    a, b = NumpyLinearScan(subset), LinearStationIndex(subset)
    for lat, lon, r in [(42.28, -83.74, 40), (34.05, -118.24, 15), (45.0, -110.0, 120)]:
        assert {s.station_id for s in a.query_radius(lat, lon, r)} == {s.station_id for s in b.query_radius(lat, lon, r)}


def test_routing_benchmark_rows_are_internally_consistent(kd_index) -> None:
    out = benchmark_routing(
        kd_index, [("Denver, CO", "Salt Lake City, UT")], [get_vehicle("Ioniq 5"), get_vehicle("Bolt")]
    )
    assert out["summary"]["trips"] == 2 and out["summary"]["optimal_slower_than_greedy"] == 0
    for row in out["rows"]:
        assert row["optimal_feasible"]
        if row["greedy_feasible"]:
            assert row["saved_vs_greedy_min"] == pytest.approx(row["greedy_min"] - row["optimal_min"], abs=0.11)
            assert row["saved_vs_greedy_min"] >= 0
        if row["greedy_trim_feasible"]:
            assert row["greedy_trim_min"] <= row["greedy_min"] + 1e-6


def test_pruning_and_scaling_benchmarks_run(kd_index) -> None:
    pruning = benchmark_pruning(kd_index, [("Los Angeles, CA", "Phoenix, AZ")], ("Ioniq 5",), (0.0, 10.0), repeats=1)
    by_cell = pruning["by_cell"]
    assert by_cell["0.0"]["max_extra_min"] == 0.0
    assert by_cell["10.0"]["mean_candidates"] < by_cell["0.0"]["mean_candidates"]
    assert by_cell["10.0"]["max_extra_min"] >= 0.0
    scaling = benchmark_router_scaling(
        kd_index, ("Los Angeles, CA", "Phoenix, AZ"), cells=(20.0, 10.0, 5.0), steps=(10.0, 5.0), repeats=1
    )
    counts = [r["candidates"] for r in scaling["by_candidates"]]
    assert counts == sorted(counts) and len(set(counts)) == 3
    assert scaling["by_soc_step"][0]["buckets"] == 11 and scaling["by_soc_step"][1]["buckets"] == 21
    assert scaling["by_soc_step"][1]["total_min"] <= scaling["by_soc_step"][0]["total_min"] + 1e-6


def test_committed_benchmark_results_match_the_committed_dataset(real_stations) -> None:
    """SPEC.md quotes data/benchmark_results.json - it must describe this dataset and be full-size."""
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    assert results["quick_mode"] is False
    assert results["dataset_stations"] == len(real_stations)
    sizes = [r["n"] for r in results["spatial_index"]["rows"]]
    assert sizes[:5] == [500, 1000, 2500, 5000, 10000] and sizes[-1] == len(real_stations)
    assert all(r["results_identical"] for r in results["spatial_index"]["rows"])
    summary = results["routing"]["summary"]
    assert summary["optimal_slower_than_greedy"] == 0
    assert summary["greedy_stranded_where_optimal_succeeds"] >= 1
    assert summary["trips"] >= 30
