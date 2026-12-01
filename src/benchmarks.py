"""Measured evidence for the DS&A decisions (run: ``python -m src.benchmarks``).

Four experiments, all on the committed real dataset:

1. **Spatial index scaling** - custom KD-tree vs brute-force linear scan for
   radius and corridor queries as N grows (plus a NumPy-vectorised linear scan
   as an honest "what if the baseline were optimised" reference).
2. **Routing quality** - State-Space Dijkstra vs the greedy heuristic (classic
   and with a trimmed final charge) across showcase corridors and vehicles.
3. **Pruning cost** - trip time and runtime with dominance pruning off / on.
4. **Router scaling** - Dijkstra runtime as candidate count and SoC
   resolution grow.

Results are printed as tables. The run quoted in ``SPEC.md`` and shown in the
Streamlit app is committed as ``data/benchmark_results.json``; it is only
overwritten when ``--update-evidence`` is passed.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.cities import CITIES, SHOWCASE_CORRIDORS, get_city
from src.data_loader import DATA_DIR, load_stations
from src.geo import haversine_miles_vec
from src.models import PRESET_VEHICLES, ChargingStation, EVVehicle, Location, get_vehicle
from src.router import StateSpaceEVRouter
from src.routing_distance import HighwayDistanceModel
from src.spatial_index import LinearStationIndex, SpatialStationIndex
from src.trip_planner import TripPlanner, select_candidates

RESULTS_PATH: Path = DATA_DIR / "benchmark_results.json"
DEFAULT_SIZES: Tuple[int, ...] = (500, 1000, 2500, 5000, 10000)
SEED: int = 507


class NumpyLinearScan:
    """Brute-force radius query vectorised with NumPy (reference only).

    Still O(N) per query, but with a ~100x smaller constant than a Python
    loop. Included so the KD-tree is also compared against a *tuned* baseline.
    """

    def __init__(self, stations: Sequence[ChargingStation]) -> None:
        self._stations = tuple(stations)
        self._lats = np.array([s.lat for s in self._stations])
        self._lons = np.array([s.lon for s in self._stations])

    def query_radius(self, lat: float, lon: float, radius_miles: float) -> List[ChargingStation]:
        hits = np.nonzero(haversine_miles_vec(lat, lon, self._lats, self._lons) <= radius_miles)[0]
        return [self._stations[i] for i in hits.tolist()]


def _best_of(fn: Callable[[], Any], repeats: int) -> Tuple[float, Any]:
    """Run ``fn`` ``repeats`` times; return (fastest seconds, last result)."""
    best = math.inf
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of log(y) vs log(x): the empirical growth exponent."""
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    return float(np.polyfit(lx, ly, 1)[0])


def benchmark_spatial_index(
    stations: Sequence[ChargingStation],
    sizes: Sequence[int] = DEFAULT_SIZES,
    n_radius_queries: int = 300,
    n_corridor_queries: int = 100,
    radius_miles: float = 25.0,
    buffer_miles: float = 30.0,
    repeats: int = 3,
    seed: int = SEED,
    include_full: bool = True,
) -> Dict[str, Any]:
    """Time KD-tree vs linear scan at several dataset sizes.

    Subsets are nested prefixes of one seeded shuffle of the real stations.
    The same query workload is replayed against every size and every index,
    and result sets are compared so a speed-up can never come from a wrong
    answer.
    """
    rng = random.Random(seed)
    shuffled = list(stations)
    rng.shuffle(shuffled)
    sizes = sorted({min(int(n), len(shuffled)) for n in sizes})
    if include_full and sizes[-1] != len(shuffled):
        sizes.append(len(shuffled))

    centers = []
    for _ in range(n_radius_queries):
        anchor = rng.choice(shuffled)
        centers.append((anchor.lat + rng.uniform(-0.3, 0.3), anchor.lon + rng.uniform(-0.3, 0.3)))
    names = sorted(CITIES)
    pairs: List[Tuple[Location, Location]] = []
    while len(pairs) < n_corridor_queries:
        a, b = rng.sample(names, 2)
        pairs.append((CITIES[a], CITIES[b]))

    rows: List[Dict[str, Any]] = []
    for n in sizes:
        subset = shuffled[:n]
        build_kd, kd = _best_of(lambda: SpatialStationIndex(subset), repeats)
        build_lin, lin = _best_of(lambda: LinearStationIndex(subset), repeats)
        vec = NumpyLinearScan(subset)

        t_kd_r, res_kd_r = _best_of(lambda: [kd.query_radius(la, lo, radius_miles) for la, lo in centers], repeats)
        t_lin_r, res_lin_r = _best_of(lambda: [lin.query_radius(la, lo, radius_miles) for la, lo in centers], repeats)
        t_vec_r, res_vec_r = _best_of(lambda: [vec.query_radius(la, lo, radius_miles) for la, lo in centers], repeats)
        t_kd_c, res_kd_c = _best_of(lambda: [kd.query_corridor(a, b, buffer_miles) for a, b in pairs], repeats)
        t_lin_c, res_lin_c = _best_of(lambda: [lin.query_corridor(a, b, buffer_miles) for a, b in pairs], repeats)

        def same(xs: List[List[ChargingStation]], ys: List[List[ChargingStation]]) -> bool:
            return all({s.station_id for s in x} == {s.station_id for s in y} for x, y in zip(xs, ys))

        rows.append(
            {
                "n": n,
                "kd_build_ms": round(build_kd * 1e3, 3),
                "linear_build_ms": round(build_lin * 1e3, 3),
                "kd_depth": kd.depth(),
                "radius_kd_us": round(t_kd_r / n_radius_queries * 1e6, 2),
                "radius_linear_us": round(t_lin_r / n_radius_queries * 1e6, 2),
                "radius_numpy_linear_us": round(t_vec_r / n_radius_queries * 1e6, 2),
                "radius_speedup": round(t_lin_r / t_kd_r, 1),
                "radius_speedup_vs_numpy": round(t_vec_r / t_kd_r, 2),
                "radius_avg_hits": round(sum(len(r) for r in res_kd_r) / n_radius_queries, 1),
                "corridor_kd_us": round(t_kd_c / n_corridor_queries * 1e6, 1),
                "corridor_linear_us": round(t_lin_c / n_corridor_queries * 1e6, 1),
                "corridor_speedup": round(t_lin_c / t_kd_c, 1),
                "corridor_avg_hits": round(sum(len(r) for r in res_kd_c) / n_corridor_queries, 1),
                "results_identical": bool(
                    same(res_kd_r, res_lin_r) and same(res_kd_r, res_vec_r) and same(res_kd_c, res_lin_c)
                ),
            }
        )
    ns = [r["n"] for r in rows]
    summary = {
        "radius_queries": n_radius_queries,
        "corridor_queries": n_corridor_queries,
        "radius_miles": radius_miles,
        "buffer_miles": buffer_miles,
        "repeats_best_of": repeats,
        "rows": rows,
    }
    if len(rows) >= 3:
        summary["growth_exponent"] = {
            "radius_kd": round(loglog_slope(ns, [r["radius_kd_us"] for r in rows]), 2),
            "radius_linear": round(loglog_slope(ns, [r["radius_linear_us"] for r in rows]), 2),
            "corridor_kd": round(loglog_slope(ns, [r["corridor_kd_us"] for r in rows]), 2),
            "corridor_linear": round(loglog_slope(ns, [r["corridor_linear_us"] for r in rows]), 2),
        }
    return summary


def benchmark_routing(
    index: SpatialStationIndex,
    corridors: Sequence[Tuple[str, str]] = SHOWCASE_CORRIDORS,
    vehicles: Sequence[EVVehicle] = PRESET_VEHICLES,
    start_soc_pct: float = 90.0,
    min_reserve_soc_pct: float = 10.0,
    road: Optional[HighwayDistanceModel] = None,
) -> Dict[str, Any]:
    """State-Space Dijkstra vs greedy (classic and trimmed) on real corridors."""
    planner = TripPlanner(index, road)
    rows: List[Dict[str, Any]] = []
    for origin_name, dest_name in corridors:
        origin, destination = get_city(origin_name), get_city(dest_name)
        for vehicle in vehicles:
            base = planner.compare(origin, destination, vehicle, start_soc_pct, min_reserve_soc_pct)
            trimmed = planner.compare(
                origin, destination, vehicle, start_soc_pct, min_reserve_soc_pct, greedy_trim_final_charge=True
            )
            opt, greedy, greedy_trim = base.optimal, base.greedy, trimmed.greedy

            def minutes(it: Any) -> Optional[float]:
                return round(it.total_minutes, 1) if it.feasible else None

            def saved(it: Any) -> Optional[float]:
                return round(it.total_minutes - opt.total_minutes, 1) if (it.feasible and opt.feasible) else None

            rows.append(
                {
                    "corridor": f"{origin_name} -> {dest_name}",
                    "vehicle": vehicle.name,
                    "buffer_miles": base.candidate_set.buffer_miles,
                    "corridor_stations": len(base.candidate_set.corridor),
                    "candidates": len(base.candidate_set.candidates),
                    "optimal_feasible": opt.feasible,
                    "optimal_min": minutes(opt),
                    "optimal_stops": opt.num_stops if opt.feasible else None,
                    "optimal_charge_min": round(opt.charge_minutes + opt.overhead_minutes, 1) if opt.feasible else None,
                    "optimal_nodes_expanded": opt.nodes_expanded,
                    "optimal_runtime_ms": round(base.optimal_runtime_ms, 1),
                    "greedy_feasible": greedy.feasible,
                    "greedy_min": minutes(greedy),
                    "greedy_stops": greedy.num_stops if greedy.feasible else None,
                    "greedy_charge_min": round(greedy.charge_minutes + greedy.overhead_minutes, 1) if greedy.feasible else None,
                    "greedy_runtime_ms": round(base.greedy_runtime_ms, 2),
                    "greedy_failure": greedy.failure_reason,
                    "saved_vs_greedy_min": saved(greedy),
                    "greedy_trim_feasible": greedy_trim.feasible,
                    "greedy_trim_min": minutes(greedy_trim),
                    "saved_vs_greedy_trim_min": saved(greedy_trim),
                }
            )
    both = [r for r in rows if r["optimal_feasible"] and r["greedy_feasible"]]
    saved_all = [r["saved_vs_greedy_min"] for r in both]
    saved_trim = [r["saved_vs_greedy_trim_min"] for r in rows if r["saved_vs_greedy_trim_min"] is not None]
    summary = {
        "trips": len(rows),
        "optimal_feasible": sum(r["optimal_feasible"] for r in rows),
        "greedy_feasible": sum(r["greedy_feasible"] for r in rows),
        "greedy_stranded_where_optimal_succeeds": sum(
            1 for r in rows if r["optimal_feasible"] and not r["greedy_feasible"]
        ),
        "optimal_slower_than_greedy": sum(1 for s in saved_all if s < -1e-6),
        "mean_saved_min": round(float(np.mean(saved_all)), 1) if saved_all else None,
        "median_saved_min": round(float(np.median(saved_all)), 1) if saved_all else None,
        "max_saved_min": round(max(saved_all), 1) if saved_all else None,
        "mean_saved_vs_trimmed_min": round(float(np.mean(saved_trim)), 1) if saved_trim else None,
        "max_optimal_runtime_ms": max(r["optimal_runtime_ms"] for r in rows),
        "start_soc_pct": start_soc_pct,
        "min_reserve_soc_pct": min_reserve_soc_pct,
    }
    return {"summary": summary, "rows": rows}


def benchmark_pruning(
    index: SpatialStationIndex,
    corridors: Sequence[Tuple[str, str]] = SHOWCASE_CORRIDORS[:5],
    vehicle_names: Sequence[str] = ("Ioniq 5", "Bolt"),
    cells: Sequence[float] = (0.0, 5.0, 10.0, 20.0),
    buffer_miles: float = 60.0,
    repeats: int = 2,
) -> Dict[str, Any]:
    """Quantify what dominance pruning costs (minutes) and buys (runtime)."""
    rows: List[Dict[str, Any]] = []
    for origin_name, dest_name in corridors:
        origin, destination = get_city(origin_name), get_city(dest_name)
        for vname in vehicle_names:
            vehicle = get_vehicle(vname)
            router = StateSpaceEVRouter(vehicle)
            baseline: Optional[float] = None
            for cell in cells:
                cs = select_candidates(
                    index, origin, destination, vehicle.connectors, buffer_miles,
                    cell_miles=cell, max_candidates=10 ** 9,
                )
                seconds, itinerary = _best_of(lambda: router.route(origin, destination, cs.candidates), repeats)
                total = itinerary.total_minutes if itinerary.feasible else None
                if cell == 0.0:
                    baseline = total
                rows.append(
                    {
                        "corridor": f"{origin_name} -> {dest_name}",
                        "vehicle": vehicle.name,
                        "cell_miles": cell,
                        "candidates": len(cs.candidates),
                        "total_min": round(total, 2) if total is not None else None,
                        "extra_min_vs_unpruned": (
                            round(total - baseline, 2) if (total is not None and baseline is not None) else None
                        ),
                        "runtime_ms": round(seconds * 1e3, 1),
                        "nodes_expanded": itinerary.nodes_expanded,
                    }
                )
    by_cell: Dict[str, Dict[str, float]] = {}
    for cell in cells:
        sel = [r for r in rows if r["cell_miles"] == cell and r["extra_min_vs_unpruned"] is not None]
        if sel:
            by_cell[str(cell)] = {
                "mean_candidates": round(float(np.mean([r["candidates"] for r in sel])), 1),
                "mean_runtime_ms": round(float(np.mean([r["runtime_ms"] for r in sel])), 1),
                "max_runtime_ms": round(max(r["runtime_ms"] for r in sel), 1),
                "mean_extra_min": round(float(np.mean([r["extra_min_vs_unpruned"] for r in sel])), 2),
                "max_extra_min": round(max(r["extra_min_vs_unpruned"] for r in sel), 2),
            }
    return {"buffer_miles": buffer_miles, "by_cell": by_cell, "rows": rows}


def benchmark_router_scaling(
    index: SpatialStationIndex,
    corridor: Tuple[str, str] = ("Chicago, IL", "Austin, TX"),
    vehicle_name: str = "Ioniq 5",
    cells: Sequence[float] = (40.0, 20.0, 10.0, 5.0, 2.5, 0.0),
    steps: Sequence[float] = (10.0, 5.0, 2.5),
    buffer_miles: float = 60.0,
    repeats: int = 2,
) -> Dict[str, Any]:
    """Dijkstra runtime vs candidate count N and SoC bucket count B."""
    origin, destination = get_city(corridor[0]), get_city(corridor[1])
    vehicle = get_vehicle(vehicle_name)
    by_n: List[Dict[str, Any]] = []
    for cell in cells:
        cs = select_candidates(
            index, origin, destination, vehicle.connectors, buffer_miles, cell_miles=cell, max_candidates=10 ** 9
        )
        router = StateSpaceEVRouter(vehicle)
        seconds, itinerary = _best_of(lambda: router.route(origin, destination, cs.candidates), repeats)
        by_n.append(
            {
                "cell_miles": cell,
                "candidates": len(cs.candidates),
                "states": len(cs.candidates) * len(router.soc_grid),
                "nodes_expanded": itinerary.nodes_expanded,
                "runtime_ms": round(seconds * 1e3, 1),
                "total_min": round(itinerary.total_minutes, 1) if itinerary.feasible else None,
            }
        )
    by_step: List[Dict[str, Any]] = []
    cs = select_candidates(index, origin, destination, vehicle.connectors, buffer_miles, cell_miles=10.0)
    for step in steps:
        router = StateSpaceEVRouter(vehicle, soc_step_pct=step)
        seconds, itinerary = _best_of(lambda: router.route(origin, destination, cs.candidates), repeats)
        by_step.append(
            {
                "soc_step_pct": step,
                "buckets": len(router.soc_grid),
                "candidates": len(cs.candidates),
                "nodes_expanded": itinerary.nodes_expanded,
                "runtime_ms": round(seconds * 1e3, 1),
                "total_min": round(itinerary.total_minutes, 1) if itinerary.feasible else None,
            }
        )
    by_n.sort(key=lambda r: r["candidates"])
    out: Dict[str, Any] = {
        "corridor": f"{corridor[0]} -> {corridor[1]}",
        "vehicle": vehicle.name,
        "by_candidates": by_n,
        "by_soc_step": by_step,
    }
    if len(by_n) >= 3:
        out["runtime_growth_exponent_in_n"] = round(
            loglog_slope([r["candidates"] for r in by_n], [r["runtime_ms"] for r in by_n]), 2
        )
    return out


def run_all(quick: bool = False) -> Dict[str, Any]:
    """Run every experiment and return one JSON-serialisable result dict."""
    stations = load_stations()
    index = SpatialStationIndex(stations)
    if quick:
        spatial = benchmark_spatial_index(stations, (500, 2500, 10000), 60, 20, repeats=1, include_full=False)
        routing = benchmark_routing(index, SHOWCASE_CORRIDORS[:2], PRESET_VEHICLES[:2])
        pruning = benchmark_pruning(index, SHOWCASE_CORRIDORS[:1], ("Ioniq 5",), (0.0, 10.0), repeats=1)
        scaling = benchmark_router_scaling(index, cells=(20.0, 10.0, 5.0), steps=(10.0, 5.0), repeats=1)
    else:
        spatial = benchmark_spatial_index(stations)
        routing = benchmark_routing(index)
        pruning = benchmark_pruning(index)
        scaling = benchmark_router_scaling(index)
    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quick_mode": quick,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "dataset_stations": len(stations),
        "spatial_index": spatial,
        "routing": routing,
        "pruning": pruning,
        "router_scaling": scaling,
    }


def _fmt(value: Any, width: int = 0, digits: int = 1) -> str:
    if value is None:
        text = "-"
    elif isinstance(value, bool):
        text = "yes" if value else "NO"
    elif isinstance(value, float):
        text = f"{value:.{digits}f}"
    else:
        text = str(value)
    return text.rjust(width)


def print_report(results: Dict[str, Any]) -> None:
    """Human-readable tables for the terminal."""
    env = results["environment"]
    print(f"\nEV optimizer benchmarks - {results['generated_at_utc']} - Python {env['python']}, "
          f"NumPy {env['numpy']}, {env['machine']}")
    print(f"Dataset: {results['dataset_stations']:,} real DC fast charging stations\n")

    sp = results["spatial_index"]
    print(f"[1] Spatial index: {sp['radius_queries']} radius queries ({sp['radius_miles']:.0f} mi) and "
          f"{sp['corridor_queries']} corridor queries ({sp['buffer_miles']:.0f} mi buffer), best of {sp['repeats_best_of']}")
    print("       N | build ms KD | radius us/query: KD   linear   numpy-lin | speedup | corridor us/query: KD    linear | speedup | identical")
    for r in sp["rows"]:
        print(f"  {r['n']:>6} | {r['kd_build_ms']:>11.2f} | {r['radius_kd_us']:>20.1f} {r['radius_linear_us']:>8.1f} "
              f"{r['radius_numpy_linear_us']:>11.1f} | {r['radius_speedup']:>6.1f}x | {r['corridor_kd_us']:>20.1f} "
              f"{r['corridor_linear_us']:>9.1f} | {r['corridor_speedup']:>6.1f}x | {_fmt(r['results_identical'])}")
    if "growth_exponent" in sp:
        g = sp["growth_exponent"]
        print(f"  empirical growth exponent (log-log slope): radius KD {g['radius_kd']}, linear {g['radius_linear']}; "
              f"corridor KD {g['corridor_kd']}, linear {g['corridor_linear']}")

    rt = results["routing"]
    s = rt["summary"]
    print(f"\n[2] Routing: State-Space Dijkstra vs greedy, start {s['start_soc_pct']:.0f}%, reserve {s['min_reserve_soc_pct']:.0f}%")
    print("  corridor                              vehicle                    N  | optimal  stops    ms | greedy   stops | saved | greedy+trim saved")
    for r in rt["rows"]:
        greedy = _fmt(r["greedy_min"], 7) if r["greedy_feasible"] else "STRANDED".rjust(7)
        print(f"  {r['corridor'][:36]:<36}  {r['vehicle'][:24]:<24} {r['candidates']:>4} | {_fmt(r['optimal_min'], 7)} "
              f"{_fmt(r['optimal_stops'], 5)} {r['optimal_runtime_ms']:>6.1f} | {greedy} {_fmt(r['greedy_stops'], 5)} | "
              f"{_fmt(r['saved_vs_greedy_min'], 5)} | {_fmt(r['greedy_trim_min'], 11)} {_fmt(r['saved_vs_greedy_trim_min'], 5)}")
    print(f"  {s['trips']} trips: optimizer feasible on {s['optimal_feasible']}, greedy on {s['greedy_feasible']}; "
          f"greedy stranded where optimizer succeeded: {s['greedy_stranded_where_optimal_succeeds']}; "
          f"optimizer slower than greedy: {s['optimal_slower_than_greedy']}")
    print(f"  time saved vs greedy (both feasible): mean {s['mean_saved_min']} min, median {s['median_saved_min']} min, "
          f"max {s['max_saved_min']} min; vs trimmed greedy mean {s['mean_saved_vs_trimmed_min']} min; "
          f"slowest optimizer run {s['max_optimal_runtime_ms']} ms")

    pr = results["pruning"]
    print(f"\n[3] Dominance pruning cost ({pr['buffer_miles']:.0f} mi buffer; cell 0 = no pruning)")
    print("  cell mi | mean candidates | mean runtime ms | max runtime ms | mean extra min | max extra min")
    for cell, v in pr["by_cell"].items():
        print(f"  {float(cell):>7.1f} | {v['mean_candidates']:>15.1f} | {v['mean_runtime_ms']:>15.1f} | "
              f"{v['max_runtime_ms']:>14.1f} | {v['mean_extra_min']:>14.2f} | {v['max_extra_min']:>13.2f}")

    sc = results["router_scaling"]
    print(f"\n[4] Router scaling on {sc['corridor']} ({sc['vehicle']})")
    print("  candidates N | states N*B | nodes expanded | runtime ms")
    for r in sc["by_candidates"]:
        print(f"  {r['candidates']:>12} | {r['states']:>10} | {r['nodes_expanded']:>14} | {r['runtime_ms']:>10.1f}")
    if "runtime_growth_exponent_in_n" in sc:
        print(f"  empirical runtime growth exponent in N: {sc['runtime_growth_exponent_in_n']}")
    print("  SoC step % | buckets B | nodes expanded | runtime ms | total min")
    for r in sc["by_soc_step"]:
        print(f"  {r['soc_step_pct']:>10} | {r['buckets']:>9} | {r['nodes_expanded']:>14} | {r['runtime_ms']:>10.1f} | {_fmt(r['total_min'], 9)}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the DS&A benchmarks on the committed dataset.")
    parser.add_argument("--quick", action="store_true", help="smaller workload (a few seconds) for a smoke run")
    parser.add_argument(
        "--update-evidence",
        action="store_true",
        help="overwrite data/benchmark_results.json, the evidence file SPEC.md quotes "
        "(then run scripts/render_evidence.py and update SPEC.md section 3)",
    )
    parser.add_argument("--out", type=Path, help="also write the JSON results to this path")
    args = parser.parse_args(argv)
    if args.update_evidence and args.quick:
        parser.error("--update-evidence needs the full workload; drop --quick")
    results = run_all(quick=args.quick)
    print_report(results)
    targets = ([RESULTS_PATH] if args.update_evidence else []) + ([args.out] if args.out else [])
    for target in targets:
        target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved results to {target}")
    if not targets:
        print("\n(Results not saved. The committed evidence in data/benchmark_results.json is unchanged; "
              "use --update-evidence to replace it.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
