"""Trip planners: the State-Space Dijkstra optimizer and a greedy baseline.

``StateSpaceEVRouter`` is the project's primary algorithm. It searches a graph
whose nodes are ``(station, soc_bucket)`` pairs, so "how much to charge" is
part of the shortest-path problem instead of a rule of thumb. ``GreedyEVRouter``
is the straightforward alternative: drive as far as possible, charge to 80 %.

Both return plans that are replayed by ``src.simulation.simulate_plan``; the
numbers in a ``TripItinerary`` never come from a planner's own bookkeeping.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.models import SOC_EPS, ChargingStation, EVVehicle, Location, TripItinerary
from src.routing_distance import HighwayDistanceModel
from src.simulation import infeasible_itinerary, simulate_plan

_ORIGIN = -1  # predecessor marker: reached by driving from the trip origin
_CHARGE = -3  # predecessor marker: reached by charging one bucket at the same station
_UNSET = -2


def build_soc_grid(step_pct: float) -> np.ndarray:
    """SoC bucket values ``0, step, 2*step, ..., 100`` (100 always included)."""
    if not (0.0 < step_pct <= 50.0):
        raise ValueError("soc_step_pct must be in (0, 50]")
    count = int(math.floor(100.0 / step_pct + 1e-9))
    values = [round(i * step_pct, 9) for i in range(count + 1)]
    if values[-1] < 100.0 - 1e-9:
        values.append(100.0)
    values[-1] = 100.0
    return np.array(values, dtype=float)


def _usable_stations(
    stations: Sequence[ChargingStation], accepted: Sequence[str]
) -> Tuple[List[ChargingStation], List[float]]:
    """Drop incompatible / duplicate stations; return stations and usable kW."""
    kept: List[ChargingStation] = []
    powers: List[float] = []
    seen: set = set()
    for station in stations:
        if station.station_id in seen:
            continue
        power = station.usable_power_kw(accepted)
        if power > 0.0:
            seen.add(station.station_id)
            kept.append(station)
            powers.append(power)
    return kept, powers


class StateSpaceEVRouter:
    """Minimum-total-time EV routing by Dijkstra over ``(station, soc_bucket)``.

    **State.** ``(v, k)`` means "plugged in at station ``v`` with the battery
    at ``grid[k]`` percent" (default grid: 0, 5, ..., 100). The trip origin is
    a separate start state carrying the exact starting SoC.

    **Transitions.**

    * *Charge:* ``(v, k) -> (v, k+1)`` costs the exact minutes to charge from
      ``grid[k]`` to ``grid[k+1]`` on that station (non-linear curve, capped by
      station power). Charging times are additive, so chaining these edges
      prices any ``k -> k'`` charge exactly.
    * *Drive:* ``(u, k) -> (v, k')`` exists when the car, leaving ``u`` at
      ``grid[k]``, reaches ``v`` with exact arrival SoC ``a >= min_reserve``.
      Its cost is driving time + the plug-in overhead (paid exactly once, on
      arrival) + the exact time to top up from ``a`` to the next bucket
      ``grid[k'] >= a``.
    * *Finish:* ``(u, k) -> destination`` when the exact arrival SoC is at
      least the reserve; cost is driving time only.

    **Invariants.**

    * Arrival SoC is never rounded: feasibility is tested on the exact value,
      and the only rounding is *upward by actually charging* (and paying for
      it). The planner therefore never believes the battery holds more than
      the simulation will show.
    * Plug-in overhead is charged once per stop (on the drive edge), never on
      charge edges, so it cannot be double counted.
    * The returned itinerary's ``planner_cost_minutes`` (Dijkstra's distance
      label) equals its simulated ``total_minutes``.
    * Over the given candidate stations and departure SoCs restricted to the
      grid, the returned plan has minimum total time (all edge weights are
      non-negative, so Dijkstra's label is exact when the goal is settled).
    """

    name = "State-Space Dijkstra"

    def __init__(
        self,
        vehicle: EVVehicle,
        road: Optional[HighwayDistanceModel] = None,
        soc_step_pct: float = 5.0,
        min_reserve_soc_pct: float = 10.0,
    ) -> None:
        if not 0.0 <= min_reserve_soc_pct < 100.0:
            raise ValueError("min_reserve_soc_pct must be within [0, 100)")
        self.vehicle = vehicle
        self.road = road or HighwayDistanceModel()
        self.soc_step_pct = float(soc_step_pct)
        self.min_reserve_soc_pct = float(min_reserve_soc_pct)
        self.soc_grid = build_soc_grid(self.soc_step_pct)

    # ------------------------------------------------------------------
    def route(
        self,
        origin: Location,
        destination: Location,
        stations: Sequence[ChargingStation],
        start_soc_pct: float = 90.0,
        connectors: Optional[Sequence[str]] = None,
    ) -> TripItinerary:
        """Plan the fastest trip through the candidate ``stations``.

        Returns a feasible ``TripItinerary`` or, when no plan exists, an
        infeasible one whose ``failure_reason`` explains why.
        """
        if not 0.0 <= start_soc_pct <= 100.0:
            raise ValueError("start_soc_pct must be within [0, 100]")
        vehicle, road, reserve = self.vehicle, self.road, self.min_reserve_soc_pct
        accepted = tuple(connectors) if connectors is not None else vehicle.connectors
        usable, powers = _usable_stations(stations, accepted)
        n = len(usable)
        grid = self.soc_grid
        n_buckets = len(grid)
        overhead = float(vehicle.plug_in_overhead_min)
        floor = reserve - SOC_EPS

        direct_miles = road.road_miles(origin.lat, origin.lon, destination.lat, destination.lon)
        best_dest = math.inf
        dest_pred: Tuple[int, int] = (_UNSET, -1)
        if start_soc_pct - float(vehicle.soc_consumed_pct(direct_miles)) >= floor:
            best_dest = float(road.drive_minutes(direct_miles))
            dest_pred = (_ORIGIN, -1)

        expanded = 1  # the origin start state
        if n > 0:
            lats = np.array([s.lat for s in usable])
            lons = np.array([s.lon for s in usable])
            miles = road.road_miles_matrix(lats, lons)
            cons = np.asarray(vehicle.soc_consumed_pct(miles), dtype=float)
            drive = np.asarray(road.drive_minutes(miles), dtype=float)
            origin_miles = road.road_miles_from(origin.lat, origin.lon, lats, lons)
            origin_cons = np.asarray(vehicle.soc_consumed_pct(origin_miles), dtype=float)
            origin_drive = np.asarray(road.drive_minutes(origin_miles), dtype=float)
            dest_miles = road.road_miles_from(destination.lat, destination.lon, lats, lons)
            dest_cons = np.asarray(vehicle.soc_consumed_pct(dest_miles), dtype=float).tolist()
            dest_drive = np.asarray(road.drive_minutes(dest_miles), dtype=float).tolist()

            # Cumulative charge-time tables: cum[i, j] = minutes to charge from
            # 0 % to xs[j] at station i. xs contains every bucket and every
            # charge-curve band edge, so linear interpolation in xs is exact.
            xs = np.array(sorted(set(grid.tolist()) | set(vehicle.charge_breakpoints())), dtype=float)
            power_rows: Dict[float, int] = {}
            table: List[List[float]] = []
            row_of_station = np.empty(n, dtype=np.int64)
            for i, power in enumerate(powers):
                effective = min(power, vehicle.max_charge_kw)
                if effective not in power_rows:
                    power_rows[effective] = len(table)
                    table.append([vehicle.charging_time_minutes(0.0, float(x), power) for x in xs])
                row_of_station[i] = power_rows[effective]
            cum = np.array(table, dtype=float)[row_of_station]  # (n, len(xs))
            grid_in_xs = np.searchsorted(xs, grid)
            cum_grid = cum[:, grid_in_xs]  # (n, n_buckets)
            step_cost = np.diff(cum_grid, axis=1).tolist()  # (n, n_buckets - 1)
            last_x = len(xs) - 2

            # Per-station neighbour lists: only stations reachable on a full
            # battery can ever be driven to.
            max_usable = 100.0 - reserve + SOC_EPS
            nbr_idx: List[np.ndarray] = []
            nbr_cons: List[np.ndarray] = []
            nbr_drive: List[np.ndarray] = []
            for v in range(n):
                mask = cons[v] <= max_usable
                mask[v] = False
                idx = np.nonzero(mask)[0]
                nbr_idx.append(idx)
                nbr_cons.append(cons[v, idx])
                nbr_drive.append(drive[v, idx])

            best = np.full((n, n_buckets), math.inf)
            pred_node = np.full((n, n_buckets), _UNSET, dtype=np.int64)
            pred_k = np.full((n, n_buckets), -1, dtype=np.int64)
            heap: List[Tuple[float, int, int]] = []
            goal = n  # pseudo node id for the destination
            if math.isfinite(best_dest):
                heap.append((best_dest, goal, 0))

            def relax_drive(
                cost: float, soc: float, idx: np.ndarray, cons_row: np.ndarray, drive_row: np.ndarray,
                src_node: int, src_k: int,
            ) -> None:
                """Relax every drive edge out of one state (vectorised)."""
                arrive = soc - cons_row
                ok = arrive >= floor
                if not ok.any():
                    return
                w = idx[ok]
                arrive = arrive[ok]
                bucket = np.searchsorted(grid, arrive - SOC_EPS, side="left")
                j = np.clip(np.searchsorted(xs, arrive, side="right") - 1, 0, last_x)
                frac = (arrive - xs[j]) / (xs[j + 1] - xs[j])
                cum_arrive = cum[w, j] + frac * (cum[w, j + 1] - cum[w, j])
                top_up = np.maximum(cum_grid[w, bucket] - cum_arrive, 0.0)
                new_cost = cost + drive_row[ok] + overhead + top_up
                better = new_cost < best[w, bucket] - 1e-12
                if not better.any():
                    return
                w, bucket, new_cost = w[better], bucket[better], new_cost[better]
                best[w, bucket] = new_cost
                pred_node[w, bucket] = src_node
                pred_k[w, bucket] = src_k
                for c, node, k in zip(new_cost.tolist(), w.tolist(), bucket.tolist()):
                    heapq.heappush(heap, (c, node, k))

            relax_drive(0.0, float(start_soc_pct), np.arange(n), origin_cons, origin_drive, _ORIGIN, -1)
            grid_list = grid.tolist()
            last_bucket = n_buckets - 1

            while heap:
                cost, v, k = heapq.heappop(heap)
                if v == goal:
                    if cost <= best_dest + 1e-12:
                        break
                    continue
                if cost > best[v, k]:
                    continue  # stale heap entry
                expanded += 1
                if k < last_bucket:
                    charged = cost + step_cost[v][k]
                    if charged < best[v, k + 1] - 1e-12:
                        best[v, k + 1] = charged
                        pred_node[v, k + 1] = _CHARGE
                        pred_k[v, k + 1] = k
                        heapq.heappush(heap, (charged, v, k + 1))
                soc = grid_list[k]
                if soc - dest_cons[v] >= floor:
                    finish = cost + dest_drive[v]
                    if finish < best_dest - 1e-12:
                        best_dest = finish
                        dest_pred = (v, k)
                        heapq.heappush(heap, (finish, goal, 0))
                relax_drive(cost, soc, nbr_idx[v], nbr_cons[v], nbr_drive[v], v, k)

        if not math.isfinite(best_dest):
            return infeasible_itinerary(
                vehicle,
                origin,
                destination,
                start_soc_pct,
                reserve,
                self.name,
                (
                    f"No feasible charging plan: {destination.name} cannot be reached from {origin.name} "
                    f"through the {n} compatible candidate stations while keeping at least "
                    f"{reserve:.0f}% state of charge."
                ),
                nodes_expanded=expanded,
                candidate_count=n,
            )

        # Walk predecessors back from the destination to recover the plan.
        plan: List[Tuple[ChargingStation, float]] = []
        v, k = dest_pred
        while v != _ORIGIN:
            depart_soc = float(grid[k])
            while pred_node[v, k] == _CHARGE:
                k = int(pred_k[v, k])
            plan.append((usable[v], depart_soc))
            v, k = int(pred_node[v, k]), int(pred_k[v, k])
        plan.reverse()

        return simulate_plan(
            vehicle,
            road,
            origin,
            destination,
            plan,
            start_soc_pct,
            reserve,
            connectors=accepted,
            algorithm=self.name,
            nodes_expanded=expanded,
            planner_cost_minutes=best_dest,
            candidate_count=n,
        )


class GreedyEVRouter:
    """The straightforward baseline: furthest reachable charger, charge to 80 %.

    Rule, repeated until the destination is reachable:

    1. among chargers reachable above the reserve that are strictly closer to
       the destination than the current position, drive to the one closest to
       the destination (i.e. as far as possible);
    2. charge to ``target_soc_pct`` (80 %); if no onward leg is possible from
       that level, charge to 100 % instead.

    It never looks at charger power and never plans more than one leg ahead,
    which is exactly why it can pick a 50 kW unit next to a 350 kW hub or drive
    into a dead end. With ``trim_final_charge=True`` it is given one piece of
    foresight: at the last stop it charges only what the final leg needs
    (rounded up to the SoC grid), a stronger baseline used in the benchmarks.

    Invariants: the returned itinerary is produced by ``simulate_plan``; when
    the rule runs out of options the itinerary is infeasible with
    ``stranded=True`` and a ``failure_reason`` naming where it got stuck.
    """

    name = "Greedy heuristic"

    def __init__(
        self,
        vehicle: EVVehicle,
        road: Optional[HighwayDistanceModel] = None,
        min_reserve_soc_pct: float = 10.0,
        target_soc_pct: float = 80.0,
        trim_final_charge: bool = False,
        soc_step_pct: float = 5.0,
    ) -> None:
        if not 0.0 <= min_reserve_soc_pct < 100.0:
            raise ValueError("min_reserve_soc_pct must be within [0, 100)")
        if not min_reserve_soc_pct < target_soc_pct <= 100.0:
            raise ValueError("target_soc_pct must be above the reserve and at most 100")
        self.vehicle = vehicle
        self.road = road or HighwayDistanceModel()
        self.min_reserve_soc_pct = float(min_reserve_soc_pct)
        self.target_soc_pct = float(target_soc_pct)
        self.trim_final_charge = bool(trim_final_charge)
        self.soc_step_pct = float(soc_step_pct)
        if self.trim_final_charge:
            self.name = "Greedy heuristic (trimmed final charge)"

    def route(
        self,
        origin: Location,
        destination: Location,
        stations: Sequence[ChargingStation],
        start_soc_pct: float = 90.0,
        connectors: Optional[Sequence[str]] = None,
    ) -> TripItinerary:
        """Apply the greedy rule; may return a stranded (infeasible) itinerary."""
        if not 0.0 <= start_soc_pct <= 100.0:
            raise ValueError("start_soc_pct must be within [0, 100]")
        vehicle, road, reserve = self.vehicle, self.road, self.min_reserve_soc_pct
        accepted = tuple(connectors) if connectors is not None else vehicle.connectors
        usable, _ = _usable_stations(stations, accepted)
        n = len(usable)
        floor = reserve - SOC_EPS

        if n:
            lats = np.array([s.lat for s in usable])
            lons = np.array([s.lon for s in usable])
            ids = np.array([s.station_id for s in usable])
            to_dest = road.road_miles_from(destination.lat, destination.lon, lats, lons)
        visited = np.zeros(n, dtype=bool)

        def progress_options(lat: float, lon: float, soc: float, remaining: float) -> Tuple[np.ndarray, np.ndarray]:
            """Indices (and arrival SoC) of unvisited chargers that are reachable and closer."""
            miles = road.road_miles_from(lat, lon, lats, lons)
            arrive = soc - np.asarray(vehicle.soc_consumed_pct(miles), dtype=float)
            ok = (~visited) & (arrive >= floor) & (to_dest < remaining - 1e-9)
            return np.nonzero(ok)[0], arrive

        def dest_reachable(lat: float, lon: float, soc: float) -> bool:
            miles = road.road_miles(lat, lon, destination.lat, destination.lon)
            return soc - float(vehicle.soc_consumed_pct(miles)) >= floor

        plan: List[Tuple[ChargingStation, float]] = []
        evaluated = 0
        here_name, lat, lon, soc = origin.name, origin.lat, origin.lon, float(start_soc_pct)
        stranded_reason: Optional[str] = None

        while not dest_reachable(lat, lon, soc):
            remaining = road.road_miles(lat, lon, destination.lat, destination.lon)
            if n == 0:
                stranded_reason = f"Stranded at {here_name}: no compatible chargers in the corridor."
                break
            options, arrive = progress_options(lat, lon, soc, remaining)
            evaluated += n
            if len(options) == 0:
                stranded_reason = (
                    f"Stranded at {here_name} with {soc:.0f}% charge: no reachable charger is closer to "
                    f"{destination.name} ({remaining:.0f} mi away) - a charger desert or dead end the "
                    f"one-leg-ahead rule could not foresee."
                )
                break
            # Furthest progress = smallest remaining distance; ties -> lowest id.
            order = np.lexsort((ids[options], to_dest[options]))
            pick = int(options[order[0]])
            station = usable[pick]
            arrive_soc = float(arrive[pick])
            visited[pick] = True

            target = max(arrive_soc, self.target_soc_pct)
            can_finish = dest_reachable(station.lat, station.lon, target)
            if not can_finish:
                onward, _ = progress_options(station.lat, station.lon, target, float(to_dest[pick]))
                evaluated += n
                if len(onward) == 0:
                    target = 100.0
            elif self.trim_final_charge:
                final_miles = road.road_miles(station.lat, station.lon, destination.lat, destination.lon)
                needed = reserve + float(vehicle.soc_consumed_pct(final_miles))
                rounded = math.ceil(needed / self.soc_step_pct - 1e-9) * self.soc_step_pct
                target = min(target, max(arrive_soc, min(100.0, rounded)))
            plan.append((station, target))
            here_name, lat, lon, soc = station.label, station.lat, station.lon, target

        return simulate_plan(
            vehicle,
            road,
            origin,
            destination,
            plan,
            start_soc_pct,
            reserve,
            connectors=accepted,
            algorithm=self.name,
            nodes_expanded=evaluated,
            candidate_count=n,
            stranded_reason=stranded_reason,
        )
