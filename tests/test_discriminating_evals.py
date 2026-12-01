"""Discriminating evaluations: the contract check must FAIL plausible bugs.

A test suite that only the correct implementation has ever been run against
proves little. Here three realistic, subtly wrong routers are defined and the
same contract harness that passes ``StateSpaceEVRouter`` is shown to reject
each of them - for the reason that bug should be caught.

Each broken router is the real search fed one wrong piece of physics, which is
exactly how such bugs arise in practice:

* ``DistanceOnlyBrokenRouter`` - minimises driving distance; charging is free.
* ``LinearChargeBrokenRouter`` - assumes charging never tapers.
* ``NoBufferBrokenRouter``     - rounds per-leg consumption to the nearest SoC
  bucket instead of tracking it exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import List, Sequence, Tuple

import numpy as np
import pytest

from src.models import ChargingStation, EVVehicle, Location
from src.router import GreedyEVRouter, StateSpaceEVRouter
from src.routing_distance import HighwayDistanceModel
from tests.helpers import (
    ALL_SCENARIOS,
    Scenario,
    dead_end_corridor,
    mixed_corridor,
    replay_plan,
    rounding_corridor,
    slow_trap_corridor,
    taper_corridor,
)

REPORT_TOLERANCE_MIN = 0.01


# ------------------------------------------------------------------ the harness
def assert_router_meets_contract(router, scenario: Scenario) -> None:
    """Raise ``AssertionError`` unless ``router`` honours the routing contract.

    ``router`` is anything with ``route(origin, destination, stations,
    start_soc_pct)`` returning an itinerary. Its *plan* is replayed with the
    scenario's true physics, so the router's own bookkeeping is not trusted.
    """
    oracle_best = scenario.oracle().best_itinerary(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    itinerary = router.route(scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct)
    if oracle_best.feasible:
        assert itinerary.feasible, f"router found no plan although one exists: {itinerary.failure_reason}"
    if not itinerary.feasible:
        return
    replay = replay_plan(scenario, itinerary.charging_plan)
    assert replay.min_soc >= -1e-9, (
        f"state of charge drops below 0% (to {replay.min_soc:.2f}%) on a leg"
    )
    assert replay.min_soc >= scenario.min_reserve_soc_pct - 1e-9, (
        f"state of charge drops below the {scenario.min_reserve_soc_pct}% reserve (to {replay.min_soc:.2f}%)"
    )
    if oracle_best.feasible:
        assert replay.total_minutes <= oracle_best.total_minutes + 1e-6, (
            f"itinerary is slower than a feasible <=2-stop alternative: {replay.total_minutes:.2f} min "
            f"vs {oracle_best.total_minutes:.2f} min"
        )
    assert abs(itinerary.total_minutes - replay.total_minutes) <= REPORT_TOLERANCE_MIN, (
        f"reported time {itinerary.total_minutes:.2f} min does not match true time {replay.total_minutes:.2f} min"
    )


# ------------------------------------------------------------- broken routers
class _WrappedRouter:
    """Base: plan with a (possibly corrupted) inner router, then report its itinerary."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario


class DistanceOnlyBrokenRouter(_WrappedRouter):
    """BUG: objective is driving distance only - charging speed is ignored."""

    def route(self, origin: Location, destination: Location, stations: Sequence[ChargingStation], start_soc_pct: float):
        sc = self.scenario
        free_charging_vehicle = sc.vehicle.with_overrides(max_charge_kw=1e9, plug_in_overhead_min=0.0)
        instant_stations = [replace(s, power_kw=1e9) for s in stations]
        blind = StateSpaceEVRouter(free_charging_vehicle, sc.road, sc.soc_step_pct, sc.min_reserve_soc_pct)
        chosen = blind.route(origin, destination, instant_stations, start_soc_pct)
        return _relabel(chosen, stations)


class LinearChargeBrokenRouter(_WrappedRouter):
    """BUG: assumes a flat charge curve (no 80-100% taper)."""

    def route(self, origin: Location, destination: Location, stations: Sequence[ChargingStation], start_soc_pct: float):
        sc = self.scenario
        flat = sc.vehicle.with_overrides(charge_curve=((0.0, 100.0, 1.0),))
        return StateSpaceEVRouter(flat, sc.road, sc.soc_step_pct, sc.min_reserve_soc_pct).route(
            origin, destination, stations, start_soc_pct
        )


@dataclass(frozen=True)
class _RoundingVehicle(EVVehicle):
    """A vehicle whose consumption is rounded to the nearest 5% bucket (the bug)."""

    def soc_consumed_pct(self, distance_miles):  # type: ignore[override]
        return np.round(super().soc_consumed_pct(distance_miles) / 5.0) * 5.0


class NoBufferBrokenRouter(_WrappedRouter):
    """BUG: SoC bookkeeping rounds to the nearest bucket and keeps no safety buffer."""

    def route(self, origin: Location, destination: Location, stations: Sequence[ChargingStation], start_soc_pct: float):
        sc = self.scenario
        rounding = _RoundingVehicle(**{f.name: getattr(sc.vehicle, f.name) for f in fields(sc.vehicle)})
        return StateSpaceEVRouter(rounding, sc.road, sc.soc_step_pct, 0.0).route(
            origin, destination, stations, start_soc_pct
        )


def _relabel(itinerary, stations: Sequence[ChargingStation]):
    """Map an itinerary planned on altered station copies back to the real stations."""
    by_id = {s.station_id: s for s in stations}

    class _Result:
        feasible = itinerary.feasible
        failure_reason = itinerary.failure_reason
        total_minutes = itinerary.total_minutes
        charging_plan: List[Tuple[ChargingStation, float]] = [
            (by_id[s.station_id], target) for s, target in itinerary.charging_plan
        ]

    return _Result()


def _correct_router(scenario: Scenario) -> StateSpaceEVRouter:
    return StateSpaceEVRouter(scenario.vehicle, scenario.road, scenario.soc_step_pct, scenario.min_reserve_soc_pct)


# ----------------------------------------------------------------------- tests
@pytest.mark.parametrize("make_scenario", ALL_SCENARIOS, ids=lambda f: f.__name__)
def test_state_space_router_passes_contract(make_scenario) -> None:
    scenario = make_scenario()
    assert_router_meets_contract(_correct_router(scenario), scenario)


@pytest.mark.parametrize("make_scenario", [slow_trap_corridor, mixed_corridor], ids=lambda f: f.__name__)
def test_distance_only_router_fails_contract(make_scenario) -> None:
    scenario = make_scenario()
    with pytest.raises(AssertionError, match="slower than a feasible"):
        assert_router_meets_contract(DistanceOnlyBrokenRouter(scenario), scenario)


@pytest.mark.parametrize("make_scenario", [taper_corridor, mixed_corridor], ids=lambda f: f.__name__)
def test_linear_charge_router_fails_contract(make_scenario) -> None:
    scenario = make_scenario()
    with pytest.raises(AssertionError, match="slower than a feasible"):
        assert_router_meets_contract(LinearChargeBrokenRouter(scenario), scenario)


@pytest.mark.parametrize("make_scenario", [rounding_corridor, dead_end_corridor], ids=lambda f: f.__name__)
def test_no_buffer_router_fails_contract(make_scenario) -> None:
    scenario = make_scenario()
    with pytest.raises(AssertionError, match="state of charge drops below"):
        assert_router_meets_contract(NoBufferBrokenRouter(scenario), scenario)


def test_no_buffer_router_actually_goes_below_zero() -> None:
    """The specific failure the falsification line names: SoC < 0% on a leg."""
    scenario = rounding_corridor()
    broken = NoBufferBrokenRouter(scenario).route(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    assert broken.feasible, "the buggy router believes its plan is fine"
    assert replay_plan(scenario, broken.charging_plan).min_soc < 0.0
    with pytest.raises(AssertionError, match="below 0%"):
        assert_router_meets_contract(NoBufferBrokenRouter(scenario), scenario)


def test_broken_routers_misreport_or_mischoose_for_the_expected_reason() -> None:
    """Pin down *why* each bug loses, so the scenarios cannot rot silently."""
    # Distance-only: stays on the direct line and uses only 50 kW chargers.
    slow = slow_trap_corridor()
    plan = DistanceOnlyBrokenRouter(slow).route(slow.origin, slow.destination, slow.stations, 90.0).charging_plan
    assert plan and all(s.power_kw == 50 for s, _ in plan)
    # Linear-charge: takes one deep charge into the taper instead of two shallow ones.
    taper = taper_corridor()
    deep = LinearChargeBrokenRouter(taper).route(taper.origin, taper.destination, taper.stations, 90.0)
    good = _correct_router(taper).route(taper.origin, taper.destination, taper.stations, 90.0)
    assert len(deep.charging_plan) == 1 and deep.charging_plan[0][1] >= 90.0
    assert good.num_stops == 2 and max(t for _, t in good.charging_plan) <= 80.0
    assert replay_plan(taper, deep.charging_plan).total_minutes > good.total_minutes + 1.0
    # ...and it under-reports its own trip time.
    assert deep.total_minutes < replay_plan(taper, deep.charging_plan).total_minutes - 1.0


def test_greedy_heuristic_does_not_meet_the_optimality_contract() -> None:
    """The harness also separates the documented baseline from the optimizer."""
    slow = slow_trap_corridor()
    greedy = GreedyEVRouter(slow.vehicle, slow.road, slow.min_reserve_soc_pct)
    with pytest.raises(AssertionError, match="slower than a feasible"):
        assert_router_meets_contract(greedy, slow)
    dead_end = dead_end_corridor()
    greedy = GreedyEVRouter(dead_end.vehicle, dead_end.road, dead_end.min_reserve_soc_pct)
    with pytest.raises(AssertionError, match="found no plan although one exists"):
        assert_router_meets_contract(greedy, dead_end)


def test_harness_rejects_an_itinerary_that_lies_about_its_time() -> None:
    """A router with the right stops but an optimistic clock is still rejected."""
    scenario = mixed_corridor()
    honest = _correct_router(scenario).route(scenario.origin, scenario.destination, scenario.stations, 90.0)

    class OptimisticClock:
        def route(self, *args, **kwargs):
            class _Result:
                feasible = True
                failure_reason = None
                charging_plan = honest.charging_plan
                total_minutes = honest.total_minutes - 5.0

            return _Result()

    with pytest.raises(AssertionError, match="does not match true time"):
        assert_router_meets_contract(OptimisticClock(), scenario)


def test_road_model_used_by_scenarios_is_the_documented_one() -> None:
    assert mixed_corridor().road == HighwayDistanceModel(1.18, 65.0)
