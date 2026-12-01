"""Direct test of the falsification line in SPEC.md section 4:

    "If the optimizer outputs a trip itinerary where the vehicle's simulated
    state-of-charge drops below 0% on any leg, or takes longer in total
    driving-plus-charging time than any feasible 2-stop alternative checked by
    exhaustive search on a corridor test graph, the routing contract is
    broken."

Run just this file with:  pytest tests/test_falsification_contract.py -v
"""

from __future__ import annotations

import random

import pytest

from src.cities import SHOWCASE_CORRIDORS, get_city
from src.models import PRESET_VEHICLES, get_vehicle
from src.router import StateSpaceEVRouter
from src.trip_planner import TripPlanner
from tests.helpers import (
    ALL_SCENARIOS,
    ROAD,
    TOLERANCE_MIN,
    Scenario,
    mixed_corridor,
    place,
    replay_plan,
    station,
)


def _route(scenario: Scenario):
    router = StateSpaceEVRouter(
        scenario.vehicle, scenario.road, scenario.soc_step_pct, scenario.min_reserve_soc_pct
    )
    return router.route(scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct)


def random_corridor(seed: int) -> Scenario:
    """A seeded random corridor: 7-9 stations, mixed power, random detours."""
    rng = random.Random(seed)
    vehicle = rng.choice([get_vehicle("Ioniq 5"), get_vehicle("Mach-E"), get_vehicle("Bolt"), get_vehicle("R1T")])
    length = rng.uniform(230, 400)
    stations = tuple(
        station(i + 1, rng.uniform(20, length - 10), rng.uniform(-35, 35), rng.choice([50, 62.5, 150, 350]))
        for i in range(rng.randint(7, 9))
    )
    return Scenario(
        f"random corridor #{seed}", vehicle, place("Origin", 0), place("Destination", length), stations,
        start_soc_pct=rng.choice([60.0, 80.0, 90.0, 100.0]),
        min_reserve_soc_pct=rng.choice([5.0, 10.0, 15.0]),
    )


# ---------------------------------------------------------------- clause 1: SoC
@pytest.mark.parametrize("make_scenario", ALL_SCENARIOS, ids=lambda f: f.__name__)
def test_soc_never_below_zero_on_synthetic_corridors(make_scenario) -> None:
    scenario = make_scenario()
    itinerary = _route(scenario)
    assert itinerary.feasible, itinerary.failure_reason
    replay = replay_plan(scenario, itinerary.charging_plan)
    assert replay.min_soc >= 0.0, f"battery dropped to {replay.min_soc:.2f}%"
    assert replay.min_soc >= scenario.min_reserve_soc_pct - 1e-9
    # The itinerary's own per-leg numbers must agree with the independent replay.
    assert [leg.arrive_soc_pct for leg in itinerary.legs] == pytest.approx(list(replay.arrival_socs), abs=1e-9)


@pytest.mark.parametrize("origin_name,dest_name", SHOWCASE_CORRIDORS, ids=lambda v: v.split(",")[0])
def test_soc_never_below_reserve_on_real_corridors(kd_index, origin_name: str, dest_name: str) -> None:
    """Every feasible itinerary on real data keeps every leg above the reserve (and above 0%)."""
    planner = TripPlanner(kd_index, ROAD)
    checked = 0
    for vehicle in PRESET_VEHICLES:
        for start_soc, reserve in ((90.0, 10.0), (100.0, 0.0), (65.0, 15.0)):
            result = planner.compare(get_city(origin_name), get_city(dest_name), vehicle, start_soc, reserve)
            itinerary = result.optimal
            if not itinerary.feasible:
                assert itinerary.failure_reason
                continue
            scenario = Scenario(
                "real", vehicle, itinerary.origin, itinerary.destination, result.candidate_set.candidates,
                start_soc, reserve,
            )
            replay = replay_plan(scenario, itinerary.charging_plan)
            assert replay.min_soc >= 0.0
            assert replay.min_soc >= reserve - 1e-9
            assert replay.total_minutes == pytest.approx(itinerary.total_minutes, abs=1e-6)
            checked += 1
    assert checked >= 12, "too few feasible real itineraries were checked for this corridor"


# ----------------------------------------------------- clause 2: optimal vs oracle
def test_router_matches_exhaustive_oracle_on_mixed_corridor() -> None:
    """Mixed 50/350 kW chargers, detours and a desert gap: router == oracle minimum."""
    scenario = mixed_corridor()
    itinerary = _route(scenario)
    oracle_best = scenario.oracle().best_itinerary(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    assert itinerary.feasible and oracle_best.feasible
    assert oracle_best.nodes_expanded >= 500, "oracle should have checked hundreds of feasible plans"
    assert itinerary.num_stops <= 2
    assert itinerary.total_minutes == pytest.approx(oracle_best.total_minutes, abs=TOLERANCE_MIN)
    # The scenario really is discriminating: the fast plan detours to both 350 kW hubs.
    assert [s.power_kw for s, _ in itinerary.charging_plan] == [350, 350]


def test_router_is_not_slower_than_any_feasible_two_stop_alternative() -> None:
    """Literal form of the falsification line: compare against EVERY enumerated plan."""
    scenario = mixed_corridor()
    itinerary = _route(scenario)
    replay = replay_plan(scenario, itinerary.charging_plan)
    alternatives = list(
        scenario.oracle().enumerate_plans(
            scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
        )
    )
    assert len(alternatives) >= 500
    # This corridor needs 175% of a battery, so only 2-stop plans are feasible;
    # 0- and 1-stop optima are exercised by the random corridors below.
    assert {len(plan) for _, plan in alternatives} == {2}
    for minutes, plan in alternatives:
        assert replay.total_minutes <= minutes + TOLERANCE_MIN, (
            f"router ({replay.total_minutes:.3f} min) is slower than alternative "
            f"{[(s.station_id, t) for s, t in plan]} ({minutes:.3f} min)"
        )
        # The oracle's own arithmetic is also cross-checked by the independent replay.
    sample_minutes, sample_plan = min(alternatives, key=lambda item: item[0])
    assert replay_plan(scenario, sample_plan).total_minutes == pytest.approx(sample_minutes, abs=1e-6)


@pytest.mark.parametrize("make_scenario", ALL_SCENARIOS, ids=lambda f: f.__name__)
def test_router_matches_oracle_on_every_designed_corridor(make_scenario) -> None:
    scenario = make_scenario()
    itinerary = _route(scenario)
    oracle_best = scenario.oracle().best_itinerary(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    assert itinerary.feasible and oracle_best.feasible
    assert itinerary.num_stops <= 2
    assert itinerary.total_minutes == pytest.approx(oracle_best.total_minutes, abs=TOLERANCE_MIN)


@pytest.mark.parametrize("seed", range(40))
def test_router_vs_oracle_on_random_corridors(seed: int) -> None:
    """40 seeded random corridors: never slower than the oracle; equal when <= 2 stops."""
    scenario = random_corridor(seed)
    itinerary = _route(scenario)
    oracle_best = scenario.oracle().best_itinerary(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    if not itinerary.feasible:
        # The router searches any number of stops, so it may only fail when
        # the oracle (<= 2 stops) fails as well.
        assert not oracle_best.feasible
        return
    replay = replay_plan(scenario, itinerary.charging_plan)
    assert replay.min_soc >= scenario.min_reserve_soc_pct - 1e-9
    assert replay.total_minutes == pytest.approx(itinerary.total_minutes, abs=1e-6)
    if oracle_best.feasible:
        assert itinerary.total_minutes <= oracle_best.total_minutes + TOLERANCE_MIN
    if itinerary.num_stops <= 2:
        assert oracle_best.feasible
        assert itinerary.total_minutes == pytest.approx(oracle_best.total_minutes, abs=TOLERANCE_MIN)


def test_random_corridor_suite_is_not_vacuous() -> None:
    """Guard: the random suite must contain many feasible <=2-stop cases with real choices."""
    equal_cases = 0
    plans_checked = 0
    for seed in range(40):
        scenario = random_corridor(seed)
        itinerary = _route(scenario)
        if itinerary.feasible and itinerary.num_stops <= 2:
            equal_cases += 1
            plans_checked += scenario.oracle().best_itinerary(
                scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
            ).nodes_expanded
    assert equal_cases >= 20
    assert plans_checked >= 5000


# ------------------------------------------------------------ internal consistency
@pytest.mark.parametrize("make_scenario", ALL_SCENARIOS, ids=lambda f: f.__name__)
def test_dijkstra_label_equals_simulated_time(make_scenario) -> None:
    """The cost Dijkstra believed equals the time the physics simulation reports."""
    itinerary = _route(make_scenario())
    assert itinerary.planner_cost_minutes == pytest.approx(itinerary.total_minutes, abs=1e-6)
    assert itinerary.total_minutes == pytest.approx(
        itinerary.drive_minutes + itinerary.charge_minutes + itinerary.overhead_minutes, abs=1e-9
    )
    assert itinerary.overhead_minutes == pytest.approx(
        itinerary.num_stops * get_vehicle("Ioniq 5").plug_in_overhead_min
    )


def test_router_reports_infeasible_when_no_plan_exists() -> None:
    """A desert wider than a full battery: router and oracle must both say 'no plan'."""
    scenario = Scenario(
        "uncrossable desert", get_vehicle("Ioniq 5"), place("Origin", 0), place("Destination", 420),
        (station(1, 60, 0, 350), station(2, 100, 0, 350)),
    )
    itinerary = _route(scenario)
    oracle_best = scenario.oracle().best_itinerary(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    assert not itinerary.feasible and not oracle_best.feasible
    assert "No feasible charging plan" in itinerary.failure_reason
    assert itinerary.legs == ()
