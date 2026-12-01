"""Regression tests for the headline DS&A claim: greedy routing fails where
State-Space Dijkstra does not - both on designed corridors and on real data."""

from __future__ import annotations

import pytest

from src.cities import SHOWCASE_CORRIDORS, get_city
from src.models import PRESET_VEHICLES, get_vehicle
from src.router import GreedyEVRouter, StateSpaceEVRouter
from src.trip_planner import TripPlanner
from tests.helpers import ROAD, dead_end_corridor, mixed_corridor, replay_plan, slow_trap_corridor


def _both(scenario, **greedy_kwargs):
    optimal = StateSpaceEVRouter(scenario.vehicle, scenario.road, 5.0, scenario.min_reserve_soc_pct).route(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    greedy = GreedyEVRouter(scenario.vehicle, scenario.road, scenario.min_reserve_soc_pct, **greedy_kwargs).route(
        scenario.origin, scenario.destination, scenario.stations, scenario.start_soc_pct
    )
    return optimal, greedy


# ---------------------------------------------------------------- optimality win
def test_greedy_picks_slow_charger_and_is_strictly_slower() -> None:
    scenario = slow_trap_corridor()
    optimal, greedy = _both(scenario)
    assert optimal.feasible and greedy.feasible
    assert greedy.total_minutes > optimal.total_minutes + 30.0
    # Why: greedy's first stop is a 50 kW unit on the line; the optimizer detours to 350 kW hubs.
    assert greedy.stops[0].station.power_kw == 50
    assert all(leg.station.power_kw == 350 for leg in optimal.stops)
    assert optimal.total_distance_miles > greedy.total_distance_miles  # it accepted a longer drive
    assert optimal.charge_minutes < greedy.charge_minutes - 30.0
    # Greedy's own itinerary is honest physics (it is slow, not wrong).
    assert replay_plan(scenario, greedy.charging_plan).total_minutes == pytest.approx(greedy.total_minutes, abs=1e-6)


def test_optimizer_charges_shallow_while_greedy_charges_to_eighty() -> None:
    scenario = mixed_corridor()
    optimal, greedy = _both(scenario)
    assert greedy.total_minutes > optimal.total_minutes + 60.0
    assert all(leg.charge_to_soc_pct >= 80.0 for leg in greedy.stops)
    assert min(leg.charge_to_soc_pct for leg in optimal.stops) < 80.0


def test_trimmed_greedy_is_better_than_classic_but_still_not_optimal() -> None:
    scenario = slow_trap_corridor()
    optimal, classic = _both(scenario)
    _, trimmed = _both(scenario, trim_final_charge=True)
    assert trimmed.feasible
    assert optimal.total_minutes < trimmed.total_minutes <= classic.total_minutes
    assert trimmed.stops[-1].charge_to_soc_pct <= classic.stops[-1].charge_to_soc_pct
    assert trimmed.legs[-1].arrive_soc_pct >= scenario.min_reserve_soc_pct - 1e-9


# --------------------------------------------------------------- correctness win
def test_greedy_strands_in_dead_end_where_optimizer_succeeds() -> None:
    scenario = dead_end_corridor()
    optimal, greedy = _both(scenario)
    assert optimal.feasible
    assert [s.station_id for s, _ in optimal.charging_plan] == [1, 3]
    assert not greedy.feasible and greedy.stranded
    assert "Stranded" in greedy.failure_reason
    assert [s.station_id for s, _ in greedy.charging_plan] == [2]  # it drove into the spur
    assert greedy.stops[-1].charge_to_soc_pct == 100.0  # even a full battery cannot get out


def test_greedy_never_beats_the_optimizer_on_designed_corridors() -> None:
    for make in (mixed_corridor, slow_trap_corridor, dead_end_corridor):
        for trim in (False, True):
            optimal, greedy = _both(make(), trim_final_charge=trim)
            if greedy.feasible:
                assert optimal.feasible
                assert optimal.total_minutes <= greedy.total_minutes + 1e-6


def test_greedy_direct_drive_and_empty_corridor() -> None:
    scenario = slow_trap_corridor()
    short_trip = GreedyEVRouter(scenario.vehicle, ROAD).route(scenario.origin, scenario.stations[0], [], 90.0)
    assert short_trip.feasible and short_trip.num_stops == 0
    stuck = GreedyEVRouter(scenario.vehicle, ROAD).route(scenario.origin, scenario.destination, [], 90.0)
    assert not stuck.feasible and stuck.stranded and "no compatible chargers" in stuck.failure_reason


def test_greedy_rejects_invalid_configuration() -> None:
    car = get_vehicle("Ioniq 5")
    with pytest.raises(ValueError):
        GreedyEVRouter(car, ROAD, min_reserve_soc_pct=20.0, target_soc_pct=15.0)
    with pytest.raises(ValueError):
        GreedyEVRouter(car, ROAD, min_reserve_soc_pct=120.0)


# ------------------------------------------------- real data (committed snapshot)
def test_real_data_optimality_win_bolt_ann_arbor_to_new_york(kd_index) -> None:
    """Chevy Bolt, Ann Arbor -> New York: the optimizer saves over an hour on real chargers."""
    result = TripPlanner(kd_index, ROAD).compare(
        get_city("Ann Arbor, MI"), get_city("New York, NY"), get_vehicle("Bolt")
    )
    assert result.optimal.feasible and result.greedy.feasible
    assert result.time_saved_minutes > 60.0


def test_real_data_optimality_win_ioniq_denver_to_salt_lake(kd_index) -> None:
    result = TripPlanner(kd_index, ROAD).compare(
        get_city("Denver, CO"), get_city("Salt Lake City, UT"), get_vehicle("Ioniq 5")
    )
    assert result.optimal.feasible and result.greedy.feasible
    assert result.time_saved_minutes > 45.0
    assert result.optimal.charge_minutes < result.greedy.charge_minutes


def test_real_data_correctness_win_leaf_chicago_to_austin(kd_index) -> None:
    """Nissan Leaf (CHAdeMO), Chicago -> Austin: greedy strands, the optimizer arrives."""
    result = TripPlanner(kd_index, ROAD).compare(
        get_city("Chicago, IL"), get_city("Austin, TX"), get_vehicle("Leaf")
    )
    assert result.optimal.feasible
    assert result.optimal.min_arrival_soc_pct >= 10.0 - 1e-9
    assert not result.greedy.feasible and result.greedy.stranded
    assert result.time_saved_minutes is None


def test_real_data_optimizer_is_never_slower_than_greedy(kd_index) -> None:
    """Across every showcase corridor and preset vehicle on the same candidate set."""
    planner = TripPlanner(kd_index, ROAD)
    wins = strands = 0
    for origin_name, dest_name in SHOWCASE_CORRIDORS:
        for vehicle in PRESET_VEHICLES:
            for trim in (False, True):
                result = planner.compare(
                    get_city(origin_name), get_city(dest_name), vehicle, greedy_trim_final_charge=trim
                )
                if result.greedy.feasible:
                    assert result.optimal.feasible, "optimizer must succeed wherever greedy does"
                    assert result.optimal.total_minutes <= result.greedy.total_minutes + 1e-6
                    wins += result.time_saved_minutes > 30.0
                elif result.optimal.feasible:
                    strands += 1
    assert wins >= 20, "expected many >30 minute wins on real corridors"
    assert strands >= 2, "expected real cases where only the optimizer finishes"
