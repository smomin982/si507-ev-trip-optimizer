"""Property-style tests of the State-Space Dijkstra router and candidate pruning.

These check relationships that must hold for *any* correct optimizer (more
battery never hurts, more chargers never hurt, a finer SoC grid never hurts),
which catch whole classes of bugs without needing a known answer.
"""

from __future__ import annotations

import pytest

from src.cities import get_city
from src.models import CCS, CHADEMO, NACS, get_vehicle
from src.router import StateSpaceEVRouter
from src.trip_planner import TripPlanner, prune_dominated, select_candidates
from tests.helpers import IONIQ, ROAD, mixed_corridor, place, slow_trap_corridor, station, taper_corridor

EPS = 1e-6


def _time(scenario, stations=None, start=None, step=5.0, reserve=None, vehicle=None) -> float:
    router = StateSpaceEVRouter(
        vehicle or scenario.vehicle, scenario.road, step,
        scenario.min_reserve_soc_pct if reserve is None else reserve,
    )
    itinerary = router.route(
        scenario.origin, scenario.destination,
        scenario.stations if stations is None else stations,
        scenario.start_soc_pct if start is None else start,
    )
    return itinerary.total_minutes if itinerary.feasible else float("inf")


def test_direct_drive_when_destination_is_in_range() -> None:
    router = StateSpaceEVRouter(IONIQ, ROAD)
    itinerary = router.route(place("O", 0), place("D", 120), mixed_corridor().stations, 90.0)
    assert itinerary.feasible and itinerary.num_stops == 0
    assert itinerary.charge_minutes == 0 and itinerary.overhead_minutes == 0
    assert itinerary.total_minutes == pytest.approx(ROAD.drive_minutes(itinerary.total_distance_miles))
    assert itinerary.nodes_expanded >= 1


def test_no_stations_and_out_of_range_is_infeasible_not_an_error() -> None:
    itinerary = StateSpaceEVRouter(IONIQ, ROAD).route(place("O", 0), place("D", 300), [], 90.0)
    assert not itinerary.feasible and itinerary.candidate_count == 0


def test_more_starting_charge_never_increases_trip_time() -> None:
    for make in (mixed_corridor, slow_trap_corridor, taper_corridor):
        scenario = make()
        times = [_time(scenario, start=s) for s in (60.0, 70.0, 80.0, 90.0, 100.0)]
        assert all(later <= earlier + EPS for earlier, later in zip(times, times[1:])), times


def test_adding_a_station_never_increases_trip_time() -> None:
    scenario = mixed_corridor()
    previous = float("inf")
    for count in range(len(scenario.stations) + 1):
        current = _time(scenario, stations=scenario.stations[:count])
        assert current <= previous + EPS
        previous = current
    assert previous < float("inf")


def test_finer_soc_grid_never_increases_trip_time() -> None:
    """The 5% grid is a subset of the 2.5% and 1% grids, so they can only do better."""
    for make in (mixed_corridor, slow_trap_corridor, taper_corridor):
        scenario = make()
        coarse, base, fine, finest = (_time(scenario, step=s) for s in (10.0, 5.0, 2.5, 1.0))
        assert finest <= fine + EPS <= base + 2 * EPS <= coarse + 3 * EPS
        assert base - finest < 5.0, "discretization loss at 5% should be a few minutes at most"


def test_higher_reserve_never_decreases_trip_time() -> None:
    scenario = mixed_corridor()
    times = [_time(scenario, reserve=r) for r in (0.0, 5.0, 10.0, 15.0)]
    assert all(b >= a - EPS for a, b in zip(times, times[1:])), times


def test_faster_charger_never_increases_trip_time() -> None:
    from dataclasses import replace

    scenario = slow_trap_corridor()
    upgraded = tuple(replace(s, power_kw=max(s.power_kw, 350.0)) for s in scenario.stations)
    assert _time(scenario, stations=upgraded) <= _time(scenario) + EPS


def test_plug_in_overhead_is_charged_exactly_once_per_stop() -> None:
    scenario = mixed_corridor()
    for overhead in (0.0, 5.0, 12.0):
        vehicle = scenario.vehicle.with_overrides(plug_in_overhead_min=overhead)
        itinerary = StateSpaceEVRouter(vehicle, scenario.road).route(
            scenario.origin, scenario.destination, scenario.stations, 90.0
        )
        assert itinerary.overhead_minutes == pytest.approx(overhead * itinerary.num_stops)
        assert all(leg.overhead_minutes == overhead for leg in itinerary.stops)
        assert len({leg.station.station_id for leg in itinerary.stops}) == itinerary.num_stops  # no repeat visits


def test_large_overhead_makes_the_optimizer_stop_less_often() -> None:
    scenario = taper_corridor()
    cheap = StateSpaceEVRouter(scenario.vehicle.with_overrides(plug_in_overhead_min=0.0), ROAD).route(
        scenario.origin, scenario.destination, scenario.stations, 90.0)
    costly = StateSpaceEVRouter(scenario.vehicle.with_overrides(plug_in_overhead_min=30.0), ROAD).route(
        scenario.origin, scenario.destination, scenario.stations, 90.0)
    assert cheap.num_stops == 2 and costly.num_stops == 1


def test_departure_socs_are_on_the_grid_and_charging_is_real() -> None:
    itinerary = StateSpaceEVRouter(IONIQ, ROAD, soc_step_pct=5.0).route(
        mixed_corridor().origin, mixed_corridor().destination, mixed_corridor().stations, 87.3
    )
    assert itinerary.legs[0].depart_soc_pct == 87.3  # exact, un-rounded start
    for leg in itinerary.stops:
        assert leg.charge_to_soc_pct % 5.0 == 0.0
        assert leg.charge_to_soc_pct > leg.arrive_soc_pct
        assert leg.charge_minutes > 0


def test_connector_filter_excludes_incompatible_stations() -> None:
    scenario = slow_trap_corridor()
    from dataclasses import replace

    nacs_fast = tuple(
        replace(s, connectors=(NACS,)) if s.power_kw == 350 else s for s in scenario.stations
    )
    ccs_only = StateSpaceEVRouter(IONIQ, ROAD).route(scenario.origin, scenario.destination, nacs_fast, 90.0)
    assert ccs_only.feasible and all(CCS in leg.station.connectors for leg in ccs_only.stops)
    assert all(leg.station.power_kw == 50 for leg in ccs_only.stops)
    with_adapter = StateSpaceEVRouter(IONIQ, ROAD).route(
        scenario.origin, scenario.destination, nacs_fast, 90.0, connectors=(CCS, NACS)
    )
    assert with_adapter.total_minutes < ccs_only.total_minutes
    nobody = StateSpaceEVRouter(IONIQ, ROAD).route(
        scenario.origin, scenario.destination, nacs_fast, 90.0, connectors=(CHADEMO,)
    )
    assert not nobody.feasible and nobody.candidate_count == 0


def test_per_connector_power_is_used_for_charging_time() -> None:
    """A CHAdeMO car at a 350 kW CCS site only gets that site's 50 kW CHAdeMO plug."""
    from dataclasses import replace

    scenario = taper_corridor()
    dual = tuple(
        replace(s, connectors=(CCS, CHADEMO), connector_power_kw=((CCS, 350.0), (CHADEMO, 50.0)))
        for s in scenario.stations
    )
    car = IONIQ.with_overrides(connectors=(CHADEMO,))
    slow = StateSpaceEVRouter(car, ROAD).route(scenario.origin, scenario.destination, dual, 90.0)
    fast = StateSpaceEVRouter(IONIQ, ROAD).route(scenario.origin, scenario.destination, dual, 90.0)
    assert all(leg.charger_power_kw == 50.0 for leg in slow.stops)
    assert slow.charge_minutes > 2 * fast.charge_minutes


def test_duplicate_station_objects_do_not_break_routing() -> None:
    scenario = mixed_corridor()
    assert _time(scenario, stations=scenario.stations + scenario.stations) == pytest.approx(_time(scenario))


@pytest.mark.parametrize("bad", [{"start_soc_pct": 101.0}, {"start_soc_pct": -1.0}])
def test_invalid_start_soc_raises(bad) -> None:
    scenario = mixed_corridor()
    with pytest.raises(ValueError):
        StateSpaceEVRouter(IONIQ, ROAD).route(scenario.origin, scenario.destination, scenario.stations, **bad)


def test_invalid_router_configuration_raises() -> None:
    with pytest.raises(ValueError):
        StateSpaceEVRouter(IONIQ, ROAD, min_reserve_soc_pct=100.0)
    with pytest.raises(ValueError):
        StateSpaceEVRouter(IONIQ, ROAD, soc_step_pct=0.0)


# --------------------------------------------------------------------- pruning
def test_prune_keeps_the_fastest_station_per_cell() -> None:
    cluster = [station(1, 100, 0, 50), station(2, 100.5, 0.5, 350), station(3, 101, 0.2, 150), station(4, 300, 0, 50)]
    kept = prune_dominated(cluster, (CCS,), cell_miles=25.0)
    assert {s.station_id for s in kept} <= {2, 4, 1, 3}
    assert 2 in {s.station_id for s in kept} and 4 in {s.station_id for s in kept}
    assert len(prune_dominated(cluster, (CCS,), cell_miles=0.0)) == 4  # disabled
    assert len(prune_dominated(cluster, (CCS,), cell_miles=5000.0)) == 1
    assert prune_dominated(cluster, (CCS,), cell_miles=5000.0)[0].station_id == 2
    with pytest.raises(ValueError):
        prune_dominated(cluster, (CCS,), keep_per_cell=0)


def test_prune_breaks_power_ties_by_port_count_then_id() -> None:
    a = station(5, 100, 0, 350, ports=2)
    b = station(6, 100.1, 0, 350, ports=8)
    c = station(7, 100.2, 0, 350, ports=8)
    assert prune_dominated([a, b, c], (CCS,), cell_miles=5000.0)[0].station_id == 6


def test_candidates_are_a_compatible_subset_of_the_corridor(kd_index) -> None:
    a, b = get_city("Ann Arbor, MI"), get_city("New York, NY")
    leaf = get_vehicle("Leaf")
    cs = select_candidates(kd_index, a, b, leaf.connectors, buffer_miles=30, min_power_kw=40)
    assert set(cs.candidates) <= set(cs.corridor)
    assert len(cs.candidates) < len(cs.corridor) < cs.corridor_total
    assert all(CHADEMO in s.connectors and s.usable_power_kw(leaf.connectors) >= 40 for s in cs.corridor)
    only_tesla = select_candidates(kd_index, a, b, (NACS,), networks=["Tesla"])
    assert only_tesla.corridor and all(s.network == "Tesla" for s in only_tesla.corridor)
    capped = select_candidates(kd_index, a, b, (CCS,), max_candidates=25)
    assert len(capped.candidates) <= 25 and capped.cell_miles > 10.0


def test_pruning_costs_little_time_on_a_real_corridor(kd_index) -> None:
    """Measured claim from SPEC.md: 10-mile pruning loses well under 1% of trip time."""
    a, b = get_city("Denver, CO"), get_city("Salt Lake City, UT")
    car = get_vehicle("Ioniq 5")
    router = StateSpaceEVRouter(car, ROAD)
    full = select_candidates(kd_index, a, b, car.connectors, 60, cell_miles=0.0, max_candidates=10 ** 9)
    pruned = select_candidates(kd_index, a, b, car.connectors, 60, cell_miles=10.0)
    t_full = router.route(a, b, full.candidates).total_minutes
    t_pruned = router.route(a, b, pruned.candidates).total_minutes
    assert len(pruned.candidates) < len(full.candidates) / 3
    assert t_full - EPS <= t_pruned <= t_full * 1.01


def test_planner_widens_the_corridor_when_the_geodesic_buffer_is_too_narrow(kd_index) -> None:
    """Minneapolis -> Billings: I-94 runs far north of the geodesic, so 30 miles is not enough."""
    planner = TripPlanner(kd_index, ROAD)
    a, b = get_city("Minneapolis, MN"), get_city("Billings, MT")
    widened = planner.compare(a, b, get_vehicle("Ioniq 5"))
    assert widened.optimal.feasible and widened.buffers_tried[-1] > 30.0
    fixed = planner.compare(a, b, get_vehicle("Ioniq 5"), auto_widen=False)
    assert fixed.buffers_tried == (30.0,) and not fixed.optimal.feasible
    assert fixed.greedy.candidate_count == fixed.optimal.candidate_count  # same candidates for both
