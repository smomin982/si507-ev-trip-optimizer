"""Charging-curve math and class invariants."""

from __future__ import annotations

import math

import pytest

from src.models import (
    CCS,
    CHADEMO,
    DEFAULT_CHARGE_CURVE,
    NACS,
    PRESET_VEHICLES,
    ChargingStation,
    EVVehicle,
    Location,
    RouteLeg,
    connector_set,
    format_minutes,
    get_vehicle,
)
from src.router import build_soc_grid
from src.routing_distance import HighwayDistanceModel
from src.simulation import simulate_plan
from tests.helpers import place, station

# A round-number vehicle so expected values can be computed by hand:
# 100 kWh, 4 mi/kWh, 200 kW peak, default taper.
CAR = EVVehicle("Test car", 100.0, 4.0, 200.0)


# ------------------------------------------------------------ energy and range
def test_range_energy_and_soc_consumption() -> None:
    assert CAR.max_range_miles() == 400.0
    assert CAR.energy_needed_kwh(100.0) == 25.0
    assert CAR.soc_consumed_pct(100.0) == 25.0
    assert CAR.soc_consumed_pct(0.0) == 0.0


# ------------------------------------------------- hand-computed charging times
def test_charging_time_within_one_band_is_energy_over_power() -> None:
    # 10% -> 60% = 50 kWh at 200 kW (fraction 1.00) = 15 minutes.
    assert CAR.charging_time_minutes(10, 60, 350) == pytest.approx(15.0)


def test_charging_time_across_bands_is_exact_piecewise_sum() -> None:
    # 0-10 at 140 kW, 10-60 at 200, 60-80 at 130, 80-90 at 60, 90-100 at 30.
    expected = (10 / 140 + 50 / 200 + 20 / 130 + 10 / 60 + 10 / 30) * 60
    assert CAR.charging_time_minutes(0, 100, 350) == pytest.approx(expected)
    # Partial bands: 55 -> 85 = 5 kWh @200 + 20 kWh @130 + 5 kWh @60.
    assert CAR.charging_time_minutes(55, 85, 350) == pytest.approx((5 / 200 + 20 / 130 + 5 / 60) * 60)


def test_sweet_spot_is_faster_per_kwh_than_the_taper() -> None:
    """10% -> 60% is strictly faster per kWh than 80% -> 100% (the reason to charge short)."""
    for vehicle in PRESET_VEHICLES:
        fast = vehicle.charging_time_minutes(10, 60, 350) / (0.50 * vehicle.battery_kwh)
        slow = vehicle.charging_time_minutes(80, 100, 350) / (0.20 * vehicle.battery_kwh)
        assert fast < slow, vehicle.name
    # Hand check: 10->60% is 50 kWh at 200 kW = 0.3 min/kWh; 80->100% is 10 kWh at 60 kW
    # plus 10 kWh at 30 kW = 30 min for 20 kWh = 1.5 min/kWh, i.e. five times slower.
    assert CAR.charging_time_minutes(10, 60, 350) / 50 == pytest.approx(0.3)
    assert CAR.charging_time_minutes(80, 100, 350) / 20 == pytest.approx(1.5)


def test_station_power_caps_the_rate() -> None:
    # On a 50 kW unit every band (>= 30 kW... except the last) is capped at 50 kW.
    expected = (90 / 50 + 10 / 30) * 60  # 0-90% at 50 kW, 90-100% at the car's own 30 kW
    assert CAR.charging_time_minutes(0, 100, 50) == pytest.approx(expected)
    assert CAR.charging_time_minutes(10, 60, 50) == pytest.approx(60.0)
    assert CAR.charging_time_minutes(10, 60, 50) > CAR.charging_time_minutes(10, 60, 150) > CAR.charging_time_minutes(10, 60, 350)


def test_vehicle_power_caps_the_rate() -> None:
    """A 55 kW car gains nothing from a 350 kW station over a 150 kW one."""
    bolt = get_vehicle("Bolt")
    assert bolt.charging_time_minutes(10, 80, 350) == bolt.charging_time_minutes(10, 80, 150)
    assert bolt.charging_time_minutes(10, 80, 350) == bolt.charging_time_minutes(10, 80, 55)
    assert bolt.charging_time_minutes(10, 80, 40) > bolt.charging_time_minutes(10, 80, 55)
    assert CAR.charge_rate_kw(30, 350) == 200.0
    assert CAR.charge_rate_kw(30, 120) == 120.0
    assert CAR.charge_rate_kw(95, 350) == pytest.approx(30.0)
    assert CAR.charge_rate_kw(100, 350) == pytest.approx(30.0)


def test_charging_time_is_zero_when_not_charging_up() -> None:
    assert CAR.charging_time_minutes(50, 50, 150) == 0.0
    assert CAR.charging_time_minutes(70, 40, 150) == 0.0


def test_charging_time_strictly_increases_with_end_soc() -> None:
    for vehicle in PRESET_VEHICLES:
        for power in (40, 150, 350):
            times = [vehicle.charging_time_minutes(5, end, power) for end in range(6, 101)]
            assert all(b > a for a, b in zip(times, times[1:])), (vehicle.name, power)


def test_charging_time_is_additive() -> None:
    """T(a->c) == T(a->b) + T(b->c): the property the router's charge edges rely on."""
    for a, b, c in [(3, 47, 96), (10, 60, 80), (12.5, 61.25, 99.9)]:
        assert CAR.charging_time_minutes(a, c, 180) == pytest.approx(
            CAR.charging_time_minutes(a, b, 180) + CAR.charging_time_minutes(b, c, 180)
        )


@pytest.mark.parametrize("args", [(-1, 50, 100), (10, 101, 100), (10, 50, 0), (10, 50, -5)])
def test_charging_time_rejects_invalid_arguments(args) -> None:
    with pytest.raises(ValueError):
        CAR.charging_time_minutes(*args)


# ------------------------------------------------------------ vehicle invariants
@pytest.mark.parametrize(
    "overrides",
    [
        {"battery_kwh": -10.0},
        {"battery_kwh": 0.0},
        {"efficiency_mi_per_kwh": 0.0},
        {"max_charge_kw": -1.0},
        {"max_charge_kw": math.nan},
        {"plug_in_overhead_min": -1.0},
        {"charge_curve": ()},
        {"charge_curve": ((0, 50, 1.0),)},  # does not reach 100%
        {"charge_curve": ((10, 100, 1.0),)},  # does not start at 0%
        {"charge_curve": ((0, 50, 1.0), (60, 100, 0.5))},  # gap
        {"charge_curve": ((0, 100, 0.0),)},  # zero rate would mean infinite time
        {"charge_curve": ((0, 100, 1.5),)},  # above peak
    ],
)
def test_vehicle_invariants_raise(overrides) -> None:
    with pytest.raises(ValueError):
        CAR.with_overrides(**overrides)


def test_presets_are_valid_and_distinct() -> None:
    assert len(PRESET_VEHICLES) >= 5
    assert len({v.name for v in PRESET_VEHICLES}) == len(PRESET_VEHICLES)
    ioniq = get_vehicle("Ioniq 5")
    assert (ioniq.battery_kwh, ioniq.max_charge_kw) == (77.4, 235.0)
    assert get_vehicle("Model 3").connectors == (NACS,)
    assert get_vehicle("Leaf").connectors == (CHADEMO,)
    with pytest.raises(KeyError):
        get_vehicle("DeLorean")
    with pytest.raises(KeyError):
        get_vehicle("e")  # ambiguous substring


# ------------------------------------------------------------ station invariants
def _station(**overrides) -> ChargingStation:
    base = dict(
        station_id=1, name="X", city="Ann Arbor", state="MI", lat=42.28, lon=-83.74,
        network="Test", dc_fast_ports=4, power_kw=150.0, connectors=(CCS,),
    )
    base.update(overrides)
    return ChargingStation(**base)


@pytest.mark.parametrize(
    "overrides",
    [
        {"lat": 90.01}, {"lat": -91.0}, {"lon": 180.5}, {"lon": -181.0}, {"lat": math.nan},
        {"power_kw": 0.0}, {"power_kw": -50.0}, {"power_kw": math.inf},
        {"dc_fast_ports": 0}, {"dc_fast_ports": -2}, {"dc_fast_ports": 1.5},
        {"connector_power_kw": ((CCS, 0.0),)},
        {"connector_power_kw": ((NACS, 250.0),)},  # connector not offered by the station
    ],
)
def test_station_invariants_raise(overrides) -> None:
    with pytest.raises(ValueError):
        _station(**overrides)


def test_station_usable_power_respects_connectors() -> None:
    site = _station(
        power_kw=350.0, connectors=(CCS, CHADEMO), connector_power_kw=((CCS, 350.0), (CHADEMO, 50.0))
    )
    assert site.usable_power_kw(None) == 350.0
    assert site.usable_power_kw((CCS,)) == 350.0
    assert site.usable_power_kw((CHADEMO,)) == 50.0
    assert site.usable_power_kw((NACS,)) == 0.0
    assert site.usable_power_kw((NACS, CHADEMO)) == 50.0
    # No per-connector figure published -> fall back to the site maximum.
    assert _station(connectors=(CCS, NACS)).usable_power_kw((NACS,)) == 150.0


def test_location_invariants() -> None:
    with pytest.raises(ValueError):
        Location("bad", 95.0, 0.0)
    with pytest.raises(ValueError):
        Location("bad", 0.0, 200.0)


# ----------------------------------------------------- legs, itineraries, helpers
def _leg(**overrides) -> RouteLeg:
    base = dict(
        from_name="A", to_name="B", from_lat=40.0, from_lon=-100.0, to_lat=40.0, to_lon=-99.0,
        distance_miles=60.0, drive_minutes=55.0, depart_soc_pct=80.0, arrive_soc_pct=50.0, energy_kwh=20.0,
    )
    base.update(overrides)
    return RouteLeg(**base)


@pytest.mark.parametrize(
    "overrides",
    [
        {"distance_miles": -1.0},
        {"arrive_soc_pct": 85.0},  # driving cannot add charge
        {"depart_soc_pct": 105.0, "arrive_soc_pct": 60.0},
        {"charge_minutes": 10.0},  # charging without a station
        {"station": station(1, 0, 0, 50)},  # station without a charge target
        {"station": station(1, 0, 0, 50), "charge_to_soc_pct": 40.0, "charger_power_kw": 50.0, "peak_charge_kw": 50.0},  # target below arrival
        {"station": station(1, 0, 0, 50), "charge_to_soc_pct": 70.0, "charger_power_kw": 50.0, "peak_charge_kw": 80.0},  # car cannot out-charge the charger
    ],
)
def test_route_leg_invariants_raise(overrides) -> None:
    with pytest.raises(ValueError):
        _leg(**overrides)


def test_itinerary_totals_are_derived_from_legs() -> None:
    road = HighwayDistanceModel()
    stop = station(1, 100, 0, 350)
    itinerary = simulate_plan(CAR, road, place("O", 0), place("D", 250), [(stop, 70.0)], 60.0, 10.0)
    assert itinerary.feasible
    assert itinerary.total_minutes == pytest.approx(
        sum(l.drive_minutes + l.charge_minutes + l.overhead_minutes for l in itinerary.legs)
    )
    assert itinerary.total_distance_miles == pytest.approx(sum(l.distance_miles for l in itinerary.legs))
    assert itinerary.num_stops == 1 and itinerary.overhead_minutes == CAR.plug_in_overhead_min
    profile = itinerary.soc_profile()
    assert profile[0] == (0.0, 60.0) and profile[-1][1] == pytest.approx(itinerary.legs[-1].arrive_soc_pct)
    assert max(p[1] for p in profile) == 70.0


def test_simulation_marks_a_leg_below_reserve_as_infeasible() -> None:
    road = HighwayDistanceModel()
    itinerary = simulate_plan(CAR, road, place("O", 0), place("D", 330), [], 90.0, 10.0)
    assert not itinerary.feasible and itinerary.stranded
    assert "below the 10% reserve" in itinerary.failure_reason
    assert itinerary.min_arrival_soc_pct < 10.0


def test_simulation_rejects_incompatible_connector() -> None:
    road = HighwayDistanceModel()
    chademo_only = station(1, 100, 0, 50, connectors=(CHADEMO,))
    itinerary = simulate_plan(CAR, road, place("O", 0), place("D", 250), [(chademo_only, 80.0)], 90.0, 10.0)
    assert not itinerary.feasible and "no connector compatible" in itinerary.failure_reason


def test_soc_grid_construction() -> None:
    assert build_soc_grid(5.0).tolist() == [float(v) for v in range(0, 101, 5)]
    assert build_soc_grid(10.0).tolist() == [float(v) for v in range(0, 101, 10)]
    assert build_soc_grid(30.0).tolist() == [0.0, 30.0, 60.0, 90.0, 100.0]  # 100 is always present
    for bad in (0.0, -5.0, 60.0):
        with pytest.raises(ValueError):
            build_soc_grid(bad)


def test_small_helpers() -> None:
    assert format_minutes(462) == "7 h 42 min"
    assert format_minutes(38.4) == "38 min"
    assert connector_set([CCS, NACS, CCS]) == (CCS, NACS)
    with pytest.raises(ValueError):
        connector_set(["TYPE2"])
    assert DEFAULT_CHARGE_CURVE[0][0] == 0.0 and DEFAULT_CHARGE_CURVE[-1][1] == 100.0
