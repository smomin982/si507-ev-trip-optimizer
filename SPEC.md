# SPEC — EV Cross-Country Trip & Fast-Charger State-Space Optimizer

SI 507 capstone. This document is the contract for the system in this repository. Every number in the
two blocks marked *generated* is copied from a committed JSON file by `scripts/render_evidence.py`, and
`tests/test_docs_consistency.py` fails if this document and those files disagree.

---

## 1. What the system claims to do

### Purpose

A gas car's trip time is almost entirely driving time. An electric car's is not: it depends on *where*
you charge (a 350 kW charger can be six times faster than a 50 kW one), on *how full* you charge
(10% → 60% is fast, 80% → 100% is very slow), and on how many times you stop. This system plans a
long-distance EV trip to **minimise total trip time = driving time + non-linear charging time + a fixed
plug-in overhead per stop**, using real U.S. fast-charger locations, and shows where the obvious
"drive as far as you can, then charge to 80%" strategy goes wrong.

### Inputs

| Input | Meaning |
|---|---|
| Origin, destination | A city from a catalog of 48 U.S. cities, or any latitude/longitude in the continental U.S. |
| Vehicle | One of six presets: battery size (kWh), highway efficiency (mi/kWh), peak charge power (kW), charge curve, accepted connector |
| Starting charge | State of charge (SoC) at departure, 0–100% |
| Minimum reserve | SoC the car must never go below on arrival at any stop or at the destination |
| Filters (optional) | Accepted connectors, charging networks, minimum charger power, corridor half-width |

### Outputs

* **A trip itinerary from State-Space Dijkstra** (`StateSpaceEVRouter`): ordered charging stops, and for
  every leg the distance, driving time, departure and arrival SoC, energy used, charger power, charge
  target and charging time; plus totals and whether a feasible plan exists.
* **The same for a greedy baseline** (`GreedyEVRouter`) on the identical candidate chargers, including an
  explicit `stranded` flag and reason when it fails.
* **Corridor resilience report**: charger density along the route, the largest gap between chargers,
  "charger desert" gaps longer than the vehicle's safe hop, and single-point-of-failure stations.
* **Stop trade-off analysis**: total trip time as a function of the SoC at which the car leaves a chosen
  stop, and the cost of nearby alternative chargers.

### What the system guarantees

1. **No overdrawn battery.** In any itinerary reported as feasible, the simulated SoC on arrival at every
   stop and at the destination is at least the minimum reserve (and therefore never below 0%).
2. **Optimal within its model.** Given a set of candidate chargers, the vehicle model, the road model, and
   departure SoCs restricted to a 5% grid, no itinerary through those chargers has a smaller total time.
3. **Honest numbers.** Every itinerary's times and SoCs are produced by one shared physics simulation
   (`src/simulation.py`), not by a planner's own bookkeeping; the optimizer's internal cost equals the
   simulated total.
4. **Exact spatial queries.** The KD-tree returns exactly the same stations as a brute-force scan.

### What the system does *not* guarantee (honest limitations)

* **It is not turn-by-turn navigation.** Road distance is modelled as great-circle distance × 1.18 and
  driving speed as a constant 65 mph. Against 24 real OSRM routes that distance model is off by about 5%
  on average and 16% at worst (Denver → Salt Lake City, where the real road is 1.41× the straight line).
  On such a corridor a leg the model calls feasible could in reality drain the battery. OSRM's own average
  speed on those routes is about 55 mph, so real driving times are likely ~18% longer than reported.
* **Energy use is a constant miles-per-kWh.** No elevation, temperature, wind, speed or payload effects.
  Winter range loss alone can exceed the default 10% reserve.
* **Vehicle parameters are illustrative assumptions**, not manufacturer data: highway efficiencies are
  deliberately conservative round numbers and each charge curve is a 3–6 step approximation.
* **A listed charger is not a working, free charger.** AFDC status "available" means the site is open, not
  that a stall is functional or unoccupied. There is no queueing, no pricing, and charger power is the
  site's nameplate maximum (power sharing between stalls is ignored). Free-text access restrictions such
  as "Teslas only" are not parsed; a connector type listed by AFDC is assumed usable.
* **Optimality is only over the candidate set.** Candidates are chargers within a buffer of the straight
  line between the endpoints, thinned to the fastest charger per 10-mile grid cell. Measured cost of that
  thinning is in section 3.4(c). A real highway that bends far from the straight line can leave the buffer;
  the planner widens the buffer up to 4× before reporting "no route", and Mode 2 "deserts" can be artifacts
  of this.
* **Departure SoC is discretised to 5%.** A finer grid can only help; the measured gain is in 3.4(d).
* **The exhaustive check covers at most two stops.** Optimality for longer trips rests on the same
  algorithm and on property tests, not on exhaustive enumeration.
* **The data is a snapshot** of the continental U.S. (no Alaska, Hawaii or territories) on the fetch date.

---

## 2. Data contract

### 2.1 Primary source — AFDC Alternative Fuel Stations API

| | |
|---|---|
| Provider | U.S. DOE Alternative Fuels Data Center (AFDC), served by the national laboratory developer network |
| Endpoint | `https://developer.nlr.gov/api/alt-fuel-stations/v1.json` (the former `developer.nrel.gov` host no longer resolves) |
| Auth | `AFDC_API_KEY` environment variable, default `DEMO_KEY` (this host allows ~10 requests/hour on the demo key; one request suffices) |
| Query | `fuel_type=ELEC`, `country=US`, `access=public`, `status=E`, `ev_charging_level=dc_fast`, `limit=all` |
| Fetch script | `scripts/fetch_data.py` (retry with exponential backoff; falls back to per-state requests if the national request fails) |
| Committed output | `data/us_dc_fast_chargers.csv` + provenance in `data/dataset_metadata.json` |

**Fields read from each raw record:** `id`, `station_name`, `street_address`, `city`, `state`, `zip`,
`latitude`, `longitude`, `ev_network`, `ev_dc_fast_num`, `ev_connector_types`, `ev_charging_units`
(for per-connector `power_kw` and `port_count`), plus `fuel_type_code`, `status_code`, `access_code` and
`country` to re-check the query filters locally.

**Cleaning rules** (`src/afdc_cleaning.py`, applied in this order; each has a unit test):

1. Keep only `fuel_type_code == "ELEC"`, `status_code == "E"` (drops planned `P` and temporarily
   unavailable `T`), `access_code == "public"`, `country == "US"`.
2. Require `ev_dc_fast_num >= 1`.
3. Require at least one passenger-car DC connector: `J1772COMBO` (CCS), `TESLA` (NACS) or `CHADEMO`.
   AC `J1772`, NEMA outlets and the truck-only `J3271` are not DC passenger connectors and are removed
   from the connector list.
4. Drop null/non-numeric coordinates and anything outside the continental-U.S. box
   (latitude 24.0–50.0, longitude −125.0 to −66.0).
5. De-duplicate on `id` (first occurrence wins); sort by `id`.
6. `ev_network` null or blank → `"Non-Networked"`. Text fields are whitespace-trimmed; coordinates are
   rounded to 6 decimals.

**Derived field `power_kw`** — the maximum `power_kw` over connectors that (a) belong to a charging unit
with `charging_level == "dc_fast"`, (b) are a passenger DC connector, (c) have `port_count > 0`, and
(d) publish at least 20 kW. The per-connector maxima are also kept (`power_kw_ccs`, `power_kw_nacs`,
`power_kw_chademo`) because one site can offer 350 kW on CCS and 50 kW on CHAdeMO; routing uses the
power of the connector the vehicle actually accepts.

**Imputation rules for missing power** (deterministic; flagged in `power_kw_is_imputed`):

* **Rule A — nothing published.** Use the median published `power_kw` of the same `ev_network`,
  provided that network has at least 20 stations with published power in the snapshot; otherwise use
  **50 kW**.
* **Rule B — an implausibly low value is published** (a DC connector reporting more than 0 but less
  than 20 kW, which is an AC-level figure). Use **50 kW**. Such a station is never raised to its
  network's median, because the publisher signalled a slow unit.

Imputed stations carry no per-connector power columns.

**Committed CSV schema** (one row per station):

| Column | Type | Rule |
|---|---|---|
| `id` | int | unique, ascending |
| `station_name`, `street_address`, `city`, `state`, `zip` | text | trimmed; `state` is a 2-letter code |
| `latitude`, `longitude` | float | inside the continental-U.S. box |
| `ev_network` | text | never empty |
| `ev_dc_fast_num` | int | ≥ 1 |
| `ev_connector_types` | text | `|`-separated subset of `J1772COMBO`, `TESLA`, `CHADEMO`; never empty |
| `power_kw` | float | ≥ 20 |
| `power_kw_is_imputed` | bool | `True` / `False` |
| `power_kw_ccs`, `power_kw_nacs`, `power_kw_chademo` | float or blank | blank when the connector is absent or unpublished |

**Assumptions about format and completeness.** The API returns one JSON object with a `fuel_stations`
list; a record's `ev_charging_units[].connectors` maps connector code → `{power_kw, port_count}`. AFDC
data is self-reported by networks and site hosts, so coverage and power figures can lag reality. A
re-fetch on a later date will differ; the tests are pinned to the committed snapshot through its SHA-256.
Loading (`src/data_loader.py`) re-validates every row and raises `DataContractError` on any violation.

<!-- DATA-EVIDENCE:START -->
Snapshot fetched **2026-12-01T19:21:47Z** from `https://developer.nlr.gov/api/alt-fuel-stations/v1.json` (live API).

| Quantity | Value |
|---|---|
| Raw records returned by the API | 16,069 |
| Dropped: `outside_conus_bbox` | 74 |
| **Clean records committed** | **15,995** |
| States (48 contiguous + DC) | 49 |
| Charging networks | 76 |
| `power_kw` imputed | 63 (0.394%) |
| – via `rule_a_network_median` | 43 |
| – via `rule_b_implausibly_low_default_50kw` | 20 |
| CSV SHA-256 | `23ba3f1221e75cc33077cae0c0af30dc836bb0f19e1bedb1d7617b61cdd917d0` |

Network medians actually used by Rule A in this snapshot: Non-Networked = 50 kW, RED_E = 160.3 kW, Tesla = 250 kW, ZEFNET = 50 kW.

| Power tier | Stations | Share |
|---|---|---|
| <50 kW | 761 | 4.8% |
| 50-149 kW | 6,341 | 39.6% |
| 150-249 kW | 2,915 | 18.2% |
| 250-349 kW | 2,994 | 18.7% |
| 350+ kW | 2,984 | 18.7% |

Road-model calibration (24 OSRM routes, 2026-12-01): measured circuity mean **1.1555**, median 1.1532, range 1.0445–1.4069; OSRM average speed 54.9 mph. With the model's ×1.18 factor the distance error is 5.19% on average and 16.13% at worst.
<!-- DATA-EVIDENCE:END -->

A re-fetch about 30 minutes after the first one produced a byte-identical CSV (same SHA-256).

### 2.2 Secondary source — OSRM (road geometry and calibration)

| | |
|---|---|
| Provider | Public OSRM demo server, `https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson` |
| Fields used | `routes[0].distance` (metres), `routes[0].duration` (seconds), `routes[0].geometry.coordinates` (lon, lat pairs) |
| Use 1 — calibration | `scripts/validate_circuity.py` compares real road distance with great-circle distance for 24 city pairs; results committed in `data/circuity_validation.json` |
| Use 2 — display only | The app can draw the winning itineraries on real roads. Planning never uses OSRM |
| Failure handling | Any error, timeout or malformed payload returns `None` and the app draws great-circle segments instead. Tests never use the network (a fixture blocks socket connections) |

### 2.3 Curated inputs (assumptions, not measurements)

* **City catalog** (`src/cities.py`): 48 city-centre coordinates typed by hand.
* **Vehicle presets** (`src/models.py`): battery and peak power are the commonly cited figures for each
  model; highway efficiency and the charge-curve steps are modelling assumptions (see limitations).

---

## 3. DS&A decision

Two independent decisions, each paired with the straightforward alternative it replaces.

### 3.1 Trip planning: State-Space Dijkstra vs. a greedy heuristic

**Chosen.** Dijkstra's algorithm (binary heap, `heapq`) over an expanded graph whose nodes are
`(station, SoC bucket)` pairs — "plugged in at this station with the battery at this level". With N
candidate stations and B = 21 buckets (0%, 5%, …, 100%):

* *charge edge* `(v, k) → (v, k+1)`: the exact minutes to add one bucket at that station (non-linear
  curve, capped by station power). Charging time is additive, so chains of these edges price any charge
  exactly.
* *drive edge* `(u, k) → (v, k′)`: leave `u` at bucket `k`, arrive at `v` with exact SoC `a ≥ reserve`;
  cost = driving time + plug-in overhead (once) + the exact time to top up from `a` to the next bucket.
* *finish edge* `(u, k) → destination` when the exact arrival SoC is at least the reserve.

Arrival SoC is never rounded: the only rounding is upward, by actually charging and paying for it.
All weights are non-negative, so the first time the destination is settled its label is optimal.

**Straightforward alternative.** Greedy: drive to the reachable charger closest to the destination,
charge to 80% (100% if the next leg needs it), repeat.

**Why the choice matters.** Greedy cannot see charger power or anything beyond the next leg. Two
consequences, both measured in 3.4(b):

* *Correctness.* It drives into dead ends — the charger closest to the destination can be one from which
  nothing further is reachable. It strands the car on trips the optimizer completes.
* *Performance (of the answer).* It chooses a 50 kW charger over a 350 kW hub a few miles off the line
  and always charges into the slow part of the curve.

A concrete case from the committed data — **Hyundai Ioniq 5, Denver → Salt Lake City**: greedy stops at a
62 kW charger in Meeker, CO and a 50 kW charger in Roosevelt, UT, charging to 80% each time (52 minutes
each). The optimizer drives 3.5 miles further to use a 250 kW charger in Craig, CO (16% → 65%, 10 minutes)
and a 350 kW charger in Vernal, UT (12% → 75%, 14 minutes). Same number of stops, 76.6 minutes saved.

| Operation | State-Space Dijkstra | Greedy heuristic |
|---|---|---|
| States / edges | V = N·B + 2; E ≤ N(B−1) + N²·B + N·B | — |
| Build distance matrix | O(N²) | O(S·N) distances, S = number of stops made |
| Plan one trip (worst case) | **O(N²·B·log(N·B))** | **O(S·N)**, at most O(N²) |
| Memory | O(N² + N·B) | O(N) |
| Finds a feasible plan whenever one exists (in the model) | yes | no |
| Returns the minimum-time plan (in the model) | yes | no |

Greedy is asymptotically cheaper to run and is, in practice, about 100× faster to compute (roughly
0.2 ms versus 20 ms per trip on average in 3.4(b)). That speed buys nothing: both are interactive, and
only one is correct.

*Implementation note.* Drive edges out of a settled state are relaxed with one NumPy pass over that
station's neighbour list (stations within one full-battery hop) rather than a Python loop; the
asymptotic bound is unchanged.

### 3.2 Finding candidate chargers: custom KD-tree vs. linear scan

**Chosen.** `SpatialStationIndex`, a hand-written 2-D KD-tree over (latitude, longitude): median splits
on the wider axis, leaves of up to 16 stations, nodes stored in flat arrays. A query turns its region
into *conservative* latitude/longitude boxes (using the exact longitude half-width of a spherical cap),
visits only subtrees that overlap, then applies the exact great-circle test to the survivors.

**Straightforward alternative.** `LinearStationIndex`: apply the same exact test to every station.

**Why the choice matters.** Both use the same exact-distance function, so correctness means "the tree
never skips a true match" — checked on the real data by comparing result sets. Performance is the reason
for the tree: the corridor query runs once per trip, and radius queries run interactively in the
trade-off view.

| Operation (N stations, m matches, S route pieces ≤ 25 mi, k neighbours) | KD-tree | Linear scan |
|---|---|---|
| Build | O(N log N) | O(N) |
| `query_radius` | O(√N + m) | O(N) |
| `query_corridor` | O(S·√N + m) | O(N) |
| `nearest_k` | O(log N + k log k) average, O(N) worst | O(N log N) |
| Memory | O(N) | O(N) |

### 3.3 Corridor pruning

A trip does not need all 15,995 stations. `select_candidates` (a) runs `query_corridor` to keep stations
within a buffer (default 30 miles) of the origin–destination geodesic, (b) applies connector, network and
minimum-power filters, then (c) overlays a 10-mile square grid and keeps the best station per cell, ranked
by usable power, then DC port count, then id. If more than 400 remain the cell size grows by 1.5× until
they fit. Step (c) is a heuristic: it shrinks the *input* to an exact search. Its measured cost is in
3.4(c).

### 3.4 Measured evidence

Reproduce with `python -m src.benchmarks` (prints tables; add `--update-evidence` to overwrite the
committed file, then `python scripts/render_evidence.py --write`).

<!-- BENCH-EVIDENCE:START -->
Run of `python -m src.benchmarks --update-evidence` at **2026-12-01T19:22:52Z** on Python 3.9.6, NumPy 2.0.2, `arm64` (macOS-27.2.1-arm64-arm-64bit), over all **15,995** committed stations. Timings are best-of-3 wall-clock.

**(a) Spatial index** — 300 radius queries (25 mi) and 100 corridor queries (30 mi buffer) per size; microseconds per query.

| N | KD build (ms) | Radius: KD-tree | Radius: linear scan | Radius: NumPy linear | KD speed-up | Corridor: KD-tree | Corridor: linear scan | KD speed-up | Same results |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 500 | 0.22 | 3.8 | 204.7 | 8.9 | 54.3× | 214.4 | 755.0 | 3.5× | yes |
| 1,000 | 0.46 | 5.1 | 410.4 | 13.5 | 80.1× | 272.1 | 1,516.7 | 5.6× | yes |
| 2,500 | 1.63 | 10.0 | 1,051.1 | 27.9 | 105.0× | 425.5 | 3,770.2 | 8.9× | yes |
| 5,000 | 3.40 | 16.5 | 2,110.7 | 53.8 | 128.1× | 656.2 | 7,670.0 | 11.7× | yes |
| 10,000 | 7.10 | 31.2 | 4,234.4 | 106.4 | 135.6× | 1,093.7 | 15,117.3 | 13.8× | yes |
| 15,995 | 8.57 | 46.1 | 6,741.5 | 164.2 | 146.4× | 1,564.1 | 24,275.9 | 15.5× | yes |

Fitted growth exponents (slope of log time vs log N): radius — KD-tree **0.74**, linear scan **1.01**; corridor — KD-tree **0.58**, linear scan **1.0**.

**(b) Routing** — 42 trips (7 corridors × 6 vehicles), start 90%, reserve 10%, both algorithms on the same candidates. Times in minutes.

- State-Space Dijkstra found a route on **41** of 42 trips; greedy on **39**.
- Greedy stranded the car on **2** trips the optimizer completed; the optimizer was slower than greedy on **0**.
- Time saved where both finish: mean **64.2**, median 48.9, max 213.4; against the stronger trimmed-final-charge greedy, mean 48.1.
- Slowest optimizer solve: **34.2 ms**.

| Corridor | Vehicle | Candidates | Optimal | Stops | Solve (ms) | Greedy | Saved | Greedy+trim | Saved |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ann Arbor, MI → New York, NY | Hyundai Ioniq 5 | 104 | 625.6 | 4 | 20.9 | 658.5 | 32.9 | 645.5 | 19.9 |
| Ann Arbor, MI → New York, NY | Tesla Model 3 Long Range | 73 | 607.6 | 3 | 13.8 | 615.1 | 7.5 | 610.2 | 2.6 |
| Ann Arbor, MI → New York, NY | Rivian R1T Large | 104 | 630.4 | 2 | 20.1 | 630.4 | 0.0 | 630.4 | 0.0 |
| Ann Arbor, MI → New York, NY | Chevy Bolt EUV | 104 | 741.8 | 4 | 18.3 | 834.9 | 93.0 | 784.7 | 42.8 |
| Ann Arbor, MI → New York, NY | Ford Mustang Mach-E Extended | 104 | 637.4 | 3 | 20.1 | 670.6 | 33.2 | 646.6 | 9.2 |
| Ann Arbor, MI → New York, NY | Nissan Leaf | 145 | 845.5 | 9 | 22.3 | 1,016.0 | 170.5 | 985.6 | 140.1 |
| Denver, CO → Salt Lake City, UT | Hyundai Ioniq 5 | 60 | 442.9 | 2 | 11.4 | 519.5 | 76.6 | 505.7 | 62.8 |
| Denver, CO → Salt Lake City, UT | Tesla Model 3 Long Range | 41 | 433.4 | 2 | 6.6 | 459.1 | 25.8 | 438.8 | 5.5 |
| Denver, CO → Salt Lake City, UT | Rivian R1T Large | 60 | 447.3 | 2 | 11.3 | 523.7 | 76.5 | 483.6 | 36.3 |
| Denver, CO → Salt Lake City, UT | Chevy Bolt EUV | 60 | 520.3 | 4 | 10.8 | 552.5 | 32.2 | 536.7 | 16.5 |
| Denver, CO → Salt Lake City, UT | Ford Mustang Mach-E Extended | 60 | 448.1 | 2 | 11.3 | 497.0 | 48.9 | 475.3 | 27.2 |
| Denver, CO → Salt Lake City, UT | Nissan Leaf | 44 | 606.6 | 5 | 7.5 | 675.7 | 69.0 | 647.7 | 41.0 |
| Chicago, IL → Austin, TX | Hyundai Ioniq 5 | 115 | 1,227.7 | 7 | 25.0 | 1,324.7 | 97.0 | 1,294.7 | 67.0 |
| Chicago, IL → Austin, TX | Tesla Model 3 Long Range | 88 | 1,180.7 | 7 | 19.4 | 1,232.2 | 51.5 | 1,214.8 | 34.1 |
| Chicago, IL → Austin, TX | Rivian R1T Large | 115 | 1,245.7 | 6 | 26.0 | 1,289.0 | 43.3 | 1,274.0 | 28.3 |
| Chicago, IL → Austin, TX | Chevy Bolt EUV | 115 | 1,479.4 | 10 | 24.2 | 1,591.4 | 112.0 | 1,551.8 | 72.5 |
| Chicago, IL → Austin, TX | Ford Mustang Mach-E Extended | 115 | 1,246.0 | 6 | 25.6 | 1,283.7 | 37.7 | 1,272.5 | 26.5 |
| Chicago, IL → Austin, TX | Nissan Leaf | 183 | 1,800.3 | 17 | 32.4 | **stranded** | — | **stranded** | — |
| Los Angeles, CA → Phoenix, AZ | Hyundai Ioniq 5 | 76 | 422.4 | 2 | 14.9 | 459.1 | 36.7 | 457.6 | 35.2 |
| Los Angeles, CA → Phoenix, AZ | Tesla Model 3 Long Range | 70 | 414.1 | 2 | 14.7 | 449.6 | 35.5 | 441.7 | 27.6 |
| Los Angeles, CA → Phoenix, AZ | Rivian R1T Large | 76 | 426.8 | 2 | 14.9 | 483.9 | 57.1 | 475.4 | 48.6 |
| Los Angeles, CA → Phoenix, AZ | Chevy Bolt EUV | 76 | 492.0 | 3 | 14.3 | 510.3 | 18.3 | 510.3 | 18.3 |
| Los Angeles, CA → Phoenix, AZ | Ford Mustang Mach-E Extended | 76 | 427.8 | 2 | 14.7 | 464.5 | 36.6 | 456.1 | 28.2 |
| Los Angeles, CA → Phoenix, AZ | Nissan Leaf | 63 | 576.1 | 5 | 11.8 | 614.0 | 37.9 | 588.4 | 12.3 |
| Seattle, WA → Bozeman, MT | Hyundai Ioniq 5 | 81 | 682.4 | 4 | 19.1 | 692.2 | 9.7 | 685.1 | 2.7 |
| Seattle, WA → Bozeman, MT | Tesla Model 3 Long Range | 40 | 653.6 | 3 | 9.0 | 678.3 | 24.6 | 665.1 | 11.5 |
| Seattle, WA → Bozeman, MT | Rivian R1T Large | 42 | 694.4 | 3 | 9.5 | 725.7 | 31.2 | 708.8 | 14.4 |
| Seattle, WA → Bozeman, MT | Chevy Bolt EUV | 81 | 820.9 | 5 | 18.3 | 930.5 | 109.6 | 899.5 | 78.7 |
| Seattle, WA → Bozeman, MT | Ford Mustang Mach-E Extended | 42 | 698.8 | 3 | 9.4 | 727.7 | 28.9 | 711.1 | 12.3 |
| Seattle, WA → Bozeman, MT | Nissan Leaf | 109 | 1,037.7 | 8 | 21.8 | **stranded** | — | **stranded** | — |
| Atlanta, GA → Miami, FL | Hyundai Ioniq 5 | 128 | 736.8 | 5 | 30.8 | 787.9 | 51.1 | 779.8 | 43.0 |
| Atlanta, GA → Miami, FL | Tesla Model 3 Long Range | 105 | 719.4 | 4 | 25.4 | 752.7 | 33.3 | 733.3 | 13.9 |
| Atlanta, GA → Miami, FL | Rivian R1T Large | 128 | 749.3 | 4 | 31.6 | 816.8 | 67.5 | 803.7 | 54.4 |
| Atlanta, GA → Miami, FL | Chevy Bolt EUV | 128 | 878.4 | 6 | 29.4 | 947.6 | 69.2 | 931.9 | 53.4 |
| Atlanta, GA → Miami, FL | Ford Mustang Mach-E Extended | 128 | 749.5 | 4 | 31.4 | 829.3 | 79.8 | 823.7 | 74.2 |
| Atlanta, GA → Miami, FL | Nissan Leaf | 88 | 958.8 | 11 | 17.7 | 1,003.3 | 44.5 | 991.3 | 32.5 |
| Minneapolis, MN → Billings, MT | Hyundai Ioniq 5 | 134 | 962.6 | 6 | 32.1 | 1,121.0 | 158.3 | 1,121.0 | 158.3 |
| Minneapolis, MN → Billings, MT | Tesla Model 3 Long Range | 65 | 920.1 | 4 | 13.8 | 981.7 | 61.6 | 974.4 | 54.3 |
| Minneapolis, MN → Billings, MT | Rivian R1T Large | 134 | 987.1 | 5 | 34.2 | 1,118.3 | 131.2 | 1,112.6 | 125.6 |
| Minneapolis, MN → Billings, MT | Chevy Bolt EUV | 134 | 1,168.8 | 7 | 32.2 | 1,382.2 | 213.4 | 1,361.4 | 192.6 |
| Minneapolis, MN → Billings, MT | Ford Mustang Mach-E Extended | 134 | 976.7 | 5 | 34.0 | 1,135.5 | 158.8 | 1,129.9 | 153.2 |
| Minneapolis, MN → Billings, MT | Nissan Leaf | 78 | no route | — | 14.6 | **stranded** | — | **stranded** | — |

**(c) Cost of dominance pruning** — 10 trips, 60-mile buffer; cell 0 = no pruning.

| Grid cell (mi) | Mean candidates | Mean solve (ms) | Max solve (ms) | Mean extra trip time (min) | Max extra (min) |
|---:|---:|---:|---:|---:|---:|
| 0 | 740.8 | 322.3 | 645.6 | 0.00 | 0.00 |
| 5 | 258.2 | 67.5 | 112.2 | 0.73 | 3.70 |
| 10 | 149.8 | 33.6 | 56.8 | 0.81 | 4.22 |
| 20 | 82.0 | 16.7 | 29.3 | 1.78 | 4.40 |

**(d) Router scaling** — Chicago, IL → Austin, TX, Hyundai Ioniq 5 (77.4 kWh).

| Candidates N | States N·B | States settled | Solve (ms) |
|---:|---:|---:|---:|
| 75 | 1,575 | 1,265 | 15.0 |
| 134 | 2,814 | 2,234 | 29.3 |
| 220 | 4,620 | 3,611 | 53.0 |
| 363 | 7,623 | 6,012 | 102.1 |
| 529 | 11,109 | 8,755 | 175.5 |
| 917 | 19,257 | 14,853 | 375.5 |

Fitted runtime growth exponent in N: **1.29**.

| SoC step | Buckets B | States settled | Solve (ms) | Trip time (min) |
|---:|---:|---:|---:|---:|
| 10% | 11 | 1,804 | 26.7 | 1,207.1 |
| 5% | 21 | 3,611 | 53.0 | 1,207.1 |
| 2.5% | 41 | 7,218 | 106.0 | 1,205.9 |
<!-- BENCH-EVIDENCE:END -->

**Reading the evidence honestly.**

* *Spatial index.* The linear scan's time grows in proportion to N (exponent ≈ 1), exactly as O(N)
  predicts. The KD-tree's radius query grows more slowly than linear and stays above the O(√N) floor
  because the number of matches m also grows with N. Corridor speed-ups are smaller than radius speed-ups
  because a corridor query is output-heavy: it returns hundreds of stations, and every one must be tested
  by either method.
* *A fairer baseline.* A NumPy-vectorised linear scan is still O(N) but about 40× faster than the Python
  loop; the pure-Python KD-tree beats it by only about 3.5× at full size. At 16,000 stations a vectorised
  scan would have been adequate. The KD-tree is the better structure asymptotically and by two orders of
  magnitude like-for-like, but it is not what makes this application possible.
* *Routing.* The optimizer was never slower than greedy on any trip, and it completed trips on which
  greedy stranded the car. One trip (Nissan Leaf, Minneapolis → Billings) has no feasible plan for either
  algorithm: CHAdeMO coverage there has a gap wider than the car's range even with a 120-mile buffer. One
  trip is a tie (Rivian, Ann Arbor → New York).
* *Router scaling.* Measured runtime grows roughly as N^1.3, well below the N² worst case, because each
  station's neighbour list holds only stations within one hop and the search stops when the destination
  is settled. Runtime is linear in the number of SoC buckets.
* *Pruning.* With no pruning at all the optimizer still answers in well under a second, so pruning is a
  convenience, not a necessity; it trades a few minutes of trip time for a roughly 10× faster solve.

---

## 4. Falsification line

> **If the optimizer outputs a trip itinerary where the vehicle's simulated state-of-charge drops below 0% on any leg, or takes longer in total driving-plus-charging time than any feasible 2-stop alternative checked by exhaustive search on a corridor test graph, the routing contract is broken.**

**How it is checked.** `pytest tests/test_falsification_contract.py -v`

| Clause | Test | What it does |
|---|---|---|
| SoC never below 0% | `test_soc_never_below_zero_on_synthetic_corridors` | Replays each itinerary with an independent re-implementation of the physics (`tests/helpers.py::replay_plan`, which shares no code with the router or simulator) and asserts every arrival SoC ≥ 0% and ≥ the reserve |
| SoC never below 0% | `test_soc_never_below_reserve_on_real_corridors` | Same check on real data: 7 corridors × 6 vehicles × 3 start/reserve settings |
| Not slower than any feasible 2-stop alternative | `test_router_is_not_slower_than_any_feasible_two_stop_alternative` | Enumerates every feasible plan with ≤ 2 stops on a 10-station corridor (mixed 50/350 kW, detours, a desert gap) and compares the router against each one |
| Matches the exhaustive minimum | `test_router_matches_exhaustive_oracle_on_mixed_corridor`, `…_on_every_designed_corridor` | Router total = `ExhaustiveCorridorOracle` minimum, within 10⁻⁶ minutes |
| Holds beyond hand-built cases | `test_router_vs_oracle_on_random_corridors` | 40 seeded random corridors; a guard test asserts the suite is not vacuous |

"Feasible 2-stop alternative" is read as *any feasible itinerary with at most two charging stops and
departure SoCs on the 5% grid*; "corridor test graph" means the small synthetic corridors in
`tests/helpers.py` and the random ones in the test file.

**Why passing means something.** A contract check that has only ever seen the correct implementation
proves little, so the suite is also shown to *fail* wrong ones:

* `tests/test_discriminating_evals.py` defines three plausible buggy routers — distance-only objective,
  flat charge curve, SoC rounded to the nearest bucket with no buffer — and asserts the same harness that
  passes the real router raises `AssertionError` for each, for the expected reason.
* `scripts/mutation_check.py` edits the shipped source instead: 14 one-line bugs across the router,
  vehicle model, simulator, KD-tree, geometry, data cleaning and the oracle itself. All 14 are caught
  (see README for the command).
