# EV Cross-Country Trip & Fast-Charger State-Space Optimizer

SI 507 capstone project. Plans long-distance electric-vehicle trips over **15,995 real U.S. DC fast
charging stations**, minimising *total* trip time — driving + non-linear charging + plug-in overhead —
with Dijkstra's algorithm over `(station, state-of-charge)` states, and shows exactly where the usual
"drive as far as you can, charge to 80%" approach is slower or strands the car.

* **Contract and evidence:** [SPEC.md](SPEC.md)
* **Build log:** [AI_LOG.md](AI_LOG.md)

Everything runs offline from the data committed in `data/`. No API key is needed.

---

## Quick start

Requires **Python 3.9 or newer**. Run every command from the repository root.

### 1. Create a virtual environment and install dependencies

macOS / Linux:

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Windows (PowerShell): replace the second command with `.venv\Scripts\Activate.ps1`.

### 2. Verify the committed dataset (offline)

```bash
python scripts/fetch_data.py --verify
```

Expected last line: `OK: committed snapshot matches its metadata and passes every schema/invariant check.`

### 3. Run the tests

```bash
pytest
```

Expected: `266 passed` in about 15 seconds. The tests block network access, so this works with no
internet connection.

The falsification test from SPEC.md section 4, on its own and verbose:

```bash
pytest tests/test_falsification_contract.py -v
```

The discriminating tests that prove buggy routers are rejected:

```bash
pytest tests/test_discriminating_evals.py -v
```

### 4. Run the benchmarks

```bash
python -m src.benchmarks
```

Takes about 45 seconds and prints four tables (spatial index scaling, routing vs. greedy, pruning cost,
router scaling). It does **not** overwrite the committed evidence. For a smoke run that takes a few seconds:

```bash
python -m src.benchmarks --quick
```

### 5. Launch the app

```bash
streamlit run app.py
```

Then open http://localhost:8501. Pick a view in the sidebar:

| View | What it does |
|---|---|
| **Trip optimizer** | State-Space Dijkstra vs. greedy for one trip: KPI cards, route map with stops coloured by charger speed, battery sawtooth chart, stop-by-stop table |
| **Charger deserts** | Corridor resilience using the KD-tree: charger density, largest gap, deserts a vehicle cannot cross, single-point-of-failure stations, speed histogram |
| **Trade-off lab** | (A) why a stop and charge level were chosen — trip time vs. departure charge, and nearby 50/150/350 kW alternatives; (B) KD-tree vs. linear-scan benchmark, runnable live, and the routing results table |

Good first things to try:

* Trip optimizer, **Denver → Salt Lake City**, Hyundai Ioniq 5 — the optimizer saves about 77 minutes by using
  250/350 kW chargers instead of the 50–62 kW ones greedy picks.
* Trip optimizer, **Chicago → Austin**, Nissan Leaf — greedy strands the car; the optimizer arrives.
* Charger deserts, **Seattle → Bozeman**, charger power 350 kW or more — watch deserts appear.

---

## Optional steps (need internet)

### Re-fetch the data from the AFDC API

```bash
python scripts/fetch_data.py
```

Uses the shared `DEMO_KEY` (about 10 requests per hour on this host; one request is enough). To use your
own free key from https://developer.nlr.gov/signup/ :

```bash
export AFDC_API_KEY=your_key_here
```

A re-fetch on a later date changes the dataset. The tests are pinned to the committed snapshot, so after
re-fetching expect the count-specific tests in `tests/test_data_loader.py` to fail until their expected
numbers are updated, and re-run the evidence steps below.

### Re-calibrate the road model against OSRM

```bash
python scripts/validate_circuity.py
```

### Regenerate the evidence quoted in SPEC.md

```bash
python -m src.benchmarks --update-evidence
```

```bash
python scripts/render_evidence.py --write
```

`render_evidence.py` copies every number in SPEC.md's generated tables from `data/*.json`;
`pytest` fails if SPEC.md and the JSON disagree.

### Mutation check (about 3 minutes)

Injects 14 one-line bugs into `src/` (in a temporary copy) and confirms the test suite catches each one:

```bash
python scripts/mutation_check.py
```

Expected last line: `14/14 mutants killed, 0 survived, 0 stale`.

---

## Repository layout

```
SPEC.md                  contract: claims, data contract, DS&A decision + measured evidence, falsification line
AI_LOG.md                dated build log
README.md                this file
app.py                   Streamlit app (3 modes)
.streamlit/config.toml   app theme (colours, Overpass typeface)
requirements.txt
pytest.ini
data/
  us_dc_fast_chargers.csv     15,995 cleaned stations (committed real data)
  dataset_metadata.json       provenance, drop counts, imputation counts, SHA-256
  circuity_validation.json    24 OSRM routes used to calibrate the road model
  benchmark_results.json      the benchmark run quoted in SPEC.md
scripts/
  fetch_data.py               fetch + clean + snapshot (and --verify)
  validate_circuity.py        OSRM calibration of the circuity factor
  render_evidence.py          writes SPEC.md's evidence tables from the JSON
  mutation_check.py           injects bugs into src/ and runs the tests
src/
  geo.py                      great-circle geometry
  models.py                   ChargingStation, EVVehicle, RouteLeg, TripItinerary (+ invariants)
  afdc_cleaning.py            the data contract as code
  data_loader.py              CSV -> validated ChargingStation objects
  cities.py                   48-city catalog and showcase corridors
  routing_distance.py         circuity road model + optional OSRM client with fallback
  spatial_index.py            custom KD-tree (SpatialStationIndex) and LinearStationIndex
  simulation.py               the one physics simulation every planner reports through
  router.py                   StateSpaceEVRouter and GreedyEVRouter
  oracle.py                   ExhaustiveCorridorOracle (0/1/2-stop brute force)
  trip_planner.py             corridor query + dominance pruning + compare
  corridor_analysis.py        gaps, deserts, single points of failure
  tradeoff.py                 departure-charge sweep and nearby-charger comparison
  charts.py                   Plotly figure builders
  ui.py                       visual identity: stylesheet and HTML builders (highway-sign theme)
  benchmarks.py               measured evidence (CLI)
tests/                        266 tests; see below
```

## What the tests cover

| File | Tests | Focus |
|---|---:|---|
| `test_falsification_contract.py` | 66 | SPEC.md section 4: SoC never below 0%/reserve; router equals the exhaustive ≤2-stop minimum on designed and 40 random corridors |
| `test_discriminating_evals.py` | 16 | Three plausible broken routers must **fail** the contract harness the real router passes |
| `test_vehicle_and_models.py` | 53 | Hand-computed charging-curve math; every class invariant raises `ValueError` |
| `test_data_loader.py` | 34 | Committed snapshot (counts, hash, no duplicates) and each cleaning/imputation rule |
| `test_spatial_index.py` | 21 | KD-tree = linear scan on real data; edge cases; a flat-earth KD-tree is caught |
| `test_router_properties.py` | 21 | Monotonicity properties, connector handling, pruning |
| `test_corridor_and_distance.py` | 17 | Geometry, road model, OSRM fallback (no network), deserts and single points of failure |
| `test_greedy_vs_optimal.py` | 11 | Greedy is strictly slower or stranded, on synthetic and real corridors |
| `test_app_and_charts.py` | 13 | All three app views render headlessly; every chart builds; verdict wording, HTML escaping and theme colours are checked |
| `test_benchmarks.py` | 6 | Benchmark harness and the committed evidence file |
| `test_docs_consistency.py` | 8 | SPEC.md and README.md agree with the code and the JSON evidence |

## Known limitations

See "What the system does *not* guarantee" in [SPEC.md](SPEC.md). The most important: distances are
great-circle × 1.18, not real roads (about 5% average error, 16% worst case against OSRM), so this is a
planning model, not navigation.

On macOS's stock Python 3.9 the optional OSRM feature works through the system `curl` because that
Python's LibreSSL is too old for the OSRM server's TLS; if both fail the app falls back to straight
segments. Map background tiles need internet; routes and stops still draw without it. The app's typeface
(Overpass) loads from Google Fonts and falls back to the system sans-serif when offline.
