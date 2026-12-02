# AI_LOG — build log

How this project was built with an AI model (Claude, via Claude Code), kept as dated entries.

Each entry has the three required parts: **Date**, **What I asked the model to do**, and
**What I kept, what I changed, and why**. The "kept / changed" text below was drafted by the model as a
factual record of what it did and where it departed from my brief.

> **✍️ TODO (me):** every block marked "My notes" is empty on purpose. Before submitting, read the entry,
> check the claims against the code, and write in my own words what I agree with, what I would change,
> and what I learned. Add a new entry (copy the template at the bottom) after every further iteration.

---

## Entry 1 — Project scaffold and real data pipeline

**Date:** 2026-12-01

**What I asked the model to do:**
Build the whole project from a written brief: an EV trip optimizer for the SI 507 capstone with seven
required deliverables (`SPEC.md`, `AI_LOG.md`, `tests/`, `src/`, a Streamlit app, committed real data with
a fetch script, `README.md`). First step: scaffold the repo, fetch public, available U.S. DC fast chargers
from the AFDC API at `developer.nlr.gov`, clean them and commit the snapshot.

**What I kept, what I changed, and why:**

* *Kept:* one national request with `limit=all` worked on `DEMO_KEY` (16,069 raw records, ~70 MB), so
  per-state batching is only a fallback in `scripts/fetch_data.py`. The rate limit on this host turned out
  to be 10 requests/hour, lower than expected.
* *Kept:* the bounding-box, status, access and de-duplication rules from the brief. Only the bounding box
  actually removed anything (74 stations in Alaska and Hawaii); the API had already applied the others.
* *Changed — imputation is much smaller than the brief assumed.* The brief expected many stations with no
  `power_kw`. The model profiled the raw data first: only 43 of 15,995 have none, and 20 more publish an
  impossible value under 20 kW. So the rule became two cases (network median, or a conservative 50 kW),
  0.39% of stations in total.
* *Changed — Rule B was made conservative after a first version.* The model's first rule replaced the
  implausibly low values with the network median, which turned a station reporting 15 kW into a 240 kW
  one. It reconsidered and switched those to the 50 kW default, on the grounds that the publisher had
  signalled a slow unit.
* *Added beyond the brief:* per-connector power columns (`power_kw_ccs`, `power_kw_nacs`,
  `power_kw_chademo`). One site can be 350 kW on CCS and 50 kW on CHAdeMO; without this a Nissan Leaf
  would be routed as if it could draw 350 kW.
* *Added:* `--verify` (offline SHA-256 and schema check) so graders can confirm the committed file is the
  one the script wrote. A second live fetch 31 minutes later produced a byte-identical CSV.

**My notes:**
> ✍️ TODO — Do I agree with 20 kW as the "implausible" cut-off? Did I spot-check a few imputed stations?

---

## Entry 2 — Domain models, KD-tree, and the routing algorithms

**Date:** 2026-12-01

**What I asked the model to do:**
Implement the core modules with invariants in docstrings and `__post_init__`: `ChargingStation`,
`EVVehicle` (non-linear charge curve), a custom KD-tree with a brute-force baseline, `StateSpaceEVRouter`
(Dijkstra over `(node, soc_bucket)`), `GreedyEVRouter`, `ExhaustiveCorridorOracle`, `TripItinerary`.

**What I kept, what I changed, and why:**

* *Kept:* the overall design — state `(station, SoC bucket)`, 5% buckets, `heapq`, corridor pruning with
  the KD-tree, greedy and exhaustive-oracle baselines.
* *Changed — arrival SoC is not rounded down.* The brief said to round the arrival SoC down to a bucket.
  The model argued that rounding makes the search's cost disagree with a continuous simulation, so the
  router could be "optimal" in its own model yet beaten by the exhaustive oracle. Instead arrival SoC is
  kept exact and the car "tops up" to the next bucket at the exactly computed cost. Result: Dijkstra's
  label equals the simulated trip time to ~1e-12 minutes, and the router matches the oracle exactly.
* *Changed — how station power caps charging.* The brief's wording allowed `min(vehicle, station) ×
  curve`. The model used `min(vehicle × curve, station)`: a 50 kW charger delivers a flat 50 kW until the
  car's own taper drops below that. This is closer to real behaviour and matters for slow chargers.
* *Changed — "piecewise-linear" curve.* The curve is step bands of constant power (as in the brief's own
  example), which makes SoC-versus-time piecewise linear and the time integral exact.
* *Changed — one simulation for everyone.* All three planners return a plan (stops + departure SoCs) and
  `src/simulation.py` produces the itinerary, so no planner reports its own optimistic numbers.
* *Added:* a sixth vehicle (Nissan Leaf, CHAdeMO) because the sparse CHAdeMO network is where greedy
  routing actually strands a car on real data; a `trim_final_charge` option for greedy so the comparison
  is not only against a naive baseline.
* *Performance:* drive-edge relaxation is vectorised with NumPy per settled state. Every real corridor
  solves in under 40 ms; even with no pruning at all the worst case measured was about 0.65 s.

**My notes:**
> ✍️ TODO — Can I explain in my own words why exact arrival SoC + paid top-up keeps Dijkstra optimal?
> Can I walk through `relax_drive` line by line?

---

## Entry 3 — Tests, discriminating evals, and the mutation check

**Date:** 2026-12-01

**What I asked the model to do:**
Write an offline `pytest` suite that goes beyond happy paths: a falsification test tied to the SPEC line,
broken-router wrappers that must fail a contract harness, KD-tree-equals-brute-force on real data, vehicle
math, invariants, greedy-vs-optimal regressions, and data-loader checks.

**What I kept, what I changed, and why:**

* *Kept:* all six requested test files and the three broken routers (distance-only, flat charge curve,
  nearest-bucket rounding with no buffer). Each is the real search fed one wrong piece of physics.
* *Added — an independent replay.* `tests/helpers.py::replay_plan` recomputes time and SoC without calling
  the simulator or router, so tests check claims against a second implementation.
* *Added — mutation check.* `scripts/mutation_check.py` injects 14 one-line bugs into the real source in a
  temporary copy and runs the suite. All 14 are caught. This is stronger evidence than the wrappers alone
  because it tests the shipped code.
* *Added:* 40 seeded random corridors against the oracle, with a guard test that fails if the random suite
  ever becomes vacuous; property tests (more charge, more stations, finer grid, faster chargers never make
  the optimal trip slower).
* *Fixed along the way (model's own mistakes, caught by running the tests):* three wrong expectations in
  the tests themselves — a hand-arithmetic slip in a charging-time check, an assumption that a corridor had
  1-stop plans when it only has 2-stop plans, and a Rivian range assumption. In each case the source was
  right and the test was corrected, with a comment explaining the real numbers.
* *Network safety:* a fixture blocks socket connections for every test.

**My notes:**
> ✍️ TODO — Run `pytest tests/test_falsification_contract.py -v` myself. Which broken router would I have
> been most likely to write by accident?

---

## Entry 4 — Benchmarks and what the numbers actually say

**Date:** 2026-12-01

**What I asked the model to do:**
Build `src/benchmarks.py` to produce real timing and optimality evidence on the committed dataset: KD-tree
vs. linear scan across N = 500 … 10,000, and State-Space Dijkstra vs. greedy on five or more real corridors.

**What I kept, what I changed, and why:**

* *Kept:* the requested sizes plus the full 15,995; seven corridors × six vehicles = 42 trips.
* *Result:* the optimizer is never slower than greedy; mean saving 64 minutes where both finish; greedy
  strands the car on 2 trips the optimizer completes.
* *Added — a less flattering baseline.* The model also timed a NumPy-vectorised linear scan. The custom
  KD-tree is ~146× faster than the pure-Python scan but only ~3.5× faster than the vectorised one. SPEC.md
  says so plainly: at 16,000 stations a vectorised scan would have been adequate.
* *Added — cost of pruning.* Measured rather than asserted: 10-mile grid pruning costs at most 4.2 minutes
  of trip time on the tested trips and makes the solve about 10× faster — and is not strictly needed.
* *Changed — circuity and speed are reported, not just asserted.* `scripts/validate_circuity.py` measured
  24 real OSRM routes: mean circuity 1.156 (the brief's 1.18 is slightly conservative, kept), worst case
  1.41 (Denver → Salt Lake City). OSRM's average speed is 55 mph, slower than the 65 mph assumption; that
  is listed as a limitation rather than tuned away.
* *Changed:* `python -m src.benchmarks` does not overwrite the committed evidence unless
  `--update-evidence` is passed, and `scripts/render_evidence.py` writes SPEC.md's tables from the JSON so
  the document cannot drift from the measurements (a test enforces this).

**My notes:**
> ✍️ TODO — Re-run the benchmarks on my own machine and compare the speed-ups. Am I comfortable defending
> the KD-tree choice given the NumPy result?

---

## Entry 5 — Streamlit app

**Date:** 2026-12-01

**What I asked the model to do:**
Build a three-mode Streamlit app: trip optimizer (optimal vs. greedy with map, KPI cards, SoC sawtooth,
itinerary), charger-desert / corridor-resilience analyzer, and a stop trade-off + benchmark lab.

**What I kept, what I changed, and why:**

* *Kept:* the three modes and every listed element. Mode 2 uses the KD-tree corridor query; Mode 3A
  re-runs the Dijkstra router for each departure SoC; Mode 3B can run the index benchmark live.
* *Changed:* figures are built in `src/charts.py` (no Streamlit import) so they can be tested; the app is
  smoke-tested headlessly with `streamlit.testing`.
* *Found by looking at the running app, then fixed:* (1) the map zoom formula cut New York off the edge;
  (2) Streamlit does not load the map library's stylesheet, so the attribution text fell below the map —
  a few CSS rules restore it; (3) a theme setting forced a light page while charts used dark colours;
  (4) a cache key that would have reused one trip's trade-off sweep for another trip; (5) KPI values were
  truncated in narrow columns.
* *Not done / caveats:* the chart colours come from a pre-validated reference palette, but its validator
  script could not be run on this machine (Node is not installed). Map background tiles need internet.
  Something that looked like a bug — Tesla Superchargers offered to a CCS car — is real: AFDC lists a CCS
  connector at 321 Tesla sites.

**My notes:**
> ✍️ TODO — Click through all three modes. What would I change in the layout for the video?

---

## Entry 6 — Documentation and self-audit

**Date:** 2026-12-01

**What I asked the model to do:**
Write `SPEC.md`, `README.md` and this log so that every number and command matches the code, then verify
the README commands in a fresh copy of the repository.

**What I kept, what I changed, and why:**

* *Kept:* SPEC.md's four required sections and the falsification sentence from my brief, word for word.
* *Changed:* the model checked its own prose against the JSON and corrected one claim it had misstated
  (how much faster greedy is to *compute*: about 100×, not 30×).
* *Verified by the model in a clean copy of the repo with a brand-new virtual environment:*
  `pip install -r requirements.txt`, `python scripts/fetch_data.py --verify` (OK), `pytest` (261 passed),
  `pytest tests/test_falsification_contract.py -v` (66 passed), `python -m src.benchmarks --quick`,
  `python scripts/render_evidence.py --check` (SPEC.md matches the JSON), and
  `python scripts/mutation_check.py` in the working copy (14/14 mutants killed). The app was opened in a
  browser and all three modes were exercised in light and dark themes.
* *Changed:* removed a `-q` default from `pytest.ini` that silently cancelled `-v`, so the live
  falsification run prints each test name.
* *Not verified:* the app on Windows or on Python newer than 3.9; behaviour with no internet at all for
  map tiles (routes and stops are drawn by the app, the background comes from a tile server).

**My notes:**
> ✍️ TODO — Read SPEC.md section 1 "does not guarantee". Which limitation will I state in the video?

---

## Entry 7 — Visual redesign of the app

**Date:** 2026-12-02

**What I asked the model to do:**
The app worked but looked like default Streamlit. I asked for it to look more professional.

**What I kept, what I changed, and why:**

* *Direction the model chose:* take the look from the subject rather than a generic dashboard skin. The
  sidebar is styled as a U.S. highway guide sign (white on sign green, white inset border, yellow accent)
  and the whole app is set in Overpass, the open-source descendant of the Highway Gothic road-sign
  typeface. The main area is plain "paper" with ruled sections instead of boxed cards.
* *Changed — the result is stated in a sentence.* The row of KPI tiles was replaced by a verdict
  ("The optimizer arrives 1 h 17 min sooner", plus why), a strip map showing both plans' stops by mile
  marker, and one ruled comparison table. The other two views open with a verdict sentence as well.
* *Changed — one fixed light theme* in `.streamlit/config.toml`, so charts and page chrome always agree.
  This removed the earlier light/dark mismatch. Emoji and "1 · 2 · 3" numbering were removed from titles.
* *Added:* `src/ui.py` (stylesheet and HTML builders, no Streamlit import, all dynamic text HTML-escaped)
  with tests for the verdict wording, escaping, and that the stylesheet and theme file use the same colours.
* *Fixed along the way:* Streamlit's font setting accepts no fallback after a font URL (the first attempt
  rendered serif), so the system sans-serif fallback is declared in CSS; replaced the deprecated
  `use_container_width` argument; and corrected a number I had rounded wrongly in SPEC.md and in the video
  script — the optimizer drives **3.5** miles further on Denver → Salt Lake City, not 4.
* *Trade-offs:* the app no longer follows the system dark mode, and the typeface needs internet (it falls
  back to the system sans-serif offline). Streamlit 1.50 or newer is now required for the theme options.

**My notes:**
> ✍️ TODO — Does the highway-sign look fit how I want to present this? Anything to tone down?

---

## Template for the next entry

```
## Entry N — <short title>

**Date:** YYYY-MM-DD

**What I asked the model to do:**
…

**What I kept, what I changed, and why:**
* Kept: …
* Changed: …
* Rejected: …

**My notes:**
> …
```
