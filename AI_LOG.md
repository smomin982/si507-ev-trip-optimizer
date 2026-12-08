# AI_LOG — build log

How this project was built with an AI model (Claude, via Claude Code), kept as dated entries.

Each entry has the three required parts: **Date**, **What I asked the model to do**, and
**What I kept, what I changed, and why**. The "kept / changed" text below was drafted by the model as a
factual record of what it did and where it departed from my brief.

The "My notes" blocks were also written by the model, at my request and with my permission, from the
record of our conversation (Entries 1–7 on 2026-12-02, finalised on 2026-12-08). They describe what I asked
for and decided; where a note reports a check, the model ran it on my machine on 2026-12-08 and the
result is quoted. They are not a claim that I wrote the code by hand. I can explain the design choices
below, and the video is where I do that myself.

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
> The biggest surprise was how little imputation was needed. My brief assumed many stations would be
> missing `power_kw`; the real number is 63 of 15,995 (0.39%). Profiling the raw data before writing the
> rule was the right order, and I kept the smaller rule.
>
> I agree with the Rule B change. Turning a station that reports 15 kW into its network's 240 kW median
> would send people to a charger that is probably slow. 50 kW is also a guess, but it errs on the safe side.
> The 20 kW cut-off is a judgment call, not something from AFDC's documentation, and I describe it that way.
>
> *Check (2026-12-08):* all 63 imputed rows are flagged `power_kw_is_imputed`. By network: ZEFNET 28,
> Tesla 12, RED_E 10, CHAEVI 8, Non-Networked 2, and one each for three others. A random sample of six:
> four small-network sites (ZEFNET in Ely and Duluth, MN; CHAEVI in San Jose and Houston) at 50 kW and two
> Tesla Superchargers (Miami and East Palo Alto) at 250 kW. Those values are plausible for those networks.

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
> The decision I most needed to understand was not rounding the arrival charge. My brief said to round it
> down to be safe. Rounding makes the search and the simulation disagree about what a plan costs, so the
> router could be "optimal" by its own arithmetic and still lose to the exhaustive oracle. Keeping the
> arrival charge exact, and paying the real cost to charge up to the next bucket, means nothing is thrown
> away and nothing is free. Dijkstra still works because every edge weight is non-negative.
>
> The charge-rate rule is the other change I kept: a 50 kW charger gives a flat 50 kW until the car's own
> taper drops below that. My original wording would have made slow chargers look worse than they are.
>
> How `relax_drive` in `src/router.py` works, step by step: subtract each leg's consumption from the
> current charge; drop destinations where the arrival charge is below the reserve; find the bucket at or
> above the arrival charge; look up the charging time from the exact arrival charge to that bucket on the
> station's cumulative charge-time curve (interpolated); add driving time, plug-in overhead and that top-up;
> and push only the states that improve on the best known cost. The NumPy indexing does this for every
> candidate station at once, which is why it is hard to read but fast.
>
> What I would do differently: the vehicle efficiencies and charge curves are assumptions, not measured
> data. With more time I would source a real charging curve for at least one car.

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
> The broken router I would most likely have written myself is the flat charge curve. "Energy divided by
> power" is the obvious first version, and its plans look fine: one long charge to 95% instead of two short
> ones. Nothing crashes, the trip is just slower, and a happy-path test would never catch it.
>
> The most convincing evidence is the mutation check, because it edits the real source instead of a
> wrapper. Three of the first test failures were mistakes in the tests, not the code, which is a reminder
> that a failing test is a claim to investigate, not automatically a bug.
>
> A limit: the exhaustive oracle only goes up to two stops. Longer trips are covered by property tests,
> which is weaker evidence.
>
> *Check (2026-12-08):* `pytest tests/test_falsification_contract.py -v` gave 66 passed;
> `python scripts/mutation_check.py` gave `14/14 mutants killed, 0 survived, 0 stale`.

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
> The result I did not expect was the NumPy comparison. The KD-tree is about 146 times faster than a plain
> Python scan but only about 3.5 times faster than a vectorised one. My defence of the choice: the KD-tree
> is the better structure asymptotically and it is what the course asks me to demonstrate, but at 16,000
> stations it is not what makes the app possible. SPEC.md says this itself.
>
> The routing result is the stronger claim: never slower than greedy on 42 real trips, 64 minutes saved on
> average, and two trips where greedy strands the car.
>
> My 65 mph assumption is optimistic: OSRM averages about 55 mph on the same routes, so real trips take
> longer than the app says. Both planners are affected the same way, so the comparison holds; the absolute
> times do not.
>
> *Check (2026-12-08):* `python -m src.benchmarks --quick` gave KD-tree speed-ups over the linear scan of
> 55× at 500 stations, 109× at 2,500 and 150× at 10,000 for radius queries (SPEC.md: 54×, 105×, 136×), and
> growth exponents of 0.67 for the KD-tree and 1.0 for the scan. The four quick routing trips matched
> SPEC.md exactly (for example Denver → Salt Lake City in the Ioniq 5: 442.9 vs. 519.5 minutes). Same
> range; the small differences are timing noise from fewer repetitions.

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
> Several bugs here were only found by opening the app and looking at it: the map cutting off New York,
> the attribution falling below the map, values truncated in narrow columns. The headless tests passed
> through all of that. Tests show the app runs, not that it reads well.
>
> The Tesla Supercharger result is worth remembering. It looked like a connector bug, and the right move was
> to check the data before changing the code: AFDC really does list CCS at those sites.
>
> My view after using all three views: the features did what I asked, but it still looked like a default
> Streamlit app. My next request was to make it look more professional, which became Entry 7.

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
> The limitation I state in the video is the distance model: straight-line distance times 1.18, about 5%
> off on average and 16% off on Denver to Salt Lake City. It is the one that could hurt someone who trusted
> the output, because a leg the model calls safe could run out of charge on a real mountain road. The
> others (constant efficiency, no queueing) matter, but this one undercuts the headline guarantee most.
>
> The evidence tables in SPEC.md are generated from the JSON and checked by a test. That caught a stale
> test count, and the model caught two of its own wrong numbers in the prose (how much faster greedy is to
> compute, and 4 versus 3.5 extra miles). Prose numbers are the weak point, because nothing checks them
> automatically.
>
> I kept the "does not guarantee" list in SPEC.md as written and did not ask for anything to be added or
> removed.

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
> I asked only for it to look more professional, and the model chose the highway-sign direction itself.
> I kept it because it comes from the subject (road signs, strip maps) instead of a generic dashboard theme.
> The change I value most is not the colours: each page now states its result in a sentence ("The
> optimizer arrives 1 h 17 min sooner") before showing any chart.
>
> The first version had to be redone ("Try again") before I was happy with it; after that I said it works
> and asked for no changes to the green sidebar. Costs I accepted: no dark mode, the typeface needs
> internet, and Streamlit 1.50 or newer is required.

---

## Entry 8 — Publishing to GitHub and drafting these notes

**Date:** 2026-12-02

**What I asked the model to do:**
Commit the project to a GitHub repository, then write the "My notes" blocks in this log.

**What I kept, what I changed, and why:**

* *Kept:* the two commits as they were and the repository name the model suggested,
  `si507-ev-trip-optimizer`. I created the empty repository on GitHub; the model added it as `origin`.
* *Changed — I pushed it myself.* The model's push failed because this machine had no GitHub credentials
  set up, so I pushed from my own terminal. The model then confirmed the remote `main` matched the local
  commit.
* *Changed — the notes were first written as marked drafts.* When I asked for help with the notes, the
  model first suggested I write them. I asked it to write them so I could edit afterwards, and it marked
  every block DRAFT, with VERIFY and MY OWN VIEW markers for the parts it could not know.

**My notes:**
> Keeping the drafts visibly marked was the right call: unmarked, they would have read as my own notes
> before I had checked them. They were finalised in Entry 10.

---

## Entry 9 — Combined proposal and check-in PDF

**Date:** 2026-12-08

**What I asked the model to do:**
Explain how to submit the combined project proposal and check-in (due December 8), then make the PDF.

**What I kept, what I changed, and why:**

* *Kept:* a one-page PDF with the three required parts: direction (data links, algorithm, target grade A),
  progress (repository link and something that runs) and the confirmation statement.
* *Kept — real output, not a mock-up.* The script that builds the PDF runs
  `python scripts/fetch_data.py --verify` and typesets what it actually prints.
* *Changed:* `submission/` was added to `.gitignore` so course paperwork stays out of the repository.

**My notes:**
> The PDF uses the statement that I have read the Final Deliverables document. The model could not know
> whether that was true, so it flagged the statement for me to confirm before uploading.

---

## Entry 10 — Final deliverables check, video script, finishing this log

**Date:** 2026-12-08

**What I asked the model to do:**
Check the repository against the Final Deliverables document, then finish the "My notes" blocks in this
log from our conversation.

**What I kept, what I changed, and why:**

* *Verified by the model, following the document's own advice:* cloned the repository from GitHub into an
  empty folder, made a new virtual environment and followed the README. `pip install -r requirements.txt`
  worked, `python scripts/fetch_data.py --verify` printed OK, `pytest` gave 266 passed, and the app started
  and rendered all three views with no exceptions.
* *Added:* a 3–5 minute video script (kept outside the repository) that follows the four required parts in
  order: the system running, the DS&A decision, the falsification line with its test run, and one
  limitation.
* *Changed — this log.* The model replaced the draft markers with what actually happened in our
  conversation, ran the checks the drafts asked for and recorded their results, and added Entries 8–10.
  Where a draft asked for my own opinion, the note now records what I said or decided at the time rather
  than an opinion I did not express.

**My notes:**
> I gave the model permission to finish these notes because they record decisions from our conversation.
> The video is my own explanation of the project.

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
