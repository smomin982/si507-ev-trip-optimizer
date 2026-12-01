#!/usr/bin/env python3
"""Mutation check: inject real bugs into ``src/`` and confirm ``pytest`` notices.

The discriminating tests in ``tests/test_discriminating_evals.py`` wrap the
router with wrong physics. This script goes one step further and edits the
shipped source: for each mutant it copies the repository to a temporary
directory, applies one small, plausible bug, runs the test suite there, and
reports whether at least one test failed ("killed") or none did ("SURVIVED").

A surviving mutant is a hole in the test suite. Nothing in the working tree is
modified.

    python scripts/mutation_check.py            # all mutants (~2 minutes)
    python scripts/mutation_check.py --list     # show the mutants
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, NamedTuple, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


class Mutant(NamedTuple):
    name: str
    file: str
    original: str
    mutated: str
    why: str


MUTANTS: List[Mutant] = [
    Mutant(
        "router-forgets-plug-in-overhead",
        "src/router.py",
        "new_cost = cost + drive_row[ok] + overhead + top_up",
        "new_cost = cost + drive_row[ok] + top_up",
        "stops look free, so the planner over-stops and its cost label disagrees with the simulation",
    ),
    Mutant(
        "router-forgets-top-up-cost",
        "src/router.py",
        "top_up = np.maximum(cum_grid[w, bucket] - cum_arrive, 0.0)",
        "top_up = np.zeros(len(w))",
        "rounding the arrival SoC up to a bucket becomes free energy",
    ),
    Mutant(
        "router-ignores-reserve",
        "src/router.py",
        "floor = reserve - SOC_EPS\n\n        direct_miles",
        "floor = -5.0\n\n        direct_miles",
        "legs may arrive below the reserve / below 0%",
    ),
    Mutant(
        "router-charge-edge-priced-at-first-bucket",
        "src/router.py",
        "charged = cost + step_cost[v][k]",
        "charged = cost + step_cost[v][0]",
        "every 5% step costs the same, i.e. the taper is ignored",
    ),
    Mutant(
        "vehicle-ignores-station-power-cap",
        "src/models.py",
        "            rate_kw = min(self.max_charge_kw * frac, station_power_kw)\n            minutes += energy_kwh / rate_kw * 60.0",
        "            rate_kw = self.max_charge_kw * frac\n            minutes += energy_kwh / rate_kw * 60.0",
        "a 50 kW charger charges as fast as a 350 kW one",
    ),
    Mutant(
        "vehicle-flat-charge-curve",
        "src/models.py",
        "            rate_kw = min(self.max_charge_kw * frac, station_power_kw)\n            minutes += energy_kwh / rate_kw * 60.0",
        "            rate_kw = min(self.max_charge_kw, station_power_kw)\n            minutes += energy_kwh / rate_kw * 60.0",
        "no taper above 60%",
    ),
    Mutant(
        "simulation-skips-reserve-check",
        "src/simulation.py",
        "        if arrive < min_reserve_soc_pct - SOC_EPS:",
        "        if arrive < -1e9:",
        "infeasible plans are reported as feasible",
    ),
    Mutant(
        "kdtree-flat-earth-longitude-box",
        "src/spatial_index.py",
        "        dlon = lon_halfwidth_deg(lat, radius_miles) + _BOX_PAD_DEG\n        positions",
        "        dlon = dlat\n        positions",
        "radius queries silently miss stations to the east/west",
    ),
    Mutant(
        "kdtree-corridor-box-forgets-buffer",
        "src/spatial_index.py",
        "        pad_miles = buffer_miles + _CORRIDOR_BULGE_MILES",
        "        pad_miles = 0.5 * buffer_miles",
        "corridor queries miss stations near the edge of the buffer",
    ),
    Mutant(
        "kdtree-nearest-prunes-too-eagerly",
        "src/spatial_index.py",
        "            stack.append((max(bound, gap * (1.0 - 1e-12)), far))",
        "            stack.append((max(bound, gap * 3.0), far))",
        "nearest-neighbour search skips subtrees that hold closer stations",
    ),
    Mutant(
        "geo-segment-distance-uses-infinite-line",
        "src/geo.py",
        "        if after_a >= 0.0 and before_b >= 0.0:",
        "        if True:",
        "stations beyond the endpoints count as inside the corridor",
    ),
    Mutant(
        "cleaning-keeps-planned-stations",
        "src/afdc_cleaning.py",
        '    if record.get("status_code") != "E":\n        return "not_available_status"',
        '    if record.get("status_code") not in ("E", "P", "T"):\n        return "not_available_status"',
        "planned / unavailable stations leak into the dataset",
    ),
    Mutant(
        "cleaning-imputes-low-power-with-network-median",
        "src/afdc_cleaning.py",
        "            if published_low_power(record):",
        "            if False:",
        "Rule B is skipped: a 10 kW unit is upgraded to its network's median",
    ),
    Mutant(
        "oracle-skips-two-stop-plans",
        "src/oracle.py",
        "yield from extend(origin.lat, origin.lon, float(start_soc_pct), 0.0, (), self.max_stops)",
        "yield from extend(origin.lat, origin.lon, float(start_soc_pct), 0.0, (), min(1, self.max_stops))",
        "the ground truth itself becomes too weak (tests must notice the oracle is broken)",
    ),
]


def run_mutant(mutant: Mutant, python: str) -> Optional[bool]:
    """Return True if killed, False if survived, None if the mutant no longer applies."""
    source = (REPO_ROOT / mutant.file).read_text(encoding="utf-8")
    if source.count(mutant.original) != 1:
        return None
    with tempfile.TemporaryDirectory(prefix="mutant_") as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(
            REPO_ROOT, work,
            ignore=shutil.ignore_patterns(".venv", "venv", ".git", "__pycache__", ".pytest_cache", "*.pyc"),
        )
        (work / mutant.file).write_text(source.replace(mutant.original, mutant.mutated), encoding="utf-8")
        completed = subprocess.run(
            [python, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
            cwd=work, capture_output=True, text=True,
        )
        return completed.returncode != 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inject bugs into src/ and confirm the tests fail.")
    parser.add_argument("--list", action="store_true", help="list mutants and exit")
    args = parser.parse_args(argv)
    if args.list:
        for m in MUTANTS:
            print(f"{m.name:<48} {m.file:<24} {m.why}")
        return 0
    killed = survived = stale = 0
    for mutant in MUTANTS:
        result = run_mutant(mutant, sys.executable)
        if result is None:
            stale += 1
            status = "STALE (source changed; update this mutant)"
        elif result:
            killed += 1
            status = "killed"
        else:
            survived += 1
            status = "SURVIVED"
        print(f"{mutant.name:<48} {status}", flush=True)
    print(f"\n{killed}/{len(MUTANTS)} mutants killed, {survived} survived, {stale} stale")
    return 0 if survived == 0 and stale == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
