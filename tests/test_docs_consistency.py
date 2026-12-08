"""SPEC.md, README.md and AI_LOG.md must agree with the code and the committed evidence."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from src.cities import CITIES
from src.models import PRESET_VEHICLES
from src.routing_distance import DEFAULT_CIRCUITY, DEFAULT_SPEED_MPH
from src.trip_planner import DEFAULT_BUFFER_MILES, DEFAULT_CELL_MILES, DEFAULT_MAX_CANDIDATES

ROOT = Path(__file__).resolve().parent.parent
SPEC = (ROOT / "SPEC.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")
AI_LOG = (ROOT / "AI_LOG.md").read_text(encoding="utf-8")

FALSIFICATION_LINE = (
    "If the optimizer outputs a trip itinerary where the vehicle's simulated state-of-charge drops below 0% on "
    "any leg, or takes longer in total driving-plus-charging time than any feasible 2-stop alternative checked "
    "by exhaustive search on a corridor test graph, the routing contract is broken."
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_required_deliverables_exist() -> None:
    for path in ("SPEC.md", "AI_LOG.md", "README.md", "app.py", "requirements.txt", "scripts/fetch_data.py",
                 "data/us_dc_fast_chargers.csv", "src/benchmarks.py", "tests/test_falsification_contract.py"):
        assert (ROOT / path).is_file(), path


def test_spec_has_the_four_required_sections_and_the_falsification_line() -> None:
    for heading in ("## 1. What the system claims to do", "## 2. Data contract", "## 3. DS&A decision",
                    "## 4. Falsification line"):
        assert heading in SPEC
    assert "does *not* guarantee" in SPEC
    assert FALSIFICATION_LINE in SPEC
    assert SPEC.count(FALSIFICATION_LINE) == 1


def test_spec_evidence_tables_match_the_committed_json() -> None:
    """Every generated number in SPEC.md is exactly what the JSON evidence says."""
    render = _load_script("render_evidence")
    assert render.rendered_spec(SPEC) == SPEC, "run: python scripts/render_evidence.py --write"
    assert "<!-- BENCH-EVIDENCE:START -->\nRun of" in SPEC and "| 15,995 |" in SPEC


def test_spec_prose_constants_match_the_code() -> None:
    assert f"× {DEFAULT_CIRCUITY}" in SPEC and f"constant {DEFAULT_SPEED_MPH:.0f} mph" in SPEC
    assert f"default {DEFAULT_BUFFER_MILES:.0f} miles" in SPEC
    assert f"{DEFAULT_CELL_MILES:.0f}-mile square grid" in SPEC
    assert f"more than {DEFAULT_MAX_CANDIDATES} remain" in SPEC
    assert f"catalog of {len(CITIES)} U.S. cities" in SPEC and f"{len(CITIES)} city-centre coordinates" in SPEC
    assert "One of six presets" in SPEC and len(PRESET_VEHICLES) == 6
    assert "B = 21 buckets" in SPEC


def test_spec_names_only_tests_that_exist() -> None:
    source = (ROOT / "tests" / "test_falsification_contract.py").read_text(encoding="utf-8")
    for name in re.findall(r"`(test_[a-z0-9_]+)`", SPEC):
        assert f"def {name}(" in source, name
    mutation = _load_script("mutation_check")
    assert f"{len(mutation.MUTANTS)} one-line bugs" in SPEC
    assert f"`{len(mutation.MUTANTS)}/{len(mutation.MUTANTS)} mutants killed" in README


def test_readme_lists_every_module_and_only_real_commands() -> None:
    for module in sorted((ROOT / "src").glob("*.py")):
        if module.name != "__init__.py":
            assert module.name in README, f"README layout is missing src/{module.name}"
    for script in sorted((ROOT / "scripts").glob("*.py")):
        assert script.name in README, f"README is missing scripts/{script.name}"
    for path in re.findall(r"python (scripts/[a-z_]+\.py)", README):
        assert (ROOT / path).is_file(), path
    for path in re.findall(r"pytest (tests/[a-z_]+\.py)", README):
        assert (ROOT / path).is_file(), path
    for flag in ("--verify", "--quick", "--update-evidence", "--write"):
        assert flag in README
    assert "streamlit run app.py" in README and "pip install -r requirements.txt" in README


def test_readme_test_counts_match_the_collected_suite(request: pytest.FixtureRequest) -> None:
    """The per-file table and the 'N passed' line in README are the real numbers."""
    counts: dict = {}
    for item in request.session.items:
        counts[Path(str(item.fspath)).name] = counts.get(Path(str(item.fspath)).name, 0) + 1
    all_files = {p.name for p in (ROOT / "tests").glob("test_*.py")}
    if set(counts) != all_files:
        pytest.skip("only meaningful when the whole suite is collected (run plain `pytest`)")
    total = sum(counts.values())
    assert f"`{total} passed`" in README, f"README should say `{total} passed`"
    assert f"{total} tests; see below" in README
    for name, count in counts.items():
        if name == "test_docs_consistency.py":
            continue
        assert re.search(rf"`{re.escape(name)}` \| {count} \|", README), f"README row for {name} should say {count}"


def test_ai_log_has_dated_entries_with_the_required_parts() -> None:
    entries = re.split(r"\n## Entry \d+", AI_LOG)[1:]
    assert len(entries) >= 5
    for entry in entries:
        assert re.search(r"\*\*Date:\*\* \d{4}-\d{2}-\d{2}", entry)
        assert "**What I asked the model to do:**" in entry
        assert "**What I kept, what I changed, and why:**" in entry
        assert "**My notes:**" in entry
        notes = entry.split("**My notes:**", 1)[1]
        for marker in ("DRAFT —", "[VERIFY BEFORE KEEPING]", "[MY OWN VIEW NEEDED]"):
            assert marker not in notes, f"unfinished draft marker {marker!r} left in AI_LOG.md"
    assert "TODO (me)" not in AI_LOG
