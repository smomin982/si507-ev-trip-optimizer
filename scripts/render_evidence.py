#!/usr/bin/env python3
"""Render the measured-evidence tables in SPEC.md from the committed JSON files.

SPEC.md contains two generated blocks, delimited by HTML comments:

    <!-- DATA-EVIDENCE:START --> ... <!-- DATA-EVIDENCE:END -->        (from data/dataset_metadata.json)
    <!-- BENCH-EVIDENCE:START --> ... <!-- BENCH-EVIDENCE:END -->      (from data/benchmark_results.json)

Every number in those blocks is copied from the JSON by this script, never
typed by hand. ``tests/test_docs_consistency.py`` fails if SPEC.md and the
JSON disagree.

    python scripts/render_evidence.py            # print both blocks
    python scripts/render_evidence.py --write    # rewrite the blocks inside SPEC.md
    python scripts/render_evidence.py --check    # exit 1 if SPEC.md is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC = REPO_ROOT / "SPEC.md"
METADATA = REPO_ROOT / "data" / "dataset_metadata.json"
BENCH = REPO_ROOT / "data" / "benchmark_results.json"
CIRCUITY = REPO_ROOT / "data" / "circuity_validation.json"


def _num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "NO"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def render_data_block() -> str:
    m = json.loads(METADATA.read_text(encoding="utf-8"))
    c = json.loads(CIRCUITY.read_text(encoding="utf-8"))
    n = m["clean_records"]
    lines: List[str] = []
    lines.append(f"Snapshot fetched **{m['fetched_at_utc']}** from `{m['api_url']}` ({m['fetched_from']}).")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("|---|---|")
    lines.append(f"| Raw records returned by the API | {m['raw_records']:,} |")
    for rule, count in m["dropped"].items():
        lines.append(f"| Dropped: `{rule}` | {count:,} |")
    lines.append(f"| **Clean records committed** | **{n:,}** |")
    lines.append(f"| States (48 contiguous + DC) | {m['states']} |")
    lines.append(f"| Charging networks | {m['networks']} |")
    lines.append(f"| `power_kw` imputed | {m['imputed_count']} ({m['imputed_pct']}%) |")
    for rule, count in m["imputed_by_rule"].items():
        lines.append(f"| – via `{rule}` | {count} |")
    lines.append(f"| CSV SHA-256 | `{m['csv_sha256']}` |")
    lines.append("")
    lines.append("Network medians actually used by Rule A in this snapshot: "
                 + ", ".join(f"{net} = {kw:g} kW" for net, kw in m["network_median_kw_used"].items()) + ".")
    lines.append("")
    lines.append("| Power tier | Stations | Share |")
    lines.append("|---|---|---|")
    for tier, count in m["power_tiers"].items():
        lines.append(f"| {tier} | {count:,} | {100 * count / n:.1f}% |")
    lines.append("")
    lines.append(
        f"Road-model calibration ({c['pairs']} OSRM routes, {c['generated_at_utc'][:10]}): measured circuity mean "
        f"**{c['circuity_mean']}**, median {c['circuity_median']}, range {c['circuity_min']}–{c['circuity_max']}; "
        f"OSRM average speed {c['speed_mean_mph']} mph. With the model's ×{c['model_circuity']} factor the distance "
        f"error is {c['model_distance_abs_error_mean_pct']}% on average and {c['model_distance_abs_error_max_pct']}% "
        f"at worst."
    )
    return "\n".join(lines)


def render_bench_block() -> str:
    r = json.loads(BENCH.read_text(encoding="utf-8"))
    env = r["environment"]
    sp, rt, pr, sc = r["spatial_index"], r["routing"], r["pruning"], r["router_scaling"]
    lines: List[str] = []
    lines.append(
        f"Run of `python -m src.benchmarks --update-evidence` at **{r['generated_at_utc']}** on Python "
        f"{env['python']}, NumPy {env['numpy']}, `{env['machine']}` ({env['platform']}), over all "
        f"**{r['dataset_stations']:,}** committed stations. Timings are best-of-{sp['repeats_best_of']} wall-clock."
    )
    lines.append("")
    lines.append(f"**(a) Spatial index** — {sp['radius_queries']} radius queries ({sp['radius_miles']:g} mi) and "
                 f"{sp['corridor_queries']} corridor queries ({sp['buffer_miles']:g} mi buffer) per size; "
                 "microseconds per query.")
    lines.append("")
    lines.append("| N | KD build (ms) | Radius: KD-tree | Radius: linear scan | Radius: NumPy linear | KD speed-up | "
                 "Corridor: KD-tree | Corridor: linear scan | KD speed-up | Same results |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for row in sp["rows"]:
        lines.append(
            f"| {row['n']:,} | {row['kd_build_ms']:.2f} | {row['radius_kd_us']:.1f} | {row['radius_linear_us']:,.1f} | "
            f"{row['radius_numpy_linear_us']:.1f} | {row['radius_speedup']:.1f}× | {row['corridor_kd_us']:,.1f} | "
            f"{row['corridor_linear_us']:,.1f} | {row['corridor_speedup']:.1f}× | {_num(row['results_identical'])} |"
        )
    g = sp["growth_exponent"]
    lines.append("")
    lines.append(
        f"Fitted growth exponents (slope of log time vs log N): radius — KD-tree **{g['radius_kd']}**, linear scan "
        f"**{g['radius_linear']}**; corridor — KD-tree **{g['corridor_kd']}**, linear scan **{g['corridor_linear']}**."
    )
    lines.append("")
    s = rt["summary"]
    lines.append(
        f"**(b) Routing** — {s['trips']} trips ({len({x['corridor'] for x in rt['rows']})} corridors × "
        f"{len({x['vehicle'] for x in rt['rows']})} vehicles), start {s['start_soc_pct']:g}%, reserve "
        f"{s['min_reserve_soc_pct']:g}%, both algorithms on the same candidates. Times in minutes."
    )
    lines.append("")
    lines.append(f"- State-Space Dijkstra found a route on **{s['optimal_feasible']}** of {s['trips']} trips; greedy on "
                 f"**{s['greedy_feasible']}**.")
    lines.append(f"- Greedy stranded the car on **{s['greedy_stranded_where_optimal_succeeds']}** trips the optimizer "
                 f"completed; the optimizer was slower than greedy on **{s['optimal_slower_than_greedy']}**.")
    lines.append(f"- Time saved where both finish: mean **{s['mean_saved_min']}**, median {s['median_saved_min']}, "
                 f"max {s['max_saved_min']}; against the stronger trimmed-final-charge greedy, mean "
                 f"{s['mean_saved_vs_trimmed_min']}.")
    lines.append(f"- Slowest optimizer solve: **{s['max_optimal_runtime_ms']} ms**.")
    lines.append("")
    lines.append("| Corridor | Vehicle | Candidates | Optimal | Stops | Solve (ms) | Greedy | Saved | Greedy+trim | Saved |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rt["rows"]:
        greedy = _num(row["greedy_min"]) if row["greedy_feasible"] else "**stranded**"
        trim = _num(row["greedy_trim_min"]) if row["greedy_trim_feasible"] else "**stranded**"
        optimal = _num(row["optimal_min"]) if row["optimal_feasible"] else "no route"
        lines.append(
            f"| {row['corridor'].replace(' -> ', ' → ')} | {row['vehicle'].split(' (')[0]} | {row['candidates']} | "
            f"{optimal} | {_num(row['optimal_stops'])} | {row['optimal_runtime_ms']:.1f} | {greedy} | "
            f"{_num(row['saved_vs_greedy_min'])} | {trim} | {_num(row['saved_vs_greedy_trim_min'])} |"
        )
    lines.append("")
    lines.append(f"**(c) Cost of dominance pruning** — {len({(x['corridor'], x['vehicle']) for x in pr['rows']})} trips, "
                 f"{pr['buffer_miles']:g}-mile buffer; cell 0 = no pruning.")
    lines.append("")
    lines.append("| Grid cell (mi) | Mean candidates | Mean solve (ms) | Max solve (ms) | Mean extra trip time (min) | Max extra (min) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for cell, v in pr["by_cell"].items():
        lines.append(f"| {float(cell):g} | {v['mean_candidates']:.1f} | {v['mean_runtime_ms']:.1f} | "
                     f"{v['max_runtime_ms']:.1f} | {v['mean_extra_min']:.2f} | {v['max_extra_min']:.2f} |")
    lines.append("")
    lines.append(f"**(d) Router scaling** — {sc['corridor'].replace(' -> ', ' → ')}, {sc['vehicle']}.")
    lines.append("")
    lines.append("| Candidates N | States N·B | States settled | Solve (ms) |")
    lines.append("|---:|---:|---:|---:|")
    for row in sc["by_candidates"]:
        lines.append(f"| {row['candidates']} | {row['states']:,} | {row['nodes_expanded']:,} | {row['runtime_ms']:.1f} |")
    lines.append("")
    lines.append(f"Fitted runtime growth exponent in N: **{sc['runtime_growth_exponent_in_n']}**.")
    lines.append("")
    lines.append("| SoC step | Buckets B | States settled | Solve (ms) | Trip time (min) |")
    lines.append("|---:|---:|---:|---:|---:|")
    for row in sc["by_soc_step"]:
        lines.append(f"| {row['soc_step_pct']:g}% | {row['buckets']} | {row['nodes_expanded']:,} | "
                     f"{row['runtime_ms']:.1f} | {_num(row['total_min'])} |")
    return "\n".join(lines)


BLOCKS = {"DATA-EVIDENCE": render_data_block, "BENCH-EVIDENCE": render_bench_block}


def replace_block(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if start not in text or end not in text:
        raise ValueError(f"SPEC.md is missing the {name} markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def rendered_spec(text: Optional[str] = None) -> str:
    text = SPEC.read_text(encoding="utf-8") if text is None else text
    for name, render in BLOCKS.items():
        text = replace_block(text, name, render())
    return text


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="rewrite the generated blocks in SPEC.md")
    parser.add_argument("--check", action="store_true", help="exit 1 if SPEC.md differs from the JSON evidence")
    args = parser.parse_args(argv)
    if args.write or args.check:
        current = SPEC.read_text(encoding="utf-8")
        updated = rendered_spec(current)
        if args.check:
            if current != updated:
                print("SPEC.md is out of date with the JSON evidence. Run: python scripts/render_evidence.py --write")
                return 1
            print("SPEC.md matches data/dataset_metadata.json and data/benchmark_results.json.")
            return 0
        SPEC.write_text(updated, encoding="utf-8")
        print("Updated the generated blocks in SPEC.md.")
        return 0
    for name, render in BLOCKS.items():
        print(f"<!-- {name}:START -->\n{render()}\n<!-- {name}:END -->\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
