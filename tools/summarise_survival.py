#!/usr/bin/env python3
"""Summarise the survival matrix for RQ2 (#191).

    .venv/bin/python tools/summarise_survival.py --issue 191
    .venv/bin/python tools/summarise_survival.py --issue 216 --this-code

Reads every "survival" and "pulse-release" entry of the benchmark log and
pools them by cell, condition and scenario (microinfer.survival_summary):
S1 to S4 the matrix's runs, three a cell in #191 and five in #216, S5 and
S6 the survival experiment's one. Logs the summary as a "survival-summary" entry naming
every run it pooled, and prints the survival table, each rate with its Wilson
95% interval, and the reaction table, B6's stages by scenario, for the
thesis.

It prints the held table too (#207, ADR-0014's amendment): each cell's
effective bits over time and share of the time at FP16, and its
session-level quality, continuation KL and top-1 by the amendment's rule,
from the latest "continuation-summary" entry; and each static tier's
perplexity beside them. A static cell logged before its runs' timelines
holds its tier by construction (*); an adaptive one is not measured (-)
until its runs log a timeline, #216's. A KL marked >= is a lower bound:
some of the time was below the lowest bits measured, and its top-1,
marked <=, an upper bound.

The restart baselines R1 and R2 (#218), and B10 (#217), get their rows
where they were run; the stall table gives each cell's restarts, the tiers
they went to, their stalls from the failure to the next step, and the
longest time between two steps after the take, for every run that logged it.

With --this-code, only the runs logged at this code are pooled (#216, which
runs every cell again on one commit): S5's and S6's first run then that
code's, and a matrix cell its five.

Refuses a dirty tree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from microinfer import ModelConfig, benchlog, controller  # noqa: E402
from microinfer import survival_matrix as matrix, survival_summary  # noqa: E402
from microinfer.model import tier_page_bytes  # noqa: E402


def tier_bits(model: str) -> dict[str, float]:
    """Each tier's effective bits on `model`, its page's bytes over FP16's."""
    page = tier_page_bytes(ModelConfig.from_card(model))
    return {tier: 16 * b / page[0] for tier, b in zip(controller.TIERS, page)}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--model", default=survival_summary.MODEL)
    parser.add_argument("--this-code", action="store_true",
                        help="pool only the runs logged at this code (#216)")
    parser.add_argument("--log", type=Path, default=benchlog.DEFAULT_LOG)
    args = parser.parse_args(argv)
    environment = benchlog.environment(args.log)
    if environment["git_dirty"]:
        parser.error("tracked files have uncommitted changes; commit first, so that the "
                     "entry names the code that produced it")
    benchlog.verify(args.log)  # the hashes the summary names are of the entries as appended
    entries = benchlog.read(args.log)
    if args.this_code:
        entries = survival_summary.at_code(
            entries, benchlog.same_code_as(environment["git_commit"], args.log))
    summary = survival_summary.summarise(entries, args.model, tier_bits=tier_bits(args.model))
    if not summary["entries"]:
        parser.error("the log has no survival run to summarise"
                     + (" at this code" if args.this_code else ""))
    config = {"issue": args.issue}
    if args.this_code:
        config["this_code"] = True
    benchlog.append(survival_summary.SUMMARY_KIND, model=args.model, context_length=None,
                    precision_tiers=None, config=config, results=summary, log=args.log)

    # The matrix's conditions, then those run beside it where they were run.
    named = {c for cells in summary["survival"].values() for c in cells}
    conditions = [*matrix.CONDITIONS, *(c for c in (*matrix.RESTARTS, matrix.OFFLOADING)
                                        if c in named)]
    print("| Condition | " + " | ".join(survival_summary.TABLE_SCENARIOS) + " |")
    print("|---|" + "---|" * len(survival_summary.TABLE_SCENARIOS))
    for condition in conditions:
        cells = [summary["survival"].get(s, {}).get(condition)
                 for s in survival_summary.TABLE_SCENARIOS]
        print(f"| {condition} | " + " | ".join(rate_cell(c) for c in cells) + " |")

    print("\n| Scenario | Detection | Wait for a step | Planning | Application "
          "| Target met | Runs |")
    print("|---|---|---|---|---|---|---|")
    for scenario, r in summary["reaction"].items():
        print(f"| {scenario} | {spread_cell(r['detection_ms'])} | {spread_cell(r['wait_ms'])} "
              f"| {spread_cell(r['planning_ms'])} | {spread_cell(r['applying_ms'])} "
              f"| {r['target_met']}/{r['plans']} | {len(r['entries'])} |")

    held = summary["held"]
    columns = [s for s in (*survival_summary.TABLE_SCENARIOS, survival_summary.POOLED)
               if s in held]
    perplexity = summary["perplexity"]
    print("\nEffective bits over time, share at FP16 (measured/runs)")
    print("| Condition | " + " | ".join(columns) + " |")
    print("|---|" + "---|" * len(columns))
    for condition in conditions:
        print(f"| {condition} | " + " | ".join(
            bits_cell(held[s].get(condition)) for s in columns) + " |")
    print(f"\nSession KL from FP16, top-1 (continuation, {summary['quality_source']}); "
          "perplexity of the static tiers")
    print("| Condition | " + " | ".join(columns) + " | Perplexity |")
    print("|---|" + "---|" * (len(columns) + 1))
    for condition in conditions:
        ppl = perplexity.get(condition)
        print(f"| {condition} | " + " | ".join(
            quality_cell(held[s].get(condition)) for s in columns)
            + f" | {'-' if ppl is None else f'{ppl:.3f}'} |")

    print("\nStalls: restarts (runs restarted/runs), the tiers gone to, the stall from "
          "the failure to the next step and the longest step after the take, "
          "median / max in s")
    print("| Scenario | Condition | Restarts | Tiers | Stall | Longest step |")
    print("|---|---|---|---|---|---|")
    for scenario, by_condition in summary["stalls"].items():
        for condition, c in by_condition.items():
            print(f"| {scenario} | {condition} | {c['restarts']} "
                  f"({c['runs_restarted']}/{c['runs']}) | "
                  + (", ".join(f"{t} {n}" for t, n in c["to_tiers"].items()) or "-")
                  + f" | {seconds_cell(c['stall_s'])} | {seconds_cell(c['longest_step_s'])} |")
    return 0


def seconds_cell(spread: dict | None) -> str:
    """Seconds' median / max, and how many."""
    return "-" if spread is None else (
        f"{spread['median']:.2f} / {spread['max']:.2f} (n={spread['n']})")


def bits_cell(cell: dict | None) -> str:
    """A cell's effective bits and FP16 share, * if by construction."""
    if cell is None or cell["effective_bits"] is None:
        return "-" if cell is None else f"- (0/{cell['runs']})"
    mark = "*" if cell["by_construction"] else ""
    return (f"{cell['effective_bits']:.3f}{mark}, {100 * cell['fp16_fraction']:.0f}% "
            f"({cell['measured']}/{cell['runs']})")


def quality_cell(cell: dict | None) -> str:
    """A cell's session KL and top-1, >= if the KL is a lower bound."""
    if cell is None or cell["kl"] is None:
        return "-"
    low, high = (">=", "<=") if cell["kl_lower_bound"] else ("", "")
    return f"{low}{cell['kl']:.2g}, {high}{100 * cell['top1']:.1f}%"


def rate_cell(cell: dict | None) -> str:
    """A cell's rate, its runs and its Wilson interval, in %."""
    if cell is None:
        return "-"
    low, high = (round(100 * b) for b in cell["wilson_95"])
    return (f"{100 * cell['rate']:.0f} ({cell['survived']}/{cell['runs']}) "
            f"[{low}, {high}]")


def spread_cell(spread: dict | None) -> str:
    """A stage's median / P90 in ms, and how many."""
    return "-" if spread is None else (
        f"{spread['median']:.1f} / {spread['p90']:.1f} (n={spread['n']})")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
