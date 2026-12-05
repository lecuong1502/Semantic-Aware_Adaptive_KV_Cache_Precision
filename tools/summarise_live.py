#!/usr/bin/env python3
"""Summarise the live runs (#220): the survival experiment against the real applications.

    .venv/bin/python tools/summarise_live.py --issue 220

Reads every "live-survival" entry of the benchmark log, each run's latest,
and pools them by condition (microinfer.live.summarise): how many of a
condition's live runs survived, each run's ending, plans, the memory they
returned and the lowest headroom the recorder saw, and its decode speed in
each span, against its condition's idle run over the same positions. Logs
the summary as a "live-summary" entry naming every run it pooled, and
prints two tables for the paper and the thesis: the runs by condition, and
each span's median slowdown.

Live runs do not repeat exactly; they illustrate the simulator's results
and do not replace them (ADR-0014, amendment #220).

Refuses a dirty tree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from microinfer import benchlog, live  # noqa: E402


def number(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def percent(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--log", type=Path, default=benchlog.DEFAULT_LOG)
    args = parser.parse_args(argv)
    if benchlog.environment(args.log)["git_dirty"]:
        parser.error("tracked files have uncommitted changes; commit first, so that the "
                     "entry names the code that produced it")
    entries = benchlog.read(args.log) if args.log.exists() else []
    if entries:
        benchlog.verify(args.log)  # the hashes the summary names are of the entries as appended
    summary = live.summarise(entries)
    if not summary["entries"]:
        parser.error("the log has no live run to summarise")
    benchlog.append(live.SUMMARY_KIND, model=None, context_length=None, precision_tiers=None,
                    config={"issue": args.issue}, results=summary, log=args.log)

    print("| Condition | Survived | Endings (positions) | Plans | Returned (MiB) "
          "| Lowest headroom (MiB) | Decode tok/s, live / idle |")
    print("|---|---|---|---|---|---|---|")
    for condition, c in summary["conditions"].items():
        runs = c["live"]
        endings = ", ".join(f"{r['ending']['state']} {r['ending']['positions']}" for r in runs)
        decode = ", ".join(number(r["decode"] and r["decode"]["tokens_per_s"]) for r in runs)
        idle = c["idle_decode"] and c["idle_decode"]["tokens_per_s"]
        print(f"| {condition} | {c['survived']}/{c['runs']} | {endings or '-'} "
              f"| {', '.join(str(r['plans']) for r in runs) or '-'} "
              f"| {', '.join(number(r['returned_mib'], 0) for r in runs) or '-'} "
              f"| {', '.join(number(r['lowest_headroom_mib'], 0) for r in runs) or '-'} "
              f"| {decode or '-'} / {number(idle)} |")

    labels = list(dict.fromkeys(label for c in summary["conditions"].values()
                                for label in c["slowdown"]))
    print("\nMedian slowdown of the decode in each span, against the idle run's over "
          "the same positions")
    print("| Condition | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for condition, c in summary["conditions"].items():
        print(f"| {condition} | "
              + " | ".join(percent(c["slowdown"].get(label)) for label in labels) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
