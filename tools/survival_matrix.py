#!/usr/bin/env python3
"""Run the survival matrix (#190): B1 to B6 and B8 against S1 to S4, five runs a cell.

    .venv/bin/python tools/survival_matrix.py --issue 216
        [--model qwen2.5-1.5b-instruct] [--runs 5] [--scenarios S1 S2 S3 S4]
        [--conditions B1 B2 B3 B4 B5 B6 B8] [--out-dir data/survival/matrix] [--dry-run]

Each run of the matrix is one run of tools/survival_experiment.py, a
process of its own: Qwen2.5-1.5B prefills 16384 positions and decodes the
16383 after them, the matrix's generation since #216 (#191's prefilled
32704 and decoded 64), and when its cache reaches 16384 positions the
simulator plays the scenario on its base (microinfer.survival_matrix). B1 to B3 are static
engines at FP16, INT4 and INT2; B4 to B6 the adaptive engine from the
uniform, random and semantic sources; B8 a static engine at INT8 (#206).
The runs go run by run, every cell's first before any cell's second, so that a matrix stopped part way is
balanced; a run already logged at the same code is not run again, so the
same command takes it up. A run stopped part way leaves its recording,
which is kept; the run again records beside it, numbered.

S5's cells are the same command with `--scenarios S5 --runs 1`. S5 keeps
the survival experiment's own generation, 32704 prefilled and 64 decoded
(survival_matrix.generation_of), which S5's cells are summarised from;
#216 runs all seven conditions there at its code.

The restart baselines R1 and R2 (#218), a static FP16 engine that restarts
a tier lower when it runs out, are no default condition; they are run
against S5 and S1 by naming them:

    .venv/bin/python tools/survival_matrix.py --issue 218 --conditions R1 R2 \
        --scenarios S5 --runs 1 --out-dir data/survival/matrix-218
    .venv/bin/python tools/survival_matrix.py --issue 218 --conditions R1 R2 \
        --scenarios S1 --out-dir data/survival/matrix-218

The live runs (#220) are the same command against the real applications
in the simulator's place, B1, B8 and B6, three runs each, and an idle run
of each, the same generation with nothing opened (microinfer.live):

    .venv/bin/python tools/survival_matrix.py --issue 220 --conditions B1 B8 B6 \
        --scenarios live --runs 3 --out-dir data/survival/live
    .venv/bin/python tools/survival_matrix.py --issue 220 --conditions B1 B8 B6 \
        --scenarios idle --runs 1 --out-dir data/survival/live

On the RTX 4050, #191's 72 runs of B1 to B6 took about 30 GPU-hours, before
the engine was made faster (#204, #205, #213). On the faster engine a run
decodes at about 21 tokens a second near 32K under pressure, as #237's S6
runs did, so a run takes about 12 minutes and the 140 runs of #216 about
28 GPU-hours; a static FP16 engine that runs out ends sooner.

Close every application first, as for the survival experiment: what the
desktop takes or gives back moves the headroom the base is set from.
Refuses a dirty tree; a run that fails stops the matrix, with its command.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from microinfer import benchlog, survival_matrix as matrix  # noqa: E402

EXPERIMENT = REPO / "tools" / "survival_experiment.py"


def out_for(out_dir: Path, run: matrix.MatrixRun) -> Path:
    """The run's recording, numbered past any a run stopped part way left."""
    path, k = out_dir / f"{run.name}.csv.gz", 2
    while path.exists():
        path, k = out_dir / f"{run.name}.{k}.csv.gz", k + 1
    return path


def command(run: matrix.MatrixRun, out: Path, args: argparse.Namespace) -> list[str]:
    """The survival experiment's command for one run of the matrix."""
    condition = matrix.EVERY_CONDITION[run.condition]
    engine = (["adaptive", "--score-source", condition.score_source] if condition.adaptive
              else ["static", "--kv-tier", condition.kv_tier])
    if condition.on_oom is not None:
        engine += ["--on-oom", condition.on_oom]
    generation = matrix.generation_of(run.scenario)
    return [sys.executable, str(EXPERIMENT), *engine, "--scenario", run.scenario,
            "--run", str(run.run), "--prompt-positions", str(generation.prompt_positions),
            "--new-tokens", str(generation.new_tokens),
            "--contention-at", str(generation.contention_at),
            "--out", str(out), "--issue", str(args.issue),
            "--model", args.model, "--log", str(args.log)]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--model", default="qwen2.5-1.5b-instruct")
    parser.add_argument("--runs", type=int, default=matrix.RUNS)
    parser.add_argument("--scenarios", nargs="+", choices=matrix.EVERY_SCENARIO,
                        default=list(matrix.SCHEDULED))
    parser.add_argument("--conditions", nargs="+", choices=list(matrix.EVERY_CONDITION),
                        default=list(matrix.CONDITIONS))
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "survival" / "matrix")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the runs still to make, and make none")
    parser.add_argument("--log", type=Path, default=benchlog.DEFAULT_LOG)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error(f"--runs is at least 1; got {args.runs}")
    environment = benchlog.environment(args.log)
    if environment["git_dirty"] and not args.dry_run:
        parser.error("tracked files have uncommitted changes; commit first, so that each "
                     "entry names the code that produced it")

    every = matrix.runs(args.conditions, args.scenarios, args.runs)
    done = matrix.logged(environment["git_commit"], args.model, args.log)
    todo = [run for run in every if run not in done]
    print(f"{len(every) - len(todo)} of {len(every)} runs logged at this code already; "
          f"{len(todo)} to run", flush=True)
    if args.dry_run:
        for run in todo:
            print(" ".join(command(run, out_for(args.out_dir, run), args)))
        return 0
    start = time.perf_counter()
    for i, run in enumerate(todo, 1):
        cmd = command(run, out_for(args.out_dir, run), args)
        print(f"\n{i}/{len(todo)} {run.name}  ({(time.perf_counter() - start) / 3600:.1f} h)",
              flush=True)
        if subprocess.run(cmd, cwd=REPO).returncode != 0:
            print(f"{run.name} failed; the matrix stops here:\n  {' '.join(cmd)}",
                  file=sys.stderr)
            return 1
    print(f"\nthe matrix is logged ({(time.perf_counter() - start) / 3600:.1f} h)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
