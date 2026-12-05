#!/usr/bin/env python3
"""The survival experiment (#108): Milestone 2's closing measurement.

    .venv/bin/python tools/survival_experiment.py static --out data/survival/static.csv.gz \\
        --issue 108
    .venv/bin/python tools/survival_experiment.py adaptive --out data/survival/adaptive.csv.gz \\
        --issue 108
        [--model qwen2.5-1.5b-instruct] [--prompt-positions 32704] [--new-tokens 64]
        [--contention-at 16384] [--shortfall 256] [--score-source semantic]
        [--pulse SECONDS] [--kv-tier FP16|INT8|INT4|INT2] [--scenario S1|S2|S3|S4|S5] [--run N]
        [--pressure-chunk-seconds SECONDS] [--on-oom restart|spill]
        [--scenario live|idle [--hold SECONDS] [--gap SECONDS]]

Qwen2.5-1.5B prefills a prompt and decodes to 32K positions, its cache at
FP16, with its pressure monitor on (microinfer.survival.run). When the cache
reaches --contention-at positions, the contention simulator, a process of
its own, takes what leaves the engine --shortfall MiB short of its full
cache, and keeps it to the end, as most of RQ1's spikes kept theirs; the
generation waits at that position until the simulator has taken it. The
recorder records the device throughout.

- `static` holds every page at FP16 and does not adapt: it runs out of
  memory before its cache is full, and the OutOfMemory is logged with the
  position it reached.
- `adaptive` downgrades on the monitor's YELLOW and RED, and on an
  allocation that fails (#105, #107), from --score-source's scores: it is
  to finish, every token decoded. Every plan is logged with the memory its
  cache returned, what the driver saw the engine's process give back, and
  whether the two agree to a granule, and how long it took. Every pressure
  event is logged with how long it waited for the step boundary at which
  the engine drained it: under pressure, prefill chunks are sized to keep
  that short (#135).

With `--pulse SECONDS`, an adaptive run's simulator gives its memory back
that long after it took it, and the generation goes on (#155): pressure
passes, and after the cooldown the upgrades restore the pages from their
shadows. The run is one "pulse-release" entry, with what its recovery comes
to (survival.recovery): the time from the end of pressure to every page back
at FP16, the effective bits over time, and any downgrade and upgrade thrash.
For #155, a prompt of 30720 positions and 2048 new tokens leave minutes of
steps after the pulse for the upgrades. The upgrades come a batch a step,
so the restore takes as long as its steps: on the RTX 4050, 1.5B's restore
took about 540 s, its prefill chunks up to 40 s each near 30K positions,
and the run about 73 min, most of it 2048 tokens decoded at 1.8 s each
after every page was back at FP16; 64 new tokens would end it within a
minute of the restore.

The rule, not a number, sets what the simulator takes, so that the two runs
face the same contention whatever else the desktop holds. Each run is one
"survival" entry in the benchmark log, with the sha256 of the trace, the
simulator's schedule and events, the engine's pressure events
(.pressure.jsonl), and its timeline (.timeline.jsonl), every step's
effective bits and pages below FP16. What its cache held over time, the
effective bits and the share of the time at FP16, is logged with it
(survival.held, #207).

With `--scenario S1` to `S4` (#190), the simulator plays that scenario of
the survival matrix in place of S5's step, the run's seed --run
(microinfer.survival_matrix): when the cache reaches --contention-at
positions, a base that leaves the scenario's headroom, and the scenario's
schedule on it, until the generation ends. `static` runs at --kv-tier,
B1 to B3, or B8 at INT8 (#206); `adaptive` at FP16 from --score-source, B4
to B6. Every entry names its condition, scenario and run, and the monitor's
detection scored against the trace, as RQ2 scored it; a static engine's
headroom below FP16 is counted as an FP16 engine's, so that every condition
faces the same bytes taken. tools/survival_matrix.py runs the matrix.

With `--response offload` (#217), an adaptive engine from semantic scores
offloads, for each plan's bytes, the pages the plan would downgrade most to
pinned host memory instead (Engine.kv_response), and reads them there at
FP16 to the end: B10, run against S5. Nothing is lost, and each step after
reads the offloaded pages across PCIe; its plans are logged as the
downgrades' are, and its timeline with them. No upgrade brings a page back,
so it takes no --pulse:

    .venv/bin/python tools/survival_experiment.py adaptive --response offload \
        --out data/survival/offload-s5.csv.gz --issue 217

With `--on-oom` (#218), a static FP16 engine answers an allocation that
fails without adapting, and goes on: `restart` keeps its token ids, frees
the cache and prefills them again a tier lower, R1; `spill` copies the cache
to host memory, frees it and re-admits it a tier lower, R2. The tier is
INT8 if the whole generation fits there in what the driver has free once
the cache is freed, else INT4, and a failure after it goes lower again, to
INT4 and no further (Engine.kv_on_oom). Each restart is logged with its
stall, the time from the failure to the next step, which the adaptive
engine's plan application is set against (survival.restarts); every run
logs the longest time between two steps after the take:

    .venv/bin/python tools/survival_experiment.py static --on-oom restart \
        --out data/survival/restart-s5.csv.gz --issue 218

With `--scenario live` (#220), the contention is the real applications in
the simulator's place (microinfer.live): when the cache reaches
--contention-at positions, RQ1's driver opens a browser with 1, 5 and 10
tabs, YouTube at 2160p, the WebGL page and VLC playing a 2160p video, each
span --hold seconds and --gap apart, and keeps them all open until the
generation ends, when it closes them. The recorder labels each span in the
run's trace. `--scenario idle` is the same run with nothing opened, the
decode speed a live run's is set against. Either is one "live-survival"
entry, logged apart from the matrix, with its clock, its decoded positions
against seconds from the take, its spans on it, and the lowest headroom
the recorder saw; tools/survival_matrix.py runs them with
`--scenarios live` and `--scenarios idle`, and tools/summarise_live.py
summarises them. The driver needs the desktop: run it in the session the
owner is logged in to.

Close every application first: what the desktop takes or gives back during
a run moves the shortfall. A 32K run takes tens of minutes. Refuses a dirty
tree, and an --out that exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from microinfer import Engine, benchlog, controller, live, monitor, recorder, replay  # noqa: E402
from microinfer import scenario as rq1_scenario  # noqa: E402
from microinfer import survival  # noqa: E402
from microinfer import survival_matrix as matrix  # noqa: E402
from microinfer.footprint import MIB  # noqa: E402
from microinfer.score_sources import RUNTIME_SOURCES  # noqa: E402

SEED = 108


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("engine", choices=("static", "adaptive"))
    parser.add_argument("--out", type=Path, required=True, help="the recorder's trace")
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--model", default="qwen2.5-1.5b-instruct")
    parser.add_argument("--prompt-positions", type=int, default=32704)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--contention-at", type=int, default=16384,
                        help="the cache's positions when the simulator takes memory")
    parser.add_argument("--shortfall", type=float, default=None,
                        help="MiB the engine is left short of its full FP16 cache, S5's; "
                             "256 by default")
    parser.add_argument("--score-source", choices=RUNTIME_SOURCES, default="semantic",
                        help="where an adaptive engine's plans take their scores (#104)")
    parser.add_argument("--pulse", type=float, default=None, metavar="SECONDS",
                        help="give the memory back this long after it was taken (#155); "
                             "adaptive only")
    parser.add_argument("--response", choices=Engine.KV_RESPONSES, default="downgrade",
                        help="what an adaptive engine does with a plan's pages: downgrade "
                             "them, or offload them to host memory (#217), B10")
    parser.add_argument("--on-oom", choices=[r for r in Engine.KV_ON_OOM if r], default=None,
                        help="what a static FP16 engine does when an allocation fails: "
                             "restart a tier lower, R1, or spill and re-admit there, R2 "
                             "(#218); by default it runs out, B1")
    parser.add_argument("--kv-tier", choices=("FP16", "INT8", "INT4", "INT2"), default="FP16",
                        help="a static engine's cache tier: B1, B8, B2 or B3 (#190, #206)")
    parser.add_argument("--scenario", choices=matrix.EVERY_SCENARIO, default="S5",
                        help="the contention: S5's step, or a scenario of the matrix (#190)")
    parser.add_argument("--run", type=int, default=0,
                        help="the run of its cell, the scenario's seed")
    parser.add_argument("--pressure-chunk-seconds", type=float, default=None,
                        help="the time a prefill chunk is sized to under pressure (#135); "
                             "the engine's default unless given. A large one, 1000, keeps "
                             "chunks of 512 under pressure too, as before #135, which "
                             "#214's reaction is set against")
    parser.add_argument("--hold", type=float, default=None,
                        help="a live run's seconds a span (#220), RQ1's by default")
    parser.add_argument("--gap", type=float, default=None,
                        help="a live run's seconds between spans, RQ1's by default")
    parser.add_argument("--log", type=Path, default=benchlog.DEFAULT_LOG)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists; a run does not overwrite a recording")
    adaptive = args.engine == "adaptive"
    if args.pulse is not None and not adaptive:
        parser.error("a pulse is released for the upgrades of an adaptive engine")
    if adaptive and args.kv_tier != "FP16":
        parser.error("an adaptive engine's cache starts at FP16")
    if args.on_oom is not None and (adaptive or args.kv_tier != "FP16"):
        parser.error("R1 and R2 are a static FP16 engine that restarts when it runs out")
    offloads = args.response == "offload"
    if offloads and (not adaptive or args.pulse is not None or args.scenario != "S5"
                     or args.score_source != "semantic"):
        parser.error("offload is B10: an adaptive engine from semantic scores, against S5, "
                     "with no pulse, since no page it offloads comes back")
    scheduled = args.scenario in matrix.SCHEDULED
    if scheduled and (args.shortfall is not None or args.pulse is not None):
        parser.error(f"{args.scenario} plays its own schedule: --shortfall and --pulse are S5's")
    is_live = args.scenario in (matrix.LIVE, matrix.IDLE)
    if is_live and (args.shortfall is not None or args.pulse is not None
                    or args.on_oom is not None):
        parser.error("a live run's contention is the applications: --shortfall, --pulse and "
                     "--on-oom are the simulator's runs'")
    if args.scenario != matrix.LIVE and (args.hold is not None or args.gap is not None):
        parser.error("--hold and --gap time a live run's spans; this run opens nothing")
    shortfall = (None if scheduled or is_live
                 else 256.0 if args.shortfall is None else args.shortfall)
    condition = (matrix.OFFLOADING if offloads
                 else matrix.condition_of(args.kv_tier, adaptive, args.score_source,
                                          args.on_oom))
    if benchlog.environment(args.log)["git_dirty"]:
        parser.error("tracked files have uncommitted changes; commit first, so that the "
                     "entry names the code that produced it")
    args.out.parent.mkdir(parents=True, exist_ok=True)  # before minutes of loading

    # The simulator's context is taken as it starts, after the headroom the
    # take is set from has been read: measured once, before the engine loads.
    # A live run starts no simulator.
    context_bytes = 0 if is_live else replay.simulator_context_bytes(args.out.parent)
    timing = rq1_scenario.Timing(**{k: v for k, v in (("hold_s", args.hold),
                                                      ("gap_s", args.gap)) if v is not None})
    if is_live:
        video = rq1_scenario.fetch_video() if args.scenario == matrix.LIVE else None
        desktop = rq1_scenario.Desktop("chrome", video)
        apps = live.Apps(args.out, desktop, args.scenario, timing)
        live_rule = {"actions": live.actions(args.scenario),
                     "labels": [s.label for s in apps.spans],
                     "hold_s": timing.hold_s, "gap_s": timing.gap_s, "browser": "chrome",
                     "video": None if video is None else video.name,
                     "video_zip_sha256": None if video is None else rq1_scenario.VIDEO_SHA256}
        contention = {"apps": apps}
    elif scheduled:
        rq1 = matrix.Rq1.read(args.log)
        scenario = matrix.SCENARIOS[args.scenario]
        scenario_schedule = scenario.schedule(args.run, rq1)
        leave = scenario.leave_bytes(args.run, rq1)

        def on_base(headroom: int):
            base = matrix.base_bytes(headroom, leave_bytes=leave,
                                     simulator_context_bytes=context_bytes)
            return matrix.raised(scenario_schedule, base)

        contention = {"schedule": on_base}
    else:
        contention = {"shortfall_bytes": int(shortfall * MIB), "pulse_s": args.pulse}
    chunk_seconds = ({} if args.pressure_chunk_seconds is None
                     else {"pressure_chunk_seconds": args.pressure_chunk_seconds})
    engine = Engine(REPO / "models" / args.model, kv_tier=args.kv_tier, kv_adaptive=adaptive,
                    kv_score_source=args.score_source, kv_response=args.response,
                    kv_on_oom=args.on_oom, **chunk_seconds)
    engine.load_weights()
    prompt = np.random.default_rng(SEED).integers(
        1000, engine.config.vocab_size - 1000, args.prompt_positions).astype(np.int32)
    result = survival.run(engine, prompt, args.new_tokens, contention_at=args.contention_at,
                          out=args.out, simulator_context_bytes=context_bytes, **contention)

    pressure = recorder.companion(args.out, ".pressure.jsonl")
    pressure.write_text("".join(
        json.dumps({**asdict(r.event), "positions_held": r.positions_held,
                    "drained_ns": r.drained_ns}) + "\n" for r in result.pressure_events))
    # Every run's timeline, what its cache held step by step (#155, #207).
    timeline = recorder.companion(args.out, ".timeline.jsonl")
    timeline.write_text("".join(json.dumps(step._asdict()) + "\n" for step in result.timeline))
    files = replay.files(args.out) + [pressure, timeline]
    if is_live:
        log_path = rq1_scenario.log_path(args.out)
        log_path.write_text(json.dumps({"config": live_rule, "spans": apps.log,
                                        "error": apps.error}, indent=1) + "\n")
        files += [recorder.labels_path(args.out), log_path]
    context = args.prompt_positions + args.new_tokens - 1
    config = {"issue": args.issue, "engine": args.engine, "condition": condition,
              "kv_tier": args.kv_tier, "scenario": args.scenario, "run": args.run,
              "score_source": args.score_source if adaptive else None,
              "response": args.response if adaptive else None,
              "on_oom": args.on_oom,
              "prompt_positions": args.prompt_positions, "new_tokens": args.new_tokens,
              "prompt_seed": SEED, "prefill_chunk": engine.prefill_chunk,
              "contention_at": args.contention_at, "shortfall_mib": shortfall,
              "pressure_chunk_seconds": engine.pressure_chunk_seconds if adaptive else None,
              "contention_rule": (
                  "when the cache reaches contention_at, the real applications of RQ1's "
                  "scenario are opened, a span each, and kept open until the generation "
                  "ends; nothing is simulated" if args.scenario == matrix.LIVE else
                  "the same generation with nothing opened, the idle run a live run's "
                  "decode is set against" if is_live else
                  "when the cache reaches contention_at, the simulator takes a base that "
                  "leaves the scenario's headroom, as an FP16 engine would have it, and "
                  "plays the scenario's schedule on it until the generation ends"
                  if scheduled else
                  "the simulator takes what leaves the engine the shortfall short of its "
                  "full FP16 cache, from the headroom, as an FP16 engine would have it, when "
                  "the cache reaches contention_at, and keeps it to the end"
                  + ("" if args.pulse is None else ", or for pulse_s, and then gives it back")),
              "scenario_rule": matrix.describe(args.scenario, args.run, rq1) if scheduled
              else None,
              "live_rule": live_rule if is_live else None,
              "pulse_s": args.pulse,
              "upgrade_cooldown_seconds": engine.kv_upgrade_cooldown_seconds,
              "upgrade_margin_mib": controller.DEFAULT_UPGRADE_MARGIN_BYTES / MIB,
              "simulator_context_bytes": None if is_live else context_bytes,
              "poll_s": monitor.POLL_S,
              "thresholds": asdict(monitor.DEFAULT),
              "files": {f.name: benchlog.file_sha256(f) for f in files if f.exists()}}
    results = {**result.summary, "contention_position": result.contention_position,
               "headroom_at_contention_mib": result.headroom_bytes / MIB,
               "taken_mib": result.taken_bytes / MIB,
               "held": survival.held(result.timeline),
               "restarts": survival.restarts(engine.restarts, result.timeline),
               "longest_step_s": survival.longest_step(result.timeline,
                                                       result.took_at_seconds),
               "pressure_events": len(result.pressure_events),
               "pressure_levels": [r.event.level.value for r in result.pressure_events],
               "pressure": survival.waits(result.pressure_events, engine.plans),
               "detection": survival.detection(args.out,
                                               [r.event for r in result.pressure_events],
                                               monitor.DEFAULT, result.started_ns)}
    if scheduled:
        played_s = (result.timeline[-1].t - result.took_at_seconds if result.timeline
                    else 0.0)
        # What the base left, as an FP16 engine would have it: less than the
        # scenario asks only for headroom already below it (base_bytes).
        headroom = survival.as_fp16(engine.config, result.headroom_bytes,
                                    positions=result.contention_position, kv_tier=args.kv_tier)
        results["schedule"] = {"base_mib": result.taken_bytes / MIB,
                               "leave_mib": leave / MIB,
                               "left_mib": (headroom - context_bytes - result.taken_bytes) / MIB,
                               "peak_mib": result.schedule.peak_bytes / MIB,
                               "points": len(result.schedule.points),
                               "duration_s": result.schedule.duration_s, "played_s": played_s,
                               "cut": played_s < result.schedule.duration_s}
    if is_live:
        _, samples = recorder.read(args.out)
        results["lowest_headroom_mib"] = int(samples["free_bytes"].min()) / MIB
        results["live"] = {"clock": live.clock(result.timeline, result.took_at_seconds),
                           "spans": apps.spans_since(result.took_at_seconds),
                           "error": apps.error}
    if args.pulse is not None:
        results["recovery"] = survival.recovery(
            result, engine.plans, cooldown_seconds=engine.kv_upgrade_cooldown_seconds)
    # An adaptive cache ends mixed, page by page; its plans say how.
    kind = (matrix.LIVE_KIND if is_live
            else "survival" if args.pulse is None else "pulse-release")
    benchlog.append(kind,
                    model=args.model, context_length=context,
                    precision_tiers=None if adaptive else {args.kv_tier: 1.0}, config=config,
                    results=results, log=args.log)
    print(json.dumps({"condition": condition, "scenario": args.scenario, "run": args.run,
                      "survived": result.summary["survived"],
                      "ending": result.summary["ending"], "taken_mib": result.taken_bytes / MIB,
                      "restarts": [(r["to_tier"], r["stall_s"]) for r in results["restarts"]],
                      "longest_step_s": results["longest_step_s"],
                      **result.summary["totals"], **({} if args.pulse is None else {
                          "recovery": results["recovery"]})}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
