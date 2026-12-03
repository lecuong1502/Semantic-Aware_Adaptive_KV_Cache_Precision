#!/usr/bin/env python3
"""Prefill and decode throughput, measured and logged separately (#15).

    .venv/bin/python tools/throughput.py --model qwen2.5-0.5b-instruct --lengths 512 2048 8192
    .venv/bin/python tools/throughput.py --model qwen2.5-1.5b-instruct --lengths 32768 --repeat 1
    .venv/bin/python tools/throughput.py --kv-tier INT4 ...
    .venv/bin/python tools/throughput.py --monitor --lengths 512 --repeat 10
    .venv/bin/python tools/throughput.py --monitor --scorer --lengths 512 --repeat 10
    .venv/bin/python tools/throughput.py --monitor --scorer --score-every 1 ...
    .venv/bin/python tools/throughput.py --model qwen2.5-1.5b-instruct --lengths 8192 32768 \
        --conditions no-plan semantic-70 semantic-80 offload-70 offload-80 --repeat 5

They are two different regimes, so they are two entries per length:
- **Prefill** runs many positions through each projection at once and is
  bound by compute. It is reported as prompt tokens per second, for a prompt
  of each length, prefilled in chunks of the engine's prefill_chunk, and
  timed with the one greedy choice after it.
- **Decode** runs one position per step and reads every weight each time,
  so it is bound by memory bandwidth. It is reported as generated tokens per
  second, after a prompt of each length, since each step's attention reads
  the whole cache. Each of --repeat runs times its steps themselves, each
  from the report of the token before (#214): the median run is the figure,
  and every run's rate is logged beside it. Before #214 a run's steps were
  timed as a generation less its prefill, which at 32K, once prefill took
  seconds and the steps one, left the steps' time in a prefill's noise.

Each prefill entry also records the peak footprint, which is how a 32K-token
prompt on the 1.5B model is shown to fit on a 6 GiB card. Prompts are
random token ids: throughput depends on length, not content. Refuses a dirty
tree, as the checkpoint recorder does.

--monitor measures what the VRAM pressure monitor costs decoding (#62)
instead: decode throughput with the engine's monitor running and without,
--repeat times each, interleaved and in alternating order so that drift
falls on both alike, and each decoded token's time, P50 and P99 over every
run of each (#187). It logs one "monitor-overhead" entry per length, with
both distributions and whether the difference of their means is within
noise: no more than twice its standard error, sqrt(s_on^2/n + s_off^2/n).
A transition also reads the own/others split, which the timed runs may never
see, so the entry carries that read's own cost, timed apart.

--monitor --scorer measures the monitor and the importance scorer (#99,
#100) together the same way: decode with both on against both off. With
the scorer on, every R-th decode step, --score-every (the engine's default
unless given), writes each page's attention mass and folds it into the
scores on the device. It logs "monitor-scorer-overhead" entries.

--conditions measures decode after a controlled plan instead (#217): for
each length, a prompt prefilled and SCORED_STEPS tokens decoded on an
adaptive, scoring engine, so that the scorer has scored its pages, and a
snapshot taken; then, for each RQ3 condition named (rq3.condition), --repeat
runs, each from the snapshot, the condition's plan applied, downgrades,
eviction or offload, and DECODE_STEPS tokens decoded after it, timed step by
step as decode is. One "decode-throughput" entry a length and condition,
with the plan, the tiers' shares, offloaded pages among them, and the GPU's
PCIe link, which an offloaded page is read across: what offload's
exactness costs in time, against what a downgrade costs in quality. Every
condition decodes with the scorer on, after SCORED_STEPS tokens, so its
rates are compared with each other, within one run of --conditions, and
not with plain decode's, whose cache does not adapt and whose context is
SCORED_STEPS shorter.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from microinfer import Engine, _microinfer, benchlog, monitor, nvml, rq3  # noqa: E402
from microinfer.engine import DECODING  # noqa: E402
from microinfer.contention import percentiles, spread  # noqa: E402

SEED = 15
DECODE_STEPS = 32
#: How many times the monitor's own/others split is read to time one.
SPLIT_READS = 50
#: The tokens decoded before a controlled plan, so that the scorer, every
#: Engine.DEFAULT_SCORE_EVERY steps, has scored the pages (#217).
SCORED_STEPS = 16


def timed(fn, repeat: int, warmup: int) -> float:
    """Median wall time of `repeat` calls, after `warmup` untimed ones:
    cuBLAS loads kernels for a new GEMM shape on first use. A 32K-token
    prefill takes minutes, against milliseconds of loading, so long lengths
    are measured without one."""
    for _ in range(warmup):
        fn()
    return statistics.median(seconds(fn) for _ in range(repeat))


def seconds(fn) -> float:
    """The wall time of one call."""
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def first_token(engine: Engine, prompt: np.ndarray):
    """Prefill `prompt` and choose one token: what a decode timing subtracts."""
    return lambda: engine.generate(prompt, 1, stop_at_eos=False)


def with_steps(engine: Engine, prompt: np.ndarray, report=None):
    """The same, and DECODE_STEPS more tokens decoded, each reported to
    `report` as generate reports them, if given."""
    return lambda: engine.generate(prompt, DECODE_STEPS + 1, stop_at_eos=False, report=report)


def decode_runs(engine: Engine, prompt: np.ndarray, repeat: int, warmup: int) -> dict:
    """`repeat` runs of DECODE_STEPS decoded tokens after `prompt`, after
    `warmup` untimed ones: each run's rate over the steps it timed, and the
    median run's."""
    for _ in range(warmup):
        with_steps(engine, prompt)()
    rates, timed = [], []
    for _ in range(repeat):
        token_s: list[float] = []
        with_steps(engine, prompt, step_clock(token_s))()
        rates.append(len(token_s) / sum(token_s))
        timed.append(len(token_s))
    # "seconds" was a generation less its prefill before #214; a run's steps'
    # own time is in its rate, so it is not given.
    return {"prompt_tokens": len(prompt), "steps": DECODE_STEPS, "steps_timed": timed,
            "tokens_per_second": statistics.median(rates), "runs_tokens_per_second": rates}


def step_clock(token_s: list[float], now=time.perf_counter):
    """A report for generate that appends to `token_s` each decoded token's
    time, from the report of the token before it. The first decoded token's
    has none: the last prefill chunk's report comes before the prefill's own
    greedy choice and the decoding workspace, which are not a step's."""
    last = None

    def report(phase: str, positions: int, token: int | None) -> None:
        nonlocal last
        if phase != DECODING:
            return
        t = now()
        if last is not None:
            token_s.append(t - last)
        last = t
    return report


def decode_prompt(engine: Engine, ids: np.ndarray) -> np.ndarray:
    """`ids`, shortened if it must be so that DECODE_STEPS more stay inside
    the model's context window."""
    return ids[: min(len(ids), engine.config.context_window - DECODE_STEPS)]


def decode_rate(engine: Engine, prompt: np.ndarray,
                token_s: list[float] | None = None) -> float:
    """Decode tokens per second after `prompt`, from one timing of each;
    each decoded token's time appended to `token_s`, if given (step_clock)."""
    report = None if token_s is None else step_clock(token_s)
    decoding = seconds(with_steps(engine, prompt, report)) - seconds(first_token(engine, prompt))
    return DECODE_STEPS / max(decoding, 1e-9)


def plan_condition(name: str) -> rq3.Condition:
    """The RQ3 condition `name`, if a run can start from a snapshot of an
    adaptive, scoring cache and plan from what it holds: the cache with
    nothing moved, a runtime source's plan, an eviction or an offload."""
    cond = rq3.condition(name)
    if not rq3.shares_turn_1(cond) or cond.source == "zipcache":
        raise ValueError(f"{name} does not plan from a snapshot of an adaptive, scoring cache")
    return cond


def scored_snapshot(engine: Engine, prompt: np.ndarray):
    """A snapshot of a cache holding `prompt` and SCORED_STEPS tokens
    decoded after it, at FP16, scored."""
    with rq3.set_for(engine, rq3.NO_PLAN), engine.conversation(for_snapshot=True) as chat:
        chat.turn(prompt, SCORED_STEPS, stop_at_eos=False)
        return chat.snapshot()


def after_plan(engine: Engine, snapshot, cond: rq3.Condition, repeat: int,
               warmup: int) -> dict:
    """`repeat` runs, after `warmup` untimed ones, each from `snapshot`,
    `cond`'s plan applied and DECODE_STEPS tokens decoded after it, each
    step timed from the token before's report: each run's rate, the median
    run's, the last run's plan, its effective bits and its tiers' shares
    over every page of positions."""
    rates, steps_timed = [], []
    for i in range(warmup + repeat):
        token_s: list[float] = []
        with rq3.set_for(engine, cond), engine.conversation(start=snapshot) as chat:
            planned = rq3.plan_at(chat, cond, seed=0)
            chat.turn(np.empty(0, dtype=np.int32), DECODE_STEPS + 1, stop_at_eos=False,
                      report=step_clock(token_s))
        if i >= warmup:
            rates.append(len(token_s) / sum(token_s))
            steps_timed.append(len(token_s))
    return {"prompt_tokens": snapshot.length, "steps": DECODE_STEPS, "steps_timed": steps_timed,
            "tokens_per_second": statistics.median(rates), "runs_tokens_per_second": rates,
            "plan": rq3.plan_summary(planned.record), "effective_bits": planned.bits,
            "tier_shares": rq3.tier_shares(planned.tiers)}


def log_after_plans(engine: Engine, ids: np.ndarray, args, method: dict) -> None:
    """For one prompt, each of --conditions' decode after its plan, logged."""
    window = engine.config.context_window - SCORED_STEPS - DECODE_STEPS
    prompt = ids[:min(len(ids), window)]
    snapshot = scored_snapshot(engine, prompt)
    link = nvml.pcie_link()
    for name in args.conditions:
        cond = plan_condition(name)
        decode = after_plan(engine, snapshot, cond, args.repeat, args.warmup)
        print(f"decode  after {len(prompt):6}, {name:12}: "
              f"{decode['tokens_per_second']:7.1f} tok/s, runs "
              + " ".join(f"{r:.1f}" for r in decode["runs_tokens_per_second"]), flush=True)
        benchlog.append("decode-throughput", model=args.model,
                        # What the cache holds after: the snapshot's
                        # positions, its last chosen token, and the steps.
                        context_length=snapshot.length + 1 + DECODE_STEPS,
                        precision_tiers=decode["tier_shares"],
                        config={**method, "steps": DECODE_STEPS, "scored_steps": SCORED_STEPS,
                                "condition": asdict(cond), "issue": args.issue,
                                "pcie_link": link,
                                "timed": "each step from the token before's report, the "
                                         "first step left out; the median run"},
                        results=decode, log=args.log)


def monitor_overhead(engine: Engine, prompt: np.ndarray, repeat: int, warmup: int,
                     scorer: bool = False, score_every: int | None = None) -> dict:
    """Decode throughput with the pressure monitor on and off, `repeat`
    times each, interleaved, the order alternating; with `scorer`, the
    importance scorer on and off with it, scoring every `score_every`-th
    step, the engine's default if None."""
    before = engine.kv_score_every
    if score_every is not None:
        engine.kv_score_every = score_every
    for _ in range(warmup):
        decode_rate(engine, prompt)
    rates: dict[bool, list[float]] = {False: [], True: []}
    token_s: dict[bool, list[float]] = {False: [], True: []}
    events, errors = 0, []
    for r in range(repeat):
        for on in ((False, True) if r % 2 == 0 else (True, False)):
            if on:
                engine.start_monitor()
                engine.kv_scoring = scorer
            try:
                rates[on].append(decode_rate(engine, prompt, token_s[on]))
            finally:
                engine.stop_monitor()
                engine.kv_scoring = False
            if on:
                events += len(engine.pressure_events)
                if engine.monitor_error is not None:
                    errors.append(str(engine.monitor_error))

    def summary(values: list[float]) -> dict:
        return {"runs": values, "mean": statistics.mean(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0}

    engine.kv_score_every = before
    off, on = summary(rates[False]), summary(rates[True])
    noise = 2 * (off["stdev"] ** 2 / repeat + on["stdev"] ** 2 / repeat) ** 0.5
    difference = on["mean"] - off["mean"]
    return {"steps": DECODE_STEPS, "off": off, "on": on, "difference": difference,
            "difference_percent": 100 * difference / off["mean"], "noise": noise,
            "within_noise": abs(difference) <= noise,
            "events_recorded": events, "monitor_errors": errors,
            # Each decoded token's time, over every run of each side (#187).
            "token_ms": {"off": token_ms(token_s[False]), "on": token_ms(token_s[True])},
            # A transition also reads the own/others split: rare, and timed
            # here, since the runs above may see none.
            "split_read_ms": spread([seconds(monitor.nvml_split) * 1e3
                                     for _ in range(SPLIT_READS)])}


def token_ms(token_s: list[float]) -> dict:
    """Decoded tokens' times in ms: the median, P99 and max, how many, and
    every one, so that another percentile can be drawn later."""
    ms = [t * 1e3 for t in token_s]
    return {**percentiles(ms, at=(50, 99)), "runs": ms}


def log_monitor_overhead(engine: Engine, ids: np.ndarray, args, method: dict,
                         tiers: dict) -> None:
    """Measure and log what the pressure monitor, and with --scorer the
    importance scorer, cost decoding after `ids`."""
    prompt = decode_prompt(engine, ids)
    results = monitor_overhead(engine, prompt, args.repeat, args.warmup, args.scorer,
                               args.score_every)
    thresholds = monitor.DEFAULT
    config = {**method, "statistic": "mean", "steps": DECODE_STEPS,
              "order": "interleaved, alternating", "poll_s": monitor.POLL_S,
              "thresholds": {"red_below_bytes": thresholds.red_below_bytes,
                             "yellow_below_bytes": thresholds.yellow_below_bytes,
                             "persist_polls": thresholds.persist_polls,
                             "thresholds_adr": 13}}
    if args.scorer:
        config["scorer"] = {"alpha": _microinfer.device.ImportanceScores.default_alpha,
                            "score_every": args.score_every or engine.kv_score_every,
                            "issue": 99}
    what = "the monitor and scorer" if args.scorer else "the monitor"
    print(f"decode after {len(prompt):6}: {results['off']['mean']:8.1f} tok/s without "
          f"{what}, {results['on']['mean']:8.1f} with "
          f"({results['difference_percent']:+.2f}%, noise +-{results['noise']:.1f}): "
          f"{'within' if results['within_noise'] else 'OUTSIDE'} noise; a split read "
          f"{results['split_read_ms']['median']:.2f} ms; a token's median/P99 "
          + ", ".join(f"{side} {t['median']:.1f}/{t['p99']:.1f} ms"
                      for side, t in results["token_ms"].items()))
    benchlog.append("monitor-scorer-overhead" if args.scorer else "monitor-overhead",
                    model=args.model,
                    context_length=len(prompt) + DECODE_STEPS, precision_tiers=tiers,
                    config=config, results=results, log=args.log)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="qwen2.5-0.5b-instruct")
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--kv-tier", default="FP16", choices=Engine.KV_TIERS,
                        help="the static tier the cache is held at (#18)")
    parser.add_argument("--prefill-only", action="store_true",
                        help="log prefill alone; at 32K each decode run costs a "
                             "prefill more")
    parser.add_argument("--monitor", action="store_true",
                        help="measure the pressure monitor's cost to decoding, instead")
    parser.add_argument("--scorer", action="store_true",
                        help="with --monitor, the importance scorer on with the monitor")
    parser.add_argument("--score-every", type=int, default=None,
                        help="with --scorer, score every this many decode steps; the "
                             "engine's default otherwise")
    parser.add_argument("--conditions", nargs="+", default=None, metavar="CONDITION",
                        help="decode after each RQ3 condition's plan instead (#217): "
                             "no-plan, a runtime source's level, evict-* or offload-*")
    parser.add_argument("--issue", type=int, default=None,
                        help="with --conditions, the ticket the runs are made for")
    parser.add_argument("--log", type=Path, default=benchlog.DEFAULT_LOG)
    args = parser.parse_args(argv)
    if args.conditions is not None:
        if args.monitor or args.prefill_only or args.kv_tier != "FP16":
            parser.error("--conditions runs an adaptive cache at FP16, and decodes; drop "
                         "--monitor, --prefill-only and --kv-tier")
        try:
            for name in args.conditions:
                plan_condition(name)
        except ValueError as exc:
            parser.error(str(exc))
    if args.monitor and args.repeat < 2:
        parser.error("--monitor compares spreads, and needs --repeat 2 or more")
    if args.scorer and not args.monitor:
        parser.error("--scorer is measured with --monitor, both on against both off")

    if benchlog.environment(args.log)["git_dirty"]:
        parser.error("tracked files have uncommitted changes; commit first")

    engine = Engine(REPO / "models" / args.model, kv_tier=args.kv_tier)
    engine.load_weights()
    rng = np.random.default_rng(SEED)
    method = {"repeat": args.repeat, "warmup": args.warmup, "statistic": "median", "seed": SEED,
              "prompt": "random token ids", "prefill_chunk": engine.prefill_chunk,
              "kv_cache": engine.kv_cache, "kv_tier": engine.kv_tier}
    tiers = {engine.kv_tier: 1.0}

    for length in args.lengths:
        ids = rng.integers(1000, engine.config.vocab_size - 1000, length).astype(np.int32)

        if args.monitor:
            log_monitor_overhead(engine, ids, args, method, tiers)
            continue
        if args.conditions is not None:
            log_after_plans(engine, ids, args, method)
            continue

        # Prefill, and the one greedy choice after it: no logits for every
        # position, which at 32K tokens would be 20 GB of host memory.
        engine.reset_peak()
        prefill_seconds = timed(first_token(engine, ids), args.repeat, args.warmup)
        peak = engine.peak_footprint()
        prefill = {"tokens": length, "seconds": prefill_seconds,
                   "tokens_per_second": length / prefill_seconds,
                   "peak": {"weights": peak.weights, "kv_cache": peak.kv_cache,
                            "workspace": peak.workspace, "engine_total": peak.engine_total,
                            "unaccounted": peak.unaccounted, "device_free": peak.device_free,
                            "device_total": peak.device_total}}
        print(f"prefill {length:6} tokens: {prefill_seconds:8.2f} s, "
              f"{length / prefill_seconds:9.1f} tok/s, "
              f"free at peak {peak.device_free / 2**20:.0f} MiB")
        benchlog.append("prefill-throughput", model=args.model, context_length=length,
                        precision_tiers=tiers, config=method, results=prefill, log=args.log)

        if args.prefill_only:
            continue

        # Decode: DECODE_STEPS tokens after the prefill's, each step timed
        # from the token before's report, the first left out (step_clock).
        # The prompt is shortened, if it must be, so that the steps stay
        # inside the model's context window.
        prompt = decode_prompt(engine, ids)
        decode = decode_runs(engine, prompt, args.repeat, args.warmup)
        print(f"decode  after {length:6}: {decode['tokens_per_second']:9.1f} tok/s, runs "
              + " ".join(f"{r:.1f}" for r in decode["runs_tokens_per_second"]))
        benchlog.append("decode-throughput", model=args.model,
                        context_length=len(prompt) + DECODE_STEPS,
                        precision_tiers=tiers,
                        config={**method, "steps": DECODE_STEPS,
                                "timed": "each step from the token before's report, the "
                                         "first step left out; the median run"},
                        results=decode, log=args.log)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
