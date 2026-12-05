"""Live runs (#220): the survival experiment against the real applications.

Every survival result of the matrix uses the contention simulator, which
takes memory but launches no kernel. A live run answers whether the engine
survives the applications themselves: when the cache reaches the take's
position, the applications of RQ1's scenario are opened for real, by its
driver (microinfer.scenario), as RQ1 opened them: a browser with 1, 5 and
10 tabs, YouTube at 2160p, the WebGL page and VLC playing a 2160p video,
each a span of RQ1's length. They are then kept open, every one of them,
in one last span, ALL_OPEN, until the generation ends, when the run closes
them. Nothing else takes memory: there is no base, and the headroom is the
desktop's.

An **idle run** is the same generation with nothing opened, one span,
"idle", to the end: the decode speed a live run's is set against, position
for position, since a step slows as the cache grows. The slowdown of a
span is 1 less its speed over the idle run's over the same positions:
what the applications' compute, and for an adaptive engine its plans,
cost the decode.

Live runs do not repeat exactly, as a scenario's schedule does: the
applications take what they take that day. They illustrate the simulator's
results and do not replace them (ADR-0014, amendment #220), so they are
logged apart, as "live-survival" entries, and pooled by no table of the
matrix.

The applications are played beside the recorder (`Apps`), which records
the run's trace and labels each span in it, as RQ1's driver labels them,
from the take to the end. A run's `clock` is its decoded positions against
seconds from the take, from which `speed` gives each span's tokens a second
and `idle_speed` the idle run's over the same positions; `summarise` pools
the logged runs by condition.
"""

from __future__ import annotations

import shutil
import statistics
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import recorder, scenario
from .engine import DECODING
from .survival_matrix import IDLE, LIVE, LIVE_KIND

#: The model the live runs are made on, the survival matrix's.
MODEL = "qwen2.5-1.5b-instruct"

#: The actions of RQ1's scenario a live run opens (scenario.ACTIONS): the
#: tabs, YouTube at 2160p, the WebGL page and VLC at 2160p, in RQ1's order.
ACTIONS = (2, 4, 6, 7)
#: The label of the last span of a live run, every application open.
ALL_OPEN = "all-open"
#: How long the last span is held at most: the generation ends it first.
KEEP_S = 24 * 3600.0
#: Every how many positions a run's clock keeps one: about a second of
#: decode, so that a plan's stall stays within the span it fell in.
CLOCK_EVERY = 16
#: How long `Apps.start` waits for the recorder to listen for its labels.
READY_TIMEOUT_S = 30.0
#: The kind of the entry tools/summarise_live.py logs.
SUMMARY_KIND = "live-summary"


def spans(which: str, desktop, timing: scenario.Timing) -> list[scenario.Span]:
    """The spans a live run plays, ACTIONS' and then ALL_OPEN to the end,
    or an idle run's one, "idle", to the end."""
    if which == IDLE:
        return scenario.spans_for((1,), desktop, scenario.Timing(idle_s=KEEP_S))
    if which != LIVE:
        raise ValueError(f"a live run is {LIVE!r} or {IDLE!r}, not {which!r}")
    return [*scenario.spans_for(ACTIONS, desktop, timing), scenario.Span(ALL_OPEN, KEEP_S)]


def actions(which: str) -> list[int]:
    """The actions of RQ1's scenario a run opens: none for an idle run."""
    return list(ACTIONS) if which == LIVE else []


class Apps:
    """The applications a live run opens, played beside the recorder.

    `start`, at the take, starts the recorder on `out` and plays the spans
    of a live or an idle run, `which` (`spans`), on `desktop`, on `timing`'s
    schedule, each labelled in the recording; `close`, as the generation
    ends, cuts the span under way short with its end label, closes every
    application and stops the recorder, raising what stopped it, if
    anything did; closing again does nothing. `log` is the scenario's log,
    each span's times on the monotonic clock (scenario.run), `error` what
    stopped the applications' thread, if anything did, kept for the run's
    entry rather than raised, and `started_ns` when the recorder started,
    on that clock."""

    def __init__(self, out: str | Path, desktop, which: str,
                 timing: scenario.Timing = scenario.Timing()):
        self.out, self.desktop, self.gap_s = Path(out), desktop, timing.gap_s
        self.spans = spans(which, desktop, timing)
        self.started_ns: int | None = None
        self.log: list[dict] = []
        self.error: str | None = None
        self._closed = False
        self._fifo = Path(tempfile.mkdtemp(prefix="microinfer-live-")) / "labels.fifo"
        self._stop, self._recorded = threading.Event(), threading.Event()
        self._failure: list[BaseException] = []
        self._recording: threading.Thread | None = None
        self._playing: threading.Thread | None = None

    def start(self) -> None:
        def record() -> None:
            try:
                recorder.record(self.out, stop=self._recorded, labels=self._fifo)
            except BaseException as exc:  # noqa: BLE001 - raised by close
                self._failure.append(exc)
                self._stop.set()

        def play() -> None:
            try:
                self.log = scenario.run(self.spans, self.desktop, self._label, self._stop,
                                        self.gap_s)
            except Exception as exc:  # noqa: BLE001 - logged with the run, which goes on
                self.error = f"{type(exc).__name__}: {exc}"

        self.started_ns = time.monotonic_ns()
        self._recording = threading.Thread(target=record, name="live-recorder")
        self._recording.start()
        deadline = time.monotonic() + READY_TIMEOUT_S
        while not self._fifo.exists():
            if self._failure or not self._recording.is_alive() \
                    or time.monotonic() > deadline:
                self.close()  # raises what stopped the recorder, if anything did
                raise RuntimeError("the recorder did not start")
            time.sleep(0.05)
        self._playing = threading.Thread(target=play, name="live-applications")
        self._playing.start()

    def _label(self, event: str, action: str) -> None:
        recorder.send_label(self._fifo, event, action, wait=10.0)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._playing is not None:  # the applications, closed with their last label
            self._playing.join()
        self._recorded.set()
        if self._recording is not None:
            self._recording.join()
        shutil.rmtree(self._fifo.parent, ignore_errors=True)
        if self._failure:
            raise RuntimeError(f"the recorder stopped: {self._failure[0]}") from self._failure[0]

    def spans_since(self, since_s: float) -> list[dict]:
        """Each span played, its start and end in seconds from `since_s`, on
        time.monotonic(), with what it opened and any error."""
        return [{"label": s["label"], "start_s": s["start_ns"] / 1e9 - since_s,
                 "end_s": s.get("end_ns", s["start_ns"]) / 1e9 - since_s,
                 **{k: s[k] for k in ("begin", "end", "error", "skipped", "overran",
                                      "cut_short", "late_s") if k in s}}
                for s in self.log]


# -- the clock and the speeds ------------------------------------------------------------


def clock(timeline, since: float, every: int = CLOCK_EVERY) -> list[list[float]]:
    """A run's decoded positions against seconds from `since`, the take,
    on time.monotonic(): every `every`-th step decoded after it, counted
    from the first, and the last."""
    decoded = [step for step in timeline if step.state == DECODING and step.t >= since]
    kept = [step for k, step in enumerate(decoded) if k % every == 0]
    if decoded and kept[-1] is not decoded[-1]:
        kept.append(decoded[-1])
    return [[step.position, round(step.t - since, 3)] for step in kept]


def speed(clock: Sequence[Sequence[float]], start_s: float, end_s: float) -> dict | None:
    """The tokens a second decoded over [start_s, end_s], cut to the clock,
    with the positions they ran over; None if nothing of it is on the
    clock, a span that began after the run ended."""
    if len(clock) < 2:
        return None
    positions, seconds = np.array(clock, dtype=float).T
    start, end = max(start_s, seconds[0]), min(end_s, seconds[-1])
    if end <= start:
        return None
    first, last = np.interp([start, end], seconds, positions)
    return {"from_position": float(first), "to_position": float(last),
            "seconds": float(end - start), "tokens_per_s": float((last - first) / (end - start))}


def idle_speed(clock: Sequence[Sequence[float]], from_position: float,
               to_position: float) -> float | None:
    """The tokens a second the idle run's `clock` decoded over the same
    positions; None for positions it did not reach."""
    if len(clock) < 2:
        return None
    positions, seconds = np.array(clock, dtype=float).T
    if from_position < positions[0] or to_position > positions[-1] \
            or to_position <= from_position:
        return None
    first, last = np.interp([from_position, to_position], positions, seconds)
    return float((to_position - from_position) / (last - first))


# -- the summary -------------------------------------------------------------------------


def latest(entries: Sequence[dict], model: str = MODEL) -> dict[tuple[str, str, int], dict]:
    """Each live and idle run of `model`'s latest entry, by (condition,
    run kind, run), in the order they were logged."""
    kept: dict[tuple[str, str, int], dict] = {}
    for e in entries:
        if e["kind"] == LIVE_KIND and e["model"] == model:
            c = e["config"]
            key = c["condition"], c["scenario"], c["run"]
            kept.pop(key, None)  # moved to where it was logged again
            kept[key] = e
    return kept


def _run(e: dict, idle: dict | None) -> dict:
    r = e["results"]
    idle_clock = None if idle is None else idle["results"]["live"]["clock"]

    def against_idle(span: dict) -> dict:
        s = speed(r["live"]["clock"], span["start_s"], span["end_s"])
        if s is None:
            return {**span, "tokens_per_s": None, "idle_tokens_per_s": None,
                    "slowdown": None}
        base = None if idle_clock is None else idle_speed(idle_clock, s["from_position"],
                                                          s["to_position"])
        return {**span, **s, "idle_tokens_per_s": base,
                "slowdown": None if base is None else 1 - s["tokens_per_s"] / base}

    clock = r["live"]["clock"]
    whole = (against_idle({"label": "decode", "start_s": clock[0][1], "end_s": clock[-1][1]})
             if len(clock) >= 2 else None)
    return {"run": e["config"]["run"], "entry": e["sha256"], "survived": r["survived"],
            "ending": {k: r["ending"][k] for k in ("state", "positions")},
            "plans": r["totals"]["plans"],
            "downgrades_applied": r["totals"]["downgrades_applied"],
            "returned_mib": r["totals"]["returned_mib"],
            "lowest_headroom_mib": r["lowest_headroom_mib"],
            "effective_bits": (r.get("held") or {}).get("effective_bits"),
            "fp16_fraction": (r.get("held") or {}).get("fp16_fraction"),
            "decode": whole,
            "spans": [against_idle(span) for span in r["live"]["spans"]]}


def summarise(entries: Sequence[dict], model: str = MODEL) -> dict:
    """The live runs of `entries` by condition, each run's latest entry:
    how many survived, each run's ending, plans, lowest headroom and held
    bits, its spans' speeds against its condition's idle run over the same
    positions, and each span's median slowdown over the runs; with the
    entries pooled, by hash. A condition's idle run is the latest logged,
    whatever its number."""
    runs = latest(entries, model)
    out: dict[str, dict] = {}
    for condition in dict.fromkeys(c for c, _, _ in runs):
        idle = next((e for (c, which, _), e in reversed(runs.items())
                     if c == condition and which == IDLE), None)
        lives = [_run(runs[k], idle) for k in sorted(runs)
                 if k[0] == condition and k[1] == LIVE]
        slowdowns: dict[str, list[float]] = {}
        for run in lives:
            for span in run["spans"]:
                if span["slowdown"] is not None:
                    slowdowns.setdefault(span["label"], []).append(span["slowdown"])
        out[condition] = {
            "runs": len(lives), "survived": sum(r["survived"] for r in lives),
            "idle": None if idle is None else idle["sha256"],
            "idle_decode": None if idle is None else speed(
                idle["results"]["live"]["clock"], 0.0, float("inf")),
            "live": lives,
            "slowdown": {label: statistics.median(v) for label, v in slowdowns.items()}}
    return {"conditions": out, "entries": [e["sha256"] for e in runs.values()]}
