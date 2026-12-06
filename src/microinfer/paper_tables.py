"""The paper's tables, regenerated from the benchmark log (#224).

Every table of docs/ICML_2027/paper_ICML.tex is built here from the log's
entries, the ones its caption cites where it cites them, and printed cell
for cell as the paper gives it, in LaTeX. A table is keyed by its label
and, where one float holds more than one tabular, the tabular's index
under that label: ("tab:moves", 1) is the decode table below the moves.

`regenerate(log)` gives every table; `paper(tex)` reads the paper's own
rows, so that the two can be compared (tools/paper_tables.py --check, and
tests/test_paper_tables.py). Header rows, those above a tabular's first
\\midrule, are not regenerated: they are the paper's wording, not data.

A few cells are definitions, not measurements: FP16's agreement with
itself (100, KL 0), a static engine's share of time at FP16 (100% or 0%),
and the effective bits of a tier, which follow from the model's shape
(ModelConfig, tier_page_bytes). They are marked where they are made.

The survival experiment's own table (tab:survival) and the prefill table
(tab:prefill) read, besides the log, the files its runs logged by hash: the
recorder's trace and the engine's timeline. `files` is the folder holding
them, RUN_FILES, in the repository and in the review copy alike.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import statistics
from collections.abc import Callable, Iterable
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

Key = tuple[str, int]
Rows = list[list[str]]

#: Where the survival runs' files are kept, from the repository's root.
RUN_FILES = Path("data") / "survival"

DASH = "--"
QWEN = "qwen2.5-1.5b-instruct"
LLAMA = "llama-3.2-1b-instruct"


# --------------------------------------------------------------------------
# Reading the log and the paper


class Log:
    """The log's entries, found by the hash prefixes the paper cites."""

    def __init__(self, entries: Iterable[dict], files: Path | None = None):
        self.entries = list(entries)
        self.files = files
        self._by_hash = {e["sha256"]: e for e in self.entries}

    def entry(self, prefix: str) -> dict:
        """The one entry whose hash starts with `prefix`."""
        found = [e for h, e in self._by_hash.items() if h.startswith(prefix)]
        if len(found) != 1:
            raise KeyError(f"{len(found)} entries have a hash starting {prefix}")
        return found[0]

    def full(self, sha256: str) -> dict:
        return self._by_hash[sha256]

    def latest(self, kind: str, **config) -> dict:
        """The latest entry of `kind` whose config holds `config`."""
        for e in reversed(self.entries):
            if e["kind"] == kind and all((e.get("config") or {}).get(k) == v
                                         for k, v in config.items()):
                return e
        raise KeyError(f"no {kind} entry with {config}")

    def between(self, first: str, last: str) -> list[dict]:
        """The entries from the one starting `first` to the one starting `last`."""
        index = {e["sha256"]: i for i, e in enumerate(self.entries)}
        a, b = index[self.entry(first)["sha256"]], index[self.entry(last)["sha256"]]
        return self.entries[min(a, b):max(a, b) + 1]

    def file(self, entry: dict, name: str) -> Path:
        """A file `entry` logged, checked against the hash the log gives it."""
        if self.files is None:
            raise FileNotFoundError(f"{name}: no folder of the runs' files was given")
        path = self.files / name
        expected = entry["config"]["files"][name]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: sha256 {actual} is not the logged {expected}")
        return path


_RULE = re.compile(r"\\(toprule|bottomrule)")


def paper(tex: str) -> dict[Key, Rows]:
    """The data rows of every tabular in the paper's table floats, keyed by
    the label before it and its index under that label, each cell with its
    whitespace collapsed."""
    tables: dict[Key, Rows] = {}
    for float_ in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.S):
        body = float_.group(1)
        for tabular in re.finditer(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}",
                                   body, re.S):
            labels = re.findall(r"\\label\{(tab:[^}]+)\}", body[:tabular.start()])
            label = labels[-1]
            index = sum(1 for k in tables if k[0] == label)
            content = _RULE.sub("", tabular.group(1))
            if "\\midrule" in content:
                content = content.split("\\midrule", 1)[1].replace("\\midrule", "")
            rows = [[cell(c) for c in row.split("&")]
                    for row in content.split("\\\\") if row.strip()]
            tables[(label, index)] = rows
    return tables


def cell(text: str) -> str:
    """A cell as compared: its whitespace collapsed."""
    return " ".join(text.split())


# --------------------------------------------------------------------------
# Formatting, as the paper does


def half_up(x: float, places: int = 0) -> str:
    """`x` to `places` decimals, halves away from zero (2.625 -> 2.63)."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def spread(values: Iterable[float], places: int = 0, unit: str = "") -> str:
    """One value, or the range low--high, as the paper gives a range."""
    values = list(values)
    low, high = (half_up(v, places) for v in (min(values), max(values)))
    return f"{low}{unit}" if low == high else f"{low}--{high}{unit}"


def thousands(n: int) -> str:
    """21504 -> 21{,}504."""
    return f"{n:,}".replace(",", "{,}")


def percent(x: float) -> str:
    return f"{half_up(100 * x)}\\%"


def kl(x: float) -> str:
    """Two significant figures; below a thousandth, one, as a power of ten."""
    if x == 0:
        return "0"
    if x < 1e-3:
        mantissa, exponent = f"{x:.0e}".split("e")
        return f"${mantissa} \\times 10^{{{int(exponent)}}}$"
    return f"{x:.2g}"


def slash(*parts: str) -> str:
    return " / ".join(parts)


def tier_bits(log: Log, model: str) -> dict[str, float]:
    """Each tier's effective bits on `model`: FP16's 16 by definition, a
    quantised tier's as its latest kv-quantisation-roundtrip entry gives them,
    from the bytes of its page with the scales (#16, #17). Read from the log,
    not from the engine's layout, so that no GPU is needed."""
    bits = {"FP16": 16.0}
    for e in log.entries:
        if e["kind"] == "kv-quantisation-roundtrip" and e["model"] == model:
            (tier,) = e["precision_tiers"]
            bits[tier] = e["results"]["effective_bits"]
    return bits


# --------------------------------------------------------------------------
# RQ1 and the monitor

#: RQ1's actions as Table 1 names them, in its order; every other action is
#: pooled as "Other".
RQ1_ACTIONS = {
    "Browser, 10 tabs": ["chrome-tabs-10"],
    "Browser, 1 tab": ["chrome-tabs-1"],
    "VLC, 2160p video": ["vlc-2160p"],
    "YouTube, 1080p / 2160p": ["chrome-youtube-1080p", "chrome-youtube-2160p"],
    "VS Code": ["vscode"],
    "Engine prefill": ["engine-prefill"],
    "WebGL page": ["chrome-webgl"],
}


def rq1(log: Log) -> Rows:
    """Spikes by action, pooled over the six recordings of the latest
    contention-summary at the 64 MiB threshold."""
    summary = log.latest("contention-summary", threshold_mib=[64.0])
    by_action: dict[str, list[float]] = {}
    for recording in summary["results"]["spikes"]["recordings"]:
        for spike in log.full(recording["entry"])["results"]["spikes"]:
            by_action.setdefault(spike["action"], []).append(spike["amplitude_mib"])
    rows = []
    for label, actions in RQ1_ACTIONS.items():
        groups = [by_action.pop(a) for a in actions]
        rows.append([label, slash(*(str(len(g)) for g in groups)),
                     slash(*(half_up(statistics.median(g)) for g in groups)),
                     slash(*(half_up(max(g)) for g in groups))])
    rest = list(by_action.values())
    rows.append(["Other", str(sum(map(len, rest))),
                 spread([statistics.median(g) for g in rest]),
                 half_up(max(max(g) for g in rest))])
    return rows


DETECTION = {"Synthetic grid": "synthetic grid", "RQ1 replayed": "replayed RQ1 recording",
             "Natural use, held out": "replayed natural use, held out"}


def detection(log: Log) -> Rows:
    """The latest monitor-summary, at ADR-0013's thresholds and K."""
    results = log.latest("monitor-summary")["results"]
    rows = []
    for label, workload in DETECTION.items():
        w = results[workload]
        latency = w["latency_ms"]
        rows.append([label, str(w["episodes"]), str(w["detectable"]),
                     str(w["missed_detectable"]), str(w["missed_below_k"]),
                     str(w["false_positives"]),
                     DASH if latency is None else
                     slash(half_up(latency["median"]), half_up(latency["max"]))])
    return rows


# --------------------------------------------------------------------------
# RQ2: survival

#: The survival matrix's conditions as the paper names them.
CONDITIONS = {"B1": "Static FP16", "B8": "Static INT8", "B2": "Static INT4",
              "B3": "Static INT2", "B4": "Adaptive, uniform", "B5": "Adaptive, random",
              "B6": "Adaptive, attention"}
RESTARTS = {"R1": "Restart, prefill again", "R2": "Restart, spill"}
LLAMACPP = {"f16": "llama.cpp, f16", "q8_0": "llama.cpp, q8\\_0", "q4_0": "llama.cpp, q4\\_0"}
SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6")
MATRIX = "382d3eb2"
RESTART = "4b7393d1"
LIVE = "39c22d27"


def _rate(cell: dict | None) -> str:
    return DASH if cell is None else f"{cell['survived']}/{cell['runs']}"


def matrix(log: Log) -> Rows:
    """Runs completed: the matrix (survival-summary 382d3eb2), the restart
    baselines (4b7393d1), llama.cpp (the latest llamacpp-summary) and the
    live runs (live-summary 39c22d27)."""
    survival = log.entry(MATRIX)["results"]["survival"]
    restarts = log.entry(RESTART)["results"]["survival"]
    live = log.entry(LIVE)["results"]["conditions"]
    llamacpp = log.latest("llamacpp-summary")["results"]["llamacpp"]
    rows = []
    for condition, label in CONDITIONS.items():
        rows.append([label, *(_rate(survival.get(s, {}).get(condition)) for s in SCENARIOS),
                     _rate(live.get(condition))])
    for cache, label in LLAMACPP.items():
        rows.append([label, *(_rate(llamacpp.get(s, {}).get(cache)) for s in SCENARIOS), DASH])
    for condition, label in RESTARTS.items():
        rows.append([label, *(_rate(restarts.get(s, {}).get(condition)) for s in SCENARIOS),
                     DASH])
    return rows


def held(log: Log) -> Rows:
    """What a session's cache held, S1--S4 pooled (382d3eb2), its quality
    from continuation-summary f833a377; the restarts in S1 (4b7393d1)."""
    pooled = log.entry(MATRIX)["results"]["held"]["S1-S4"]
    restarts = log.entry(RESTART)["results"]["held"]["S1"]
    continuation = log.entry(CONTINUATION)["results"]["by_condition"]
    bits = tier_bits(log, QWEN)
    rows = [["Static FP16", half_up(16, 2), "100\\%", "0", "100"]]  # by definition
    for tier in ("INT8", "INT4", "INT2"):
        q = continuation[f"static-{tier.lower()}"]
        rows.append([f"Static {tier}", half_up(bits[tier], 2), "0\\%",  # by construction
                     kl(q["kl_mean"]), half_up(100 * q["top1"], 1)])

    def adaptive(label: str, c: dict) -> list[str]:
        return [label, half_up(c["effective_bits"], 2), percent(c["fp16_fraction"]),
                kl(c["kl"]), half_up(100 * c["top1"], 1)]

    rows += [adaptive(CONDITIONS[c], pooled[c]) for c in ("B4", "B5", "B6")]
    rows += [adaptive(f"{RESTARTS[c]} (S1)", restarts[c]) for c in RESTARTS]
    return rows


#: The static FP16 live run that met VLC alone, its browser closed after its
#: first span (live-summary 39c22d27); the paper's ranges leave it out.
LIVE_ASIDE = "ce7119c3"
LIVE_CONDITIONS = ("B1", "B8", "B6")


def live(log: Log) -> Rows:
    """The live runs (live-summary 39c22d27), ranges over each engine's runs."""
    conditions = log.entry(LIVE)["results"]["conditions"]
    columns = []
    for condition in LIVE_CONDITIONS:
        c = conditions[condition]
        runs = [r for r in c["live"] if not r["entry"].startswith(LIVE_ASIDE)]
        plans = [r["plans"] for r in runs]
        returned = DASH if not any(plans) else spread(r["returned_mib"] for r in runs)
        bits = [r["effective_bits"] for r in runs]
        columns.append([
            f"{c['survived']}/{c['runs']}",
            spread(r["lowest_headroom_mib"] for r in runs),
            slash(spread(plans), returned),
            spread(bits, 2) if len(set(bits)) == 1 else spread(bits, 1),
            spread((100 * r["fp16_fraction"] for r in runs), unit="\\%"),
            slash(spread((r["decode"]["tokens_per_s"] for r in runs), 1),
                  half_up(c["idle_decode"]["tokens_per_s"], 1)),
            spread((100 * r["spans"][-1]["slowdown"] for r in runs), unit="\\%"),
        ])
    labels = ["Completed", "Lowest free (MiB)", "Plans / returned (MiB)", "Effective bits",
              "At FP16", "Decode, live / idle (tokens/s)", "Slowdown, all open"]
    return by_row(labels, columns)


def by_row(labels: list[str], columns: list[list[str]]) -> Rows:
    """A table built a column at a time, as the paper prints it: a row a label."""
    return [[label, *(column[i] for column in columns)] for i, label in enumerate(labels)]


def _seconds(text: str) -> str:
    return f"{text}\\,s"


def restart(log: Log) -> Rows:
    """Each restart baseline's one restart a run (survival-summary 4b7393d1):
    where it failed, in thousands of positions, the spill, the prefill or
    re-admission, and the stall, median and range over S1's five runs."""
    stalls = log.entry(RESTART)["results"]["stalls"]
    rows = []
    for scenario in ("S1", "S5"):
        for condition, name in (("R1", "Prefill again"), ("R2", "Spill")):
            done = [r for h in stalls[scenario][condition]["entries"]
                    for r in log.full(h)["results"]["restarts"]]
            stall = [r["stall_s"] for r in done]
            spill = (DASH if condition == "R1" else
                     _seconds(spread((r["spill_s"] for r in done), 2)))
            median = _seconds(half_up(statistics.median(stall), 1))
            rows.append([scenario, name, spread((r["positions"] / 1000 for r in done), 1) + "K",
                         spill, _seconds(spread((r["readmit_s"] for r in done), 1)),
                         median if len(stall) == 1 else f"{median} ({spread(stall, 1)})"])
    return rows


# The survival experiment's runs, and the files they logged

SURVIVAL = {"Static FP16": "15927e16", "Downgrading": "ad920f4f", "Offloading": "5c0c75a6"}
#: tab:prefill's runs: now, chunks sized under pressure and kept at 512; before
#: split-key decode and prefill on the tensor cores, the same two.
PREFILL = {"now, sized": "ad920f4f", "now, 512": "62abaf82",
           "before, sized": "04b95e3f", "before, 512": "1fdbeebd"}


#: What the tables read of a run's files, by how its name ends: the
#: recorder's trace (not its process list, .procs.csv.gz), the simulator's
#: events, the engine's timeline and its pressure events.
READ = {"trace": ".csv.gz", "events": ".events.jsonl", "timeline": ".timeline.jsonl",
        "pressure": ".pressure.jsonl"}


def _named(entry: dict, part: str) -> str | None:
    """The name of the run's file `part` (of READ), if it logged one."""
    names = [n for n in entry["config"]["files"]
             if n.endswith(READ[part]) and not n.endswith(".procs.csv.gz")]
    return names[0] if names else None


def read_files(entry: dict) -> list[str]:
    """The names of the run's files the tables read."""
    return [n for n in (_named(entry, part) for part in READ) if n is not None]


def _files(log: Log, entry: dict, part: str) -> Path:
    """The run's logged file `part` (of READ), checked against its hash."""
    return log.file(entry, _named(entry, part))


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _take_ns(log: Log, entry: dict) -> int:
    """When the simulator's take was applied, from the run's events."""
    return next(e["applied_ns"] for e in _jsonl(_files(log, entry, "events"))
                if e["taken_bytes"] > 0)


def _trace(log: Log, entry: dict) -> list[tuple[int, int]]:
    """The recorder's (t_mono_ns, free_bytes) samples."""
    with gzip.open(_files(log, entry, "trace"), "rt") as f:
        lines = [line for line in f if not line.startswith("#")][1:]
    return [(int(t), int(free)) for t, _, free, *_ in (line.split(",") for line in lines)]


def _timeline(log: Log, entry: dict) -> list[dict] | None:
    return _jsonl(_files(log, entry, "timeline")) if _named(entry, "timeline") else None


def _end_ns(log: Log, entry: dict) -> int:
    """The run's last step, from its timeline; a run logged before timelines
    were, by the recorder's last sample, which stops as the run does."""
    timeline = _timeline(log, entry)
    if timeline is not None:
        return round(timeline[-1]["t"] * 1e9)
    return _trace(log, entry)[-1][0]


def _decode_rate(timeline: list[dict]) -> float:
    """Tokens a second over the decode steps, the first left out, as
    tools/throughput.py times decode."""
    steps = [s for s in timeline if s["state"] == "decoding"]
    return (steps[-1]["position"] - steps[0]["position"]) / (steps[-1]["t"] - steps[0]["t"])


def survival_run(log: Log) -> Rows:
    """The survival experiment (survival 15927e16, ad920f4f, 5c0c75a6), with
    the recorder's trace and the engine's timeline each logged by hash."""
    columns = []
    for prefix in SURVIVAL.values():
        e = log.entry(prefix)
        r = e["results"]
        take = _take_ns(log, e)
        totals = r["totals"]
        moved = [p for p in r["plans"] if p["applied"] > 0]
        ending = r["ending"]
        timeline = _timeline(log, e)
        decoded = timeline is not None and any(s["state"] == "decoding" for s in timeline)
        columns.append([
            "complete" if ending["state"] == "complete"
            else f"OOM at {thousands(ending['positions'])}",
            slash(half_up(r["headroom_at_contention_mib"]), half_up(r["taken_mib"])),
            half_up(min(free for t, free in _trace(log, e) if t >= take) / MIB),
            slash(str(totals["plans"]),
                  thousands(totals["downgrades_applied"] + totals.get("offloads_applied", 0))),
            DASH if not moved else slash(half_up(totals["returned_mib"]),
                                         half_up(totals["seen_mib"])),
            DASH if not moved else
            f"{sum(1 for p in moved if p['seen_within_granule'])} of {len(moved)}",
            half_up(_decode_rate(timeline), 1) if decoded else DASH,
            _seconds(half_up((_end_ns(log, e) - take) / 1e9, 1)),
        ])
    labels = ["Ending", "Headroom at the take / taken (MiB)", "Lowest free after the take (MiB)",
              "Plans / pages moved", "Returned / seen by the driver (MiB)",
              "Plans matching the driver to a granule", "Decode at the end (tokens/s)",
              "From the take to the end"]
    return by_row(labels, columns)


def prefill(log: Log) -> Rows:
    """From a pressure event to the step boundary at which the engine took it
    up, in the survival experiment's runs (tab:prefill), from each run's
    logged pressure events: the episode's first event, and the later ones
    while the engine was still prefilling."""
    columns = []
    for prefix in PREFILL.values():
        e = log.entry(prefix)
        prompt = e["config"]["prompt_positions"]
        events = [p for p in _jsonl(_files(log, e, "pressure"))
                  if p["previous"] is not None]
        waits = [(p["drained_ns"] - p["t_mono_ns"]) / 1e9 for p in events]
        later = [w for p, w in zip(events[1:], waits[1:]) if p["positions_held"] < prompt]
        columns.append([
            _seconds(_rounded_seconds(waits[0])),
            _seconds(_rounded_seconds(statistics.median(later))),
            f"{sum(w < 1 for w in later)} of {len(later)}",
            _seconds(_rounded_seconds((_end_ns(log, e) - _take_ns(log, e)) / 1e9)),
        ])
    labels = ["First event of the episode", "Later events, median",
              "Later events within 1\\,s", "From the take to the end"]
    return by_row(labels, columns)


def _rounded_seconds(seconds: float) -> str:
    """Seconds as the paper gives them: two decimals below one, one below a
    hundred, whole above."""
    return half_up(seconds, 2 if seconds < 1 else 1 if seconds < 100 else 0)


# --------------------------------------------------------------------------
# RQ3

RQ3_8K, RQ3_32K = "5cac8cf7", "9de9c876"
ANCHORS = "56ede328"
CONTINUATION = "f833a377"
EVICTION = {"8K": "09e56353", "32K": "ac65e0d3", "facts": "2f484275"}
OFFLOAD = {"8K": "71da5323", "32K": "38118f78"}
RQ3_ROWS = {"FP16": "fp16", "Static INT8": "static-int8", "Static INT4": "static-int4",
            "Static INT2": "static-int2", "Uniform": "uniform-80", "Random": "random-80",
            "Attention": "semantic-80", "ZipCache": "zipcache-80"}


def _continuation_kl(x: float) -> str:
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def rq3(log: Log) -> Rows:
    """RQ3 at 80%, question-blind: needles at 8K and 32K, facts, continuation."""
    needles = log.entry(RQ3_8K)["results"]["accuracy"]["question-blind"]
    long = log.entry(RQ3_32K)["results"]["accuracy"]["question-blind"]
    facts = log.entry(ANCHORS)["results"]["recall"]
    continuation = log.entry(CONTINUATION)["results"]["by_condition"]
    rows = []
    for label, condition in RQ3_ROWS.items():
        if condition == "fp16":
            top1, divergence = "100", "0"  # FP16 against itself, by definition
        else:
            c = continuation[condition]
            top1, divergence = half_up(100 * c["top1"], 1), _continuation_kl(c["kl_mean"])
        rows.append([label, half_up(needles[condition]["effective_bits"], 2),
                     str(needles[condition]["correct"]), str(long[condition]["correct"]),
                     str(facts[condition]["correct"]), top1, divergence])
    bits = half_up(needles["semantic-80"]["effective_bits"], 2)
    evicted = [log.entry(EVICTION[k])["results"] for k in ("8K", "32K", "facts")]
    rows.append(["Eviction", bits, str(evicted[0]["levels"]["80%"]["eviction"]["correct"]),
                 str(evicted[1]["levels"]["80%"]["eviction"]["correct"]),
                 str(evicted[2]["evictions"]["80%"]["eviction"]["correct"]), DASH, DASH])
    offloaded = [log.entry(OFFLOAD[k])["results"]["levels"]["80%"]["offload"]["correct"]
                 for k in ("8K", "32K")]
    rows.append(["Offload", bits, *(str(o) for o in offloaded), DASH, DASH, DASH])
    return rows


RULER_TASKS = {"niah_multikey_1": "MK-1", "niah_multikey_2": "MK-2",
               "niah_multikey_3": "MK-3", "niah_multivalue": "MV", "vt": "VT"}
RULER = {"8K": "353f8471", "32K": "33bad175"}


def _answered(task: dict, condition: str) -> int | None:
    c = task["by_condition"].get(condition)
    return None if c is None else c["answered"]


def _levels(tasks: list[dict], source: str) -> str:
    per = [[_answered(t, f"{source}-{level}") for t in tasks] for level in (70, 80)]
    if any(None in p for p in per):
        return DASH
    return slash(*(str(sum(p)) for p in per))


def ruler(log: Log) -> Rows:
    """RULER, question-blind, Qwen2.5-1.5B (ruler-summary 353f8471, 33bad175)."""
    rows = []
    for length, prefix in RULER.items():
        tasks = log.entry(prefix)["results"]["tasks"]
        ordered = [tasks[t] for t in RULER_TASKS]
        for i, (name, t) in enumerate(zip(RULER_TASKS.values(), ordered)):
            rows.append([length if i == 0 else "", name,
                         str(_answered(t, "static-int2")),
                         *(_levels([t], s) for s in ("semantic", "uniform", "random",
                                                    "zipcache"))])
        rows.append(["", "All", str(sum(_answered(t, "static-int2") for t in ordered)),
                     *(_levels(ordered, s) for s in ("semantic", "uniform", "random",
                                                    "zipcache"))])
    return rows


def llama(log: Log) -> Rows:
    """RULER at 8K on Llama-3.2-1B (the latest ruler-summary of the model at 8K)."""
    summary = next(e for e in reversed(log.entries)
                   if e["kind"] == "ruler-summary" and e["model"] == LLAMA
                   and e["config"].get("length") == "8K")
    tasks = summary["results"]["tasks"]
    ordered = [tasks[t] for t in RULER_TASKS]
    sources = ("semantic", "uniform", "random", "evict")
    rows = [[name, *(str(_answered(t, f"static-{tier}")) for tier in ("int2", "int4", "int8")),
             *(_levels([t], s) for s in sources)]
            for name, t in zip(RULER_TASKS.values(), ordered)]
    rows.append(["All, 80\\%", "", "", "",
                 *(str(sum(_answered(t, f"{s}-80") for t in ordered)) for s in sources)])
    return rows


# --------------------------------------------------------------------------
# The cost of a tier and of a move

MIB = 1024 * 1024


def tiers(log: Log) -> Rows:
    """Each tier: the 32K footprint (kv-footprint), the effective bits
    (kv-quantisation-roundtrip) and WikiText-2 perplexity (survival-summary
    382d3eb2)."""
    bits = tier_bits(log, QWEN)
    perplexity = log.entry(MATRIX)["results"]["perplexity"]
    condition = {"FP16": "B1", "INT8": "B8", "INT4": "B2", "INT2": "B3"}
    rows = []
    for tier in ("FP16", "INT8", "INT4", "INT2"):
        footprint = next(e for e in reversed(log.entries)
                         if e["kind"] == "kv-footprint" and e["model"] == QWEN
                         and e["context_length"] == 32768
                         and e["precision_tiers"] == {tier: 1.0})
        rows.append([tier, half_up(footprint["results"]["measured_bytes"] / MIB),
                     half_up(bits[tier], 2), half_up(perplexity[condition[tier]], 3)])
    return rows


def _move(latencies: dict, source: str, target: str, first: bool = False) -> str:
    return half_up(1e6 * latencies[(source, target, first)])


def moves(log: Log) -> Rows:
    """The median move (requantisation-latency 28072fdf to 28c74887) and
    decode at 32K at each tier (decode-throughput a7901dd7 to 1f8a9ec8)."""
    latencies = {(e["config"]["from_tier"], e["config"]["to_tier"],
                  e["config"]["first_downgrade"]): e["results"]["seconds"]["median"]
                 for e in log.between("28072fdf", "28c74887")
                 if e["kind"] == "requantisation-latency"}
    to_fp16 = [v for (s, t, _), v in latencies.items() if t == "FP16"]
    decode = [log.entry(h)["results"]["tokens_per_second"]
              for h in ("a7901dd7", "5dc61b71", "5edba09b", "1f8a9ec8")]
    return [
        ["FP16 to INT8 / INT4 / INT2",
         slash(*(_move(latencies, "FP16", t) for t in ("INT8", "INT4", "INT2")))],
        ["The same, a first downgrade, copying the shadow",
         slash(*(_move(latencies, "FP16", t, True) for t in ("INT8", "INT4", "INT2")))],
        ["INT8 to INT4 / INT2, from the shadow",
         slash(*(_move(latencies, "INT8", t) for t in ("INT4", "INT2")))],
        ["INT4 to INT8 / INT2, from the shadow",
         slash(*(_move(latencies, "INT4", t) for t in ("INT8", "INT2")))],
        ["INT2 to INT8 / INT4, from the shadow",
         slash(*(_move(latencies, "INT2", t) for t in ("INT8", "INT4")))],
        ["Any tier to FP16, from the shadow", spread(1e6 * v for v in to_fp16)],
        ["Decode at 32K, FP16 / INT8 / INT4 / INT2 (tokens/s)",
         slash(*(half_up(d, 1) for d in decode))],
    ]


def _plan_decode(e: dict) -> tuple[str, int, float]:
    """A decode-throughput entry after a plan: its row, length and speed."""
    plan = e["results"].get("plan")
    row = ("nothing" if plan is None else "offload" if plan.get("offloads")
           else "downgrade")
    return row, e["context_length"], e["results"]["tokens_per_second"]


def after_plan(log: Log) -> Rows:
    """Decode after a controlled plan at 70% / 80% (decode-throughput
    d787b146 to ca236510), in the order logged within a row and length."""
    runs: dict[tuple[str, str], list[float]] = {}
    for e in log.between("d787b146", "ca236510"):
        if e["kind"] == "decode-throughput":
            row, length, speed = _plan_decode(e)
            runs.setdefault((row, "8K" if length < 16384 else "32K"), []).append(speed)
    labels = {"nothing": "Nothing moved", "downgrade": "Attention-guided, downgrading",
              "offload": "Offloading the pages eviction takes"}
    return [[label, *(slash(*(half_up(s, 1) for s in runs[(row, length)]))
                      for length in ("8K", "32K"))]
            for row, label in labels.items()]


# --------------------------------------------------------------------------
# Every table

TABLES: dict[Key, Callable[[Log], Rows]] = {
    ("tab:rq1", 0): rq1,
    ("tab:detection", 0): detection,
    ("tab:matrix", 0): matrix,
    ("tab:rq3", 0): rq3,
    ("tab:ruler", 0): ruler,
    ("tab:held", 0): held,
    ("tab:live", 0): live,
    ("tab:restart", 0): restart,
    ("tab:survival", 0): survival_run,
    ("tab:prefill", 0): prefill,
    ("tab:llama", 0): llama,
    ("tab:tiers", 0): tiers,
    ("tab:moves", 0): moves,
    ("tab:moves", 1): after_plan,
}


def regenerate(log: Log) -> dict[Key, Rows]:
    """Every table this module regenerates, from `log`."""
    return {key: make(log) for key, make in TABLES.items()}


def load(path: Path, files: Path | None = None) -> Log:
    """The log at `path`, read line by line."""
    with open(path, encoding="utf-8") as f:
        return Log((json.loads(line) for line in f if line.strip()), files)
