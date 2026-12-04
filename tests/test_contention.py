"""RQ1's results from a recording: spikes attributed to processes, statistics
per action or per hour, sensitivity to the threshold, and the log entry
(#50).

Tested on synthetic streams whose spikes and processes are planted, so that
which process caused each spike is known in advance.
"""

import gzip
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import load_tool
from microinfer import benchlog, contention, recorder, spikes
from microinfer.contention import Unnamed

VERIFY = Path(__file__).resolve().parent.parent / "tools" / "verify_release.py"
MiB = 2**20
RATE = 50
BASE = 3000 * MiB
T0 = 10**12
NAMES = {100: "Xorg", 200: "chrome", 300: "game", 400: "engine"}


def device(seconds):
    t = T0 + (np.arange(int(seconds * RATE)) * 1e9 / RATE).astype(np.int64)
    return t, np.full(len(t), BASE, dtype=np.int64)


def take(t, free, at, seconds, mib):
    """A square spike: `mib` taken `at` seconds in, for `seconds`."""
    s = np.round((t - T0) / 1e9, 9)
    free[(s >= at) & (s < at + seconds)] -= mib * MiB


def processes(seconds, held, names=NAMES):
    """A 5 Hz processes stream. `held(pid, s)` is what process `pid` holds `s`
    seconds in: None where it is not on the GPU, -1 where the driver does not
    say. `names(pid, s)` may rename a pid, as a reused one would be."""
    t = T0 + (np.arange(int(seconds * 5)) * 2e8).astype(np.int64)
    states = np.zeros(len(t), dtype=recorder.STATE_DTYPE)
    states["t_mono_ns"] = t
    rows = []
    for ti in t:
        s = (ti - T0) / 1e9
        for pid in NAMES:
            used = held(pid, s)
            if used is not None:
                name = names(pid, s) if callable(names) else names[pid]
                rows.append((ti, 0.0, pid, "graphics", used, name))
    return contention.ProcessStream(states, np.array(rows, dtype=recorder.PROCESS_DTYPE))


def test_each_spike_names_the_process_most_responsible_or_says_why_not():
    """Chrome grows into one spike and a game starts into another; the engine
    and chrome share a third, and the larger is named with its share. A pid
    that another program took over is credited with all it holds. A spike no
    process's gain explains, one too brief for a 5 Hz sample to fall in its
    peak, and one whose cause the driver does not report, name no one, and
    say why."""
    t, free = device(80)
    take(t, free, 10, 2.0, 300)  # chrome grows by 300 MiB
    take(t, free, 20, 2.0, 500)  # the game starts, holding 500 MiB
    take(t, free, 30, 2.0, 300)  # the engine takes 180 MiB, chrome 120
    take(t, free, 40, 2.0, 400)  # nothing on the process list moves
    take(t, free, 50.02, 0.12, 400)  # between two 5 Hz samples, at 50.0 and 50.2 s
    take(t, free, 60, 2.0, 400)  # Xorg's pid, reused by a program holding 400 MiB

    def held(pid, s):
        if pid == 100:
            return (400 if 60 <= s < 62 else 90) * MiB
        if pid == 200:
            return (400 if 10 <= s < 12 else 220 if 30 <= s < 32 else 100) * MiB
        if pid == 300:
            return 500 * MiB if 20 <= s < 22 else None
        return (1180 if 30 <= s < 32 else 1000) * MiB

    def names(pid, s):
        return "newcomer" if pid == 100 and 60 <= s < 62 else NAMES[pid]

    stream = processes(80, held, names)
    found = spikes.find_spikes(t, free)
    named = [contention.attribute(s, stream) for s in found]
    assert [(a.name, a.pid) for a in named] == [
        ("chrome", 200), ("game", 300), ("engine", 400), (None, None), (None, None),
        ("newcomer", 100)]
    assert named[0].gain_bytes == 300 * MiB and named[0].share == pytest.approx(1.0)
    assert named[2].share == pytest.approx(180 / 300)
    assert named[3].unnamed is Unnamed.TOO_SMALL
    assert named[4].unnamed is Unnamed.NO_SAMPLE_DURING
    assert named[5].gain_bytes == 400 * MiB

    unreported = processes(80, lambda pid, s: -1 if pid == 200 else held(pid, s), names)
    assert contention.attribute(found[0], unreported).unnamed is Unnamed.UNREPORTED
    assert contention.attribute(found[0], contention.ProcessStream.absent()).unnamed \
        is Unnamed.NO_STREAM


def test_a_recording_s_statistics_per_action_and_per_hour_with_sensitivity():
    """Spikes of 50, 100 and 200 MiB under their actions, one between them
    and one cut off by the end of the trace: every action is reported, the
    quiet one with a count of 0; a censored spike counts, but its duration,
    a lower bound, joins no distribution. Counts at 32, 64 and 128 MiB, in
    total and per action; without labels, rates per hour of recorded time."""
    t, free = device(3600)
    for at in (10, 20, 30):
        take(t, free, at, 0.5, 100)  # scroll
    for at in (100, 110):
        take(t, free, at, 0.5, 200)  # video
    take(t, free, 200, 0.5, 50)  # idle: too shallow at 64 MiB
    take(t, free, 300, 0.5, 100)  # between actions
    take(t, free, 3599.5, 1.0, 100)  # cut off by the end
    labels = np.array(
        [(T0 + int(at * 1e9), 0.0, event, action) for action, a, b in
         (("scroll", 5, 40), ("video", 95, 120), ("idle", 195, 210), ("end", 3590, 3600))
         for event, at in ((recorder.START, a), (recorder.END, b))],
        dtype=recorder.LABEL_DTYPE)
    samples = np.zeros(len(t), dtype=recorder.DEVICE_DTYPE)
    samples["t_mono_ns"], samples["free_bytes"] = t, free
    stream = contention.ProcessStream.absent()

    results = contention.analyse(samples, stream, labels)
    assert results["sensitivity_mib"]["32"] == {
        "count": 8, "by_action": {"(between actions)": 1, "end": 1, "idle": 1, "scroll": 3,
                                  "video": 2}}
    assert results["sensitivity_mib"]["64"]["count"] == 7
    assert results["sensitivity_mib"]["128"]["count"] == 2
    by_action = results["by_action"]
    assert by_action["idle"]["count"] == 0 and by_action["idle"]["amplitude_mib"] is None
    assert by_action["scroll"]["amplitude_mib"] == {"median": 100.0, "p90": 100.0, "max": 100.0}
    assert by_action["scroll"]["duration_ms"]["median"] == pytest.approx(500, abs=25)
    assert by_action["(between actions)"]["count"] == 1
    assert by_action["end"]["endings"]["censored"] == 1 and by_action["end"]["duration_ms"] is None
    assert results["all"]["attributed"] == {"(none)": 7}
    assert len(results["spikes"]) == 7 and results["spikes"][0]["action"] == "scroll"
    assert results["spikes"][0]["unnamed"] == Unnamed.NO_STREAM.value
    assert "per_hour" not in results

    unlabelled = contention.analyse(samples, stream, None)
    assert "by_action" not in unlabelled
    assert unlabelled["per_hour"]["spikes"] == pytest.approx(7, rel=0.01)
    gapped = samples[(t - T0) % int(600e9) >= int(300e9)]  # half the hour missing
    assert contention.analyse(gapped, stream, None)["recorded_hours"] == \
        pytest.approx(0.5, rel=0.01)
    short = samples[: 60 * RATE]
    assert contention.analyse(short, stream, None)["per_hour"] is None  # too short to rate


def test_a_recording_is_logged_with_every_spike_and_the_sha256_of_its_files(tmp_path):
    path = tmp_path / "trace.csv.gz"
    calls = iter(range(10**6))

    def reader():  # a 200 MiB spike from the second second, for half a second
        s = next(calls) / 100
        free = BASE - (200 * MiB if 1.0 <= s < 1.5 else 0)
        return free, 6 * 2**30 - free

    recorder.record(path, rate_hz=100, duration=2.0, reader=reader,
                    meta={"device": "fake", "model": "Qwen2.5-1.5B", "context_length": 32768,
                          "precision": "FP16"})
    scenario_log = recorder.companion(path, ".scenario.json")
    scenario_log.write_text('{"spans": []}\n')  # as the scenario driver leaves it
    log = tmp_path / "log.jsonl"
    entry = contention.log_recording(path, issue=50, log=log, window_s=0.5)

    assert benchlog.read(log) == [entry]
    assert entry["kind"] == "contention-trace" and entry["model"] == "Qwen2.5-1.5B"
    assert entry["context_length"] == 32768 and entry["precision_tiers"] is None
    assert entry["config"]["recording"]["precision"] == "FP16"
    assert entry["config"]["files"] == {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (path, scenario_log)}
    results = entry["results"]
    assert results["complete"] and not results["process_stream"]
    assert [s["amplitude_mib"] for s in results["spikes"]] == [200.0]

    with gzip.open(tmp_path / "other.csv.gz", "wt") as f:
        f.write("not a trace\n")
    with pytest.raises(ValueError, match="not a contention trace"):
        contention.log_recording(tmp_path / "other.csv.gz", issue=50, log=log)
    assert len(benchlog.read(log)) == 1

    # Before publishing: every file matches what the log records, until one
    # is changed, or is not in the log at all.
    def verify(*files):
        return subprocess.run([sys.executable, str(VERIFY), "--log", str(log),
                               *map(str, files)], capture_output=True, text=True)

    assert verify(path, scenario_log).returncode == 0
    scenario_log.write_text('{"spans": [1]}\n')
    unlogged = tmp_path / "other.csv.gz"
    result = verify(path, scenario_log, unlogged)
    assert result.returncode == 1
    assert f"MISMATCH  {scenario_log}" in result.stdout
    assert f"UNLOGGED  {unlogged}" in result.stdout and f"ok        {path}" in result.stdout


def logged_spikes(sha: str, *rows: tuple[str, float, float | None, float]) -> dict:
    """A "contention-trace" entry of its spikes, a row each: ending, amplitude
    in MiB, rise and duration in ms. Its trace's hash is its own, reversed."""
    return {"sha256": sha, "config": {"trace": f"{sha}.csv.gz", "threshold_mib": 64.0,
                                      "files": {f"{sha}.csv.gz": sha[::-1]}},
            "results": {"spikes": [
                {"ending": e, "amplitude_mib": a, "rise_ms": r, "duration_ms": d,
                 "process": None if a < 100 else "chrome"} for e, a, r, d in rows]}}


def test_rq1s_spikes_are_pooled_over_its_recordings_by_percentile():
    """Every spike of every recording, censored ones aside: their amplitude
    and rise at P10, median, P90 and max, the duration of the recovered,
    the endings, and how many name a process; each recording by its
    entry's hash and its trace's."""
    entries = [logged_spikes("ab", ("lasting", 50, 100, 5000), ("recovered", 150, 200, 300)),
               logged_spikes("cd", ("lasting", 250, None, 5000), ("recovered", 350, 400, 700),
                             ("censored", 1000, 50, 10))]
    pooled = contention.pooled(entries)
    assert pooled["count"] == 4
    assert pooled["endings"] == {"recovered": 2, "lasting": 2, "censored": 1}
    assert pooled["amplitude_mib"] == {"p10": pytest.approx(80), "median": 200, "p90": 320,
                                       "max": 350, "n": 4}
    assert pooled["rise_ms"]["median"] == 200 and pooled["rise_ms"]["n"] == 3
    assert pooled["duration_ms"] == {"p10": pytest.approx(340), "median": 500,
                                     "p90": pytest.approx(660), "max": 700, "n": 2}
    assert pooled["attributed"] == 3
    assert pooled["recordings"] == [{"entry": "ab", "trace": "ab.csv.gz", "sha256": "ba"},
                                    {"entry": "cd", "trace": "cd.csv.gz", "sha256": "dc"}]


def test_the_summary_tool_logs_the_pooled_spikes_and_the_host(tmp_path, monkeypatch, capsys):
    """Over the logged RQ1 recordings, one "contention-summary" entry with the
    pooled spikes and the host, the CPU, memory and CUDA toolkit; refused on
    a log with no recording."""
    tool = load_tool("summarise_contention")
    real = benchlog.environment  # this test runs on a tree being changed
    monkeypatch.setattr(tool.benchlog, "environment",
                        lambda log=benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    log = tmp_path / "benchmark.jsonl"
    benchlog.append("smoke", model=None, context_length=None, precision_tiers=None,
                    config={}, results={}, log=log)
    with pytest.raises(SystemExit):
        tool.main(["--issue", "186", "--log", str(log)])
    entry = logged_spikes("aa", ("lasting", 50, 100, 5000), ("recovered", 150, 200, 300))
    benchlog.append("contention-trace", model=None, context_length=None, precision_tiers=None,
                    config={"issue": 56, **entry["config"]}, results=entry["results"], log=log)
    assert tool.main(["--issue", "186", "--log", str(log)]) == 0
    summary = benchlog.read(log)[-1]
    assert summary["kind"] == "contention-summary"
    assert summary["results"]["spikes"]["count"] == 2
    assert summary["config"]["threshold_mib"] == [64.0]
    machine = summary["results"]["host"]
    assert machine["cpu"] and machine["threads"] >= machine["cores"] >= 1
    assert machine["memory_bytes"] > 2**30 and machine["linux_release"]
    assert "Duration, recovered spikes" in capsys.readouterr().out


def hold_labels(*spans):
    """The labels a hold leaves on the recorder (tools/hold_engine.py
    --labels): `(pid, start_s, end_s)` each, end_s None for a hold never
    ended."""
    rows = []
    for pid, start, end in spans:
        rows.append((T0 + int(start * 1e9), 0.0, recorder.START, contention.hold_action(pid)))
        if end is not None:
            rows.append((T0 + int(end * 1e9), 0.0, recorder.END, contention.hold_action(pid)))
    return np.array(sorted(rows), dtype=recorder.LABEL_DTYPE)


def test_a_day_of_natural_use_is_rated_per_hour_with_the_engine_s_own_spikes_apart():
    """An hour of ordinary use, with the engine held for part of it (#219):
    chrome keeps 300 MiB, a game 500 MiB, chrome takes 200 and 100 MiB for
    half a second each, and the engine loads 1500 MiB, held from 1600 to
    2400 s. The hold's labels make the recording no less unlabelled: its
    rates are per hour, and the engine's spike, by the pid its labels name,
    is counted apart from the contention. A spike cut off by the end is
    counted, outside the rates."""
    t, free = device(3600)
    take(t, free, 100, 3500, 300)  # chrome grows, and keeps it
    take(t, free, 500, 0.5, 200)  # chrome, back at once
    take(t, free, 1000, 2600, 500)  # a game starts
    take(t, free, 1500, 900, 1500)  # the engine loads, and exits at 2400 s
    take(t, free, 2000, 0.5, 100)  # chrome, while the engine is held
    take(t, free, 3599.5, 1.0, 100)  # cut off by the end

    def held(pid, s):
        if pid == 100:
            return 90 * MiB
        if pid == 200:
            return (100 + (300 if s >= 100 else 0) + (200 if 500 <= s < 500.5 else 0)
                    + (100 if 2000 <= s < 2000.5 or s >= 3599.5 else 0)) * MiB
        if pid == 300:
            return 500 * MiB if s >= 1000 else None
        return 1500 * MiB if 1500 <= s < 2400 else None

    samples = np.zeros(len(t), dtype=recorder.DEVICE_DTYPE)
    samples["t_mono_ns"], samples["free_bytes"] = t, free
    stream = processes(3600, held)

    results = contention.analyse(samples, stream, hold_labels((400, 1600, 2400)))
    assert "by_action" not in results and "action" not in results["spikes"][0]
    assert results["holds"] == [{"pid": 400, "start_s": 1600.0, "end_s": 2400.0}]
    assert [(s["process"], s["engine"]) for s in results["spikes"]] == [
        ("chrome", False), ("chrome", False), ("game", False), ("engine", True),
        ("chrome", False), ("chrome", False)]
    rate = results["rate"]
    assert rate["recorded_hours"] == pytest.approx(1, rel=0.01)
    assert rate["engine_spikes"] == 1 and rate["censored"] == 1
    assert rate["per_hour"] == {"spikes": pytest.approx(4, rel=0.01),
                                "recovered": pytest.approx(2, rel=0.01),
                                "lasting": pytest.approx(2, rel=0.01)}
    assert rate["amplitude_mib"]["lasting"] == {"p10": pytest.approx(320), "median": 400,
                                                "p90": pytest.approx(480), "max": 500, "n": 2}
    assert rate["amplitude_mib"]["recovered"]["max"] == 200
    assert rate["amplitude_mib"]["spikes"]["n"] == 4

    # A hold ends where its labels end it, or, never ended, nowhere; beside
    # a scenario's actions it is not one of them.
    # A hold that ran out before its cache was full has no held span; its
    # run's labels still name its pid, and its spikes are still its own.
    run = np.array([(T0 + int(1490e9), 0.0, recorder.START, contention.run_action(400)),
                    (T0 + int(1550e9), 0.0, recorder.END, contention.run_action(400))],
                   dtype=recorder.LABEL_DTYPE)
    ran_out = contention.analyse(samples, stream, run)
    assert ran_out["holds"] == [] and "by_action" not in ran_out
    assert ran_out["rate"]["engine_spikes"] == 1
    assert ran_out["rate"]["per_hour"]["lasting"] == pytest.approx(2, rel=0.01)

    unended = contention.analyse(samples, stream, hold_labels((400, 1600, None)))
    assert unended["holds"] == [{"pid": 400, "start_s": 1600.0, "end_s": None}]
    idle = np.array([(T0 + int(5e9), 0.0, recorder.START, "idle"),
                     (T0 + int(50e9), 0.0, recorder.END, "idle")], dtype=recorder.LABEL_DTYPE)
    both = np.concatenate([idle, hold_labels((400, 1600, 2400))])
    labelled = contention.analyse(samples, stream, both)
    assert set(labelled["by_action"]) == {"idle", "(between actions)"}
    assert labelled["holds"][0]["pid"] == 400 and "rate" not in labelled
    assert contention.analyse(samples[: 60 * RATE], stream, None)["rate"] is None


def test_the_rate_pools_every_natural_recording_over_its_hours():
    """Over #219's recordings: every spike that is not the engine's and was
    not cut off, per hour of all their recorded time, by ending, with the
    amplitudes of each; each recording by its entry's hash and its trace's."""
    a = logged_spikes("ab", ("lasting", 300, 100, 5000), ("recovered", 150, 200, 300))
    b = logged_spikes("cd", ("lasting", 1500, 100, 5000), ("recovered", 350, 400, 700),
                      ("censored", 100, 50, 10))
    a["results"]["recorded_hours"], b["results"]["recorded_hours"] = 1.5, 2.5
    for s in a["results"]["spikes"] + b["results"]["spikes"]:
        s["engine"] = s["amplitude_mib"] == 1500
    pooled = contention.pooled_rate([a, b])
    assert pooled["recorded_hours"] == 4.0
    assert pooled["engine_spikes"] == 1 and pooled["censored"] == 1
    assert pooled["per_hour"] == {"spikes": 0.75, "recovered": 0.5, "lasting": 0.25}
    assert pooled["amplitude_mib"]["recovered"]["median"] == 250
    assert pooled["amplitude_mib"]["lasting"]["n"] == 1
    assert [r["entry"] for r in pooled["recordings"]] == ["ab", "cd"]
    assert contention.pooled_rate([])["per_hour"] is None
    # A recording analysed again counts once, as its latest entry.
    again = {**a, "sha256": "ef"}
    assert contention.pooled_rate([a, b, again])["recorded_hours"] == 4.0
    assert [r["entry"] for r in contention.pooled_rate([a, b, again])["recordings"]] == \
        ["cd", "ef"]


def test_the_summary_tool_logs_the_rate_of_natural_use_apart_from_rq1(tmp_path, monkeypatch,
                                                                     capsys):
    """With --natural, one "contention-rate-summary" entry over #219's
    recordings alone, RQ1's left out, and the rates printed as a table;
    refused on a log with none."""
    tool = load_tool("summarise_contention")
    real = benchlog.environment  # this test runs on a tree being changed
    monkeypatch.setattr(tool.benchlog, "environment",
                        lambda log=benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    log = tmp_path / "benchmark.jsonl"
    for issue, sha in ((56, "aa"), (219, "bb")):
        entry = logged_spikes(sha, ("lasting", 300, 100, 5000), ("recovered", 150, 200, 300))
        entry["results"]["recorded_hours"] = 2.0
        benchlog.append("contention-trace", model=None, context_length=None,
                        precision_tiers=None, config={"issue": issue, **entry["config"]},
                        results=entry["results"], log=log)
        if issue == 56:
            with pytest.raises(SystemExit):
                tool.main(["--issue", "219", "--natural", "--log", str(log)])
    assert tool.main(["--issue", "219", "--natural", "--log", str(log)]) == 0
    summary = benchlog.read(log)[-1]
    assert summary["kind"] == "contention-rate-summary"
    assert summary["config"] == {"issue": 219, "issues": [219], "threshold_mib": [64.0]}
    rates = summary["results"]
    assert rates["recorded_hours"] == 2.0 and rates["per_hour"]["spikes"] == 1.0
    assert [r["trace"] for r in rates["recordings"]] == ["bb.csv.gz"]
    assert "Lasting drops" in capsys.readouterr().out
