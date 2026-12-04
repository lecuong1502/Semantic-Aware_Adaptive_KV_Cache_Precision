"""Evaluating the pressure monitor on synthetic and replayed contention, the
summary across both (#64, #65), and the grid at each K (#159).

Ground truth is the recorder's trace with the monitor's thresholds applied,
never the monitor's own events. Tested on traces and events written here,
whose every episode is known, and on the grid's schedule.
"""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from conftest import each, load_tool
from microinfer import benchlog, evaluation, patterns, recorder
from microinfer.footprint import MIB
from microinfer.monitor import DEFAULT, GREEN, RED, YELLOW, PressureEvent, Thresholds

T = Thresholds(red_below_bytes=512 * MIB, yellow_below_bytes=1024 * MIB, persist_polls=3)
MS = 1_000_000


def trace(levels_ms):
    """A 50 Hz trace of headroom from (from_ms, headroom) steps, to 10 s."""
    t = np.arange(0, 10_000, 20) * MS
    free = np.zeros(len(t), dtype=np.int64)
    for start, headroom in levels_ms:
        free[t >= start * MS] = headroom
    return t, free


def red(at_ms, previous=YELLOW):
    return PressureEvent(at_ms * MS, 0, previous, RED, 100 * MIB)


def back(at_ms):
    """The monitor leaving RED."""
    return PressureEvent(at_ms * MS, 0, RED, YELLOW, 800 * MIB)


def episode(start_ms, end_ms):
    return evaluation.Episode(start_ms * MS, end_ms * MS)


def test_true_red_episodes_come_from_the_trace_by_the_thresholds():
    """Runs of samples below RED, from the first below to the first back at
    or above; one the trace ends in runs to its end."""
    t, free = trace([(0, 2000 * MIB), (1000, 100 * MIB), (1300, 800 * MIB), (5000, 511 * MIB),
                     (5040, 2000 * MIB), (9000, 0)])
    assert evaluation.true_red(t, free, T) == [episode(1000, 1300), episode(5000, 5040),
                                               episode(9000, 9980)]


def test_latency_false_negatives_and_false_positives_are_counted_against_the_truth():
    """An episode of 100 ms or more is detected by the first unused RED event
    from its start to one poll after its end: its latency, in ms and polls.
    One with none is a false negative, counted apart if shorter than K + 1
    polls, as the monitor cannot catch it; one that begins with the monitor
    still RED is counted apart too; one shorter than 100 ms is none of them.
    A RED event with no true RED over the K polls that settled it, one poll
    either side, is a false positive. `within` keeps what begins in it."""
    episodes = [episode(1000, 1300), episode(3000, 3500), episode(5000, 5040),
                episode(7000, 7120)]
    recovered = [back(1400), back(3600), back(7300)]

    def scores(events, latencies_ms, missed, below_k, already, false_positives,
               within=None):
        s = evaluation.score(episodes, events, T, within=within)
        assert s.latencies_ms == pytest.approx(latencies_ms)
        assert s.latencies_polls == pytest.approx([ms / 50 for ms in latencies_ms])
        assert (s.missed_detectable, s.missed_below_k, s.already_red, s.false_positives) == (
            missed, below_k, already, false_positives)

    each([
        # The 120 ms episode ends before K polls could report it; the late
        # event after it is not false, for RED was there.
        ([red(1150), red(3160), red(7240)] + recovered, [150, 160], 0, 1, 0, 0),
        # The second episode missed; an event at 6 s, far from any, is false,
        # and the monitor is still RED when the last episode begins.
        ([red(1150), red(6000)] + recovered, [150], 1, 0, 1, 1),
        # Only RED events count, and each detects one episode at most.
        ([PressureEvent(1150 * MS, 0, GREEN, YELLOW, 0), red(1160), red(1250), red(3100),
          red(7100)] + recovered, [160, 100, 100], 0, 0, 0, 0),
        # Never back from RED: the later episodes begin already RED.
        ([red(1150)], [150], 0, 0, 2, 0),
        ([red(1150), red(3160)] + recovered, [160], 0, 0, 0, 0, (2000 * MS, 4000 * MS)),
    ], scores)
    # Measured at exactly K + 1 polls, an episode may have been a sample shorter.
    edge = evaluation.score([episode(0, 200), episode(1000, 1220)], [], T)
    assert (edge.missed_below_k, edge.missed_detectable) == (1, 1)


def test_the_grid_schedule_takes_a_base_then_each_cell_in_turn_and_is_scored_per_cell():
    """The base is taken first and kept, so that headroom starts in GREEN;
    each cell's pulses follow in turn, a gap apart, seeded gaps a fraction
    of a poll longer; and the schedule gives everything back at its end.
    Each pulse's start is when the simulator began its first change, not
    when the change returned: the device shows memory taken while the
    allocator's calls are still running (#159). A cell is scored on what
    begins from its pulses' starts to the next."""
    cells = [evaluation.Cell(256 * MIB, ramp_s=0.0, plateau_s=0.5),
             evaluation.Cell(512 * MIB, ramp_s=0.2, plateau_s=0.1)]
    grid = evaluation.grid_schedule(cells, base_bytes=1024 * MIB, repeats=2, gap_s=1.0,
                                    lead_s=2.0, resolution_s=0.02)
    s = grid.schedule
    assert s.at(0.0) == 1024 * MIB and s.at(1.9) == 1024 * MIB
    assert [p.cell for p in grid.pulses] == [0, 0, 1, 1]
    starts = [p.start_s for p in grid.pulses]
    assert starts == pytest.approx([2.0, 3.5, 5.0, 6.5])
    assert s.at(2.25) == 1280 * MIB and s.at(3.0) == 1024 * MIB
    assert s.at(5.0 + 0.2 + 0.05) == 1536 * MIB
    assert s.points[-1][1] == 0 and s.duration_s > starts[-1] + 0.6
    assert all(b % patterns.granule_bytes() == 0 for _, b in s.points)
    jittered = [p.start_s for p in evaluation.grid_schedule(
        cells, 1024 * MIB, repeats=2, gap_s=1.0, lead_s=2.0, seed=7).pulses]
    extra = np.diff(jittered) - np.diff(starts)
    assert all(0 <= x < 0.05 for x in extra) and len(set(np.round(extra, 9))) > 1

    started = 10**12
    # The simulator's changes: every point of the schedule, begun 1 ms late
    # and returned 8 ms late.
    changes = [{"scheduled_ns": started + int(t * 1e9), "late_s": 0.001,
                "applied_ns": started + int(t * 1e9) + 8 * MS} for t, _ in s.points]
    at = evaluation.pulse_starts(grid, started, changes)
    # A ramp's first change is one step of the schedule's resolution in.
    assert all(1 * MS <= a - started - int(t * 1e9) <= 21 * MS for a, t in zip(at, starts))
    assert at[0] - started - int(starts[0] * 1e9) == 1 * MS  # a sheer edge's is its first
    ms = [a // MS for a in at]
    # The first pulse's RED begins before its change returned.
    episodes = [episode(ms[0] + 4, ms[0] + 400), episode(ms[2] + 50, ms[2] + 300)]
    events = [red(ms[0] + 154), back(ms[0] + 500), red(ms[1] + 100), back(ms[1] + 400)]
    first, second = evaluation.score_cells(grid, at, started + int(s.duration_s * 1e9),
                                           episodes, events, T)
    assert (first.episodes, first.latencies_ms, first.false_positives) == (1, [150.0], 1)
    assert first.missed_detectable == 0
    assert (second.episodes, second.missed_detectable, second.red_events) == (1, 1, 0)


def entry(sha, workload, recording=None, latencies=(), missed=0, false=0, to_s=None,
          persist_polls=DEFAULT.persist_polls, hold=None):
    """A monitor-evaluation entry, its thresholds ADR-0013's but for K."""
    thresholds = asdict(replace(DEFAULT, persist_polls=persist_polls))
    return {"sha256": sha, "kind": "monitor-evaluation", "git_commit": f"commit-{sha}",
            "config": {"workload": workload, "recording": recording, "to_s": to_s,
                       "thresholds": thresholds, "amplitudes_mib": [768, 1152],
                       **({} if hold is None else {"hold": hold})},
            "results": {"overall": {"episodes": len(latencies) + missed,
                                    "detectable": len(latencies) + missed,
                                    "latencies_ms": list(latencies),
                                    "latencies_polls": [x / 50 for x in latencies],
                                    "missed_detectable": missed, "missed_below_k": 0,
                                    "already_red": 0, "false_positives": false,
                                    "red_events": len(latencies) + false}}}


def test_the_summary_pools_the_latest_uncorrected_evaluation_of_each_workload():
    """Per workload, the latest entry of the grid and of each recording
    replayed whole that no correction supersedes: their episodes, false
    negatives and false positives summed, their latencies pooled. A
    correction that amends, and says it does not supersede, leaves it in; a
    replay of part of a recording is not that recording's, and an evaluation
    at another K than ADR-0013's is not the monitor's (#159)."""
    entries = [
        entry("a", "synthetic grid", latencies=[100], missed=1),
        {"kind": "correction", "results": {"corrects": ["a"]}},
        entry("b", "synthetic grid", latencies=[110, 130]),
        entry("c", "replayed RQ1 recording", "r1.csv.gz", latencies=[400]),
        entry("d", "replayed RQ1 recording", "r1.csv.gz", latencies=[150], false=1),
        entry("e", "replayed RQ1 recording", "r2.csv.gz", latencies=[90, 170]),
        {"kind": "correction", "results": {"corrects": ["b"], "supersedes": False}},
        entry("g", "replayed RQ1 recording", "r2.csv.gz", latencies=[5], to_s=60.0),
        entry("h", "synthetic grid", latencies=[60], persist_polls=1),
        {"kind": "decode-throughput", "sha256": "f"},
    ]
    s = evaluation.summarise(entries)
    grid, replays = s["synthetic grid"], s["replayed RQ1 recording"]
    assert grid["entries"] == ["b"] and grid["episodes"] == 2 and grid["missed_detectable"] == 0
    assert replays["entries"] == ["d", "e"] and replays["episodes"] == 3
    assert replays["false_positives"] == 1
    assert replays["latency_ms"]["median"] == 150 and replays["latency_ms"]["max"] == 170


def test_natural_use_is_summarised_a_hold_at_a_time_apart_from_rq1():
    """A day of natural use is replayed a hold at a time, each from its
    start to its end (#219): the latest replay of each hold enters the
    summary, under a workload of its own, though none runs to the
    recording's end; a replay of part of a hold has no hold to name."""
    natural = evaluation.NATURAL_WORKLOAD
    entries = [
        entry("a", natural, "day1.csv.gz", latencies=[300], to_s=900.0, hold=1),
        entry("b", natural, "day1.csv.gz", latencies=[100], to_s=900.0, hold=1),
        entry("c", natural, "day1.csv.gz", latencies=[120, 140], to_s=3000.0, hold=2),
        entry("d", natural, "day2.csv.gz", missed=1, false=1, to_s=500.0, hold=1),
        entry("e", natural, "day2.csv.gz", latencies=[9], to_s=200.0),
        entry("f", "replayed RQ1 recording", "r1.csv.gz", latencies=[110]),
    ]
    s = evaluation.summarise(entries)
    assert s["replayed RQ1 recording"]["entries"] == ["f"]
    held_out = s[natural]
    assert held_out["entries"] == ["b", "c", "d"] and held_out["episodes"] == 4
    assert held_out["missed_detectable"] == 1 and held_out["false_positives"] == 1
    assert held_out["latency_ms"]["max"] == 140


def test_the_grid_at_each_k_is_its_latest_uncorrected_evaluation():
    """Per K, the latest grid that no correction supersedes, its thresholds
    otherwise ADR-0013's, with its counts, latencies, entry and code (#159);
    no replay. Grids at other code, or of another shape, are refused."""
    entries = [
        entry("a", "synthetic grid", latencies=[120, 200]),
        entry("b", "synthetic grid", latencies=[60], false=2, persist_polls=1),
        entry("c", "synthetic grid", latencies=[50, 70], false=3, persist_polls=1),
        {"kind": "correction", "results": {"corrects": ["c"]}},
        entry("d", "synthetic grid", latencies=[300], missed=1, persist_polls=5),
        entry("e", "replayed RQ1 recording", "r1.csv.gz", latencies=[10], persist_polls=5),
    ]
    other_red = entry("f", "synthetic grid", latencies=[1], persist_polls=5)
    other_red["config"]["thresholds"]["red_below_bytes"] = 256 * MIB
    for e in entries:
        e["git_commit"] = "one"
    by_k = evaluation.grid_by_persist_polls([*entries, other_red])
    assert list(by_k) == [1, 3, 5]
    assert (by_k[1]["entry"], by_k[1]["commit"], by_k[1]["false_positives"]) == \
        ("b", "one", 2)
    assert by_k[3]["latency_ms"]["median"] == 160 and by_k[3]["episodes"] == 2
    assert (by_k[5]["entry"], by_k[5]["missed_detectable"]) == ("d", 1)
    later = entry("g", "synthetic grid", latencies=[2], persist_polls=5)
    with pytest.raises(ValueError, match="code or shape"):
        evaluation.grid_by_persist_polls([*entries, later])
    later["git_commit"], later["config"]["repeats"] = "one", 5
    with pytest.raises(ValueError, match="code or shape"):
        evaluation.grid_by_persist_polls([*entries, later])


def clean_tree(monkeypatch, *tools):
    """The tools' benchmark logs read a clean tree: these tests run on a
    tree being changed."""
    real = benchlog.environment
    for tool in tools:
        monkeypatch.setattr(tool.benchlog, "environment",
                            lambda log=benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})


def test_the_tools_take_k_and_summarise_the_grid_at_each(tmp_path, monkeypatch, capsys):
    """The evaluation refuses a K below one before it loads anything, and a
    K for a replay; the summary of the grid at each K is logged and printed,
    one row a K, and RQ2's summary leaves the other K out (#159)."""
    evaluate, summarise = load_tool("evaluate_monitor"), load_tool("summarise_monitor")
    with pytest.raises(SystemExit):
        evaluate.main(["grid", "--out", str(tmp_path / "grid.csv.gz"), "--issue", "159",
                       "--persist-polls", "0"])
    with pytest.raises(SystemExit):
        evaluate.main(["replay", "--recording", "r.csv.gz", "--out",
                       str(tmp_path / "replay.csv.gz"), "--issue", "159",
                       "--persist-polls", "1"])
    log = tmp_path / "benchmark.jsonl"
    clean_tree(monkeypatch, summarise)
    log.write_text("")
    with pytest.raises(SystemExit):  # nothing to summarise yet
        summarise.main(["--issue", "159", "--hysteresis", "--log", str(log)])
    for k, latencies in ((5, [300]), (1, [60, 80]), (3, [120])):
        e = entry("-", "synthetic grid", latencies=latencies, persist_polls=k)
        benchlog.append("monitor-evaluation", model="m", context_length=None,
                        precision_tiers=None, config=e["config"], results=e["results"],
                        log=log)
    capsys.readouterr()
    assert summarise.main(["--issue", "159", "--hysteresis", "--log", str(log)]) == 0
    rows = [r for r in capsys.readouterr().out.splitlines() if r[:4] in ("| 1 ", "| 3 ", "| 5 ")]
    assert [r[:3] for r in rows] == ["| 1", "| 3", "| 5"]
    logged = list(benchlog.read(log))[-1]
    assert logged["kind"] == "monitor-hysteresis-summary"
    assert logged["results"]["1"]["episodes"] == 2
    assert summarise.main(["--issue", "159", "--log", str(log)]) == 0
    assert list(benchlog.read(log))[-1]["results"]["synthetic grid"]["episodes"] == 1


def test_a_grid_is_rescored_from_its_files(tmp_path, monkeypatch, capsys):
    """A grid's evaluation, scored again from its trace, the simulator's
    changes and the monitor's events, is logged as an entry of the same
    config naming the one it rescores. A sheer edge's RED, begun before its
    change returned, is its own pulse's (#159). A file changed since is
    refused."""
    evaluate = load_tool("evaluate_monitor")
    log, out = tmp_path / "benchmark.jsonl", tmp_path / "grid.csv.gz"
    clean_tree(monkeypatch, evaluate)
    config = {"workload": "synthetic grid", "repeats": 2, "gap_s": 1.0, "lead_s": 1.0,
              "phase_seed": evaluate.SEED, "start_headroom_mib": 1536.0,
              "amplitudes_mib": [1408.0], "ramps_s": [0.0], "plateaus_s": [0.5],
              "base_bytes": 512 * MIB, "thresholds": asdict(T),
              "min_episode_s": evaluation.MIN_EPISODE_S}
    grid = evaluation.grid_schedule([evaluation.Cell(1408 * MIB, 0.0, 0.5)], 512 * MIB, 2,
                                    1.0, 1.0, seed=evaluate.SEED)
    started = 10**12
    changes = [{"scheduled_ns": started + int(t * 1e9), "late_s": 0.001,
                "applied_ns": started + int(t * 1e9) + 30 * MS} for t, _ in grid.schedule.points]
    recorder.companion(out, ".events.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in changes))
    recorder.companion(out, ".replay.json").write_text(json.dumps({"started_ns": started}))
    t = started + np.arange(int(grid.schedule.duration_s * 50)) * 20 * MS
    rises = [started + int(t * 1e9) for t, b in grid.schedule.points if b > 512 * MIB]
    reds = [(r + 5 * MS, r + 505 * MS) for r in rises]  # before the change returned
    free = np.where([any(a <= x < b for a, b in reds) for x in t], 300 * MIB, 2000 * MIB)
    trace = recorder._TraceWriter(out, recorder.FORMAT, {}, recorder.COLUMNS)
    for ti, f in zip(t, free):
        trace.row(int(ti), 0.0, int(f), 1000 * MIB, 1000)
    trace.close({"samples": len(t), "missed": 0})
    events = [PressureEvent(started - 10**9, 0, None, GREEN, 2000 * MIB)]
    for a, b in reds:
        events += [PressureEvent(a + 150 * MS, 1, GREEN, RED, 300 * MIB),
                   PressureEvent(b + 150 * MS, 2, RED, GREEN, 2000 * MIB)]
    pressure = recorder.companion(out, ".pressure.jsonl")
    pressure.write_text("".join(json.dumps(asdict(e)) + "\n" for e in events))
    files = [out, recorder.companion(out, ".events.jsonl"),
             recorder.companion(out, ".replay.json"), pressure]
    config["files"] = {f.name: benchlog.file_sha256(f) for f in files}
    benchlog.append("monitor-evaluation", model="m", context_length=1088,
                    precision_tiers={"FP16": 1.0}, config={**config, "issue": 64},
                    results={"overall": {}, "cells": [], "missed_polls": 0}, log=log)
    shape = ["rescore", "--out", str(out), "--issue", "159", "--log", str(log)]
    assert evaluate.main(shape) == 0
    first, rescored = list(benchlog.read(log))
    assert rescored["config"] == {**config, "issue": 159, "rescores": first["sha256"]}
    (cell,) = rescored["results"]["cells"]
    assert (cell["episodes"], cell["missed_detectable"]) == (2, 0)
    assert cell["latencies_ms"] == pytest.approx([135.0, 135.0])  # from the sample at 20 ms
    assert rescored["results"]["overall"]["episodes"] == 2
    assert rescored["results"]["missed_polls"] == 0
    assert evaluate.main(shape) == 0  # again: the run's entry, not its rescore
    assert list(benchlog.read(log))[-1]["config"]["rescores"] == first["sha256"]
    pressure.write_text("")
    with pytest.raises(SystemExit):
        evaluate.main(shape)
