"""Live runs (#220): the survival experiment against the real applications
of RQ1's scenario, opened when the cache reaches the take's position and
kept open to the end, and its idle runs, the same generation with nothing
opened, which the decode's slowdown is set against.

Three seams. microinfer.live holds the pure logic: the spans a live or an
idle run plays, a run's clock (its positions against time), the decode
speed over a span and over the same positions of the idle run, and the
summary of the logged runs. live.Apps plays the spans beside the recorder,
tested on a desktop that only records what it is asked. And survival.run
takes the applications in the simulator's place, tested through the
survival tool on Qwen2.5-0.5B, the desktop again a fake.
"""

import importlib.util
import time
from pathlib import Path

import pytest

from conftest import require_model
from microinfer import benchlog, live, recorder, scenario, survival, survival_summary
from microinfer import survival_matrix as matrix
from microinfer.engine import DECODING, PREFILLING
from microinfer.survival import Step

REPO = Path(__file__).resolve().parent.parent
NAME = "qwen2.5-0.5b-instruct"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


class FakeDesktop:
    """Records what it is asked to do, as the scenario's tests' desktop does."""

    browser_name = "chrome"

    def __init__(self, *_, **__):
        self.calls = []

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, *args))
            return {"did": name}
        return call


def steps(start_t, start_position, count, seconds_each, state=DECODING):
    return [Step(start_t + k * seconds_each, state, start_position + k, 16.0, 0)
            for k in range(count)]


# -- the spans ---------------------------------------------------------------------------


def test_a_live_run_opens_rq1_s_applications_in_its_order_and_keeps_them_open():
    """The tabs at 1, 5 and 10, YouTube at 2160p, the WebGL page and VLC at
    2160p, RQ1's spans for them, and then one span with every one of them
    open, which lasts until the run stops it; nothing is closed before."""
    desktop = FakeDesktop()
    timing = scenario.Timing(hold_s=60, gap_s=10)
    spans = live.spans(matrix.LIVE, desktop, timing)
    assert [s.label for s in spans] == [
        "chrome-tabs-1", "chrome-tabs-5", "chrome-tabs-10", "chrome-youtube-2160p",
        "chrome-webgl", "vlc-2160p", live.ALL_OPEN]
    assert [s.hold_s for s in spans[:-1]] == [60] * 6
    assert spans[-1].hold_s >= 24 * 3600


def test_an_idle_run_opens_nothing_and_is_one_span_to_the_end():
    (span,) = live.spans(matrix.IDLE, FakeDesktop(), scenario.Timing())
    assert span.label == "idle" and span.hold_s >= 24 * 3600


# -- the clock and the speeds ------------------------------------------------------------


def test_a_run_s_clock_is_its_decode_positions_against_seconds_from_the_take():
    """Every `every`-th position decoded after the take, and the last, in
    seconds from the take; the prefill and the steps before the take are
    not on it."""
    timeline = (steps(90.0, 100, 4, 1.0, PREFILLING) + steps(99.0, 1000, 10, 0.5))
    assert live.clock(timeline, since=100.0, every=4) == [
        [1002, 0.0], [1006, 2.0], [1009, 3.5]]


def test_the_speed_over_a_span_is_the_positions_it_decoded_over_its_seconds():
    """Interpolated on the clock, and cut where the clock ends, as a run
    that ran out does; a span after the clock has no speed."""
    clock = [[1000, 0.0], [1100, 10.0], [1150, 20.0]]
    assert live.speed(clock, 0.0, 10.0) == {
        "from_position": 1000.0, "to_position": 1100.0, "seconds": 10.0,
        "tokens_per_s": 10.0}
    assert live.speed(clock, 5.0, 40.0)["seconds"] == 15.0  # cut at 20 s
    assert live.speed(clock, 5.0, 40.0)["tokens_per_s"] == pytest.approx(100 / 15)
    assert live.speed(clock, 25.0, 40.0) is None


def test_the_idle_speed_is_over_the_same_positions():
    idle = [[1000, 0.0], [2000, 50.0]]
    assert live.idle_speed(idle, 1000.0, 1100.0) == pytest.approx(20.0)
    assert live.idle_speed(idle, 1900.0, 2100.0) is None  # beyond the idle run's


# -- the summary -------------------------------------------------------------------------


def entry(condition, which, run, *, survived=True, clock=None, spans=None, sha=None):
    """A logged live or idle run, as the survival tool logs it."""
    return {"kind": matrix.LIVE_KIND, "model": survival_summary.MODEL,
            "sha256": sha or f"{condition}-{which}-{run}",
            "config": {"condition": condition, "scenario": which, "run": run,
                       **matrix.GENERATION._asdict()},
            "results": {"survived": survived,
                        "ending": {"state": "complete" if survived else "out of memory",
                                   "positions": 32767 if survived else 20000},
                        "totals": {"plans": 0 if condition != "B6" else 3,
                                   "downgrades_applied": 0 if condition != "B6" else 5,
                                   "returned_mib": 0.0 if condition != "B6" else 300.0},
                        "held": {"effective_bits": 16.0, "fp16_fraction": 1.0},
                        "lowest_headroom_mib": 400.0,
                        "live": {"clock": clock or [[16384, 0.0], [32767, 819.15]],
                                 "spans": spans or [{"label": "idle", "start_s": 0.0,
                                                     "end_s": 819.15}]}}}


def test_the_summary_sets_each_span_s_speed_against_the_idle_run_s_over_its_positions():
    """A live run's spans each with its speed, the idle run's over the
    same positions, and the slowdown between them; a condition's runs
    with their endings, plans and lowest headroom, and the median
    slowdown of each span over them."""
    live_clock = [[16384, 0.0], [17384, 100.0], [18384, 300.0]]  # 10 then 5 tok/s
    spans = [{"label": "chrome-tabs-1", "start_s": 0.0, "end_s": 100.0},
             {"label": live.ALL_OPEN, "start_s": 100.0, "end_s": 300.0}]
    idle_clock = [[16384, 0.0], [18384, 100.0]]  # 20 tok/s throughout
    entries = [entry("B1", matrix.IDLE, 0, clock=idle_clock),
               entry("B1", matrix.LIVE, 0, clock=live_clock, spans=spans),
               entry("B1", matrix.LIVE, 1, clock=live_clock, spans=spans, survived=False)]
    s = live.summarise(entries)
    b1 = s["conditions"]["B1"]
    assert b1["survived"] == 1 and b1["runs"] == 2
    assert b1["idle"] == "B1-idle-0"
    run = b1["live"][0]
    assert run["ending"] == {"state": "complete", "positions": 32767}
    assert run["lowest_headroom_mib"] == 400.0
    tabs, everything = run["spans"]
    assert tabs["tokens_per_s"] == pytest.approx(10.0)
    assert tabs["idle_tokens_per_s"] == pytest.approx(20.0)
    assert tabs["slowdown"] == pytest.approx(0.5)
    assert everything["slowdown"] == pytest.approx(0.75)
    assert b1["slowdown"] == {"chrome-tabs-1": pytest.approx(0.5),
                              live.ALL_OPEN: pytest.approx(0.75)}
    assert set(s["entries"]) == {"B1-idle-0", "B1-live-0", "B1-live-1"}


def test_a_run_logged_again_counts_once_and_a_condition_with_no_idle_run_has_no_slowdown():
    first = entry("B8", matrix.LIVE, 0, sha="first")
    again = entry("B8", matrix.LIVE, 0, sha="again", survived=False)
    s = live.summarise([first, again])
    b8 = s["conditions"]["B8"]
    assert b8["runs"] == 1 and b8["survived"] == 0 and b8["idle"] is None
    assert b8["live"][0]["spans"][0]["slowdown"] is None
    assert s["entries"] == ["again"]


def test_live_runs_are_not_cells_of_the_survival_table_but_the_matrix_takes_them_up(tmp_path):
    """Logged apart, as illustrations of the simulator's results, not
    runs of its matrix; but the matrix tool takes up the ones logged."""
    e = entry("B6", matrix.LIVE, 2)
    assert survival_summary.cell_of(e) is None
    assert matrix.run_of(e) == matrix.MatrixRun("B6", matrix.LIVE, 2)
    assert matrix.generation_of(matrix.LIVE) == matrix.GENERATION


# -- the applications beside the recorder ------------------------------------------------


def test_the_applications_are_played_beside_the_recorder_and_closed_when_it_stops(tmp_path):
    """Started at the take, the spans labelled in the run's own recording,
    the last kept open until close, which cuts it short with its end
    label, closes the desktop and stops the recorder, its files whole."""
    out = tmp_path / "live.csv.gz"
    desktop = FakeDesktop()
    apps = live.Apps(out, desktop, matrix.LIVE, scenario.Timing(hold_s=0.1, gap_s=0.05))
    before = time.monotonic_ns()
    apps.start()
    assert apps.started_ns >= before
    time.sleep(1.5)
    apps.close()
    meta, labels = recorder.read_labels(recorder.labels_path(out))
    assert meta["complete"] and recorder.read(out)[0]["complete"]
    assert list(labels["action"]).count(live.ALL_OPEN) == 2  # its start and end
    assert [s["label"] for s in apps.log][-1] == live.ALL_OPEN
    assert apps.log[-1]["cut_short"]
    assert ("close_all",) in desktop.calls
    assert ("vlc",) in desktop.calls


def test_a_recorder_that_fails_is_raised_at_close(tmp_path, monkeypatch):
    def broken(*_, **__):
        raise RuntimeError("no device")

    monkeypatch.setattr(live.recorder, "record", broken)
    apps = live.Apps(tmp_path / "x.csv.gz", FakeDesktop(), matrix.IDLE)
    with pytest.raises(RuntimeError, match="recorder"):
        apps.start()
        apps.close()


def test_a_run_s_contention_is_a_shortfall_a_schedule_or_the_applications():
    for wrong in ({"shortfall_bytes": 1, "apps": object()},
                  {"schedule": lambda h: None, "apps": object()},
                  {"pulse_s": 1.0, "apps": object()},
                  {"shortfall_bytes": 1, "schedule": lambda h: None}, {}):
        with pytest.raises(ValueError):
            survival.run(None, None, 1, contention_at=1, out="x", simulator_context_bytes=0,
                         **wrong)


# -- the tools ---------------------------------------------------------------------------


def refused(tool, argv, capsys) -> str:
    """What the tool says as it refuses `argv`, before it loads anything."""
    with pytest.raises(SystemExit):
        tool.main(argv)
    return capsys.readouterr().err


def test_the_tool_refuses_a_live_run_with_the_simulator_s_settings(tmp_path, capsys):
    tool = load_tool("survival_experiment")
    for extra in (["--shortfall", "10"], ["--pulse", "5"]):
        err = refused(tool, ["adaptive", "--scenario", matrix.LIVE, *extra,
                             "--out", str(tmp_path / "x.csv.gz"), "--issue", "220"], capsys)
        assert "a live run's contention is the applications" in err


def test_the_matrix_tool_runs_live_and_idle_runs_on_the_matrix_s_generation(tmp_path):
    tool = load_tool("survival_matrix")
    args = tool.argparse.Namespace(issue=220, model="m", log=tmp_path / "b.jsonl")
    cmd = tool.command(matrix.MatrixRun("B8", matrix.LIVE, 1), tmp_path / "x.csv.gz", args)
    assert cmd[2:7] == ["static", "--kv-tier", "INT8", "--scenario", matrix.LIVE]
    assert cmd[cmd.index("--prompt-positions") + 1] == "16384"
    assert cmd[cmd.index("--new-tokens") + 1] == "16384"


@pytest.mark.slow
@pytest.mark.parametrize("which", [matrix.LIVE, matrix.IDLE])
def test_the_tool_logs_a_live_run_and_an_idle_run(which, tmp_path, monkeypatch):
    """On Qwen2.5-0.5B, adaptive: 1024 positions prefilled and 300 decoded,
    the applications, a fake desktop's, opened at 512 and kept open to the
    end. One "live-survival" entry naming its condition, scenario and run,
    with its plans, its clock and its spans on it, its lowest headroom, and
    the scenario's log and labels hashed with the trace."""
    require_model(NAME)
    tool = load_tool("survival_experiment")
    real = benchlog.environment
    monkeypatch.setattr(tool.benchlog, "environment",
                        lambda log=benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    monkeypatch.setattr(tool.rq1_scenario, "Desktop", FakeDesktop)
    monkeypatch.setattr(tool.rq1_scenario, "fetch_video", lambda: Path("video.mp4"))
    log = tmp_path / "benchmark.jsonl"
    out = tmp_path / f"{which}.csv.gz"
    assert tool.main(["adaptive", "--scenario", which, "--run", "0", "--out", str(out),
                      "--issue", "220", "--model", NAME, "--prompt-positions", "1024",
                      "--new-tokens", "300", "--contention-at", "512", "--log", str(log),
                      *(["--hold", "0.2", "--gap", "0.1"] if which == matrix.LIVE else [])
                      ]) == 0
    (e,) = benchlog.read(log)
    assert e["kind"] == matrix.LIVE_KIND
    assert matrix.run_of(e) == matrix.MatrixRun("B6", which, 0)
    r = e["results"]
    assert r["survived"] is True and r["taken_mib"] == 0
    assert r["live"]["clock"][0][1] >= 0.0 and r["live"]["clock"][-1][0] == 1024 + 299
    labels = [s["label"] for s in r["live"]["spans"]]
    assert labels[-1] == (live.ALL_OPEN if which == matrix.LIVE else "idle")
    assert r["lowest_headroom_mib"] > 0 and r["live"]["error"] is None
    files = e["config"]["files"]
    assert f"{which}.labels.csv.gz" in files and f"{which}.scenario.json" in files
    assert e["config"]["live_rule"]["actions"] == (list(live.ACTIONS) if which == matrix.LIVE
                                                   else [])


def test_the_summary_tool_logs_the_live_runs_and_prints_their_table(tmp_path, monkeypatch,
                                                                       capsys):
    tool = load_tool("summarise_live")
    real = benchlog.environment
    monkeypatch.setattr(tool.benchlog, "environment",
                        lambda log=benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    log = tmp_path / "benchmark.jsonl"
    with pytest.raises(SystemExit):  # nothing to summarise
        tool.main(["--issue", "220", "--log", str(log)])
    for e in (entry("B1", matrix.IDLE, 0), entry("B1", matrix.LIVE, 0)):
        benchlog.append(e["kind"], model=e["model"], context_length=None,
                        precision_tiers=None, config=e["config"], results=e["results"],
                        log=log)
    assert tool.main(["--issue", "220", "--log", str(log)]) == 0
    summary = benchlog.read(log)[-1]
    assert summary["kind"] == live.SUMMARY_KIND and summary["config"] == {"issue": 220}
    assert summary["results"]["conditions"]["B1"]["survived"] == 1
    assert len(summary["results"]["entries"]) == 2
    printed = capsys.readouterr().out
    assert "| B1 | 1/1 |" in printed


def test_an_idle_run_of_any_run_number_is_its_condition_s_and_other_models_are_left_out():
    idle = entry("B1", matrix.IDLE, 1, clock=[[16384, 0.0], [32767, 819.15]])
    other = {**entry("B6", matrix.LIVE, 0), "model": "another-model"}
    s = live.summarise([idle, entry("B1", matrix.LIVE, 0), other])
    assert s["conditions"]["B1"]["idle"] == "B1-idle-1"
    assert "B6" not in s["conditions"]


def test_applications_that_fail_are_logged_with_the_error_and_closing_twice_is_once(
        tmp_path, monkeypatch):
    """A failure of the applications' thread does not lose the run: its
    error is kept for the log. A second close, as survival.run's finally
    makes after a failed start, does nothing."""
    def broken(*_, **__):
        raise RuntimeError("the desktop is gone")

    monkeypatch.setattr(live.scenario, "run", broken)
    apps = live.Apps(tmp_path / "x.csv.gz", FakeDesktop(), matrix.IDLE)
    apps.start()
    apps.close()
    apps.close()
    assert "the desktop is gone" in apps.error


def test_the_tool_refuses_a_span_s_timing_for_a_run_that_opens_nothing(tmp_path, capsys):
    tool = load_tool("survival_experiment")
    for which in ("S1", "S5", matrix.IDLE):
        err = refused(tool, ["adaptive", "--scenario", which, "--gap", "5",
                             "--out", str(tmp_path / "x.csv.gz"), "--issue", "220"], capsys)
        assert "--hold and --gap" in err
