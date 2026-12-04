"""Engine hold mode: a generation kept in progress for as long as a scenario
runs (#51), and what it records when contention takes the memory it needs
(#52).

RQ1's with-engine runs need the engine holding a full context, decoding the
whole time. The window ends, the hold must not: holding prefills the
context less a span to decode, decodes to the end of the window, then goes
back to the end of the prompt and decodes the span again, over the same
pages. Its memory is that of the full context from the first pass on.

Tested on Qwen2.5-0.5B over a short context, which rewinds every few
seconds; the tool is the same code at 32K on 1.5B.
"""

import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import require_model
from microinfer import Engine, contention, nvml, recorder

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "hold_engine.py"
MODEL = "qwen2.5-0.5b-instruct"


@pytest.fixture(scope="module")
def engine():
    e = Engine(require_model(MODEL))
    e.load_weights()
    return e


def test_holding_decodes_the_span_again_and_again_as_a_fresh_generation_would(engine):
    """Each pass after a rewind is exactly what generating from the prompt
    and the token it starts from gives: nothing of the pass before is read.
    The cache holds the full context and does not grow from pass to pass."""
    prompt = np.random.default_rng(51).integers(0, 1000, 120).astype(np.int32)
    context = 160
    stop = threading.Event()
    passes, cache_bytes, states = [], [], set()

    def report(state, position, token):
        states.add(state)
        if state != "decoding":
            return
        assert len(prompt) < position <= context
        if position == len(prompt) + 1:  # a pass begins
            passes.append([])
            cache_bytes.append(engine.footprint().kv_cache)
        passes[-1].append(token)
        if len(passes) == 4 and len(passes[-1]) == context - len(prompt):
            stop.set()

    engine.hold(prompt, context=context, stop=stop, report=report)

    assert states == {"prefilling", "decoding"}
    span = context - len(prompt)
    assert [len(p) for p in passes] == [span] * 4
    first = engine.generate(prompt, span + 1, stop_at_eos=False)
    assert list(first[1:]) == passes[0]
    for before, after in zip(passes, passes[1:]):
        again = engine.generate(np.append(prompt, before[-1]), span, stop_at_eos=False)
        assert list(again) == after
    assert cache_bytes[1] == cache_bytes[2] == cache_bytes[3] > 0
    assert engine.footprint().kv_cache == 0  # released on stopping

    stopped_early = []

    def stop_at_once(state, position, token):
        stopped_early.append(state)
        stop.set()

    stop.clear()
    long_prompt = np.random.default_rng(1).integers(0, 1000, 2000).astype(np.int32)
    engine.hold(long_prompt, context=2100, stop=stop, report=stop_at_once)
    assert stopped_early == ["prefilling"]  # stopped after the first chunk, not the fourth

    with pytest.raises(ValueError, match="FP16"):
        Engine(require_model(MODEL), kv_tier="INT8").hold(prompt, context=context, stop=stop)
    with pytest.raises(ValueError, match="context"):
        engine.hold(prompt, context=len(prompt), stop=stop)


def test_other_threads_run_while_the_engine_works(engine):
    """The extension releases the GIL while the device works, and while it
    frees what a step used, which waits for the work queued before it: a
    thread beside a long prefill, as the status writer and the pressure
    monitor are, is never held up for as long as a chunk takes."""
    ticks, done = [], threading.Event()

    def tick():
        while not done.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.005)

    ticker = threading.Thread(target=tick)
    ticker.start()
    prompt = np.random.default_rng(0).integers(1000, 100000, 4096).astype(np.int32)
    engine.generate(prompt, 1)
    done.set()
    ticker.join()
    assert np.diff(ticks).max() < 0.1


def read_status(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def test_the_tool_reports_its_state_every_second_and_gives_everything_back(tmp_path):
    """Run as RQ1 runs it: loading, prefilling, then decoding until told to
    stop, the status file rewritten at least once a second throughout, as
    the spec asks (it aims at four). On SIGTERM it stops cleanly, says so,
    and leaves nothing on the device."""
    require_model(MODEL)
    status = tmp_path / "hold.json"
    proc = subprocess.Popen([sys.executable, str(TOOL), "--model", MODEL, "--context", "2048",
                             "--decode-positions", "256", "--status", str(status)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        seen, stamps = set(), []
        end = time.monotonic() + 120
        while time.monotonic() < end:
            s = read_status(status)
            if s is not None:
                seen.add(s["state"])
                stamps.append((time.monotonic_ns(), s["t_mono_ns"]))
                if s["state"] == "decoding" and s["tokens_per_second"] > 0 \
                        and len([1 for _, u in stamps if u > stamps[-1][1] - 3e9]) > 20:
                    break
            time.sleep(0.1)
        assert s is not None and s["state"] == "decoding", (s, proc.poll())
        assert s["pid"] == proc.pid and s["context"] == 2048
        assert 1792 < s["position"] <= s["held_positions"] <= 2048
        assert s["tokens_per_second"] > 10
        assert {"loading", "decoding"} <= seen
        # Never more than a second between one write and the next seen.
        written = np.unique([u for _, u in stamps])
        assert np.diff(written).max() < 1.2e9
        assert proc.pid in {p.pid for p in nvml.processes()}

        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        _, err = proc.communicate(timeout=10)
        if proc.returncode != 0:
            print(err, file=sys.stderr)
    assert read_status(status)["state"] == "stopped"
    assert proc.pid not in {p.pid for p in nvml.processes()}


def test_a_hold_labels_its_span_on_a_listening_recorder(tmp_path):
    """In a day of natural use (#219), the hold tells the recorder when it
    runs, and when its cache is full and when it ends, naming its pid, so
    that its spikes are set apart and the held span can be replayed with
    the engine taken off. A --labels that is not a FIFO is
    refused before anything loads."""
    trace, fifo = tmp_path / "day.csv.gz", tmp_path / "labels.fifo"
    refused = subprocess.run([sys.executable, str(TOOL), "--status", str(tmp_path / "h.json"),
                              "--labels", str(fifo)], capture_output=True, text=True,
                             timeout=60)
    assert refused.returncode == 2 and "FIFO" in refused.stderr
    require_model(MODEL)

    stop = threading.Event()
    recording = threading.Thread(target=recorder.record, args=(trace, 50.0), kwargs={
        "stop": stop, "reader": lambda: (2**30, 2**30), "labels": fifo})
    recording.start()
    status = tmp_path / "hold.json"
    deadline = time.monotonic() + 10
    while not fifo.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    proc = subprocess.Popen([sys.executable, str(TOOL), "--model", MODEL, "--context", "1024",
                             "--decode-positions", "128", "--status", str(status),
                             "--labels", str(fifo)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            s = read_status(status)
            if s is not None and s["held_positions"] == 1024 and s["position"] < 1024:
                break  # rewound: the cache was full a pass ago
            time.sleep(0.1)
        full_ns = time.monotonic_ns()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 0
        stopped_ns = time.monotonic_ns()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=10)
        stop.set()
        recording.join()
    _, labels = recorder.read_labels(recorder.labels_path(trace))
    (hold,) = contention.holds(labels)
    assert hold.pid == proc.pid
    assert hold.start_ns < full_ns < hold.end_ns < stopped_ns
    # Its run spans the held span, from before the load to the exit.
    assert list(zip(labels["event"], labels["action"])) == [
        ("start", contention.run_action(proc.pid)), ("start", contention.hold_action(proc.pid)),
        ("end", contention.hold_action(proc.pid)), ("end", contention.run_action(proc.pid))]


#: Another process that takes every granule the device has, and goes on
#: taking any another process gives back, as contention does, so that the
#: desktop freeing a little cannot keep the hold going.
HOG = """
import time
from microinfer import _microinfer as m
g = m.granule_bytes()
cache = m.PagedKVCache([g] * 4, [8192, 0, 0, 0])
n, full = 0, False
end = time.monotonic() + 300
while time.monotonic() < end:
    try:
        cache.allocate(0, n, m.Tier.FP16)
        n += 1
    except m.OutOfMemory:
        if not full:
            full = True
            print(n, flush=True)
        time.sleep(0.01)
"""


@pytest.mark.slow
def test_out_of_memory_is_recorded_and_the_tool_exits_with_nothing_held(tmp_path):
    """Another process takes every granule the device has left while the
    hold is still growing its cache: the next allocation fails. The status
    file records when, at what position, the headroom then and the
    allocation that failed; the tool exits, with its own code, and holds
    nothing on the device."""
    require_model(MODEL)
    status = tmp_path / "hold.json"
    proc = subprocess.Popen([sys.executable, str(TOOL), "--model", MODEL, "--context", "16384",
                             "--decode-positions", "15872", "--status", str(status)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    hog = None
    try:
        end = time.monotonic() + 120
        while time.monotonic() < end:
            s = read_status(status)
            if s is not None and s["state"] == "decoding":
                break
            time.sleep(0.1)
        assert s is not None and s["state"] == "decoding", (s, proc.poll())
        hog = subprocess.Popen([sys.executable, "-c", HOG], stdout=subprocess.PIPE, text=True)
        assert int(hog.stdout.readline()) > 0  # the device is full
        full = time.monotonic_ns()
        assert proc.wait(timeout=120) == 3
    finally:
        for p in (proc, hog):
            if p is not None and p.poll() is None:
                p.kill()
        if hog is not None:
            hog.wait(timeout=30)  # the device is not the next test's until it is gone
        _, err = proc.communicate(timeout=10)
        if proc.returncode not in (3, -signal.SIGKILL):
            print(err, file=sys.stderr)

    s = read_status(status)
    assert s["state"] == "out_of_memory"
    failure = s["failure"]
    assert failure["phase"] == "decoding" and failure["position"] > 512
    assert full - 10**9 < failure["t_mono_ns"] < time.monotonic_ns()
    assert 0 <= failure["headroom_bytes"] < 64 * 2**20
    # What the extension names: a page and the granule it needed, or the
    # few bytes of a step's token ids.
    allocation = failure["allocation"]
    assert ("page (layer" in allocation and failure["headroom_at"] == "failure") or \
        "cudaMalloc of" in allocation, allocation
    # Released before the status said so: what remains is the CUDA context.
    assert 0 < failure["held_after_release_bytes"] < 256 * 2**20
    assert proc.pid not in {p.pid for p in nvml.processes()}
