"""Restart baselines: catch the out-of-memory error and resume (#218, Seam A).

A static FP16 engine whose allocation fails can answer it without adapting:

- **R1, restart** (`kv_on_oom="restart"`): keep the token ids, free the
  cache, prefill them again into a cache at INT8 if the whole generation
  fits there, else INT4, and run the failed step again.
- **R2, spill** (`kv_on_oom="spill"`): copy the whole cache to host memory,
  free it, and re-admit it at that tier, quantised from the FP16 rows it
  stored, and run the failed step again.

The failures are made where the allocator raises them, in the cache's
reserve, as test_emergency_downgrade makes them; what answers them is real.
Each answer is checked against what it claims to be: R1's tokens after the
failure are a fresh generation's at the new tier, from the ids it kept, and
R2's a conversation's at that tier started from the same FP16 rows.
"""

import dataclasses

import numpy as np
import pytest

from conftest import require_model
from microinfer import Engine, _microinfer, model
from microinfer import engine as engine_module
from microinfer.engine import COMPLETE

NAME = "qwen2.5-0.5b-instruct"
FIRST = 20  # the decode step refused: the one that feeds the 20th token
TOKENS = 40


def make(**kwargs) -> Engine:
    e = Engine(require_model(NAME), prefill_chunk=256, **kwargs)
    e.load_weights()
    return e


@pytest.fixture(scope="module")
def restarting() -> Engine:
    return make(kv_on_oom="restart")


@pytest.fixture(scope="module")
def spilling() -> Engine:
    return make(kv_on_oom="spill")


@pytest.fixture(scope="module")
def at_int8() -> Engine:
    return make(kv_tier="INT8")


@pytest.fixture(scope="module")
def at_int4() -> Engine:
    return make(kv_tier="INT4")


def failing_at(monkeypatch, tokens, times):
    """Make reserving `tokens` positions or more fail, `times` times in all
    (None for every time); returns the list of the sizes refused."""
    refused = []
    real = model.PagedCache.reserve

    def reserve(cache, n):
        if n >= tokens and (times is None or len(refused) < times):
            refused.append(n)
            raise _microinfer.OutOfMemory(f"simulated: reserving {n} positions")
        real(cache, n)

    monkeypatch.setattr(model.PagedCache, "reserve", reserve)
    return refused


def free_bytes(monkeypatch, nbytes):
    """What the engine reads as free once it has freed its cache."""
    monkeypatch.setattr(Engine, "_free_bytes", lambda self: nbytes)


def prompt(n, seed):
    return np.random.default_rng(seed).integers(1000, 100_000, n).astype(np.int32)


# -- the spill -------------------------------------------------------------------------------


def test_a_spill_copies_to_the_host_what_the_cache_stored(spilling):
    """KVPages.spill: every layer's keys and values, as store() wrote them,
    the rows a snapshot of the same turn keeps."""
    ids = prompt(300, 2181)
    with spilling.conversation(for_snapshot=True) as chat:
        chat.turn(ids, 5, stop_at_eos=False)
        cache = chat._cache
        spilled = [cache.pages.spill(layer, cache.length) for layer in range(cache.pages.layers)]
        snap = chat.snapshot()
    for (keys, values), want_k, want_v in zip(spilled, snap.keys, snap.values):
        assert keys.dtype == np.float16 and keys.shape == want_k.shape
        np.testing.assert_array_equal(keys, want_k)
        np.testing.assert_array_equal(values, want_v)


def test_a_cache_that_seals_is_not_spilled(at_int8):
    with at_int8.conversation() as chat:
        chat.turn(prompt(64, 2182), 2, stop_at_eos=False)
        with pytest.raises(RuntimeError, match="does not seal"):
            chat._cache.pages.spill(0, 32)


# -- R1 and R2 ---------------------------------------------------------------------------------


def test_r1_restarts_at_int8_as_a_fresh_generation_from_the_ids_it_kept(restarting, at_int8,
                                                                       monkeypatch):
    """Refused at the 20th decode step, with room for the whole generation at
    INT8: the cache is freed and its ids prefilled again at INT8, the step
    runs again, and the generation completes. Its first 20 tokens are
    FP16's; the rest are those INT8 decodes after prefilling the prompt and
    the 19 tokens the cache held, and feeding the 20th."""
    ids = prompt(1024, 2183)
    want = restarting.generate(ids, TOKENS, stop_at_eos=False)
    refused = failing_at(monkeypatch, len(ids) + FIRST, times=1)
    restarting.restarts.clear()
    out = restarting.generate(ids, TOKENS, stop_at_eos=False)
    monkeypatch.undo()
    assert refused == [len(ids) + FIRST]
    assert restarting.ending.state == COMPLETE
    assert restarting.ending.positions == len(ids) + TOKENS - 1
    np.testing.assert_array_equal(out[:FIRST], want[:FIRST])
    with at_int8.conversation() as chat:
        chat.turn(np.concatenate([ids, out[:FIRST - 1]]), 1, stop_at_eos=False)
        chat._unfed = out[FIRST - 1:FIRST]  # the token the refused step fed
        after = chat.turn(np.empty(0, np.int32), TOKENS - FIRST, stop_at_eos=False)
    np.testing.assert_array_equal(out[FIRST:], after)
    (record,) = restarting.restarts
    assert (record.response, record.from_tier, record.to_tier) == ("restart", "FP16", "INT8")
    assert record.positions == len(ids) + FIRST - 1
    assert "simulated" in record.error
    assert record.freed_bytes > 0 and record.seconds >= record.readmit_seconds > 0
    assert record.spill_seconds == 0


def test_r2_spills_and_re_admits_the_fp16_rows_at_int8(spilling, at_int8, monkeypatch):
    """Refused at the 20th decode step: the cache is copied to the host,
    freed, and its FP16 rows stored again into a cache at INT8, and the step
    runs again. What it decodes after is what an INT8 conversation started
    from the same rows decodes, to the token."""
    ids = prompt(1024, 2184)
    with spilling.conversation(for_snapshot=True) as chat:
        head = chat.turn(ids, FIRST, stop_at_eos=False)
        snap = chat.snapshot()
    refused = failing_at(monkeypatch, len(ids) + FIRST, times=1)
    spilling.restarts.clear()
    out = spilling.generate(ids, TOKENS, stop_at_eos=False)
    monkeypatch.undo()
    assert refused == [len(ids) + FIRST]
    assert spilling.ending.state == COMPLETE
    np.testing.assert_array_equal(out[:FIRST], head)
    readmitted = dataclasses.replace(snap, options=at_int8._cache_options())
    with at_int8.conversation(start=readmitted) as chat:
        rest = chat.turn(np.empty(0, np.int32), TOKENS - FIRST, stop_at_eos=False)
    np.testing.assert_array_equal(out[FIRST:], rest)
    (record,) = spilling.restarts
    assert (record.response, record.from_tier, record.to_tier) == ("spill", "FP16", "INT8")
    assert record.spill_seconds > 0 and record.readmit_seconds > 0


def test_a_restart_in_the_prefill_prefills_again_and_goes_on(restarting, at_int8, monkeypatch):
    """Refused at a prefill chunk: what was prefilled is prefilled again at
    INT8, in the same chunks, and the prefill goes on, so the generation is
    INT8's from the start."""
    ids = prompt(1024, 2185)
    refused = failing_at(monkeypatch, 768, times=1)
    out = restarting.generate(ids, 8, stop_at_eos=False)
    monkeypatch.undo()
    assert refused == [768]
    np.testing.assert_array_equal(out, at_int8.generate(ids, 8, stop_at_eos=False))
    assert restarting.restarts[-1].positions == 512


@pytest.mark.parametrize("response", ["restart", "spill"])
def test_without_room_for_the_generation_at_int8_it_restarts_at_int4(response, restarting,
                                                                    spilling, monkeypatch):
    engine = restarting if response == "restart" else spilling
    ids = prompt(512, 2186)
    free_bytes(monkeypatch, 1)
    failing_at(monkeypatch, len(ids) + 4, times=1)
    engine.restarts.clear()
    out = engine.generate(ids, 8, stop_at_eos=False)
    assert len(out) == 8 and engine.ending.state == COMPLETE
    assert [r.to_tier for r in engine.restarts] == ["INT4"]
    assert engine.restarts[0].free_bytes == 1


@pytest.mark.parametrize("response", ["restart", "spill"])
def test_a_failure_again_goes_a_tier_lower_and_below_int4_runs_out(response, restarting,
                                                                  spilling, monkeypatch):
    """Refused at every step from the 4th on: INT8, then INT4, then nothing
    lower to go to, and the generation raises OutOfMemory as a static
    engine's does."""
    engine = restarting if response == "restart" else spilling
    ids = prompt(512, 2187)
    failing_at(monkeypatch, len(ids) + 4, times=None)
    engine.restarts.clear()
    with pytest.raises(_microinfer.OutOfMemory, match="simulated"):
        engine.generate(ids, 8, stop_at_eos=False)
    assert [(r.from_tier, r.to_tier) for r in engine.restarts] == [("FP16", "INT8"),
                                                                    ("INT8", "INT4")]
    assert engine._cache is None


def test_a_session_that_never_runs_out_never_restarts(restarting, monkeypatch):
    ids = prompt(256, 2188)
    restarting.restarts.clear()
    want = make().generate(ids, 8, stop_at_eos=False)
    np.testing.assert_array_equal(restarting.generate(ids, 8, stop_at_eos=False), want)
    assert restarting.restarts == []


def test_a_response_to_running_out_is_a_static_paged_engine_s():
    path = require_model(NAME)
    with pytest.raises(ValueError, match="kv_on_oom is one of"):
        Engine(path, kv_on_oom="retry")
    with pytest.raises(ValueError, match="static"):
        Engine(path, kv_on_oom="restart", kv_adaptive=True)
    with pytest.raises(ValueError, match="paged"):
        Engine(path, kv_on_oom="restart", kv_cache="contiguous")
    with pytest.raises(ValueError, match="FP16"):
        Engine(path, kv_on_oom="spill", kv_tier="INT8")


def test_the_tiers_a_restart_goes_to():
    assert engine_module.RESTART_TIERS == ("INT8", "INT4")


# -- through the survival tool, against the real simulator --------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("on_oom, condition", [("restart", "R1"), ("spill", "R2")])
def test_the_survival_tool_runs_r1_and_r2_against_s5(on_oom, condition, tmp_path, monkeypatch):
    """R1 and R2 through the survival tool at a small scale: Qwen2.5-0.5B
    prefills 4096 positions to decode 16 tokens, and at 2048 the simulator
    takes what leaves it 24 MiB short of its full FP16 cache, and keeps it,
    which ran the static FP16 engine out (test_survival). The engine
    restarts a tier lower, and the entry names the condition and logs each
    restart with its stall, from the failure to the next step."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "tools" / "survival_experiment.py"
    spec = importlib.util.spec_from_file_location("survival_tool", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    real = tool.benchlog.environment  # this test runs on a tree being changed
    monkeypatch.setattr(tool.benchlog, "environment",
                        lambda log=tool.benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    log = tmp_path / "benchmark.jsonl"
    assert tool.main(["static", "--on-oom", on_oom, "--model", NAME,
                      "--prompt-positions", "4096", "--new-tokens", "16",
                      "--contention-at", "2048", "--shortfall", "24",
                      "--out", str(tmp_path / f"{condition}.csv.gz"), "--issue", "218",
                      "--log", str(log)]) == 0
    (entry,) = [e for e in tool.benchlog.read(log) if e["kind"] == "survival"]
    assert entry["config"]["condition"] == condition and entry["config"]["on_oom"] == on_oom
    r = entry["results"]
    print(f"\n{condition}: {r['ending']}, {r['restarts']}, longest {r['longest_step_s']}")
    assert r["restarts"], "the take ran the FP16 cache out, as it runs B1 out"
    first = r["restarts"][0]
    assert first["from_tier"] == "FP16" and first["to_tier"] in ("INT8", "INT4")
    assert first["positions"] >= 2048
    assert r["survived"] == (r["ending"]["state"] == "complete")
    if r["survived"]:
        assert r["ending"]["tokens"] == 16
        assert all(x["stall_s"] > 0 for x in r["restarts"])
        assert r["longest_step_s"] >= first["stall_s"]
    assert (first["spill_s"] > 0) == (on_oom == "spill")
