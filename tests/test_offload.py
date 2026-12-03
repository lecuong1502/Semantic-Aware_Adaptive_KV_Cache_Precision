"""Offload to host at equal bytes, the lossless alternative to downgrading (#217).

An offloaded page is freed on the device, its memory back to the driver,
and read from then on where its FP16 bytes lie, in pinned host memory
mapped into the device's address space: the page's own bytes, copied
there, or its shadow, if a downgrade copied them already (#94). The same
kernels read it, over PCIe. The proof is equality, not tolerance:
attention over a cache with pages offloaded is, to the bit, attention over
the same cache with those pages on the device at FP16, which is ADR-0006's
gate with nothing to spare.
"""

import json
from dataclasses import asdict

import numpy as np
import pytest
from conftest import load_tool, require_model
from test_eviction import stored
from test_kv_pages import CFG, LAYERS, PAGE_TOKENS, normal, put
from test_quantised_pages import attend

from microinfer import (Engine, _microinfer, benchlog, chat, controller, monitor, needles,
                        rq3, rq3_summary)
from microinfer._microinfer import Tier

MIB = 2**20

device = _microinfer.device


def decode_step(cache, seq, rng, *, mass=True):
    """One query at position `seq`, its key and value stored first in layer
    0: the output and, with `mass`, the per-page attention mass."""
    heads, kv_heads, hd = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim
    q, k, v = normal(rng, 1, heads, hd), normal(rng, 1, kv_heads, hd), normal(rng, 1, kv_heads, hd)
    cache.reserve(seq + 1)
    cache.store(0, put(k), put(v), seq, 1)
    page_tokens = cache.page_tokens
    pages = device.empty_f32(heads * (seq // page_tokens + 1)) if mass else None
    out = device.empty(heads * hd)
    rope = device.RopeTable(hd, CFG.rope_theta)
    rope.cover(seq + 1)
    cache.attention(0, put(q), None, rope, out, 1, seq + 1, heads, kv_heads, hd, put(k), put(v),
                    pages)
    return out.to_numpy(), None if pages is None else pages.to_numpy()


def test_attention_over_offloaded_pages_is_attention_over_them_on_the_device_to_the_bit():
    """Pages offloaded from one cache, page 0 among them, one at FP16 and one
    downgraded first, whose shadow holds its FP16 bytes, and left held in
    its twin, the downgraded one upgraded back to FP16 there: every query's
    output is the same to the bit, prefill's and a decode step's, with and
    without the key bias, and the decode step's per-page mass too."""
    heads, kv_heads, hd = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim

    def offloaded(page_tokens):
        seq = 5 * page_tokens + 3
        (held, offloading), k, v, start = stored(page_tokens, seq)
        for _, cache in (held, offloading):
            cache.downgrade(0, 2, Tier.INT4)
        held[1].upgrade(0, 2, Tier.FP16)
        for page in (0, 2, 3):
            offloading[1].offload(0, page)
        offloading[1].offload(1, 1)
        rng = np.random.default_rng(217)
        for layer in range(LAYERS):
            for bias in (None, normal(rng, kv_heads, hd) * 30):
                q = normal(rng, seq - start, heads, hd)
                got = attend(CFG, offloading[1], layer, q, k[layer], v[layer], bias, start)
                want = attend(CFG, held[1], layer, q, k[layer], v[layer], bias, start)
                np.testing.assert_array_equal(got, want, err_msg=f"layer {layer}")
        steps = [decode_step(c, seq, np.random.default_rng(3)) for _, c in (offloading, held)]
        np.testing.assert_array_equal(steps[0][0], steps[1][0])
        np.testing.assert_array_equal(steps[0][1], steps[1][1])
        assert (steps[0][1].reshape(heads, -1)[:, [0, 2, 3]] > 0).all()  # read, unlike evicted

    for page_tokens in PAGE_TOKENS:
        offloaded(page_tokens)


def test_a_long_decode_step_over_offloaded_pages_is_the_same_to_the_bit():
    """At enough positions that a decode launch splits its keys into runs
    (#204), most pages offloaded: the step's output and mass are its twin's."""
    page_tokens = PAGE_TOKENS[0]
    seq = 256 * page_tokens
    (held, offloading), _, _, _ = stored(page_tokens, seq)
    for layer in range(LAYERS):
        for page in range(0, 256, 5):
            if page % 2:
                offloading[1].downgrade(layer, page, Tier.INT2)
            offloading[1].offload(layer, page)
    got = decode_step(offloading[1], seq, np.random.default_rng(4))
    want = decode_step(held[1], seq, np.random.default_rng(4))
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


def test_an_offloaded_pages_device_memory_returns_to_the_driver_and_its_bytes_lie_on_the_host():
    """Offloading pages that fill granules of an FP16 range gives the
    granules back, as eviction does; the pages are no longer in the page
    table, and each holds its FP16 bytes in pinned host memory, its shadow,
    the one a downgrade took or one taken now. The rest hold what they
    held. The planner sees them as offloaded, holding no device bytes, with
    no shadow an upgrade plan may restore from."""
    page_tokens = PAGE_TOKENS[0]
    seq = 640 * page_tokens
    (pair, _), _, _, _ = stored(page_tokens, seq)
    allocator, cache = pair
    before = allocator.mapped_bytes(Tier.FP16)
    held = {key: allocator.read(*key) for key in allocator.pages(Tier.FP16)}
    cache.downgrade(0, 7, Tier.INT4)
    gone = [(layer, page) for layer in range(LAYERS) for page in range(400)]
    cache.offload_pages(gone)
    granule = allocator.granule_bytes
    left = len(allocator.pages(Tier.FP16)) * allocator.page_bytes(Tier.FP16)
    assert allocator.mapped_bytes(Tier.FP16) == -(-left // granule) * granule < before
    assert not set(gone) & set(allocator.pages(Tier.FP16))
    assert not allocator.pages(Tier.INT4)
    for key in gone:
        np.testing.assert_array_equal(cache.shadow(*key), held[key])
    for key in allocator.pages(Tier.FP16):
        np.testing.assert_array_equal(allocator.read(*key), held[key])
    assert cache.offloaded()[:, :400].all() and not cache.offloaded()[:, 400:].any()
    assert not cache.evicted().any()
    tiers = cache.page_tiers()
    assert controller.OFFLOADED == device.offloaded_tier  # the planner's name for it
    assert (tiers[:, :400] == controller.OFFLOADED).all()
    assert (tiers[:, 400:] == int(Tier.FP16)).all()
    assert not cache.shadowed().any()


def test_what_an_offload_refuses():
    """A page not sealed, one offloaded already, evicted, or masked, is not
    offloaded; an offloaded page neither moves, nor is evicted or masked; a
    page born at a quantised tier, with no FP16 bytes, is not offloaded;
    and a cache that does not seal offloads nothing."""
    page_tokens = PAGE_TOKENS[0]
    seq = 3 * page_tokens + 5
    ((_, cache), (_, twin)), _, _, _ = stored(page_tokens, seq)
    cache.offload(0, 1)
    cache.evict(1, 1)
    twin.mask(0, 1)
    for call in (lambda: cache.offload(0, 3), lambda: cache.offload(0, 1),
                 lambda: cache.offload(1, 1), lambda: twin.offload(0, 1),
                 lambda: cache.evict(0, 1), lambda: cache.mask(0, 1),
                 lambda: cache.downgrade(0, 1, Tier.INT4), lambda: cache.upgrade(0, 1, Tier.FP16),
                 lambda: cache.move_pages([(0, 1, Tier.INT4)]),
                 lambda: cache.offload(LAYERS, 0)):
        with pytest.raises((ValueError, IndexError)):
            call()
    with pytest.raises(Exception, match="not in the page table"):
        cache.page_tier(0, 1)
    # A batch is refused whole: nothing of it is offloaded.
    for batch in ([(0, 0), (0, 2), (0, 0)], [(0, 0), (0, 1)], [(0, 0), (0, 3)]):
        with pytest.raises(ValueError):
            cache.offload_pages(batch)
    assert cache.offloaded().sum() == 1
    cache.offload_pages([(0, 0), (1, 2)])
    assert cache.offloaded()[0, 0] and cache.offloaded()[1, 2]
    from test_quantised_pages import pages_for
    allocator, born = pages_for(CFG, page_tokens, Tier.INT4)
    rng = np.random.default_rng(5)
    kv_heads, hd = CFG.num_key_value_heads, CFG.head_dim
    born.reserve(2 * page_tokens)
    born.store(0, put(normal(rng, 2 * page_tokens, kv_heads, hd)),
               put(normal(rng, 2 * page_tokens, kv_heads, hd)), 0, 2 * page_tokens)
    with pytest.raises(ValueError, match="FP16"):
        born.offload(0, 0)


# -- the controller ---------------------------------------------------------------------


def test_an_offloaded_page_holds_no_device_bytes_and_no_plan_moves_it():
    """In a tier map, an offloaded page holds no device bytes, counts toward
    no share and is no candidate; the bytes between two maps count what it
    held as given back; and it has a place of its own, apart from eviction."""
    page_bytes = {"FP16": 1000, "INT8": 550, "INT4": 300, "INT2": 170}
    tiers = np.zeros((1, 6), dtype=np.int8)
    after = tiers.copy()
    after[0, 1] = controller.OFFLOADED
    assert controller.bytes_given_back(tiers, after, page_bytes) == 1000
    assert not controller.candidates(after, 6 * 32, 32, 0)[0, 1]
    assert controller.full_pages(after, 6 * 32, 32, 0)[0, 1]
    assert controller.share_target_bytes(0.5, after, page_bytes, positions=6 * 32,
                                         page_tokens=32, recency_floor=0) == 2500
    assert controller.PLACES[controller.OFFLOADED] == benchlog.OFFLOADED == "offloaded"
    assert controller.OFFLOADED != controller.EVICTED


# -- through a conversation -------------------------------------------------------------

NAME = "qwen2.5-0.5b-instruct"


def prompt(n, seed):
    return np.random.default_rng(seed).integers(1000, 100_000, n).astype(np.int32)


@pytest.fixture(scope="module")
def engine():
    e = Engine(require_model(NAME), kv_adaptive=True, kv_scoring=True, prefill_chunk=None)
    e.load_weights()
    return e


@pytest.mark.slow
def test_logits_after_an_offload_are_those_with_nothing_moved_to_the_bit(engine):
    """2048 positions, the last 48 decoded one by one so that the scorer
    has scores, then an offload at 80% in one conversation, an eviction at
    80% in another and nothing in a third, from the same snapshot: the
    offload takes eviction's pages, for its bytes, and the next tokens'
    logits are those with nothing moved, to the bit, prefilled together and
    decoded one by one."""
    with engine.conversation(for_snapshot=True) as chat:
        chat.force(prompt(2000, 217))
        chat.force(prompt(48, 2170), one_by_one=True)
        snapshot = chat.snapshot()
    logits, taken, records = [], [], []
    for how in ("offload", "evict", "nothing"):
        with engine.conversation(start=snapshot) as chat:
            if how != "nothing":
                records.append(getattr(chat, how)(0.8))
                pages = chat._cache.pages
                taken.append(pages.offloaded() if how == "offload" else pages.evicted())
            logits.append([chat.force(prompt(40, 2171), logits=True),
                           chat.force(prompt(8, 2172), one_by_one=True, logits=True)])
    for got, evicted, whole in zip(*logits):
        np.testing.assert_array_equal(got, whole)
        assert not np.array_equal(got, evicted)
    np.testing.assert_array_equal(taken[0], taken[1])
    record, eviction = records
    c = record.controlled
    assert c["offloads"] and not c["evicts"] and c["source"] == "semantic" and c["target_met"]
    assert c["reclaimed_bytes"] == eviction.controlled["reclaimed_bytes"]
    assert c["target_bytes"] <= c["reclaimed_bytes"] < c["target_bytes"] + engine.page_bytes["FP16"]
    assert record.ended == "applied" and len(record.plan) == int(taken[0].sum()) > 0


@pytest.mark.slow
def test_an_offloads_memory_returns_to_the_driver(engine):
    """The bytes the allocator gives back are those the driver sees given
    back, to a granule, and the cache holds less by them; the pages' bytes
    are pinned on the host, in the shadows, instead."""
    engine.measure_plans = True
    try:
        with engine.conversation() as chat:
            chat.turn(prompt(4096, 2173), 8, stop_at_eos=False)
            record = chat.offload(0.8)
            shadows = chat._cache.pages.shadow_bytes
            chat.turn(prompt(8, 2174), 2, stop_at_eos=False)  # the cache reads on after it
    finally:
        engine.measure_plans = False
    (batch,) = record.batches
    returned = batch.cache_bytes_before - batch.cache_bytes_after
    seen = batch.own_bytes_before - batch.own_bytes_after
    assert returned >= record.controlled["reclaimed_bytes"] - _microinfer.granule_bytes()
    assert abs(seen - returned) <= _microinfer.granule_bytes()
    assert shadows >= record.controlled["reclaimed_bytes"]


def test_an_offload_condition_answers_a_needle_as_nothing_moved_does(engine):
    """offload-80 holds turn 1 as the source conditions do, logs the offload
    as a plan, its pages offloaded among the tiers' shares, and answers as
    the cache with no plan answers, token for token."""
    assert rq3.shares_turn_1(rq3.condition("offload-80"))
    sample = needles.needle_set(load_tool("perplexity").held_out_text(), engine.tokenizer,
                                seed=217, template=chat.QWEN, samples_per_depth=1,
                                haystack_tokens=1024)[5]
    (_, offloaded), (_, nothing) = rq3.runs(
        engine, sample, [rq3.condition("offload-80"), rq3.NO_PLAN], "question-blind")
    assert offloaded["plan"]["offloads"] and offloaded["plan"]["target_met"]
    assert offloaded["plan"]["moves"] > 0 and "offloaded" in offloaded["tier_shares"]
    assert offloaded["answer_tokens"] == nothing["answer_tokens"]
    assert offloaded["correct"] == nothing["correct"]


# -- as the engine's response to pressure ----------------------------------------------


@pytest.mark.slow
def test_an_engine_that_offloads_answers_red_by_offloading_for_the_plans_bytes():
    """RED, on an engine whose response is to offload: the plan's pages that
    it would downgrade most are offloaded at once, for its bytes, recorded
    with the event; no page goes below FP16, none is upgraded later, and the
    tokens are those of an engine under no pressure."""
    engine = Engine(require_model(NAME), kv_adaptive=True, prefill_chunk=None,
                    kv_response="offload")
    engine.load_weights()
    engine.measure_plans = True
    ids = prompt(2048, 2175)
    calm = engine.generate(ids, 16, stop_at_eos=False)
    engine.plans.clear()
    engine.start_monitor(monitor.Monitor(reader=lambda: 100 * MIB, poll_s=0.002))
    try:
        out = engine.generate(ids, 16, stop_at_eos=False)
    finally:
        engine.stop_monitor()
    first = engine.plans[0]
    assert isinstance(first.plan, controller.EvictionPlan) and first.ended == "applied"
    assert first.pressure.event.level == monitor.RED and len(first.plan) > 0
    batch = first.batches[0]
    assert batch.cache_bytes_before - batch.cache_bytes_after >= first.plan.reclaimed_bytes \
        - _microinfer.granule_bytes()
    assert first.plan.reclaimed_bytes >= first.plan.target_bytes or first.plan.short
    np.testing.assert_array_equal(out, calm)
    with pytest.raises(ValueError, match="kv_response"):
        Engine(require_model(NAME), kv_response="evict")


@pytest.mark.slow
def test_an_engine_that_offloads_answers_a_failed_allocation_by_offloading(monkeypatch):
    """An allocation refused once: the emergency plan's pages are offloaded,
    the step is run again, and the generation completes."""
    from test_emergency_downgrade import failing_at
    engine = Engine(require_model(NAME), kv_adaptive=True, prefill_chunk=None,
                    kv_response="offload")
    engine.load_weights()
    ids = prompt(1024, 2176)
    refused = failing_at(monkeypatch, len(ids) + 20, times=1)
    out = engine.generate(ids, 40, stop_at_eos=False)
    assert refused == [len(ids) + 20] and len(out) == 40
    (record,) = [p for p in engine.plans if p.emergency]
    assert isinstance(record.plan, controller.EvictionPlan) and record.ended == "applied"
    assert record.batches[0].cache_bytes_after < record.batches[0].cache_bytes_before


# -- the summaries and the tools -------------------------------------------------------

KEPT = ["d00-0", "d10-0", "d20-0", "d30-0"]
SET = ("m", 140, 7936)


def logged_run(log, sample_id, name, correct, *, answer=(1, 2), bits=3.4, reclaimed=1000,
               needle_pages=None):
    benchlog.append(
        "rq3-needle", model="m", context_length=8000, precision_tiers=None,
        config={"sample_id": sample_id, "condition": asdict(rq3.condition(name)),
                "experiment": "question-blind", "needle_seed": 140, "plan_seed": 0,
                "haystack_tokens": 7936, "depth": int(sample_id[1:3]) / 100},
        results={"correct": correct, "answer_tokens": list(answer), "effective_bits": bits,
                 "candidate_effective_bits": bits,
                 "needle_page_tiers": needle_pages or {"FP16": 2},
                 "plan": None if name == "no-plan" else
                 {"short": False, "target_met": True, "reclaimed_bytes": reclaimed}},
        log=log)


def test_offload_is_given_against_the_semantic_source_and_the_cache_with_nothing_moved(
        tmp_path):
    """At 80%, nothing moved and offload answer all four, token for token
    the same, and semantic one; at 70%, one of offload's answers differs
    from nothing moved's. Each pair with semantic is by sample, with
    McNemar's test, the change and its interval, and each condition's bits
    and bytes; and each condition's accuracy by depth, with where its
    needles' pages were held or whether they were offloaded."""
    log = tmp_path / "benchmark.jsonl"
    benchlog.append("needle-screening", model="m", context_length=None,
                    precision_tiers={"FP16": 1.0},
                    config={"needle_seed": 140, "draws": 5, "haystack_tokens": 7936},
                    results={"kept": KEPT, "rejected": [], "complete": True}, log=log)
    for i, s in enumerate(KEPT):
        logged_run(log, s, "no-plan", True, bits=16.0)
        logged_run(log, s, "semantic-70", True, bits=5.0)
        logged_run(log, s, "semantic-80", i == 0, bits=3.2)
        logged_run(log, s, "offload-70", True, answer=(1, 3) if i == 2 else (1, 2), bits=4.8)
        logged_run(log, s, "offload-80", True, bits=3.1, reclaimed=1010,
                   needle_pages={"offloaded": 1} if i else {"FP16": 1})
    with pytest.raises(ValueError, match=r"no run of 4 .*--offloads"):
        rq3_summary.summarise_offloads(benchlog.read(log)[:-4], *SET)
    summary = rq3_summary.summarise_offloads(benchlog.read(log), *SET)
    at_80 = summary["levels"]["80%"]
    assert at_80["offload"]["name"] == "offload-80" and at_80["semantic"]["name"] == "semantic-80"
    assert (at_80["offload"]["correct"], at_80["semantic"]["correct"]) == (4, 1)
    assert at_80["nothing_moved"]["correct"] == 4 and at_80["answers_as_nothing_moved"] == 4
    assert (at_80["offload_only"], at_80["semantic_only"]) == (3, 0)
    assert at_80["change"] == pytest.approx(0.75)
    assert at_80["mcnemar_p"] == pytest.approx(rq3_summary.mcnemar(3, 0))
    assert at_80["offload"]["reclaimed_bytes"] == 1010
    assert at_80["offload"]["effective_bits"] == pytest.approx(3.1)
    assert summary["levels"]["70%"]["answers_as_nothing_moved"] == 3
    assert len(summary["entries"]) == 20
    assert summary["needle_page_tiers"]["offload-80"] == {"FP16": 0.25, "offloaded": 0.75}
    assert "| 80% | 4/4 | 1/4 | 4/4 | 4/4 |" in rq3_summary.offload_table(summary["levels"])


@pytest.mark.slowest
def test_the_tools_run_and_summarise_offload_on_the_needles(tmp_path, monkeypatch):
    """--offloads runs nothing moved, the semantic source and offload at
    both levels on a screened needle, and again none; its summary is
    logged, and offload answers as nothing moved does."""
    needle_tool, summarise = (load_tool(n) for n in ("rq3", "summarise_rq3"))
    log = tmp_path / "benchmark.jsonl"
    real = benchlog.environment  # this test runs on a tree being changed
    for t in (needle_tool, summarise):
        monkeypatch.setattr(t.benchlog, "environment",
                            lambda log=benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    shape = ["--issue", "217", "--model", NAME, "--needle-seed", "217",
             "--haystack-tokens", "1024", "--log", str(log)]
    benchlog.append("needle-screening", model=NAME, context_length=None,
                    precision_tiers={"FP16": 1.0},
                    config={"needle_seed": 217, "draws": 1, "haystack_tokens": 1024},
                    results={"kept": ["d50-0"], "rejected": [], "complete": True}, log=log)
    with pytest.raises(SystemExit):  # offload does not hold the closing question
        needle_tool.main([*shape, "--screened", "--conditions", "offload-80",
                          "--experiments", "question-aware"])
    assert needle_tool.main([*shape, "--offloads"]) == 0
    runs = [e for e in benchlog.read(log) if e["kind"] == "rq3-needle"]
    assert [e["config"]["condition"]["name"] for e in runs] == list(rq3_summary.OFFLOAD_NAMES)
    assert needle_tool.main([*shape, "--offloads"]) == 0
    assert len([e for e in benchlog.read(log) if e["kind"] == "rq3-needle"]) == len(runs)
    assert summarise.main([*shape, "--offloads"]) == 0
    (summary,) = [e for e in benchlog.read(log)
                  if e["kind"] == rq3_summary.OFFLOAD_SUMMARY_KIND]
    levels = summary["results"]["levels"]
    assert list(levels) == ["70%", "80%"]
    assert all(x["answers_as_nothing_moved"] == 1 for x in levels.values())


def test_the_survival_tool_offloads_as_b10_only():
    """Offload is B10: an adaptive engine from semantic scores against S5,
    with no pulse; anything else is refused before any work."""
    tool = load_tool("survival_experiment")
    base = ["--out", "unused.csv.gz", "--issue", "217", "--response", "offload"]
    for argv in (["static", *base], ["adaptive", *base, "--pulse", "30"],
                 ["adaptive", *base, "--score-source", "uniform"],
                 ["adaptive", *base, "--scenario", "S1"]):
        with pytest.raises(SystemExit):
            tool.main(argv)


@pytest.mark.slowest
def test_an_engine_that_offloads_survives_s5_as_b10(tmp_path, monkeypatch):
    """B10 through the survival tool at a small scale: Qwen2.5-0.5B
    prefills 4096 positions and decodes 16 tokens; at 2048 the simulator
    takes what leaves the engine 24 MiB short of its full cache. The engine
    offloads instead of downgrading, finishes with every token, and its
    entry names B10 and its response, its plans offloads, no page ever
    below FP16."""
    tool = load_tool("survival_experiment")
    real = tool.benchlog.environment  # this test runs on a tree being changed
    monkeypatch.setattr(tool.benchlog, "environment",
                        lambda log=tool.benchlog.DEFAULT_LOG: {**real(log), "git_dirty": False})
    log = tmp_path / "benchmark.jsonl"
    assert tool.main(["adaptive", "--response", "offload", "--model", NAME,
                      "--prompt-positions", "4096", "--new-tokens", "16",
                      "--contention-at", "2048", "--shortfall", "24",
                      "--out", str(tmp_path / "b10.csv.gz"), "--issue", "217",
                      "--log", str(log)]) == 0
    (entry,) = [e for e in tool.benchlog.read(log) if e["kind"] == "survival"]
    assert entry["config"]["condition"] == "B10" and entry["config"]["response"] == "offload"
    r = entry["results"]
    assert r["survived"] is True and r["ending"]["tokens"] == 16
    assert r["plans"] and all(p["offloads"] for p in r["plans"])
    assert r["totals"]["offloads_applied"] > 0 and r["totals"]["downgrades_applied"] == 0
    assert r["held"]["fp16_fraction"] == 1.0
    timeline = [json.loads(line) for line in
                (tmp_path / "b10.timeline.jsonl").read_text().splitlines()]
    assert timeline[-1]["pages_offloaded"] > 0 and timeline[-1]["pages_below_fp16"] == 0
