"""The engine's Seam A: load a model, run it, and know what it costs.

`forward` and `generate` are the Milestone 0 checkpoint (#12): a from-scratch
FP16 inference path over a simple contiguous KV cache, one sequence at a time.
There is no batch dimension anywhere, by design; the thesis is about a single
user's cache under contention, and batching machinery would be code with no
experiment behind it.
"""

from __future__ import annotations

import collections
import json
import math
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from . import _microinfer, controller, model, nvml, weights, zipcache
from .config import ConfigMismatch, ModelConfig
from .footprint import Footprint
from .models import VERIFIED
from .monitor import DEFAULT as DEFAULT_THRESHOLDS
from .monitor import GREEN, RED, YELLOW, Monitor, PressureEvent, Thresholds
from .score_sources import RUNTIME_SOURCES, SEEDED, score_array


def expected_weight_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Every tensor the checkpoint must hold, by its name there, with its
    shape: implied by config.json alone.

    Derived rather than read, so that a mismatch against the real checkpoint
    is a finding rather than a tautology. Qwen2 puts a bias on the query, key
    and value projections and none on the output projection; Llama-3.2 puts
    none on any (attention_bias, #209); a model that ties its embeddings
    stores no LM head.
    """
    h, i, vocab = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim

    shapes = {"model.embed_tokens.weight": (vocab, h)}
    for layer in range(cfg.num_hidden_layers):
        p = f"model.layers.{layer}."
        shapes[p + "input_layernorm.weight"] = (h,)
        for proj, rows in (("q", q_dim), ("k", kv_dim), ("v", kv_dim)):
            shapes[p + f"self_attn.{proj}_proj.weight"] = (rows, h)
            if cfg.attention_bias:
                shapes[p + f"self_attn.{proj}_proj.bias"] = (rows,)
        shapes.update({
            p + "self_attn.o_proj.weight": (h, q_dim),
            p + "post_attention_layernorm.weight": (h,),
            p + "mlp.gate_proj.weight": (i, h),
            p + "mlp.up_proj.weight": (i, h),
            p + "mlp.down_proj.weight": (h, i),
        })
    shapes["model.norm.weight"] = (h,)
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (vocab, h)
    return shapes


FP16_BYTES = np.dtype(np.float16).itemsize


def expected_weight_bytes(cfg: ModelConfig) -> int:
    """Parameter bytes implied by config.json alone, at fp16."""
    return FP16_BYTES * sum(int(np.prod(shape)) for shape in expected_weight_shapes(cfg).values())


@dataclass(frozen=True)
class WeightLayout:
    """Where each weight goes in the engine's one weight arena (#23), and how
    big the arena is."""

    offsets: dict[str, int]
    nbytes: int


def weight_layout(cfg: ModelConfig) -> WeightLayout:
    """Each weight's byte offset in the arena, in expected_weight_shapes'
    order, each a multiple of the alignment every weight is given
    (weight_alignment, kernels.h); and the arena's size, rounded up to it too.
    From config.json alone, so the arena is sized before anything is read or
    uploaded."""
    align = _microinfer.weight_alignment

    def aligned(n: int) -> int:
        return -(-n // align) * align

    offsets, end = {}, 0
    for name, shape in expected_weight_shapes(cfg).items():
        offsets[name] = aligned(end)
        end = offsets[name] + FP16_BYTES * int(np.prod(shape))
    return WeightLayout(offsets, aligned(end))


def kv_cache_bytes(cfg: ModelConfig, context_length: int,
                   bytes_per_element: float = 2.0) -> int:
    """Raw cache bytes at a given context length and element size.

    A *projection*, not a measurement: nothing here has been allocated. It is
    what the cache would occupy, which is the quantity ADR-0003's model choice
    was argued from.

    `bytes_per_element` is fractional below one byte — 0.5 at INT4, 0.25 at
    INT2 — hence the float. **Scale metadata is excluded.** ADR-0005 keeps that
    with the quantiser, where its size is known, and reminds anyone quoting a
    compression ratio to count it: INT4 is 4.63 effective bits, not 4.

    It is also the raw bytes, not what the paged cache takes from the driver.
    That is whole granules for whole pages (ADR-0007, #14), plus the RoPE
    table that completes the keys (ADR-0009); `Engine.footprint` reports it.
    """
    per_token = cfg.kv_bytes_per_token // 2  # kv_bytes_per_token is at fp16
    return int(per_token * context_length * bytes_per_element)


def tier_map_of(names: list[list[str]] | None) -> list[list]:
    """A tier map of tier names as KVPages takes it, of Tiers; None is
    the empty map."""
    return [[getattr(_microinfer.Tier, name) for name in row] for row in names or []]


def paged_cache_ranges(cfg: ModelConfig, context_length: int, tier: str = "FP16",
                       tier_map: list[list[str]] | None = None) -> list[int]:
    """The bytes the paged cache's pages need for `context_length` positions,
    at a static tier (#18) or built from a tier map of tier names (#92), one
    figure per tier's address range, indexed by Tier: computed from the
    layout, before the driver rounds anything.

    A cache that does not seal, at FP16 with no other tier in its map, has a
    page for every started span of P positions in every layer, all at FP16.
    One that seals has a page for every *full* span at its birth tier's size,
    scale metadata included, and two FP16 open pages per layer for the rest
    (ADR-0005, ADR-0011), in the FP16 range beside any page born there."""
    device = _microinfer.device
    page_tokens = device.page_tokens
    layers = cfg.num_hidden_layers
    page_bytes = model.tier_page_bytes(cfg)
    fp16 = int(_microinfer.Tier.FP16)
    cache_tier = getattr(_microinfer.Tier, tier)
    rows = tier_map_of(tier_map) or [[] for _ in range(layers)]
    ranges = [0] * len(page_bytes)
    if not device.KVPages.seals_for(cache_tier, rows):
        ranges[fp16] = layers * -(-context_length // page_tokens) * page_bytes[fp16]
        return ranges
    for row in rows:
        for i in range(context_length // page_tokens):
            born = int(row[i] if i < len(row) else cache_tier)
            ranges[born] += page_bytes[born]
    if context_length > 0:
        ranges[fp16] += layers * len(device.open_pages) * page_bytes[fp16]
    return ranges


def paged_cache_bytes(cfg: ModelConfig, context_length: int, tier: str = "FP16",
                      tier_map: list[list[str]] | None = None) -> int:
    """What the paged cache's pages take from the driver for `context_length`
    positions, at a static tier or built from a tier map: paged_cache_ranges,
    each rounded up to whole granules, since the driver backs each range in
    granules (ADR-0007). The RoPE table beside the pages is not included; it
    is the same at every tier."""
    granule = _microinfer.granule_bytes()
    return sum(-(-n // granule) * granule
               for n in paged_cache_ranges(cfg, context_length, tier, tier_map))


#: What Engine.hold reports after each prefill chunk and each decoded token.
PREFILLING, DECODING = "prefilling", "decoding"
#: How a generation ended (#107): every token asked for, or up to an end of
#: sequence; or stopped gracefully, memory exhausted.
COMPLETE, EXHAUSTED = "complete", "exhausted"


@dataclass(frozen=True)
class Ending:
    """How a generation ended: its state, COMPLETE or EXHAUSTED, the
    positions its cache held, the tokens it kept, and, if exhausted, why."""

    state: str
    positions: int
    tokens: np.ndarray
    reason: str = ""


#: The tiers a static engine that ran out of memory starts again at (#218),
#: highest first: R1 and R2 take the first below the cache's own at which
#: the whole generation fits in what the driver has free once the cache is
#: freed, and the lowest if none does.
RESTART_TIERS = ("INT8", "INT4")


@dataclass
class RestartRecord:
    """How a static engine answered running out of memory (#218): with R1's
    `restart`, prefilling its ids again, or R2's `spill`, re-admitting its
    rows from the host, at `to_tier`, from the cache at `from_tier` that
    held `positions` when the allocation failed with `error`."""

    response: str
    error: str
    positions: int
    from_tier: str
    to_tier: str
    #: When the allocation failed, on time.monotonic(), the clock of a
    #: generation's report: the stall a user sees runs from here to the
    #: next step (survival.restarts).
    failed_at: float
    #: The device memory the freed cache held, by its allocator, and what
    #: the driver had free once it was freed, which the tier was chosen by.
    freed_bytes: int
    free_bytes: int
    #: The time to copy the cache to the host (R2's alone), to prefill or
    #: re-admit it at the new tier, and the whole answer, the failed step
    #: not included.
    spill_seconds: float
    readmit_seconds: float
    seconds: float


class ForcingExhausted(RuntimeError):
    """Teacher forcing ran out of device memory, again after an emergency
    plan, or with nothing to downgrade (Conversation.force): a turn would
    end exhausted; forcing has no tokens to end with, and raises this."""


class _Exhausted(Exception):
    """A step's allocation failed and an emergency plan did not answer it."""


@dataclass(frozen=True)
class PressureRecord:
    """A pressure event as the engine drained it: how many positions its
    cache held then, and when, on the monitor's clock (time.monotonic_ns)."""

    event: PressureEvent
    positions_held: int
    drained_ns: int

    @property
    def waited_ns(self) -> int:
        """How long the event waited for the step boundary that drained it."""
        return self.drained_ns - self.event.t_mono_ns


def pressure_chunk(fixed_seconds: float, seconds_per_position: float, *, seconds: float,
                   tile: int, cap: int | None, half_of: int | None = None) -> int:
    """The positions of a prefill chunk run under pressure (#135), for a
    step that costs `fixed_seconds` before its first position and
    `seconds_per_position` for each: as many as `seconds` holds after the
    fixed cost, in whole `tile`s, the attention kernel's query tile
    (ADR-0011). Where the fixed cost alone overruns `seconds`, as at long
    contexts it does, no chunk can meet it, and one tile would make every
    step mostly fixed cost: the chunk is then the positions worth the fixed
    cost again, so that a step takes about twice its fixed cost. One tile at
    least, and no more than `cap`, the engine's prefill_chunk, if it has
    one, nor than half of `half_of`, the last chunk, when given: until a
    step's cost is split, so that the next two steps are wide apart."""
    if seconds_per_position <= 0:
        raise ValueError(f"a time per position is positive; got {seconds_per_position}")
    if fixed_seconds <= seconds:
        positions = (seconds - fixed_seconds) / seconds_per_position
    else:
        positions = fixed_seconds / seconds_per_position
    if cap is not None:
        positions = min(positions, cap)
    if half_of is not None:
        positions = min(positions, half_of / 2)
    return max(1, int(positions) // tile) * tile


class StepCost:
    """What a prefill step costs, as a fixed part and a part per position,
    estimated from the steps run (#135). A step is compared only with the
    step just before it, at nearly the same context: a position costs more
    as the context grows, and a step from further back would make the
    per-position cost too small. Two steps in a row whose sizes are wide
    apart split a step's time: the per-position cost from their difference,
    the fixed part from the latest. A comparison that makes no sense, as
    noise can make a larger step the quicker, is ignored, and so is a step
    close in size to the one before: the per-position cost stands, and the
    fixed part, which grows with the context, follows the step. Until a
    split is made, a step is taken as all per position."""

    def __init__(self):
        self.fixed_seconds = 0.0
        self.seconds_per_position = 0.0
        #: The last step's positions, or None before one.
        self.last_positions: int | None = None
        self._last_seconds = 0.0
        #: Whether two steps in a row have split the cost yet.
        self.split = False

    @property
    def known(self) -> bool:
        """Whether a step has been seen to estimate from."""
        return self.last_positions is not None

    def observe(self, positions: int, seconds: float) -> None:
        n, s = self.last_positions, self._last_seconds
        if n is not None and max(n, positions) >= 2 * min(n, positions):
            per = (s - seconds) / (n - positions)
            if per > 0 and seconds - per * positions >= 0:
                self.seconds_per_position, self.split = per, True
        self.last_positions, self._last_seconds = positions, seconds
        if self.split:
            self.fixed_seconds = max(0.0, seconds - self.seconds_per_position * positions)
        else:
            self.fixed_seconds, self.seconds_per_position = 0.0, seconds / positions


#: The least room a YELLOW step keeps in its budget past its batches'
#: estimate, for what a garbage collection or a slow driver call adds.
MOVE_MARGIN_SECONDS = 0.002
#: A batch of moves' fixed part, whatever its size: its synchronises and its
#: copy of addresses, about 0.3 ms measured (#205), taken high.
BATCH_FIXED_SECONDS = 0.0005
#: What pinning a page's shadow adds to its move in a batch: page-locking
#: host memory at about 4 GB/s, 8 µs for Qwen2.5-1.5B's 32 KiB page, about
#: 13 µs measured in a batch (#205), taken high.
SHADOW_PIN_SECONDS = 2e-5
#: The least a move is taken to cost when the budget sizes a batch.
MIN_MOVE_SECONDS = 1e-6
#: Moves a batch has before its time a move is measured, past its fixed
#: part; a smaller batch gives the pace no time at all (#237).
PACED_BATCH_MOVES = 32
#: The empty granules an adaptive cache keeps mapped at each quantised tier,
#: so that an emergency plan's first downgrades have room (#107).
EMERGENCY_SPARES = 1
#: How often, at GREEN with no plan in hand, the engine looks for upgrades to
#: make (#106): not every step, most of which would find none.
UPGRADE_RETRY_SECONDS = 0.25
#: FP16's index into controller.TIERS, as a tier map holds it.
FP16 = controller.TIERS.index("FP16")


@dataclass(frozen=True)
class MoveBatch:
    """A batch of moves next_batch makes of a plan: the (layer, page, tier)
    moves, the plan's index after the last move it took, the moves it
    skipped, and the bytes its new pages take."""

    moves: list
    end: int
    skipped: int
    bytes: int


def next_batch(plan, first: int, held: np.ndarray, shadowed: np.ndarray,
               page_bytes: list[int], bytes_cap: float, seconds_cap: float,
               move_seconds: float) -> MoveBatch:
    """The next batch of moves of `plan`, from its move `first` (#205).

    A batch names each page once, at the tier the plan's moves for it end
    at, a page moved in steps being one quantised straight from FP16
    (ADR-0015). A move whose page the batch's earlier moves, or `held`, the
    cache's tiers, do not leave at the tier the plan expects is skipped. The
    batch takes moves while its new pages' bytes fit `bytes_cap` and its
    time fits `seconds_cap`: `move_seconds` a page, and SHADOW_PIN_SECONDS
    more for one at FP16 with no shadow yet, whose shadow the batch pins.
    It takes one move at least. A chain of moves that ends at the tier the
    page holds moves nothing."""
    ends: dict[tuple[int, int], int] = {}
    skipped, needs, cost, k = 0, 0, 0.0, first
    while k < len(plan):
        key = (int(plan.layers[k]), int(plan.pages[k]))
        now = ends.get(key, int(held[key]))
        if now != plan.current[k]:
            skipped += 1
            k += 1
            continue
        target = int(plan.target[k])
        more = page_bytes[target] - (page_bytes[ends[key]] if key in ends else 0)
        takes = 0.0
        if key not in ends:
            takes = move_seconds + (SHADOW_PIN_SECONDS if now == FP16 and not shadowed[key]
                                    else 0.0)
        if ends and (needs + more > bytes_cap or cost + takes > seconds_cap):
            break
        ends[key], needs, cost = target, needs + more, cost + takes
        k += 1
    moves = [(layer, page, getattr(_microinfer.Tier, controller.TIERS[t]))
             for (layer, page), t in ends.items() if t != int(held[layer, page])]
    return MoveBatch(moves, k, skipped, needs)


def move_seconds(batch: dict) -> float | None:
    """What a move of a batch took, for pacing the next (#205): past the
    batch's fixed part and its shadows' pinning, for a batch large enough
    that those are measured apart; None for a smaller one, whose time is
    mostly its fixed part. Taken for a move's time, as it was before #237,
    such a batch, a step's last, cut short by the budget, raised the pace's
    maximum for the next 64 batches tenfold, and kept them small, to be
    measured so in turn: upgrades from the semantic source went at 36 pages
    a step."""
    if batch["moves"] < PACED_BATCH_MOVES:
        return None
    rest = (batch["seconds"] - BATCH_FIXED_SECONDS
            - batch["shadows_taken"] * SHADOW_PIN_SECONDS)
    return max(rest, 0.0) / batch["moves"]


@dataclass
class AppliedBatch:
    """The part of a plan one step applied: its downgrades [start, end),
    the step's wall time for them, the plan's making included in the step
    that made it, and the memory the cache held before and after, by its
    allocator and, when the engine measures plans, by the driver's account
    of this process."""

    start: int
    end: int
    seconds: float
    cache_bytes_before: int
    cache_bytes_after: int
    own_bytes_before: int | None = None
    own_bytes_after: int | None = None
    #: When the step finished, on time.monotonic().
    at_seconds: float = 0.0


@dataclass
class PlanRecord:
    """A plan the engine made, downgrades, upgrades, or evictions (#160) or
    offloads (#217), its pages an EvictionPlan's,
    with the pressure event that caused it, and what became of it: the
    batches applied, the moves skipped (their page had moved since), and
    how it ended,
    "applied", "cancelled at GREEN", "replaced" by a later plan,
    "cancelled by pressure" (upgrades), or the error that stopped it. An
    emergency plan answers an allocation that failed, not an event: its
    `pressure` is the last event, if any, and `emergency` the error."""

    pressure: PressureRecord | None
    plan: controller.Plan | controller.UpgradePlan | controller.EvictionPlan
    planning_seconds: float
    batches: list[AppliedBatch]
    skipped: int = 0
    ended: str = ""
    #: The headroom the plan was made for: the event's, or, for a plan made
    #: because pressure persisted, the monitor's latest reading.
    headroom_bytes: int = 0
    #: Made not on an event but because the level stayed YELLOW or RED while
    #: the cache sealed more pages.
    persisting: bool = False
    #: The OutOfMemory an emergency plan answers (#107); None for any other.
    emergency: str | None = None
    #: The EWMA weight of the scores the plan came from, for a plan from
    #: semantic scores (#143); None for one from another source.
    score_alpha: float | None = None
    #: For a controlled plan (#142), made between turns for a share and a
    #: score source rather than on an event: the source and its seed, the
    #: share, the byte target and the bytes the plan reclaimed, whether it
    #: met the target, and the average effective bits it left, over the
    #: pages it could move and over every page of positions. For a
    #: controlled restore (#155), upgrades: `restore` true, the source and
    #: its seed, the bytes the pages took back, whether every page holding
    #: a shadow is at FP16 after it, and the effective bits. For a
    #: controlled eviction (#160), a controlled plan's, `evicts` true, the
    #: bytes those evicted held reclaimed. None otherwise.
    controlled: dict | None = None

    @property
    def applied(self) -> int:
        return sum(b.end - b.start for b in self.batches)

    @property
    def upgrades(self) -> bool:
        return isinstance(self.plan, controller.UpgradePlan)


class ShareAsked(NamedTuple):
    """What a controlled plan or eviction is asked for (#142, #160): the
    share of the bytes, the score source and its seed, and the zipcache
    source's scores (#210), None for another's."""

    share: float
    source: str
    seed: int
    probed: np.ndarray | None = None


def _alpha_of(cache, source: str) -> float | None:
    """The EWMA weight of the scores a plan from `source` reads: the cache's
    scorer's, for semantic scores; None for any other source (#143)."""
    if source != "semantic" or cache.scores is None:
        return None
    return cache.scores.alpha


@dataclass(frozen=True)
class CacheOptions:
    """What decides how a conversation's cache is made and what it keeps,
    and the model's shape it is made for: two engines alike in these make
    caches alike (Engine._new_cache)."""

    kv_cache: str
    kv_tier: str
    kv_halves: str
    kv_tier_map: list | None
    kv_adaptive: bool
    #: Whether the cache keeps importance scores.
    scoring: bool
    kv_score_alpha: float
    kv_score_every: int
    layers: int
    kv_width: int


@dataclass(frozen=True)
class Snapshot:
    """What a conversation's cache held after its turns, on the host (#172):
    every layer's keys and values as they were stored, (length, kv_width)
    fp16, the tokens they are of, the importance scores, if it kept them,
    and the token the last turn chose, not yet fed. A conversation started from it holds the same,
    on an engine whose cache is made as it was (`options`), and goes on as
    the one it was taken from would have, to the bit."""

    keys: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]
    scores: np.ndarray | None
    tokens: np.ndarray
    unfed: np.ndarray
    options: CacheOptions

    @property
    def length(self) -> int:
        return len(self.keys[0])


class Conversation:
    """Turns over one paged cache (#141), from Engine.conversation.

    A turn appends a prompt to what the cache holds and decodes after it,
    greedily, as Engine.generate does. The last token a turn chose is not in
    the cache yet: the next turn feeds it first, before its own prompt, as
    the token after it would be fed in one generation. The scorer's scores
    live with the cache, so each turn starts from the last one's. The cache
    is released when the conversation ends, by `close` or by leaving the
    `with` block, or when a turn ends exhausted or raises, since a turn that
    raises leaves the cache half written; a turn after that is refused.

    A conversation made for a snapshot copies to the host what its cache
    stores, and can take one `snapshot` after its turns; one started from a
    snapshot holds what that cache held, and goes on from there (#172): a
    needle sample's conditions that hold turn 1 alike run it once."""

    def __init__(self, engine: Engine, *, for_snapshot: bool = False,
                 start: Snapshot | None = None):
        if for_snapshot and start is not None:
            raise ValueError("a conversation started from a snapshot is not made for one: "
                             "what it holds was not stored by it")
        if start is not None and start.options != engine._cache_options():
            raise ValueError(f"a snapshot starts a conversation on an engine whose cache is "
                             f"made as its was, {start.options}; this engine's is "
                             f"{engine._cache_options()}")
        self._engine = engine
        self._cache = engine._new_cache(capacity=engine.config.context_window)
        engine._conversations.add(self)
        #: The last token the last turn chose, not yet in the cache.
        self._unfed = np.empty(0, dtype=np.int32)
        #: The tokens the cache holds, in order (#210).
        self._tokens = np.empty(0, dtype=np.int32)
        self._ended: str | None = None
        if for_snapshot:
            self._cache.keep_stored()
        if start is not None:
            self._restore(start)

    def _restore(self, snapshot: Snapshot) -> None:
        """Store a snapshot's keys and values, whole, and put its scores back."""
        cache, length = self._cache, snapshot.length
        shape = (length, cache.kv_width)
        if (len(snapshot.keys) != self._engine.config.num_hidden_layers
                or any(a.shape != shape for a in (*snapshot.keys, *snapshot.values))):
            raise ValueError(f"a snapshot holds every layer's keys and values, {shape} each")
        cache.reserve(length)
        for layer, (keys, values) in enumerate(zip(snapshot.keys, snapshot.values)):
            cache.store(layer, _microinfer.upload_fp16(keys.astype(np.float32).ravel()),
                        _microinfer.upload_fp16(values.astype(np.float32).ravel()), 0, length)
        cache.length = length
        if snapshot.scores is not None:
            cache.scores.upload(snapshot.scores)
        self._unfed = snapshot.unfed.copy()
        self._tokens = snapshot.tokens.copy()

    def snapshot(self) -> Snapshot:
        """What the cache holds now, for a conversation to start from: once,
        from a conversation made for one, while every page is at FP16, since
        what was stored is then what the cache holds. The cache's copy of
        what it stored becomes the snapshot's, so that the host holds it
        once; the turns after it are not copied."""
        if self._ended is not None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        cache = self._cache
        if cache.stored is None:
            raise ValueError("a snapshot is of a conversation made for one, once: "
                             "Engine.conversation(for_snapshot=True)")
        tiers = cache.pages.page_tiers()
        if (tiers[tiers >= 0] != FP16).any():
            raise ValueError("a snapshot holds what was stored, at FP16; a page of this "
                             "cache is below it now")
        keys, values = cache.take_stored()
        return Snapshot(keys, values, None if cache.scores is None else cache.scores.download(),
                        self._tokens.copy(), self._unfed.copy(),
                        self._engine._cache_options())

    def __enter__(self) -> Conversation:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def positions(self) -> int:
        """The positions the cache holds."""
        return 0 if self._cache is None else self._cache.length

    @property
    def nbytes(self) -> int:
        """What the cache holds of device memory, by its allocator."""
        return 0 if self._cache is None else self._cache.nbytes

    def turn(self, prompt, max_new_tokens: int = 64, *, stop_at_eos: bool = True,
             report: Callable[[str, int, int | None], None] | None = None,
             logits: list[np.ndarray] | None = None) -> np.ndarray:
        """Append `prompt`, text or token ids, and decode up to
        `max_new_tokens`, one at least: the new token ids. `report` is called
        as generate calls it, and the fp32 logits each new token was chosen
        from are appended to `logits`, if given. How the turn ended is the
        engine's `ending`. An empty prompt goes on with the last turn's
        answer, from the token it chose last (#147)."""
        if self._ended is not None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        engine = self._engine
        if isinstance(prompt, str):
            ids = engine.encode(prompt)
        elif len(prompt) == 0 and len(self._unfed):
            ids = np.empty(0, dtype=np.int32)
        else:
            ids = engine._check_ids(prompt)
        if max_new_tokens < 1:
            raise ValueError(f"a turn decodes one token at least, got {max_new_tokens}")
        fed = np.concatenate([self._unfed, ids])
        engine._check_window(self._cache.length + len(fed) + max_new_tokens - 1)
        engine.ending = None
        try:
            ending = engine._turn(self._cache, fed, max_new_tokens, stop_at_eos,
                                  report or (lambda *_: None), logits)
        except BaseException as exc:
            self.close(f"a turn raised {type(exc).__name__}")
            raise
        if ending.state == EXHAUSTED:
            self.close(f"a turn ended exhausted: {ending.reason}")
        else:
            self._tokens = np.concatenate([self._tokens, fed, ending.tokens[:-1]])
            self._unfed = ending.tokens[-1:]
        return engine._end(ending)

    def force(self, ids, *, one_by_one: bool = False, logits: bool = False,
              after_turn: bool = False) -> np.ndarray | None:
        """Teacher-force `ids`, token ids, into the cache (#153): the tokens
        given, not those the model would choose, after what it holds. At
        once, in prefill chunks, or `one_by_one`, a position a step, so
        that the scorer folds each in as it does a decoded token. With
        `logits`, the fp32 logits after each position, (len(ids), vocab);
        else None. Refused after a turn, whose last chosen token waits to be
        fed first, unless `after_turn`: that token is then forced first, as
        the next turn would feed it, and has a row of logits of its own
        (#188). A turn after forcing appends its prompt to what was
        forced. Each step allocates as a decode step does, an adaptive
        engine answering a failure with an emergency plan; one that still
        fails ends the conversation and raises ForcingExhausted. No monitor
        is drained meanwhile, so forcing is refused while one runs. Logits
        are (n, vocab) fp32 on the host: a long prefill forced with them
        holds as many."""
        if self._ended is not None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        if self._engine._monitor is not None:
            raise ValueError("forcing drains no monitor's events: one running would go "
                             "unheard, or plan against the tokens being forced")
        if len(self._unfed) and not after_turn:
            raise RuntimeError("forcing feeds only the tokens it is given; after a turn, the "
                               "token the turn chose last waits to be fed first")
        if after_turn and not len(self._unfed):
            raise RuntimeError("forcing after a turn feeds the token it chose last first; "
                               "no turn has left one")
        engine = self._engine
        ids = np.concatenate([self._unfed, engine._check_ids(ids)])
        engine._check_window(self._cache.length + len(ids))
        out = [] if logits else None
        try:
            if one_by_one:
                ws = model.Workspace(engine.config, rows=1)
                with engine._holding(self._cache, ws):
                    for i in range(len(ids)):
                        engine._run(ws, self._cache, ids[i:i + 1])
                        if out is not None:
                            out.append(engine._model.logits(ws, 1))
            else:
                for chunk, ws, _, _ in engine._prefill(self._cache, ids):
                    if out is not None:
                        out.append(engine._model.logits(ws, len(chunk)))
        except _Exhausted as exc:
            self.close(f"forcing ended exhausted: {exc}")
            raise ForcingExhausted(str(exc)) from exc
        except BaseException as exc:
            self.close(f"forcing raised {type(exc).__name__}")
            raise
        self._tokens = np.concatenate([self._tokens, ids])
        self._unfed = np.empty(0, dtype=np.int32)
        return None if out is None else np.concatenate(out)

    def downgrade(self, layer: int, page: int, tier: str) -> None:
        """Downgrade one page of positions of `layer` to the lower `tier`,
        between turns (#188), quantised from FP16, the page's or its
        shadow's (KVPages.downgrade). No plan is made or recorded. The same
        engine and cache as `plan` needs, and a sealed page."""
        self._move(layer, page, tier, lower=True)

    def upgrade(self, layer: int, page: int, tier: str = "FP16") -> None:
        """Upgrade one downgraded page of positions of `layer` to the higher
        `tier`, between turns (#188), from its shadow: to FP16, exactly its
        bytes before its first downgrade (KVPages.upgrade). As `downgrade`."""
        self._move(layer, page, tier, lower=False)

    def _move(self, layer: int, page: int, tier: str, *, lower: bool) -> None:
        self._controlled("uniform")  # a source that reads no scores
        pages = self._cache.pages
        at = int(pages.page_tier(layer, page))
        target = controller.TIERS.index(tier)
        if (target > at) != lower or target == at:
            raise ValueError(f"page {page} of layer {layer} is at {controller.TIERS[at]}: "
                             f"{'downgrade' if lower else 'upgrade'} to {tier} is no such move")
        move = pages.downgrade if lower else pages.upgrade
        move(layer, page, getattr(_microinfer.Tier, tier))

    def plan(self, share: float, *, source: str = "semantic", seed: int = 0) -> PlanRecord:
        """Apply a controlled plan between turns (#142, ADR-0017): reclaim
        `share` of the FP16 bytes of the pages outside the recency floor,
        by the planner of a pressure event (ADR-0016), from `source`'s
        scores, `seed` the random one's, or of the zipcache one's probes, at
        once. Needs an adaptive engine, whose cache seals and so can
        downgrade, and, for semantic scores, a cache that keeps them. The
        plan's record, in the engine's `plans`."""
        engine = self._controlled(source)
        return engine._controlled_plan(self._cache, ShareAsked(
            share, source, seed, self._probed_for(source, seed)))

    def evict(self, share: float, *, source: str = "semantic", seed: int = 0) -> PlanRecord:
        """Evict, between turns, the pages `plan` would downgrade most, for
        the same share's bytes (#160): H2O's family, as a condition. Each
        page is freed, its memory back to the driver, and attended to by no query
        again; none comes back. `source` and `seed` are as `plan`'s, and it
        needs the same engine and cache.
        The eviction's record, in the engine's `plans`."""
        engine = self._controlled(source)
        return engine._controlled_eviction(self._cache, ShareAsked(
            share, source, seed, self._probed_for(source, seed)))

    def offload(self, share: float, *, source: str = "semantic", seed: int = 0) -> PlanRecord:
        """Offload, between turns, the pages `evict` would evict, for the same
        share's bytes (#217): ArkVale's and FlexGen's family, as a condition.
        Each page is freed on the device, its memory back to the driver, and
        read from then on at FP16 from its shadow in pinned host memory, over
        PCIe (KVPages.offload): nothing is lost, and every later token reads
        it across the link. None comes back to the device. `source` and
        `seed` are as `plan`'s, and it needs the same engine and cache. The
        offload's record, in the engine's `plans`."""
        engine = self._controlled(source)
        return engine._controlled_eviction(self._cache, ShareAsked(
            share, source, seed, self._probed_for(source, seed)), offloads=True)

    def restore(self, *, source: str = "semantic", seed: int = 0) -> PlanRecord:
        """Restore, between turns, every page that holds a shadow to FP16,
        as upgrades do once pressure has passed (#155, ADR-0017): the
        upgrade policy's plan (#103), in its order from `source`'s scores,
        `seed` as `plan`'s, for headroom enough for every upgrade, with
        no cooldown, at once. The same engine and cache as `plan` needs.
        The plan's record, in the engine's `plans`."""
        return self._controlled(source)._controlled_restore(
            self._cache, source, seed, self._probed_for(source, seed))

    def _controlled(self, source: str) -> Engine:
        """The engine, once it is known to hold a cache a controlled plan or
        restore can move, from `source`'s scores."""
        if self._ended is not None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        engine = self._engine
        if not engine.kv_adaptive:
            raise ValueError("a controlled plan downgrades pages, which only an adaptive "
                             "engine's cache can")
        if engine._monitor is not None:
            raise ValueError("a controlled plan involves no monitor: one running could "
                             "replace it, add to it, or upgrade its pages back")
        if source == "semantic" and self._cache.scores is None:
            raise ValueError("semantic scores need a cache that keeps them: kv_scoring=True")
        return engine

    def _probed_for(self, source: str, seed: int) -> np.ndarray | None:
        """The zipcache source's scores, by a pass its `seed` draws the
        probes of; None for another source, which needs none."""
        return self.probed_scores(seed=seed) if source == "zipcache" else None

    @property
    def tokens(self) -> np.ndarray:
        """The tokens the cache holds, one a position, in order."""
        return self._tokens.copy()

    def probed_scores(self, *, seed: int = 0) -> np.ndarray:
        """ZipCache's normalised attention of each page of what the cache
        holds (#210), from a pass over its tokens (Engine.probed_scores):
        the zipcache source's scores. The conversation's own cache is not
        read or changed."""
        if self._ended is not None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        return self._engine.probed_scores(self._tokens, seed=seed)

    def tiers(self) -> np.ndarray:
        """Each page's tier, (layers, pages), as an index into controller.TIERS,
        -1 for a page the cache does not hold."""
        if self._cache is None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        return self._cache.pages.page_tiers()

    def effective_bits(self) -> dict:
        """The average effective bits per cached element the cache holds now:
        `effective_bits` over every full page, and `candidate_effective_bits`
        over those outside the recency floor, as a controlled plan's record
        gives them (#142)."""
        if self._cache is None:
            raise RuntimeError(f"the conversation has ended: {self._ended}")
        return self._engine._bits_held(self._cache)

    @property
    def score_alpha(self) -> float | None:
        """The EWMA weight the cache's scorer folds in with; None if it keeps
        no scores."""
        if self._cache is None or self._cache.scores is None:
            return None
        return self._cache.scores.alpha

    def scores(self) -> np.ndarray | None:
        """The importance scores the cache holds, (layers, pages), NaN for a
        page never observed; None if it keeps none."""
        if self._cache is None or self._cache.scores is None:
            return None
        return self._cache.scores.download()

    def close(self, why: str = "it was closed") -> None:
        """Release the cache, and any plan not yet done on it, whose pages
        would name another cache's; later turns are refused."""
        if self._ended is None:
            self._ended = why
        engine = self._engine
        if self._cache is not None and engine._pending is not None:
            engine._pending.ended, engine._pending = "cancelled: its cache was released", None
        engine._conversations.discard(self)
        self._cache = None


class Engine:
    """Seam A. Everything a test or a caller touches goes through here."""

    #: The KV cache layouts: "paged", the engine's own (#14), and "contiguous",
    #: the Milestone 0 cache it replaced, kept as the reference the paged one
    #: is proven bit-identical to.
    KV_CACHES = ("paged", "contiguous")

    #: Tokens per prefill chunk (#15). A long prompt is prefilled this many
    #: positions at a time, so the workspace is sized to a chunk, not to the
    #: prompt. With it, Qwen2.5-1.5B prefills its whole 32K-token window on a
    #: 6 GiB card (benchmark log, prefill-throughput at 32768 tokens).
    DEFAULT_PREFILL_CHUNK = 512

    #: The precision tiers a page of the paged cache can be held at (ADR-0008).
    #: A page keeps its tier for the life of a cache: kv_tier (#18), or the
    #: one kv_tier_map names for it (#92).
    KV_TIERS = ("FP16", "INT8", "INT4", "INT2")

    #: The time a prefill chunk aims at under pressure (#135), below #135's
    #: target of 1 s from an event to its plan by what a plan between steps
    #: and a step's growth can add. On Qwen2.5-1.5B at 8K positions under
    #: RED, in an unlogged probe, 0.8 s prefilled at 130 tokens per second and
    #: 0.5 s at 106, against 190 with no pressure.
    DEFAULT_PRESSURE_CHUNK_SECONDS = 0.8

    #: With kv_scoring, how many decode steps apart the scores take a step's
    #: attention mass (#100): every step cost Qwen2.5-0.5B's decode more
    #: than noise at 512 positions, and #88 makes every R-th its fallback.
    DEFAULT_SCORE_EVERY = 4

    #: The importance scorer's EWMA weight by default (#99), the one #88
    #: chose: a step's mass is folded in at 0.2.
    DEFAULT_SCORE_ALPHA = model.device.ImportanceScores.default_alpha

    #: Which halves of a page a quantised tier quantises. "both" is the tier;
    #: "keys" and "values" are a diagnostic that splits its cost (kv_pages.h).
    KV_HALVES = ("both", "keys", "values")
    #: What an adaptive engine does with the pages a plan chooses: downgrade
    #: them (ADR-0016), or offload those it would downgrade most, for its
    #: bytes, to host memory (#217).
    KV_RESPONSES = ("downgrade", "offload")
    #: What a static engine does when an allocation fails (#218): None
    #: raises OutOfMemory, B1; "restart" prefills its ids again in a cache a
    #: tier lower, R1; "spill" copies the cache to the host and re-admits it
    #: a tier lower, R2. Either then runs the failed step again.
    KV_ON_OOM = (None, "restart", "spill")

    def __init__(self, model_dir: str | Path, *, verify: bool = True, kv_cache: str = "paged",
                 kv_tier: str = "FP16", kv_halves: str = "both",
                 kv_tier_map: list[list[str]] | None = None, kv_scoring: bool = False,
                 kv_score_every: int | None = None,
                 kv_score_alpha: float = DEFAULT_SCORE_ALPHA, kv_adaptive: bool = False,
                 kv_plan_options: controller.PlanOptions = controller.DEFAULT_OPTIONS,
                 kv_recency_floor: int = controller.DEFAULT_RECENCY_FLOOR,
                 kv_score_source: str = "semantic", kv_score_seed: int = 0,
                 kv_plan_budget_seconds: float = controller.DEFAULT_BUDGET_SECONDS,
                 kv_upgrade_cooldown_seconds: float = controller.DEFAULT_UPGRADE_COOLDOWN_SECONDS,
                 kv_response: str = "downgrade", kv_on_oom: str | None = None,
                 prefill_chunk: int | None = DEFAULT_PREFILL_CHUNK,
                 pressure_chunk_seconds: float = DEFAULT_PRESSURE_CHUNK_SECONDS):
        if kv_cache not in self.KV_CACHES:
            raise ValueError(f"kv_cache is one of {self.KV_CACHES}, got {kv_cache!r}")
        if prefill_chunk is not None and prefill_chunk < 1:
            raise ValueError(f"prefill_chunk must be positive or None, got {prefill_chunk}")
        if kv_response not in self.KV_RESPONSES:
            raise ValueError(f"kv_response is one of {self.KV_RESPONSES}, got {kv_response!r}")
        if pressure_chunk_seconds <= 0:
            raise ValueError(f"pressure_chunk_seconds must be positive, got "
                             f"{pressure_chunk_seconds}")
        if kv_on_oom not in self.KV_ON_OOM:
            raise ValueError(f"kv_on_oom is one of {self.KV_ON_OOM}, got {kv_on_oom!r}")
        if kv_on_oom is not None:
            if kv_adaptive:
                raise ValueError("restarting on out of memory is a static engine's answer; "
                                 "an adaptive one downgrades")
            if kv_cache != "paged" or kv_halves != "both" or kv_tier_map is not None:
                raise ValueError("restarting on out of memory remakes a paged cache of one "
                                 "tier")
            if kv_on_oom == "spill" and kv_tier != "FP16":
                raise ValueError("a spill copies a cache of FP16 pages to the host")
        self.kv_cache = kv_cache
        self.kv_tier = kv_tier
        self.kv_halves = kv_halves
        #: None prefills a prompt in one step, with a workspace for all of it.
        self.prefill_chunk = prefill_chunk
        #: The time a prefill chunk aims at while an adaptive engine's
        #: monitor reads YELLOW or RED (#135): each such chunk is sized from
        #: the chunk before it, so that the next event is drained, and
        #: planned for, within about this long.
        self.pressure_chunk_seconds = pressure_chunk_seconds
        self.model_dir = Path(model_dir)
        self.config = ModelConfig.from_model_dir(self.model_dir)
        self.kv_tier_map = kv_tier_map
        self.kv_scoring = kv_scoring
        self.kv_score_every = (self.DEFAULT_SCORE_EVERY if kv_score_every is None
                               else kv_score_every)
        self.kv_score_alpha = kv_score_alpha
        if kv_adaptive and (kv_cache == "contiguous" or kv_halves != "both"):
            raise ValueError("an adaptive cache is paged, and no diagnostic kv_halves")
        #: Whether pressure events make the engine downgrade pages (#105):
        #: on YELLOW or RED, a plan from the scores, applied between steps.
        self.kv_adaptive = kv_adaptive
        #: The last probed pass, its tokens and seed with its scores (#210).
        self._probed: tuple[tuple[bytes, int], np.ndarray] | None = None
        #: Where a plan's scores come from (#104), and the random one's seed.
        self.kv_score_source, self.kv_score_seed = kv_score_source, kv_score_seed
        self.kv_plan_options = kv_plan_options
        self.kv_recency_floor = kv_recency_floor
        #: The time a YELLOW plan, or upgrades at GREEN, may take of one step,
        #: planning included.
        self.kv_plan_budget_seconds = kv_plan_budget_seconds
        #: How long after the last downgrade an upgrade waits (#103, #106).
        self.kv_upgrade_cooldown_seconds = kv_upgrade_cooldown_seconds
        #: What a pressure plan's pages are given (KV_RESPONSES): offloaded
        #: pages are never upgraded, nor brought back (#217).
        self.kv_response = kv_response
        #: What a static engine does when an allocation fails (KV_ON_OOM).
        self.kv_on_oom = kv_on_oom
        #: Every time it did, in order (#218).
        self.restarts: list[RestartRecord] = []
        #: Read what this process holds by the driver's account around every
        #: batch a plan applies; off, as each reading costs a millisecond.
        self.measure_plans = False
        #: Every plan made, with its event and what became of it.
        self.plans: list[PlanRecord] = []
        #: When the last downgrade was applied, on time.monotonic().
        self.last_downgrade_seconds: float | None = None
        #: When pressure last ended, the monitor's GREEN after a YELLOW or a
        #: RED, on time.monotonic(): the upgrade cooldown runs from this or
        #: the last downgrade, the later (#106).
        self.pressure_ended_seconds: float | None = None
        self._pending: PlanRecord | None = None
        self._cursor = 0
        self._last_pressure: PressureRecord | None = None
        self._planned_pages = 0
        self._upgrades_looked_at: float | None = None
        #: What a move took in each of the last batches, past the batch's
        #: fixed part (#205), the longest of them the guess for the next: an
        #: outlier passes out of it, as none would of a max.
        self._recent_moves: collections.deque[float] = collections.deque(maxlen=64)
        self._thresholds: Thresholds | None = None
        #: How the last generation ended (#107); None before the first, and
        #: while one runs.
        self.ending: Ending | None = None

        if verify:
            expected = VERIFIED.get(self.config.name)
            if expected is None:
                raise ConfigMismatch(
                    f"{self.config.name!r} has no verified constants recorded. "
                    f"Known: {', '.join(sorted(VERIFIED))}. Add a card and an "
                    f"entry in models.py before running against it."
                )
            self.config.verify(expected)

        self._tensors: dict[str, _microinfer.DeviceTensor] = {}
        self._arena: _microinfer.DeviceArena | None = None
        self._model: model.Model | None = None
        self._workspace_bytes = 0
        self._cache = None
        #: The conversations open on this engine, whose caches live between
        #: turns, when no step holds them (#141).
        self._conversations: weakref.WeakSet[Conversation] = weakref.WeakSet()
        self._peak: Footprint | None = None
        self._monitor: Monitor | None = None
        #: Every pressure event drained, in order (start_monitor).
        self.pressure_events: list[PressureRecord] = []
        #: The error a monitor stopped on, if one did.
        self.monitor_error: BaseException | None = None
        self._positions_held = 0  # by the last cache drained beside

    # -- loading ------------------------------------------------------------

    def load_weights(self) -> None:
        """Read the checkpoint and put it on the device as fp16, in one arena.

        The checkpoint's tensors are checked against the ones config.json
        implies, by name and shape, before anything is allocated. Then one
        arena is allocated, sized from config.json (weight_layout), and each
        tensor is uploaded into it at its offset (#23): one allocation, where
        one per tensor cost several per cent of the weights' size (ADR-0007,
        note from #23).

        Every tensor is range-checked on the way. bf16 carries float32's
        exponent and reaches far past fp16's 65504; a weight over that line
        would become an infinity and poison everything downstream in silence.
        """
        path = self.model_dir / "model.safetensors"
        weights.check_shapes(path, expected_weight_shapes(self.config), "config.json")

        layout = weight_layout(self.config)
        arena = _microinfer.DeviceArena(layout.nbytes)
        rejected: dict[str, str] = {}

        # Built locally and committed only on success. Uploading into
        # self._tensors as we go would leave a half-loaded model observable
        # through `tensors` and `footprint()` after the raise, reported as
        # though it were whole. On a raise, the arena goes with the last
        # tensor in it.
        loaded: dict[str, _microinfer.DeviceTensor] = {}
        for name, values in weights.iter_tensors(path):
            reason = weights.check_fp16_range(name, values)
            if reason is not None:
                rejected[name] = reason
                continue
            flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
            loaded[name] = arena.put(layout.offsets[name], flat)

        if rejected:
            detail = "\n".join(f"    {n}: {why}" for n, why in rejected.items())
            raise weights.WeightError(
                f"{len(rejected)} tensor(s) cannot be stored as fp16 and were "
                f"not uploaded:\n{detail}\n  The checkpoint is bf16, which "
                f"carries float32's exponent and reaches far past fp16's "
                f"{weights.FP16_MAX:.0f}. Converting anyway would put an "
                f"infinity or a NaN into the weights, silently."
            )

        self._arena = arena
        self._tensors = loaded
        self._model = model.Model(self.config, model.Weights.from_tensors(self.config, loaded))

    @property
    def weight_arena(self) -> _microinfer.DeviceArena | None:
        """The one allocation the weights live in, once loaded (#23)."""
        return self._arena

    @property
    def kv_tier(self) -> str:
        """The tier every page of a cache is held at (#18), or, with a
        kv_tier_map, every page beyond the map's rows. Static within a cache:
        nothing changes a page's tier after it is allocated. Setting it
        applies to the next cache, and is checked as the constructor checks
        it."""
        return self._kv_tier

    @kv_tier.setter
    def kv_tier(self, tier: str) -> None:
        if tier not in self.KV_TIERS:
            raise ValueError(f"kv_tier is one of {self.KV_TIERS}, got {tier!r}")
        if self.kv_cache == "contiguous" and tier != "FP16":
            raise ValueError("the contiguous cache holds FP16 only; quantised tiers are on pages")
        self._kv_tier = tier

    @property
    def kv_halves(self) -> str:
        """Which halves of a page the tier quantises: "both", or, as a
        diagnostic, "keys" or "values" alone (kv_pages.h)."""
        return self._kv_halves

    @kv_halves.setter
    def kv_halves(self, halves: str) -> None:
        if halves not in self.KV_HALVES:
            raise ValueError(f"kv_halves is one of {self.KV_HALVES}, got {halves!r}")
        # Before the constructor sets a map, there is none to check.
        if halves != "both" and getattr(self, "_kv_tier_map", None) is not None:
            raise ValueError("a diagnostic kv_halves rounds every page at kv_tier, and "
                             "takes no tier map")
        self._kv_halves = halves

    @property
    def kv_scoring(self) -> bool:
        """Whether a cache keeps the importance score of its pages (#99),
        folding each decode step's attention mass into it on the device.
        Setting it applies to the next cache."""
        return self._kv_scoring

    @kv_scoring.setter
    def kv_scoring(self, scoring: bool) -> None:
        if scoring and self.kv_cache == "contiguous":
            raise ValueError("the contiguous cache has no pages to score")
        self._kv_scoring = bool(scoring)

    @property
    def kv_score_every(self) -> int:
        """With kv_scoring, how many decode steps apart the scores take a
        step's attention mass: every step at 1 (#99), every R-th at R, the
        fallback #88 allows where every step costs more than noise (#100).
        Setting it applies to the next cache."""
        return self._kv_score_every

    @kv_score_every.setter
    def kv_score_every(self, every: int) -> None:
        if not isinstance(every, int) or every < 1:
            raise ValueError(f"kv_score_every is a count of decode steps, at least 1; "
                             f"got {every!r}")
        self._kv_score_every = every

    @property
    def kv_score_alpha(self) -> float:
        """With kv_scoring, the EWMA weight the scores fold each step's
        attention mass in with (#143), in (0, 1]: 0.2 by default (#99),
        and ADR-0018's 0.05 and 0.5 its ablation. Setting it applies to the
        next cache."""
        return self._kv_score_alpha

    @kv_score_alpha.setter
    def kv_score_alpha(self, alpha: float) -> None:
        if not 0 < alpha <= 1:  # NaN is refused too
            raise ValueError(f"kv_score_alpha is an EWMA weight, in (0, 1]; got {alpha!r}")
        self._kv_score_alpha = alpha

    @property
    def kv_score_source(self) -> str:
        """Where the engine's own plans read their scores (#104), one of
        RUNTIME_SOURCES: not zipcache's, which take a pass, for a controlled
        plan only (#210). Setting it applies to the next plan."""
        return self._kv_score_source

    @kv_score_source.setter
    def kv_score_source(self, source: str) -> None:
        if source not in RUNTIME_SOURCES:
            raise ValueError(f"kv_score_source is one of {RUNTIME_SOURCES}, got {source!r}: "
                             f"zipcache's scores take a pass, for a controlled plan only")
        self._kv_score_source = source

    @property
    def kv_plan_options(self) -> controller.PlanOptions:
        """The planner's options for ADR-0018's ablations (#144), given to
        every plan the engine makes, downgrades and upgrades, and recorded in
        each: ADR-0016's policy by default. Of them, only the layer weights
        (#145) change upgrades; one for each of the model's layers."""
        return self._kv_plan_options

    @kv_plan_options.setter
    def kv_plan_options(self, options: controller.PlanOptions) -> None:
        if not isinstance(options, controller.PlanOptions):
            raise TypeError(f"kv_plan_options is a controller.PlanOptions; got "
                            f"{type(options).__name__}")
        layers = self.config.num_hidden_layers
        if options.layer_weights is not None and len(options.layer_weights) != layers:
            raise ValueError(f"{len(options.layer_weights)} layer weights for a model of "
                             f"{layers} layers")
        self._kv_plan_options = options

    @property
    def kv_recency_floor(self) -> int:
        """The recency floor of the engine's downgrade plans, W positions
        (#102), for ADR-0018's ablation of it (#158): the open pages and the
        last W positions are never downgraded. A controlled plan's share is
        taken outside the default floor whatever W is (share_target_bytes),
        so that W = 0 and W = 512 chase the full policy's bytes; W does not
        change upgrades, which move only pages below FP16."""
        return self._kv_recency_floor

    @kv_recency_floor.setter
    def kv_recency_floor(self, floor: int) -> None:
        if isinstance(floor, bool) or not isinstance(floor, int) or floor < 0:
            raise ValueError(f"kv_recency_floor is a count of positions, >= 0; got {floor!r}")
        self._kv_recency_floor = floor

    @property
    def kv_tier_map(self) -> list[list[str]] | None:
        """The tier map a cache is built from (#92), or None: row l names, by
        tier name, the tier each page of layer l is born at, page i at
        [l][i], and kv_tier beyond a row (ADR-0011, amended by #90). Setting
        it applies to the next cache, and is checked as the constructor
        checks it."""
        return self._kv_tier_map

    @kv_tier_map.setter
    def kv_tier_map(self, tier_map: list[list[str]] | None) -> None:
        if tier_map is not None:
            layers = self.config.num_hidden_layers
            if len(tier_map) != layers:
                raise ValueError(f"a tier map needs a row for every layer: {len(tier_map)} "
                                 f"rows for {layers} layers")
            names = {name for row in tier_map for name in row}
            if not names <= set(self.KV_TIERS):
                raise ValueError(f"kv_tier_map names tiers of {self.KV_TIERS}, got "
                                 f"{sorted(names - set(self.KV_TIERS))}")
            if self.kv_cache == "contiguous":
                raise ValueError("the contiguous cache holds FP16 only; a tier map is on pages")
            if self.kv_halves != "both":
                raise ValueError("a diagnostic kv_halves rounds every page at kv_tier, and "
                                 "takes no tier map")
            tier_map = [list(row) for row in tier_map]
        self._kv_tier_map = tier_map

    def _seals(self) -> bool:
        """Whether the next cache seals its pages (ADR-0011): KVPages's rule,
        for kv_tier and kv_tier_map. A diagnostic kv_halves is at a quantised
        kv_tier, so it seals too."""
        return _microinfer.device.KVPages.seals_for(
            getattr(_microinfer.Tier, self.kv_tier), tier_map_of(self.kv_tier_map),
            self.kv_adaptive)

    @property
    def tensors(self) -> dict[str, _microinfer.DeviceTensor]:
        return dict(self._tensors)

    # -- text ---------------------------------------------------------------

    @cached_property
    def tokenizer(self):
        """The checkpoint's own tokenizer.json, through HuggingFace's
        `tokenizers`: a Rust library with no torch and no CUDA, so it can sit
        in the engine's process (ADR-0002)."""
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self.tokenizer.encode(text).ids, dtype=np.int32)

    def decode(self, token_ids) -> str:
        return self.tokenizer.decode([int(t) for t in token_ids])

    @property
    def chat_template(self):
        """The template RQ3's turns are written in: the family's (chat, #209)."""
        from . import chat

        return chat.template_for(self.config)

    @cached_property
    def begin_of_text_id(self) -> int | None:
        """The token the family's contexts open with, <|begin_of_text|> for
        Llama-3.2; None for Qwen2.5, which has none (#209)."""
        begin = self.chat_template.begin
        return None if begin is None else self.tokenizer.token_to_id(begin)

    @cached_property
    def end_of_turn_id(self) -> int:
        """The token that ends a turn in the family's template: <|im_end|>
        for Qwen2.5, <|eot_id|> for Llama-3.2."""
        return self.tokenizer.token_to_id(self.chat_template.end_of_turn)

    @cached_property
    def eos_token_ids(self) -> frozenset[int]:
        """Where generation stops: generation_config.json's eos_token_id, which
        for Qwen2.5's instruct models is both <|im_end|> and <|endoftext|>, and
        for Llama-3.2's <|end_of_text|>, <|eom_id|> and <|eot_id|>."""
        eos = json.loads((self.model_dir / "generation_config.json").read_text())["eos_token_id"]
        return frozenset(eos if isinstance(eos, list) else [eos])

    # -- inference ----------------------------------------------------------

    def forward(self, token_ids, *, capture_hidden_states: bool = False):
        """Logits for every position of one sequence, as fp32 (seq, vocab).

        With `capture_hidden_states=True`, returns `(logits, hidden_states)`,
        where hidden_states is (layers + 1, seq, hidden) in HuggingFace's
        `output_hidden_states` order: the per-layer diagnostic ADR-0006 runs
        when the gate goes red.
        """
        ids = self._check_ids(token_ids)
        self._check_window(len(ids))
        cache = self._new_cache(capacity=len(ids))
        logits, states = [], []
        chunks = self._prefill(cache, ids, hidden_states=capture_hidden_states)
        for chunk, ws, captured, _ in chunks:
            logits.append(self._model.logits(ws, len(chunk)))
            if capture_hidden_states:
                states.append(np.stack(captured))
        logits = np.concatenate(logits)
        if capture_hidden_states:
            # Each chunk captured every state for its own positions.
            return logits, np.concatenate(states, axis=1)
        return logits

    def generate(self, prompt, max_new_tokens: int = 64, *, stop_at_eos: bool = True,
                 report: Callable[[str, int, int | None], None] | None = None) -> np.ndarray:
        """Greedy continuation of one prompt: the new token ids only.

        `prompt` is text, which is tokenised, or token ids. The prompt is
        prefilled in chunks of `prefill_chunk` positions, then each new token
        is decoded against the cache. Stops after `max_new_tokens`, or at an end-of-sequence token,
        which is included, as HuggingFace's generate includes it.

        `report`, if given, is called as hold calls it (#108): after each
        prefill chunk, as (PREFILLING, positions so far, None), and after
        each decoded token, as (DECODING, the position after it, the token).
        The first new token is the prefill's, and is not reported.
        """
        report = report or (lambda *_: None)
        ids = self.encode(prompt) if isinstance(prompt, str) else self._check_ids(prompt)
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must not be negative, got {max_new_tokens}")
        if max_new_tokens == 0:
            return np.empty(0, dtype=np.int32)

        # The last new token is never fed back, so the cache needs one row less
        # than prompt plus output.
        self._check_window(len(ids) + max_new_tokens - 1)
        self.ending = None
        cache = self._new_cache(capacity=len(ids) + max_new_tokens - 1)
        return self._end(self._turn(cache, ids, max_new_tokens, stop_at_eos, report))

    def conversation(self, *, for_snapshot: bool = False,
                     start: Snapshot | None = None) -> Conversation:
        """A conversation of turns over one paged cache (#141), released when
        the conversation ends; use it as a context manager. One made
        `for_snapshot` can take a snapshot, and one can `start` from a
        snapshot (#172). See Conversation."""
        if self.kv_cache != "paged":
            raise ValueError("a conversation keeps a paged cache; this engine's is "
                             f"{self.kv_cache!r}")
        return Conversation(self, for_snapshot=for_snapshot, start=start)

    def _cache_options(self) -> CacheOptions:
        """What the caches this engine makes now are made with (_new_cache)."""
        return CacheOptions(
            kv_cache=self.kv_cache, kv_tier=self.kv_tier, kv_halves=self.kv_halves,
            kv_tier_map=self.kv_tier_map, kv_adaptive=self.kv_adaptive,
            scoring=self.kv_scoring or (self.kv_adaptive and self.kv_score_source == "semantic"),
            kv_score_alpha=self.kv_score_alpha, kv_score_every=self.kv_score_every,
            layers=self.config.num_hidden_layers,
            kv_width=self.config.num_key_value_heads * self.config.head_dim)

    def _turn(self, cache, ids: np.ndarray, max_new_tokens: int, stop_at_eos: bool,
              report: Callable[[str, int, int | None], None],
              logits: list[np.ndarray] | None = None) -> Ending:
        """Prefill `ids` after what `cache` holds and decode up to
        `max_new_tokens` greedily after them, as generate describes; the
        logits each token was chosen from are appended to `logits`, if
        given. How the turn ended, the tokens with it."""
        out: list[int] = []

        def prefilled() -> bool:
            report(PREFILLING, cache.length, None)
            return True

        try:
            out.append(self._first_token(cache, ids, go_on=prefilled, logits=logits))
            step = model.Workspace(self.config, rows=1)
            with self._holding(cache, step):
                while len(out) < max_new_tokens and not (stop_at_eos
                                                         and out[-1] in self.eos_token_ids):
                    self._run(step, cache, np.array(out[-1:], np.int32))
                    if logits is not None:
                        logits.append(self._model.last_logits(step, 1))
                    out.append(self._model.greedy_last(step, 1))
                    self._drain_pressure(cache)
                    report(DECODING, cache.length, out[-1])
        except (_Exhausted, _microinfer.OutOfMemory) as exc:
            # Out of memory anywhere else, a workspace or a step's logits, is
            # answered as one the emergency plan could not answer.
            if not (isinstance(exc, _Exhausted) or self._adapts(cache)):
                raise
            return Ending(EXHAUSTED, cache.length, np.asarray(out, np.int32), str(exc))
        return Ending(COMPLETE, cache.length, np.asarray(out, np.int32))

    def _end(self, ending: Ending) -> np.ndarray:
        self.ending = ending
        return ending.tokens

    def _adapts(self, cache) -> bool:
        return self.kv_adaptive and isinstance(cache, model.PagedCache)

    def _run(self, ws: model.Workspace, cache, ids: np.ndarray, captured=None) -> None:
        """One step, a decoded token or a prefill chunk. In an adaptive
        engine, a step whose allocation fails is answered by an emergency
        plan, and run once more (#107): a RED plan for no headroom, applied
        at once. A step that fails reserves nothing (KVPages::reserve), so
        it can be run again. If the plan has nothing to downgrade, frees
        nothing, or the step fails again, the generation is exhausted. An
        engine that does not adapt raises OutOfMemory, as it did, unless it
        restarts (kv_on_oom, #218): then a step whose allocation fails is
        answered by a cache a tier lower, and run again, until there is no
        tier lower."""
        if self.kv_on_oom is not None and isinstance(cache, model.PagedCache):
            while True:
                try:
                    self._model.run(ws, cache, ids, captured)
                except _microinfer.OutOfMemory as exc:
                    self._restart(cache, exc, ws)
                    continue
                if cache.ids is not None:
                    cache.ids.append(np.asarray(ids, np.int32))
                return
        for attempt in range(2):
            try:
                self._model.run(ws, cache, ids, captured)
                return
            except _microinfer.OutOfMemory as exc:
                if not self._adapts(cache):
                    raise
                if attempt == 1:
                    raise _Exhausted(f"{exc}, again after an emergency plan") from exc
                self._emergency(cache, exc)

    def _restart(self, cache: model.PagedCache, exc: Exception, ws: model.Workspace) -> None:
        """Answer a failed allocation as R1 or R2 (#218): keep what the cache
        holds, its ids or its rows copied to the host, free it, make it again
        at the first of RESTART_TIERS below its own at which the whole
        generation fits in what the driver then has free, the lowest if none
        does, and prefill or re-admit what it held; a tier lower again if
        that fails too. Raises `exc` with no tier lower. R1 prefills in
        the failed step's workspace, `ws`, if that step was a prefill chunk."""
        failed_at, began = time.monotonic(), time.perf_counter()
        from_tier = cache.tier.name
        lower = [t for t in RESTART_TIERS
                 if self.KV_TIERS.index(t) > self.KV_TIERS.index(from_tier)]
        if not lower:
            raise exc
        positions, freed = cache.length, cache.nbytes
        spill_seconds = 0.0
        if self.kv_on_oom == "spill":
            keys, values = cache.spill()
            spill_seconds = time.perf_counter() - began
        else:
            ids = (np.concatenate(cache.ids) if cache.ids else np.empty(0, np.int32))[:positions]
        cache.free_pages()
        free = self._free_bytes()
        fits = [t for t in lower if paged_cache_bytes(self.config, cache.capacity, t) <= free]
        tiers = lower[lower.index(fits[0]):] if fits else lower[-1:]
        for i, tier in enumerate(tiers):
            readmitting = time.perf_counter()
            if cache.pages is not None:
                cache.free_pages()
            cache.remake(getattr(_microinfer.Tier, tier))
            try:
                if self.kv_on_oom == "spill":
                    cache.readmit(keys, values)
                else:
                    self._prefill_again(cache, ids, ws)
            except _microinfer.OutOfMemory:
                if i == len(tiers) - 1:
                    cache.free_pages()
                    raise exc from None
                continue
            break
        done = time.perf_counter()
        self.restarts.append(RestartRecord(
            self.kv_on_oom, str(exc), positions, from_tier, tier, failed_at, freed, free,
            spill_seconds, done - readmitting, done - began))

    def _prefill_again(self, cache: model.PagedCache, ids: np.ndarray,
                        ws: model.Workspace) -> None:
        """R1's prefill of the ids an empty cache held before (#218), with no
        monitor between its chunks: in `ws`, a chunk of its rows at a time,
        if it is a prefill's, the prefill that failed going on in it; else in
        a workspace of its own, of the chunks a prefill takes, taken now
        that the cache is freed."""
        cache.ids = [ids]
        if not len(ids):
            return
        if ws.rows > 1:
            size = ws.rows
        else:
            size = len(ids) if self.prefill_chunk is None else min(self.prefill_chunk, len(ids))
            ws = model.Workspace(self.config, rows=size)
        for start in range(0, len(ids), size):
            self._model.run(ws, cache, ids[start:start + size])

    def _free_bytes(self) -> int:
        """What the driver has free on the device now."""
        return nvml.memory().free

    def _emergency(self, cache: model.PagedCache, exc: Exception) -> None:
        """Plan and apply every downgrade for no headroom, or offload in their
        stead (#217); raises _Exhausted if that freed no cache memory, with
        why."""
        started = time.perf_counter()
        if self._pending is not None:
            self._pending.ended, self._pending = "replaced", None
        self._recent_moves.clear()
        before, made = cache.nbytes, len(self.plans)
        entry = self._make_plan(cache, self._last_pressure, 0, started, emergency=str(exc))
        # None, and recorded applied, is a plan offloaded already (#217).
        if entry is None and (len(self.plans) == made or self.plans[-1].ended != "applied"):
            raise _Exhausted(f"{exc}; nothing to {self.kv_response}") from exc
        if entry is not None:
            self._pending, self._cursor = entry, 0
            self._apply(cache, started, True, self._own_bytes())
            if self._pending is not None:  # only a RED plan is applied at once
                raise RuntimeError(f"an emergency plan was left part done: {entry.ended}")
        entry = self.plans[-1]
        if cache.nbytes >= before:
            raise _Exhausted(f"{exc}; the emergency plan freed nothing ({entry.ended})") from exc

    def hold(self, prompt, *, context: int | None = None, stop: threading.Event,
             report: Callable[[str, int, int | None], None] | None = None) -> None:
        """Hold a generation in progress until `stop` is set: RQ1's engine
        under contention (#51).

        The prompt is prefilled, then tokens are decoded greedily to position
        `context`, the model's window by default. There the hold goes back to
        the end of the prompt and decodes the same span again, a new *pass*,
        from the last token it produced, over the pages it already holds:
        from the end of the first pass the cache holds the full context, and
        holds no more however long the hold lasts. Each pass reads only the
        prompt and itself, as a fresh generation from that token would.

        Going back rewrites positions in place, which only FP16 pages allow: a
        quantised page is sealed once its positions are written (ADR-0011).
        It also means that once the first pass is done a hold allocates
        nothing but each step's token ids: only while the cache still grows
        can contention make it run out of memory (OutOfMemory, #52).

        `report(state, position, token)` is called after each prefill chunk,
        as (PREFILLING, positions so far, None), and after each decoded token,
        as (DECODING, the position after it, the token). `stop` is checked
        after every chunk and every step, so a hold stops within one, and
        releases its cache as it returns.
        """
        if self._seals():
            raise ValueError("holding rewrites positions in place, which only FP16 pages allow")
        ids = self.encode(prompt) if isinstance(prompt, str) else self._check_ids(prompt)
        context = self.config.context_window if context is None else context
        if not len(ids) < context:
            raise ValueError(f"the context, {context}, must exceed the prompt's "
                             f"{len(ids)} positions, to leave a span to decode")
        self._check_window(context)
        report = report or (lambda *_: None)

        cache = self._new_cache(capacity=context)

        def prefilled() -> bool:
            report(PREFILLING, cache.length, None)
            return not stop.is_set()

        token = self._first_token(cache, ids, go_on=prefilled)
        if token is None:
            return  # stopped while prefilling
        step = model.Workspace(self.config, rows=1)
        with self._holding(cache, step):
            while not stop.is_set():
                if cache.length == context:
                    cache.length = len(ids)  # back to the end of the prompt
                self._model.run(step, cache, np.array([token], np.int32))
                token = self._model.greedy_last(step, 1)
                self._drain_pressure(cache)
                report(DECODING, cache.length, token)

    def _first_token(self, cache, ids: np.ndarray, *,
                     go_on: Callable[[], bool] | None = None,
                     logits: list[np.ndarray] | None = None) -> int | None:
        """Prefill `ids` into `cache`: the greedy choice the prompt's last row
        makes, the first new token, its logits appended to `logits` if
        given. `go_on`, if given, is asked after every chunk; if it says no,
        prefilling stops there and this returns None."""
        token = None
        for chunk, ws, _, last in self._prefill(cache, ids):
            self._drain_pressure(cache)
            if go_on is not None and not go_on():
                return None
            if last:
                if logits is not None:
                    logits.append(self._model.last_logits(ws, len(chunk)))
                token = self._model.greedy_last(ws, len(chunk))
        # Run out, not left: the prefill notes its peak footprint as it ends.
        return token

    # -- the pressure monitor (#62) -----------------------------------------

    def start_monitor(self, monitor: Monitor | None = None) -> Monitor:
        """Start `monitor`, a VRAM pressure monitor on NVML by default, and
        from now on drain its events between steps into pressure_events,
        which it starts empty, as it does monitor_error. A step is a decoded
        token, and a prefill chunk too: a 32K-token prefill takes minutes,
        and its chunks are where it can be interrupted. The engine records
        the events; with kv_adaptive it also plans and downgrades on YELLOW
        and RED (#105), and records each plan in `plans`, which it starts
        empty. Returns the monitor."""
        if self._monitor is not None:
            raise RuntimeError("a pressure monitor is already running; stop it first")
        self.pressure_events, self.monitor_error, self._positions_held = [], None, 0
        self.plans, self._pending, self.last_downgrade_seconds = [], None, None
        self._last_pressure, self._planned_pages = None, 0
        self._upgrades_looked_at, self.pressure_ended_seconds = None, None
        if self.kv_adaptive:
            self._plan_inputs  # read from the log now, not in a step a plan delays
        self._monitor = (monitor or Monitor()).start()
        self._thresholds = self._monitor.thresholds
        return self._monitor

    def stop_monitor(self) -> None:
        """Stop the monitor and record whatever it left undrained, beside the
        positions the last cache drained beside held."""
        if self._monitor is None:
            return
        self._monitor.stop()
        self._drain_pressure(self._cache)
        self._monitor = None

    def _drain_pressure(self, cache) -> None:
        """Record the monitor's events, with the positions `cache` holds. A
        monitor that failed is recorded in monitor_error and let go: the
        generation it watched goes on."""
        if self._monitor is None:
            return
        try:
            events = self._monitor.drain()
        except RuntimeError as exc:
            self.monitor_error, self._monitor = exc, None
            return
        now = time.monotonic_ns()
        if cache is not None:
            self._positions_held = cache.length
        drained = [PressureRecord(e, self._positions_held, now) for e in events]
        self.pressure_events += drained
        if self.kv_adaptive and isinstance(cache, model.PagedCache):
            self._react(cache, drained)

    # -- plans (#105) --------------------------------------------------------

    def _react(self, cache: model.PagedCache, drained: list[PressureRecord]) -> None:
        """Between two steps: make a plan for the latest YELLOW or RED among
        the events just drained, replacing any not yet done; cancel one at
        GREEN; and apply what this step may of the plan in hand. At RED a
        plan is applied at once. At YELLOW a step takes no more than the
        budget, planning included: downgrades are applied in batches, each
        sized to what the budget has left by what a batch takes, its fixed
        part and twice the longest part a move of the last 64 batches
        (_apply, #205), every batch timed, so that a step is held to the
        budget, not to an estimate of it; and MOVE_MARGIN_SECONDS is kept
        besides, for what a batch that pins shadows or a garbage collection
        adds. A step that makes no plan applies one downgrade at least."""
        own_before = self._own_bytes()
        started = time.perf_counter()
        planned = False
        # The latest level is the one to answer: one plan a step at most.
        latest = drained[-1] if drained else None
        if latest is not None:
            self._last_pressure = latest
        for record in drained:
            if record.event.level == GREEN and record.event.previous in (YELLOW, RED):
                self.pressure_ended_seconds = record.event.t_mono_ns / 1e9
        if (self._pending is not None and self._pending.upgrades
                and any(r.event.level in (YELLOW, RED) for r in drained)):
            # Pressure, though it may have passed within the step: the
            # upgrades not yet made wait for the cooldown again.
            self._pending.ended, self._pending = "cancelled by pressure", None
        if (latest is not None and latest.event.level == GREEN and self._pending is not None
                and not self._pending.upgrades):
            self._pending.ended, self._pending = "cancelled at GREEN", None
        elif latest is not None and latest.event.level in (YELLOW, RED):
            if self._pending is not None:
                self._pending.ended = "replaced"
            self._recent_moves.clear()  # a new plan's moves are timed afresh
            self._pending = self._make_plan(cache, latest, latest.event.headroom_bytes, started)
            self._cursor, planned = 0, True
        elif self._persisting(cache):
            # The level held, no plan is in hand, and the cache has sealed
            # pages since the last plan: plan again, for the headroom now.
            self._recent_moves.clear()
            self._pending = self._make_plan(cache, self._last_pressure,
                                            self._monitor.headroom_bytes, started,
                                            persisting=True)
            self._cursor, planned = 0, self._pending is not None
        elif self._upgrades_due():
            # GREEN, no plan in hand: restore pages, as the policy allows.
            self._recent_moves.clear()
            self._pending = self._make_upgrade_plan(cache, started)
            self._cursor, planned = 0, self._pending is not None
        if self._pending is not None:
            self._apply(cache, started, planned, own_before)

    def _upgrades_due(self) -> bool:
        if (self._pending is not None or self._monitor is None
                or self._monitor.level != GREEN or self._monitor.headroom_bytes is None
                or self.last_downgrade_seconds is None):
            return False
        now = time.monotonic()
        if (self._upgrades_looked_at is not None
                and now - self._upgrades_looked_at < UPGRADE_RETRY_SECONDS):
            return False
        self._upgrades_looked_at = now
        return True

    def _make_upgrade_plan(self, cache: model.PagedCache, started: float) -> PlanRecord | None:
        """Upgrades for the headroom the monitor reads now (#106): from each
        page's shadow, in the policy's order (#103), recorded with the
        pressure event that brought GREEN; None, unrecorded, if the policy
        holds them or there are none to make. The cooldown runs from the
        last downgrade or the end of the last pressure, the later: under a
        train of pulses whose later ones find nothing left to downgrade,
        upgrades between them would be undone by the next."""
        pages = cache.pages
        tiers, scores = self._tiers_and_scores(cache, self.kv_score_source, self.kv_score_seed)
        page_bytes, errors, seconds = self._plan_inputs
        cooldown_from = max(t for t in (self.last_downgrade_seconds, self.pressure_ended_seconds)
                            if t is not None)
        plan = controller.upgrade_plan_arrays(
            self._monitor.headroom_bytes, self._thresholds, scores, tiers, pages.shadowed(),
            page_bytes, errors, move_seconds=seconds,
            last_downgrade_seconds=cooldown_from,
            cooldown_seconds=self.kv_upgrade_cooldown_seconds,
            budget_seconds=self.kv_plan_budget_seconds, options=self.kv_plan_options)
        if len(plan) == 0:
            return None
        entry = PlanRecord(self._last_pressure, plan, time.perf_counter() - started, [],
                           score_alpha=_alpha_of(cache, self.kv_score_source),
                           headroom_bytes=self._monitor.headroom_bytes)
        self.plans.append(entry)
        self._recent_moves.append(float(plan.seconds.max()))  # until one is timed
        return entry

    def _share_plan(self, cache: model.PagedCache,
                    asked: ShareAsked) -> tuple[np.ndarray, int, controller.Plan]:
        """The cache's tiers, the share's byte target, and a RED plan for it
        from the source's scores, so that it is applied at once."""
        pages, share = cache.pages, asked.share
        tiers, scores = self._tiers_and_scores(cache, asked.source, asked.seed, asked.probed)
        page_bytes, errors, seconds = self._plan_inputs
        # The share is of the pages outside the default floor, whatever floor
        # the plan keeps, so that an ablation of W chases the same bytes.
        target = controller.share_target_bytes(share, tiers, page_bytes,
                                               positions=cache.length,
                                               page_tokens=pages.page_tokens,
                                               recency_floor=controller.DEFAULT_RECENCY_FLOOR)
        plan = controller.target_plan_arrays(
            target, RED, scores, tiers, page_bytes, errors, move_seconds=seconds,
            positions=cache.length, page_tokens=pages.page_tokens,
            recency_floor=self.kv_recency_floor, budget_seconds=self.kv_plan_budget_seconds,
            options=self.kv_plan_options)
        return tiers, target, plan

    def _share_controlled(self, cache: model.PagedCache, entry: PlanRecord, tiers: np.ndarray,
                          asked: ShareAsked, *, evicts: bool = False,
                          offloads: bool = False) -> dict:
        """A controlled plan's, eviction's or offload's `controlled` fields:
        what it reclaimed from `tiers`, the cache's before it, against its
        target."""
        page_bytes = self.page_bytes
        reclaimed = controller.bytes_given_back(tiers, cache.pages.page_tiers(), page_bytes)
        target = entry.plan.target_bytes
        source = asked.source
        return {"source": source, "seed": asked.seed if source in SEEDED else None,
                "share": asked.share, "evicts": evicts, "offloads": offloads,
                "target_bytes": target, "reclaimed_bytes": reclaimed,
                "target_met": entry.ended == "applied" and reclaimed >= target,
                **self._effective_bits(cache, page_bytes, controller.DEFAULT_RECENCY_FLOOR)}

    def _controlled_plan(self, cache: model.PagedCache, asked: ShareAsked) -> PlanRecord:
        """Conversation.plan: a RED plan for the share's byte target, so that
        it is applied at once, recorded with no pressure event and with what
        controlled it."""
        own_before = self._own_bytes()
        started = time.perf_counter()
        tiers, _, plan = self._share_plan(cache, asked)
        entry = self._controlled_record(cache, plan, asked.source, started)
        if len(plan):
            self._pending, self._cursor = entry, 0
            self._recent_moves.clear()
            self._apply(cache, started, True, own_before)
        else:
            self._pending, entry.ended = None, "applied"
        # What the pages gave back, which a plan stopped part way, or one
        # whose moves were skipped, makes less than was planned.
        entry.controlled = self._share_controlled(cache, entry, tiers, asked)
        return entry

    def _controlled_eviction(self, cache: model.PagedCache, asked: ShareAsked, *,
                             offloads: bool = False) -> PlanRecord:
        """Conversation.evict, or with `offloads` Conversation.offload: the
        pages the share's controlled plan would downgrade most, evicted or
        offloaded at once in the plan's stead (controller.eviction_plan),
        recorded as a controlled plan is, in one batch."""
        own_before = self._own_bytes()
        started = time.perf_counter()
        tiers, target, plan = self._share_plan(cache, asked)
        eviction = controller.eviction_plan(target, plan, tiers, self.page_bytes)
        entry = self._controlled_record(cache, eviction, asked.source, started)
        self._pending = None  # the record replaced any plan in hand
        self._release(cache, entry, started, own_before, offloads=offloads)
        entry.controlled = self._share_controlled(cache, entry, tiers, asked,
                                                  evicts=not offloads, offloads=offloads)
        return entry

    def _release(self, cache: model.PagedCache, entry: PlanRecord, started: float,
                 own_before: int | None, *, offloads: bool) -> None:
        """Evict, or offload, every page of `entry`'s EvictionPlan, in one
        batch, which the record is given, and mark it applied. Neither
        allocates, so neither fails for want of memory."""
        pages, cache_before = cache.pages, cache.nbytes
        chosen = list(zip(entry.plan.layers.tolist(), entry.plan.pages.tolist()))
        if offloads:
            pages.offload_pages(chosen)  # their shadows' memory pinned at once
        else:
            for layer, page in chosen:
                pages.evict(layer, page)
        entry.batches.append(AppliedBatch(0, len(entry.plan), time.perf_counter() - started,
                                          cache_before, cache.nbytes, own_before,
                                          self._own_bytes(), time.monotonic()))
        entry.ended = "applied"

    def _controlled_restore(self, cache: model.PagedCache, source: str, seed: int,
                            probed: np.ndarray | None) -> PlanRecord:
        """Conversation.restore: an upgrade plan at GREEN, for the headroom
        that takes every page holding a shadow back to FP16, applied step by
        step within the budget until it is done, recorded with no pressure
        event and with what controlled it."""
        own_before = self._own_bytes()
        started = time.perf_counter()
        pages = cache.pages
        tiers, scores = self._tiers_and_scores(cache, source, seed, probed)
        shadowed = pages.shadowed()
        page_bytes, errors, seconds = self._plan_inputs
        bytes_at = controller.place_bytes(page_bytes)
        below = shadowed & (tiers > FP16)
        needed = int((page_bytes["FP16"] - bytes_at[tiers[below]]).sum())
        thresholds = self._thresholds or DEFAULT_THRESHOLDS
        plan = controller.upgrade_plan_arrays(
            thresholds.yellow_below_bytes + needed + 1, thresholds, scores, tiers, shadowed,
            page_bytes, errors, move_seconds=seconds, last_downgrade_seconds=None,
            upgrade_margin_bytes=0, budget_seconds=self.kv_plan_budget_seconds,
            options=self.kv_plan_options)
        entry = self._controlled_record(cache, plan, source, started)
        self._pending, entry.ended = None, "applied"
        if len(plan):
            self._pending, self._cursor, entry.ended = entry, 0, ""
            self._recent_moves.clear()
            self._recent_moves.append(float(plan.seconds.max()))  # until one is timed
            planned = True
            while self._pending is entry:  # a step's budget at a time, as at GREEN
                self._apply(cache, started, planned, own_before)
                started, planned, own_before = time.perf_counter(), False, self._own_bytes()
        after = pages.page_tiers()
        entry.controlled = {
            "restore": True, "source": source, "seed": seed if source in SEEDED else None,
            "restored_bytes": -controller.bytes_given_back(tiers, after, page_bytes),
            "restored": bool((after[shadowed] == FP16).all()),
            **self._effective_bits(cache, page_bytes, controller.DEFAULT_RECENCY_FLOOR)}
        return entry

    def _controlled_record(self, cache: model.PagedCache, plan, source: str,
                           started: float) -> PlanRecord:
        """A controlled plan's or restore's record, in `plans`, with no
        pressure event; it replaces any plan in hand."""
        entry = PlanRecord(None, plan, time.perf_counter() - started, [],
                           score_alpha=_alpha_of(cache, source))
        self.plans.append(entry)
        if self._pending is not None:
            self._pending.ended = "replaced"
        return entry

    def held_bits(self) -> dict | None:
        """While a generation holds a paged cache, as it does when it calls
        its `report`: the cache's effective bits, as Conversation.effective_bits
        gives them, its (layer, page)s below FP16 (#155), and those offloaded
        (#217); None otherwise."""
        cache = self._cache
        if not isinstance(cache, model.PagedCache):
            return None
        tiers = cache.pages.page_tiers()
        return {**self._bits_held(cache),
                "pages_below_fp16": int(np.isin(tiers, range(FP16 + 1, controller.EVICTED)).sum()),
                "pages_offloaded": int((tiers == controller.OFFLOADED).sum())}

    def _bits_held(self, cache: model.PagedCache) -> dict:
        """_effective_bits of what `cache` holds now, outside the default
        recency floor and over every full page."""
        return self._effective_bits(cache, self.page_bytes, controller.DEFAULT_RECENCY_FLOOR)

    def _tiers_and_scores(self, cache: model.PagedCache, source: str, seed: int,
                          probed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The cache's page tiers, and the scores `source` gives its pages,
        the zipcache one's `probed`."""
        tiers = cache.pages.page_tiers()
        layers, count = tiers.shape
        semantic = cache.scores.download() if source == "semantic" else None
        return tiers, score_array(source, layers, count, semantic=semantic,
                                  zipcache=probed, seed=seed)

    def _effective_bits(self, cache: model.PagedCache, page_bytes: dict[str, int],
                        recency_floor: int) -> dict:
        """The average effective bits per cached element of the pages a plan
        may move, those outside `recency_floor`, and of every full page of
        positions: each tier's bytes, metadata counted, over the elements a
        full page holds, an evicted page's none (#160). A page still being
        filled is left out of both."""
        pages = cache.pages
        tiers = pages.page_tiers()
        bytes_at = controller.place_bytes(page_bytes)
        elements = 2 * pages.page_tokens * self.config.num_key_value_heads * self.config.head_dim
        held = controller.full_pages(tiers, cache.length, pages.page_tokens, 0)
        movable = controller.full_pages(tiers, cache.length, pages.page_tokens, recency_floor)

        def bits(where: np.ndarray) -> float | None:
            n = int(where.sum())
            return None if n == 0 else float(bytes_at[tiers[where]].sum() * 8 / (n * elements))

        return {"candidate_effective_bits": bits(movable), "effective_bits": bits(held)}

    def _persisting(self, cache: model.PagedCache) -> bool:
        return (self._pending is None and self._under_pressure(cache)
                and self._last_pressure is not None
                and self._monitor.headroom_bytes is not None
                and cache.pages.pages_per_layer > self._planned_pages)

    def _make_plan(self, cache: model.PagedCache, record: PressureRecord | None, headroom: int,
                   started: float, persisting: bool = False,
                   emergency: str | None = None) -> PlanRecord | None:
        """A plan for this headroom, recorded with the event it answers, or
        the error an emergency plan answers; None if it has nothing to do,
        recorded as applied, unless it was made because pressure persisted,
        when nothing is recorded. An engine whose response is to offload
        (#217) offloads the pages the plan would downgrade most for its
        bytes, as Conversation.offload does, and gives None: what it does is
        done, recorded as applied."""
        self._planned_pages = cache.pages.pages_per_layer
        pages = cache.pages
        tiers, scores = self._tiers_and_scores(cache, self.kv_score_source, self.kv_score_seed)
        page_bytes, errors, seconds = self._plan_inputs
        # The monitor's thresholds; ADR-0013's for an emergency plan made
        # with no monitor running.
        plan = controller.plan_arrays(
            headroom, self._thresholds or DEFAULT_THRESHOLDS, scores, tiers, page_bytes, errors,
            move_seconds=seconds, positions=cache.length, page_tokens=pages.page_tokens,
            recency_floor=self.kv_recency_floor, budget_seconds=self.kv_plan_budget_seconds,
            options=self.kv_plan_options)
        entry = PlanRecord(record, plan, time.perf_counter() - started, [],
                           score_alpha=_alpha_of(cache, self.kv_score_source),
                           headroom_bytes=headroom, persisting=persisting, emergency=emergency)
        if len(plan) == 0 and persisting:
            return None
        self.plans.append(entry)
        if len(plan) == 0:
            entry.ended = "nothing to downgrade" if emergency else "applied"
            return None
        if self.kv_response == "offload":
            # Its pages offloaded in its stead, at once and for its bytes:
            # nothing is left in hand.
            entry.plan = controller.eviction_plan(plan.target_bytes, plan, tiers, page_bytes)
            self._release(cache, entry, started, self._own_bytes(), offloads=True)
            self.last_downgrade_seconds = time.monotonic()
            return None
        self._recent_moves.append(float(plan.seconds.max()))  # until one is timed
        return entry

    @cached_property
    def page_bytes(self) -> dict[str, int]:
        """The bytes one page of one layer holds at each tier, metadata
        counted, by tier name."""
        return dict(zip(controller.TIERS, model.tier_page_bytes(self.config)))

    @cached_property
    def _plan_inputs(self):
        """Each tier's page bytes, its logged roundtrip error, and each
        downgrade's logged latency: this model's, or, not measured, any
        model's as an estimate."""
        errors = controller.logged_tier_errors(self.config.name)
        try:
            seconds = controller.logged_move_seconds(self.config.name)
        except ValueError:
            seconds = controller.logged_move_seconds(None)
        return self.page_bytes, errors, seconds

    def _apply(self, cache: model.PagedCache, started: float, planned: bool,
               own_before: int | None) -> None:
        """Apply what this step may of the plan in hand, in batches of moves
        on the device (#205), each made by next_batch. A plan at RED is
        applied at once; any other, a downgrade plan at YELLOW or an
        upgrade plan at GREEN, takes no more of a step than the budget, each
        batch sized to what is left of it, so that pressure that returns
        while upgrades are under way cancels those left (#106). A batch
        also fits the device's free memory, since its new pages are all
        allocated before any old one is freed; one that cannot allocate is
        tried again at half its size, and a single move that cannot is
        #107's emergency."""
        entry = self._pending
        plan, pages = entry.plan, cache.pages
        cache_before, start, i = cache.nbytes, self._cursor, self._cursor
        paced = plan.level != RED
        bytes_cap = None  # set once a batch could not allocate
        page_bytes = [self.page_bytes[t] for t in controller.TIERS]
        try:
            while i < len(plan):
                per = max(2 * max(self._recent_moves, default=0.0), MIN_MOVE_SECONDS)
                seconds = math.inf
                if paced:
                    seconds = (self.kv_plan_budget_seconds - (time.perf_counter() - started)
                               - BATCH_FIXED_SECONDS - MOVE_MARGIN_SECONDS)
                    if seconds < per and (i > start or planned):
                        break
                free = _microinfer.device_memory_info()["free"] - self._batch_margin_bytes
                batch = next_batch(plan, i, pages.page_tiers(), pages.shadowed(), page_bytes,
                                   free if bytes_cap is None else min(free, bytes_cap),
                                   seconds, per)
                if batch.moves:
                    try:
                        pages.move_pages(batch.moves)
                    except _microinfer.OutOfMemory:
                        if len(batch.moves) == 1:
                            raise
                        bytes_cap = batch.bytes // 2
                        continue
                    measured = move_seconds(pages.last_batch)
                    if measured is not None:
                        self._recent_moves.append(measured)
                    if not entry.upgrades:
                        self.last_downgrade_seconds = time.monotonic()
                entry.skipped += batch.skipped
                i = batch.end
        except _microinfer.OutOfMemory as exc:  # the emergency is #107's to answer
            entry.ended, self._pending = f"stopped: {exc}", None
        seconds = time.perf_counter() - started
        if i > start:
            entry.batches.append(AppliedBatch(start, i, seconds, cache_before, cache.nbytes,
                                              own_before, self._own_bytes(), time.monotonic()))
        self._cursor = i
        if self._pending is not None and i == len(plan):
            entry.ended, self._pending = "applied", None

    @cached_property
    def _batch_margin_bytes(self) -> int:
        """The device memory a batch leaves free: two granules a tier, what
        its tiers' tails may map beyond its pages' bytes, and as much again.
        The granule is the driver's, asked for (ADR-0007)."""
        return 2 * len(controller.TIERS) * _microinfer.granule_bytes()

    def _own_bytes(self) -> int | None:
        if not self.measure_plans:
            return None
        try:
            return nvml.settled_own_used_bytes()
        except nvml.NvmlUnavailable:
            return None

    def cached_kv(self, token_ids) -> tuple[np.ndarray, np.ndarray]:
        """What the cache holds after prefilling one sequence: keys and values,
        each fp32 (layers, seq, kv_heads, head_dim). The keys are as stored,
        rotated and without their projection's bias (ADR-0009), which is what
        a precision tier rounds (#16).

        Prefilled through the contiguous cache, whose buffers read back as
        they are; the paged cache holds the same bits (#14)."""
        ids = self._check_ids(token_ids)
        self._check_window(len(ids))
        cache = model.ContiguousCache(self.config, capacity=len(ids))
        for _ in self._prefill(cache, ids):
            pass
        shape = (len(ids), self.config.num_key_value_heads, self.config.head_dim)
        return tuple(np.stack([t.to_numpy().reshape(shape) for t in buffers])
                     for buffers in (cache.keys, cache.values))

    def _check_ids(self, token_ids) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("no weights on the device; call load_weights() first")
        ids = np.asarray(token_ids)
        if ids.ndim != 1:
            raise ValueError(
                f"token_ids must be one sequence, 1-D; got shape {ids.shape}. The engine "
                f"runs a single sequence at a time and has no batch dimension.")
        if ids.size == 0:
            raise ValueError("token_ids is empty")
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError(f"token_ids must be integers, got {ids.dtype}")
        if ids.min() < 0 or ids.max() >= self.config.vocab_size:
            raise ValueError(f"token ids must lie in [0, {self.config.vocab_size}); "
                             f"got [{ids.min()}, {ids.max()}]")
        return ids.astype(np.int32)

    def _check_window(self, positions: int) -> None:
        """Refuse, before any work, a sequence the engine was not built for:
        past the model's own window its RoPE angles were never trained, past
        the engine's 32K no experiment runs (config.CONTEXT_WINDOW), and the
        paged cache reserves exactly context_window positions."""
        window = self.config.context_window
        if positions > window:
            raise ValueError(f"{positions} positions exceed the model's context window of "
                             f"{window}: shorten the prompt or ask for fewer new tokens")

    def _prefill(self, cache, ids: np.ndarray, *, hidden_states: bool = False):
        """Run `ids` into `cache` a chunk at a time. Yields, per chunk: the
        chunk's ids; the workspace holding its final-normed states, which the
        next chunk overwrites; the hidden states it captured, if asked for,
        else None; and whether it is the prompt's last chunk.

        One workspace serves every chunk, sized to the chunk rather than to the
        prompt (#15). The cache already continues a sequence from its length:
        each chunk's positions, its RoPE angles and its causal mask follow from
        where the one before it stopped.

        While an adaptive engine's monitor reads YELLOW or RED, a chunk is
        sized by pressure_chunk from what the steps before it cost, a fixed
        part and a part per position (StepCost, #135), so that the events the monitor raises
        meanwhile are drained between short steps. At GREEN a chunk is
        prefill_chunk, as without a monitor."""
        n = len(ids)
        size = n if self.prefill_chunk is None else min(self.prefill_chunk, n)
        ws = model.Workspace(self.config, rows=size)
        cost = StepCost()
        with self._holding(cache, ws):
            start = 0
            while start < n:
                step = size
                if cost.known and self._under_pressure(cache):
                    step = pressure_chunk(
                        cost.fixed_seconds, cost.seconds_per_position,
                        seconds=self.pressure_chunk_seconds,
                        tile=_microinfer.attention_tiles["query"], cap=size,
                        half_of=None if cost.split else cost.last_positions)
                chunk = ids[start:start + step]
                captured = [] if hidden_states else None
                began = time.perf_counter()
                self._run(ws, cache, chunk, captured)
                cost.observe(len(chunk), time.perf_counter() - began)
                start += len(chunk)
                yield chunk, ws, captured, start >= n

    def probed_scores(self, ids: np.ndarray, *, seed: int = 0) -> np.ndarray:
        """ZipCache's normalised attention (microinfer.zipcache) of each page
        of a cache that holds `ids`, (layers, pages), NaN past its pages: a
        pass over `ids` into a cache of its own, at FP16, the probes that
        `seed` draws fed a position at a time, what is between them in
        prefill chunks. The last pass's scores are kept, so that a sample's
        plans at both levels make it once."""
        key = (np.asarray(ids, np.int32).tobytes(), seed)
        if self._probed is not None and self._probed[0] == key:
            return self._probed[1].copy()
        self._check_window(len(ids))
        page_tokens = _microinfer.device.page_tokens
        taken = zipcache.ProbedMass(self.config.num_hidden_layers,
                                    -(-self.config.context_window // page_tokens), page_tokens)
        cache = model.PagedCache(self.config, masses_to=taken)
        probes = zipcache.probe_positions(len(ids), seed)
        size = min(self.prefill_chunk or len(ids), len(ids))
        ws = model.Workspace(self.config, rows=size)
        with self._holding(cache, ws):
            start = 0
            for probe in probes.tolist():
                # Not _run: no plan answers a pass that does not fit.
                for at in range(start, probe, size):
                    self._model.run(ws, cache, ids[at:min(at + size, probe)])
                with taken.at(probe):
                    self._model.run(ws, cache, ids[probe:probe + 1])
                start = probe + 1
        scores = taken.scores()
        self._probed = (key, scores)
        return scores.copy()

    def _under_pressure(self, cache) -> bool:
        """Whether this engine adapts and its monitor's level is YELLOW or
        RED: a monitor that stopped, or none, is no pressure to act on."""
        return (self._adapts(cache) and self._monitor is not None
                and self._monitor.level in (YELLOW, RED))

    def _new_cache(self, capacity: int):
        """A cache for one sequence. The contiguous one is sized for `capacity`
        up front; the paged one ignores it and takes pages as positions arrive,
        so a generation that stops early never held room for the rest."""
        if self.kv_cache == "contiguous":
            return model.ContiguousCache(self.config, capacity)
        Tier = _microinfer.Tier
        tier = getattr(Tier, self.kv_tier)
        if self.kv_on_oom is not None:
            # Made again lower if it runs out (#218), for the whole generation.
            cache = model.PagedCache(self.config, tier)
            cache.capacity = capacity
            if self.kv_on_oom == "restart":
                cache.ids = []
            return cache
        if self.kv_halves == "both":
            # An adaptive cache seals, so that any page can be downgraded, and
            # scores its pages when a plan reads the scorer's scores.
            scoring = self._cache_options().scoring
            cache = model.PagedCache(self.config, tier, tier_map=tier_map_of(self.kv_tier_map),
                                     always_seal=self.kv_adaptive, scoring=scoring,
                                     alpha=self.kv_score_alpha,
                                     score_every=self.kv_score_every)
            if self.kv_adaptive:
                # A spare granule at each quantised tier (#107): a downgrade
                # maps its new page before it frees the old, so with none, an
                # emergency plan, made when the driver has nothing to give,
                # could not start. Once it has freed enough FP16 pages to
                # empty a granule, the driver has room again.
                for t in controller.TIERS[1:]:
                    cache.allocator.keep_spare_granules(getattr(Tier, t), EMERGENCY_SPARES)
            return cache
        if tier == Tier.FP16:
            raise ValueError("kv_halves splits a quantised tier; FP16 has nothing to split")
        return model.PagedCache(self.config, tier,
                                getattr(_microinfer.device.Halves, self.kv_halves.title()),
                                scoring=self.kv_scoring, alpha=self.kv_score_alpha,
                                score_every=self.kv_score_every)

    @contextmanager
    def _holding(self, cache, ws: model.Workspace):
        """Account for a cache and a workspace while they are alive, and note
        the peak: the footprint at the moment the engine held the most.

        Read after the work, not before it. Memory taken lazily while the work
        runs, such as cuBLAS's workspace on first use and the device copies of
        token ids and positions, then shows in the device reading. It shows as
        `unaccounted`, since the engine did not allocate it, but it is not
        missed."""
        self._cache = cache
        self._workspace_bytes = ws.nbytes
        try:
            yield
            now = self.footprint()
            if self._peak is None or now.engine_total > self._peak.engine_total or (
                    now.engine_total == self._peak.engine_total
                    and now.device_free < self._peak.device_free):
                self._peak = now
        finally:
            self._cache = None
            self._workspace_bytes = 0

    def peak_footprint(self) -> Footprint | None:
        """The footprint when the engine held the most device memory, or None
        if nothing has run: the reading taken after the largest cache and
        workspace had done their work."""
        return self._peak

    def reset_peak(self) -> None:
        self._peak = None

    # -- accounting ---------------------------------------------------------

    def footprint(self) -> Footprint:
        """What the engine currently holds. Measurement only.

        Takes no context length on purpose. An earlier version accepted one and
        folded the *projected* cache into the same object, which made
        `unaccounted` subtract bytes nobody had allocated — it shrank as the
        projection grew and went negative past a large enough context. A number
        whose job is to separate causes cannot itself mix them. Projections go
        through `project_kv_cache`.
        """
        info = _microinfer.device_memory_info()
        # The cache a step holds, and those of the conversations open between
        # their turns, each once: a turn's cache is its conversation's.
        caches = {id(c): c for c in [self._cache, *(v._cache for v in self._conversations)]
                  if c is not None}
        return Footprint(
            weights=sum(t.nbytes for t in self._tensors.values()),
            # Read now, not when the cache was made: a paged cache grows.
            kv_cache=sum(c.nbytes for c in caches.values()),
            workspace=self._workspace_bytes,
            device_free=info["free"],
            device_total=info["total"],
        )

    def project_kv_cache(self, context_length: int, bytes_per_element: float = 2.0) -> int:
        """What a cache of that length would cost. Nothing is allocated."""
        return kv_cache_bytes(self.config, context_length, bytes_per_element)

    def expected_weight_bytes(self) -> int:
        return expected_weight_bytes(self.config)
