"""The precision controller's plan: a byte target met greedily by marginal
cost (#101, #88). Pure logic: no device code, nothing moved.

Given the headroom and ADR-0013's thresholds, the plan reclaims the bytes
that bring headroom back above YELLOW with a margin: the target is
yellow_below + margin - headroom, and nothing at GREEN. It takes, again and
again, the move with the smallest marginal cost among every page's next
move one tier down,

    score x (error(lower) - error(current)) / (bytes(current) - bytes(lower)),

until the moves reclaim the target; the last move is the one that meets
it, so the plan overshoots by less than one move. A page whose score is
equal to the others' goes one tier at a time, breadth first, since each
tier down costs more error per byte than the last; one the model hardly
attends costs almost nothing at every tier, and goes deep first. INT2's
error puts it last unless a score outweighs it.

A page with no score yet (NaN) is given a neutral one: the mean of the
scored candidates', or, before any has a score, the same for every page.
Pages within the floor are no candidates, and do not set it.
Before any score exists the plan therefore goes breadth first in position
order, the oldest page first (#88), and a page not yet scored, usually one
of the newest, goes no deeper than a page of average importance. Ties in
cost go to the lower score, then the oldest page, then the lowest layer:
so that scores order pages even where a step adds no error, as one
between two tiers whose logged errors were equal would.

The recency floor (#102): the open pages and the last W positions, W = 128
by default, are never downgraded, under every policy: every policy's plan
is made here. A page any of whose positions is among the last W, the
partly filled last page with them, is no candidate, whatever its score
and however short of memory the cache is, nor is an open page, (layer,
-1) or (layer, -2), whatever `tiers` holds. Every plan records W.

Upgrades (#103) are planned at GREEN only, at least 5 s after the last
downgrade, and never past a headroom of GREEN's threshold, T_high, plus
128 MiB, two spike thresholds (#237): in the reverse of a downgrade plan's order, the
largest score x error removed / bytes taken first, in batches within the
same budget. With room for every one, and the scores a plan was made from
unchanged and all present, they undo it backwards: each tier down costs
more error per byte than the last, so a plan's downgrades come in rising
cost, and the upgrades' gains are those costs.

A tier's error is its relative mean squared error on the keys and values
the model caches, keys and values weighed alike, from Milestone 0's logged
roundtrips (tools/quant_roundtrip.py); FP16's is 0. Values dominate it
below INT8, being the harder to quantise. At YELLOW the plan is split into
batches of downgrades whose estimated time, from #97's logged latencies,
is within a per-step budget, so that decoding goes on between them; at RED
it is one batch, reclaimed at once. The engine holds each step to the
budget by the time it measures, the batches being the plan's estimate. The budget is about 20 ms (#88): at
the 0.02-0.04 ms a downgrade took on Qwen2.5-1.5B, some 500 a batch.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Collection
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import benchlog
from .footprint import MIB
from .monitor import GREEN, RED, Level, Thresholds
from .spikes import DEFAULT_THRESHOLD_BYTES

#: The tiers, from FP16 down: a downgrade takes a page one step along it.
TIERS = ("FP16", "INT8", "INT4", "INT2")
#: A page evicted (#160), in a tier map as plan_arrays takes one: one past
#: the lowest tier, holding no bytes, and moved by no plan.
EVICTED = len(TIERS)
#: A page offloaded (#217), read from host memory at FP16: one past an
#: evicted page, holding no device bytes, and moved by no plan.
OFFLOADED = EVICTED + 1
#: Where a page of positions is, by its index in a tier map: a tier,
#: evicted, or offloaded.
PLACES = (*TIERS, benchlog.EVICTED, benchlog.OFFLOADED)
#: The headroom kept above YELLOW's threshold once a plan is applied.
DEFAULT_MARGIN_BYTES = 64 * MIB
#: The time one batch of moves may take between two decode steps.
DEFAULT_BUDGET_SECONDS = 0.020
#: The most recent positions no plan downgrades, the open page with them.
DEFAULT_RECENCY_FLOOR = 128
#: How long after the last downgrade an upgrade must wait (#88, #103).
DEFAULT_UPGRADE_COOLDOWN_SECONDS = 5.0
#: The headroom kept above GREEN's threshold, T_high, once upgrades are
#: made: two spike thresholds, 128 MiB, so that the level does not swing
#: between YELLOW and GREEN on the desktop's own jitter (#237). T_high
#: already keeps one P90 spike above RED (ADR-0013). It was one P90 spike
#: more, 512 MiB (#88), which an FP16 cache of 32K positions on Qwen2.5-1.5B
#: never left on the RTX 4050: once downgraded, the cache could not come
#: back to FP16.
DEFAULT_UPGRADE_MARGIN_BYTES = 2 * DEFAULT_THRESHOLD_BYTES


@dataclass(frozen=True)
class Downgrade:
    """One page, one tier down: an entry of a requantisation plan, with
    what it saves, its marginal cost and its estimated time."""

    layer: int
    page: int
    current_tier: str
    target_tier: str
    bytes_saved: int
    cost: float
    score: float
    seconds: float


@dataclass(frozen=True)
class PlanOptions:
    """Options of the planner for ADR-0018's ablations, recorded in every
    plan (#144). The defaults are ADR-0016's policy.

    - `lowest_tier`: the lowest tier a plan may move a page to.
    - `importance_only`: a marginal cost of the page's score alone, the
      tier's error left out, and with it the bytes it is weighed by, so
      that pages go down in score order, the least attended all the way
      first. The plan's `costs` are then those scores.
    - `protect_first_page`: page 0 of every layer is never downgraded, as
      though the recency floor held the attention sink too. A page not yet
      scored takes the mean of the pages a plan may choose, so page 0 is
      left out of that mean as well.
    - `layer_weights`: one weight a layer, by which each page's score is
      multiplied before planning, downgrades and upgrades alike (#145): the
      layers' measured sensitivities, normalised (logged_layer_weights). A
      page not yet scored takes the neutral score, weighted by its layer.
      The plan's `scores` and costs are then the weighted ones. None, every
      layer alike.

    A controlled plan's share is taken over the same pages whatever the
    options (share_target_bytes), so that an ablation chases the full
    policy's bytes; one that cannot reach them is recorded as short."""

    lowest_tier: str = "INT2"
    importance_only: bool = False
    protect_first_page: bool = False
    layer_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.lowest_tier not in TIERS[1:]:
            raise ValueError(f"the lowest tier is a quantised tier, one of {TIERS[1:]}; got "
                             f"{self.lowest_tier!r}")
        if self.layer_weights is not None:
            weights = tuple(float(w) for w in self.layer_weights)
            if not weights or not all(math.isfinite(w) and w > 0 for w in weights):
                raise ValueError(f"a layer weight is positive and finite, one a layer; got "
                                 f"{self.layer_weights!r}")
            object.__setattr__(self, "layer_weights", weights)

    def weighed(self, scores: np.ndarray) -> np.ndarray:
        """`scores`, (layers, pages), each multiplied by its layer's weight;
        the same scores without weights."""
        if self.layer_weights is None:
            return scores
        if len(self.layer_weights) != scores.shape[0]:
            raise ValueError(f"{len(self.layer_weights)} layer weights for a cache of "
                             f"{scores.shape[0]} layers")
        return scores * np.array(self.layer_weights)[:, None]


#: ADR-0016's policy.
DEFAULT_OPTIONS = PlanOptions()


@dataclass(frozen=True, eq=False)
class Plan:
    """The downgrades, in the order they were chosen, and the batches they
    are applied in. `short` if every page outside the recency floor went as
    low as it can and the byte target was still not met. `recency_floor`
    is the W the plan kept.

    The downgrades are held as arrays, one entry each, tiers as indices
    into TIERS, so that a plan of thousands costs a step no objects (#105);
    `downgrades`, `batches` and `batch_bounds`, each batch's [start, end) in
    them, are made on first reading. The batches are the plan's estimate:
    the engine holds each step to the budget by the time it measures."""

    level: Level
    target_bytes: int
    short: bool
    recency_floor: int
    layers: np.ndarray
    pages: np.ndarray
    current: np.ndarray
    lower: np.ndarray
    saved: np.ndarray
    costs: np.ndarray
    scores: np.ndarray
    seconds: np.ndarray
    budget_seconds: float
    #: The planner's options the plan was made with (#144).
    options: PlanOptions = DEFAULT_OPTIONS

    @functools.cached_property
    def batch_bounds(self) -> tuple[tuple[int, int], ...]:
        return batch_bounds(self.seconds, self.level, self.budget_seconds)

    @property
    def target(self) -> np.ndarray:
        """Each downgrade's target tier: `lower`, named as an UpgradePlan's
        `target` is, so that one loop applies either."""
        return self.lower

    @property
    def reclaimed_bytes(self) -> int:
        return int(self.saved.sum())

    def __len__(self) -> int:
        return len(self.layers)

    @functools.cached_property
    def downgrades(self) -> tuple[Downgrade, ...]:
        return tuple(self.downgrade(i) for i in range(len(self)))

    @functools.cached_property
    def batches(self) -> tuple[tuple[Downgrade, ...], ...]:
        return tuple(self.downgrades[a:b] for a, b in self.batch_bounds)

    def downgrade(self, i: int) -> Downgrade:
        return Downgrade(int(self.layers[i]), int(self.pages[i]), TIERS[self.current[i]],
                         TIERS[self.lower[i]], int(self.saved[i]), float(self.costs[i]),
                         float(self.scores[i]), float(self.seconds[i]))


def _empty_plan(level: Level, recency_floor: int, budget_seconds: float,
                options: PlanOptions = DEFAULT_OPTIONS) -> Plan:
    none, nothing = np.zeros(0, dtype=np.int64), np.zeros(0)
    return Plan(level=level, target_bytes=0, short=False, recency_floor=recency_floor,
                layers=none, pages=none, current=none, lower=none, saved=none, costs=nothing,
                scores=nothing, seconds=nothing, budget_seconds=budget_seconds,
                options=options)


def plan(headroom_bytes: int, thresholds: Thresholds, scores: dict[tuple[int, int], float],
         tiers: dict[tuple[int, int], str], page_bytes: dict[str, int],
         errors: dict[str, float], *, move_seconds: dict[tuple[str, str], float],
         positions: int, page_tokens: int,
         recency_floor: int = DEFAULT_RECENCY_FLOOR,
         margin_bytes: int = DEFAULT_MARGIN_BYTES,
         budget_seconds: float = DEFAULT_BUDGET_SECONDS,
         options: PlanOptions = DEFAULT_OPTIONS) -> Plan:
    """The plan for this headroom: `scores` and `tiers` by (layer, page),
    for the cache's pages; `page_bytes` and `errors` by tier; `move_seconds`
    by (current, target) tier. The cache holds `positions` positions, pages
    of `page_tokens` each; no page with a position among the last
    `recency_floor` is downgraded. plan_arrays, on arrays."""
    _check_pages(scores, tiers)
    keys = [key for key in tiers if key[1] >= 0]  # an open page is never a candidate
    layers = max((layer for layer, _ in keys), default=-1) + 1
    pages = max((page for _, page in keys), default=-1) + 1
    tier_index = np.full((layers, pages), -1, dtype=np.int8)
    score_array = np.full((layers, pages), np.nan)
    for layer, page in keys:
        tier_index[layer, page] = TIERS.index(tiers[(layer, page)])
        score_array[layer, page] = scores[(layer, page)]
    return plan_arrays(headroom_bytes, thresholds, score_array, tier_index, page_bytes, errors,
                       move_seconds=move_seconds, positions=positions, page_tokens=page_tokens,
                       recency_floor=recency_floor, margin_bytes=margin_bytes,
                       budget_seconds=budget_seconds, options=options)


def plan_arrays(headroom_bytes: int, thresholds: Thresholds, scores: np.ndarray,
                tiers: np.ndarray, page_bytes: dict[str, int], errors: dict[str, float], *,
                move_seconds: dict[tuple[str, str], float], positions: int, page_tokens: int,
                recency_floor: int = DEFAULT_RECENCY_FLOOR,
                margin_bytes: int = DEFAULT_MARGIN_BYTES,
                budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                options: PlanOptions = DEFAULT_OPTIONS) -> Plan:
    """plan(), on arrays: `scores` and `tiers`, (layers, pages), page i of
    layer l at [l, i], a tier as its index into TIERS, -1 for a page the
    cache does not hold, NaN for a score not yet given.

    It computes the greedy by sorting: each page's downgrades cost more,
    tier after tier, so taking the cheapest of every page's next downgrade
    again and again takes every downgrade in order of cost, ties to the
    lower score, then the oldest page, then the layer, then the tier. It is
    exactly the greedy while costs rise tier after tier, as the logged
    errors make them. Were they logged out of order, a page's downgrade is
    taken no sooner than the one before it, at that one's cost, which the
    greedy would order slightly differently among pages tied there. Only as
    many of the cheapest as can meet the target are sorted, so a YELLOW
    plan for a whole 32K window costs a step a few milliseconds (#105)."""
    level = thresholds.classify(headroom_bytes)
    target_bytes = max(0, thresholds.yellow_below_bytes + margin_bytes - headroom_bytes)
    if level == GREEN:
        _check_plan_inputs(scores, tiers, positions, page_tokens, recency_floor)
        return _empty_plan(level, recency_floor, budget_seconds, options)
    return target_plan_arrays(target_bytes, level, scores, tiers, page_bytes, errors,
                              move_seconds=move_seconds, positions=positions,
                              page_tokens=page_tokens, recency_floor=recency_floor,
                              budget_seconds=budget_seconds, options=options)


def share_target_bytes(share: float, tiers: np.ndarray, page_bytes: dict[str, int], *,
                       positions: int, page_tokens: int,
                       recency_floor: int = DEFAULT_RECENCY_FLOOR) -> int:
    """The bytes a controlled plan reclaims for `share`, a fraction of the
    FP16 bytes of the pages a plan may downgrade, those outside the recency
    floor (ADR-0017): what those pages hold now, less what they would hold
    were they `share` smaller than at FP16. A page already below FP16 has
    given its part already. `tiers` as plan_arrays takes them."""
    if not 0 <= share <= 1:
        raise ValueError(f"a share is a fraction of the bytes, in [0, 1]; got {share}")
    _check_plan_inputs(None, tiers, positions, page_tokens, recency_floor)
    candidate = candidates(tiers, positions, page_tokens, recency_floor)
    held = int(place_bytes(page_bytes)[tiers[candidate]].sum())
    # In exact fractions: a share of 0.8 is 4/5, and the bytes are whole.
    left = (1 - Fraction(str(share))) * page_bytes["FP16"] * int(candidate.sum())
    return max(0, math.ceil(held - left))


def bytes_given_back(before: np.ndarray, after: np.ndarray, page_bytes: dict[str, int]) -> int:
    """What the pages gave back between two tier maps, as plan_arrays takes
    them, both of the same pages: the bytes they held before less those
    they hold after, each page at its tier's bytes."""
    held = (before >= 0) & (after >= 0)
    at = place_bytes(page_bytes)
    return int(at[before[held]].sum() - at[after[held]].sum())


def place_bytes(page_bytes: dict[str, int]) -> np.ndarray:
    """What a page holds of device memory, by its index in a tier map: each
    tier's bytes, and an evicted or offloaded page's, none."""
    return np.array([*(page_bytes[t] for t in TIERS), 0, 0], dtype=np.int64)


def target_plan_arrays(target_bytes: int, level: Level, scores: np.ndarray, tiers: np.ndarray,
                       page_bytes: dict[str, int], errors: dict[str, float], *,
                       move_seconds: dict[tuple[str, str], float], positions: int,
                       page_tokens: int, recency_floor: int = DEFAULT_RECENCY_FLOOR,
                       budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                       options: PlanOptions = DEFAULT_OPTIONS) -> Plan:
    """The plan that reclaims `target_bytes`, by the greedy plan_arrays
    describes, whatever gives the target: a pressure event's headroom, or
    a controlled plan's share (#142). `level` is the plan's, which sets how
    it is applied: at RED, at once. `options` vary the policy for
    ADR-0018's ablations, and are recorded in the plan (#144)."""
    _check_plan_inputs(scores, tiers, positions, page_tokens, recency_floor)
    if target_bytes <= 0:
        return _empty_plan(level, recency_floor, budget_seconds, options)
    candidate = candidates(tiers, positions, page_tokens, recency_floor)
    if options.protect_first_page:
        candidate[:, 0] = False
    scored = scores[candidate & ~np.isnan(scores)]
    neutral = float(scored.mean()) if scored.size else 1.0
    score = options.weighed(np.where(np.isnan(scores), neutral, scores))

    steps = len(TIERS) - 1  # step k takes a page from tier k to k + 1
    bytes_at = np.array([page_bytes[t] for t in TIERS], dtype=np.int64)
    error_at = np.array([errors[t] for t in TIERS], dtype=np.float64)
    saved = bytes_at[:-1] - bytes_at[1:]
    seconds = np.array([move_seconds[(TIERS[k], TIERS[k + 1])] for k in range(steps)])
    k = np.arange(steps)[None, None, :]
    # A step is still to take if the page is above it, and allowed if it
    # goes no lower than the lowest tier.
    taken = (k >= tiers[:, :, None]) & (k < TIERS.index(options.lowest_tier))
    if options.importance_only:
        # The page's score alone: a page goes all the way down, in score
        # order, whatever each tier's error.
        cost = np.broadcast_to(score[:, :, None], (*score.shape, steps)).astype(np.float64)
    else:
        # score x added error / bytes saved, rounded in that order, as the
        # greedy's own arithmetic is.
        cost = score[:, :, None] * (error_at[1:] - error_at[:-1])[None, None, :] / saved
    cost = np.maximum.accumulate(np.where(taken, cost, -np.inf), axis=2)
    li, pi, ki = np.nonzero(taken & candidate[:, :, None])
    costs, step_scores = cost[li, pi, ki], score[li, pi]

    # Only the cheapest that could meet the target need sorting: no more
    # than target / the smallest saving of them.
    need = min(len(costs), int(-(-target_bytes // int(saved.min()))) + 1)
    if need < len(costs):
        kth = np.partition(costs, need - 1)[need - 1]
        keep = np.nonzero(costs <= kth)[0]
    else:
        keep = np.arange(len(costs))
    order = keep[np.lexsort((ki[keep], li[keep], pi[keep], step_scores[keep], costs[keep]))]
    reclaimed = np.cumsum(saved[ki[order]])
    count = int(np.searchsorted(reclaimed, target_bytes)) + 1
    short = len(order) == 0 or reclaimed[-1] < target_bytes
    order = order[:count]

    steps_taken = ki[order].astype(np.int64)
    return Plan(level=level, target_bytes=target_bytes, short=bool(short),
                recency_floor=recency_floor, layers=li[order].astype(np.int64),
                pages=pi[order].astype(np.int64), current=steps_taken, lower=steps_taken + 1,
                saved=saved[steps_taken], costs=costs[order], scores=step_scores[order],
                seconds=seconds[steps_taken], budget_seconds=budget_seconds, options=options)


@dataclass(frozen=True, eq=False)
class EvictionPlan:
    """The pages an eviction evicts (#160), in the order it takes them, and
    what each gives back, `freed`: the bytes it held. `short` if every page
    the plan it follows moves was taken and the byte target was still not
    met. That plan's recency floor and options are recorded with it."""

    target_bytes: int
    short: bool
    recency_floor: int
    options: PlanOptions
    layers: np.ndarray
    pages: np.ndarray
    freed: np.ndarray

    @property
    def reclaimed_bytes(self) -> int:
        return int(self.freed.sum())

    def __len__(self) -> int:
        return len(self.layers)


def eviction_plan(target_bytes: int, plan: Plan, tiers: np.ndarray,
                  page_bytes: dict[str, int]) -> EvictionPlan:
    """The pages `plan` would downgrade most, evicted instead until they give
    back `target_bytes` (#160), H2O's family at a policy's bytes: every
    page the plan moves, those it leaves at the lowest tier first, and of
    those it leaves at one tier, the first it took there first, by its
    last downgrade. Each gives back what it holds now, in `tiers`, as
    plan_arrays takes them; the last is the one that meets the target."""
    key = plan.layers * tiers.shape[1] + plan.pages
    # Each page's last downgrade: the first of its key from the end.
    _, from_end = np.unique(key[::-1], return_index=True)
    last = len(key) - 1 - from_end
    order = last[np.lexsort((last, -plan.lower[last]))]
    layers, pages = plan.layers[order], plan.pages[order]
    freed = place_bytes(page_bytes)[tiers[layers, pages]]
    reclaimed = np.cumsum(freed)
    count = int(np.searchsorted(reclaimed, target_bytes)) + 1 if target_bytes > 0 else 0
    return EvictionPlan(target_bytes=target_bytes,
                        short=bool(target_bytes > 0 and (len(order) == 0
                                                         or reclaimed[-1] < target_bytes)),
                        recency_floor=plan.recency_floor, options=plan.options,
                        layers=layers[:count], pages=pages[:count], freed=freed[:count])


def _check_plan_inputs(scores: np.ndarray | None, tiers: np.ndarray, positions: int,
                       page_tokens: int, recency_floor: int) -> None:
    if recency_floor < 0:
        raise ValueError(f"the recency floor is a count of positions, >= 0; got {recency_floor}")
    if page_tokens <= 0 or positions < 0:
        raise ValueError(f"a cache holds positions >= 0 on pages of > 0; got {positions} "
                         f"positions on pages of {page_tokens}")
    if scores is not None and np.any(scores[tiers >= 0] < 0):
        raise ValueError("a score is a mass, >= 0")


def candidates(tiers: np.ndarray, positions: int, page_tokens: int,
                recency_floor: int) -> np.ndarray:
    """The pages a plan may downgrade: pages of positions whose last position
    comes before the floor's first, but those evicted or offloaded. No open
    page is one, and the partly filled last page never is."""
    return (full_pages(tiers, positions, page_tokens, recency_floor)
            & (tiers < EVICTED))


def full_pages(tiers: np.ndarray, positions: int, page_tokens: int,
               recency_floor: int) -> np.ndarray:
    """The pages of positions whose last position comes before the floor's
    first, held, evicted (#160) or offloaded (#217): what effective bits are
    taken over."""
    pages = tiers.shape[1]
    ends = (np.arange(pages) + 1) * page_tokens
    return (tiers >= 0) & (ends <= positions - recency_floor)[None, :]


def batch_bounds(seconds: np.ndarray, level: Level,
                 budget_seconds: float) -> tuple[tuple[int, int], ...]:
    """Each batch's [start, end) in moves of these estimated `seconds`: at
    RED, one of them all; otherwise as full as the budget allows, one longer
    than the budget a batch of its own, and over it."""
    if len(seconds) == 0:
        return ()
    if level == RED:
        return ((0, len(seconds)),)
    bounds, start, spent = [], 0, 0.0
    for i, s in enumerate(seconds.tolist()):
        if i > start and spent + s > budget_seconds:
            bounds.append((start, i))
            start, spent = i, 0.0
        spent += s
    bounds.append((start, len(seconds)))
    return tuple(bounds)


def _check_pages(scores: dict[tuple[int, int], float], tiers: dict[tuple[int, int], str]) -> None:
    for key, tier in tiers.items():
        if tier not in TIERS:
            raise ValueError(f"page {key} is at {tier!r}; a tier is one of {TIERS}")
        if key not in scores:
            raise ValueError(f"page {key} has no score; give NaN for one not yet scored")
        if scores[key] < 0:
            raise ValueError(f"page {key}'s score is {scores[key]}; a score is a mass, >= 0")


@dataclass(frozen=True)
class Upgrade:
    """One page, one tier up: what it takes, the marginal gain that orders
    it, score x error removed / bytes taken, and its estimated time."""

    layer: int
    page: int
    current_tier: str
    target_tier: str
    bytes_taken: int
    gain: float
    score: float
    seconds: float


@dataclass(frozen=True, eq=False)
class UpgradePlan:
    """The upgrades, in the order they were chosen, and their batches; or
    none, and `held_by` says what held them.

    Held as arrays, one entry each, tiers as indices into TIERS, as a Plan
    is (#106); `upgrades`, `batches` and `batch_bounds` are made on first
    reading."""

    level: Level
    available_bytes: int
    held_by: str
    layers: np.ndarray
    pages: np.ndarray
    current: np.ndarray
    higher: np.ndarray
    taken: np.ndarray
    gains: np.ndarray
    scores: np.ndarray
    seconds: np.ndarray
    budget_seconds: float
    #: The planner's options of the run the plan belongs to (#144): only the
    #: layer weights change how pages move up (#145), but every plan of a run
    #: says which options it ran with.
    options: PlanOptions = DEFAULT_OPTIONS

    @property
    def target(self) -> np.ndarray:
        """Each upgrade's target tier, as a Plan's `target` is each
        downgrade's."""
        return self.higher

    @property
    def taken_bytes(self) -> int:
        return int(self.taken.sum())

    def __len__(self) -> int:
        return len(self.layers)

    @functools.cached_property
    def batch_bounds(self) -> tuple[tuple[int, int], ...]:
        return batch_bounds(self.seconds, self.level, self.budget_seconds)

    @functools.cached_property
    def upgrades(self) -> tuple[Upgrade, ...]:
        return tuple(self.upgrade(i) for i in range(len(self)))

    @functools.cached_property
    def batches(self) -> tuple[tuple[Upgrade, ...], ...]:
        return tuple(self.upgrades[a:b] for a, b in self.batch_bounds)

    def upgrade(self, i: int) -> Upgrade:
        return Upgrade(int(self.layers[i]), int(self.pages[i]), TIERS[self.current[i]],
                       TIERS[self.higher[i]], int(self.taken[i]), float(self.gains[i]),
                       float(self.scores[i]), float(self.seconds[i]))


def upgrade_plan(headroom_bytes: int, thresholds: Thresholds,
                 scores: dict[tuple[int, int], float], tiers: dict[tuple[int, int], str],
                 page_bytes: dict[str, int], errors: dict[str, float], *,
                 move_seconds: dict[tuple[str, str], float],
                 shadowed: Collection[tuple[int, int]],
                 last_downgrade_seconds: float | None,
                 now_seconds: float | None = None,
                 cooldown_seconds: float = DEFAULT_UPGRADE_COOLDOWN_SECONDS,
                 upgrade_margin_bytes: int = DEFAULT_UPGRADE_MARGIN_BYTES,
                 budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                 options: PlanOptions = DEFAULT_OPTIONS) -> UpgradePlan:
    """The upgrades for this headroom (#103), at GREEN only: at least
    `cooldown_seconds` after the last downgrade, and taking no more than the
    headroom above GREEN's threshold, T_high, plus `upgrade_margin_bytes`, a
    margin against the desktop's jitter (#237). `scores` and `tiers` by
    (layer, page). Only the pages in
    `shadowed`, those holding an FP16 shadow, are upgraded, each from it
    (#96): a page born at a quantised tier never had FP16 bytes, and stays
    where it is. The clock is time.monotonic(), `now_seconds` unless given;
    `last_downgrade_seconds` is from the same clock, or None if no
    downgrade was made. One later than now is a clock mixed up, refused.

    They come in the reverse of a downgrade plan's order: the upgrade with
    the largest score x (error(current) - error(higher)) / (bytes(higher) -
    bytes(current)) first, again and again, one tier at a time, until the
    next does not fit what is left of the headroom: deliberately, so that
    no upgrade comes before one of larger gain, at the cost of room a
    smaller one could have used. Ties go to the higher score, then the
    newest page, the reverse of a plan's. A page not yet scored takes the
    mean of the scored pages that can be upgraded. The upgrades fall into
    batches within `budget_seconds` each.

    The headroom kept is the net of each upgrade. While one runs, its new
    page is held beside the page it replaces, and, to a quantised tier, an
    FP16 page the shadow is uploaded to as well, for as long as the upgrade
    takes (#96). It converts its inputs to arrays and calls
    upgrade_plan_arrays()."""
    _check_pages(scores, tiers)
    keys = [key for key in tiers if key[1] >= 0]  # an open page is never upgraded
    layers = max((layer for layer, _ in keys), default=-1) + 1
    pages = max((page for _, page in keys), default=-1) + 1
    tier_index = np.full((layers, pages), -1, dtype=np.int8)
    score_array = np.full((layers, pages), np.nan)
    shadow_array = np.zeros((layers, pages), dtype=bool)
    for layer, page in keys:
        tier_index[layer, page] = TIERS.index(tiers[(layer, page)])
        score_array[layer, page] = scores[(layer, page)]
        shadow_array[layer, page] = (layer, page) in shadowed
    return upgrade_plan_arrays(
        headroom_bytes, thresholds, score_array, tier_index, shadow_array, page_bytes, errors,
        move_seconds=move_seconds, last_downgrade_seconds=last_downgrade_seconds,
        now_seconds=now_seconds, cooldown_seconds=cooldown_seconds,
        upgrade_margin_bytes=upgrade_margin_bytes,
        budget_seconds=budget_seconds, options=options)


def upgrade_plan_arrays(headroom_bytes: int, thresholds: Thresholds, scores: np.ndarray,
                        tiers: np.ndarray, shadowed: np.ndarray, page_bytes: dict[str, int],
                        errors: dict[str, float], *, move_seconds: dict[tuple[str, str], float],
                        last_downgrade_seconds: float | None,
                        now_seconds: float | None = None,
                        cooldown_seconds: float = DEFAULT_UPGRADE_COOLDOWN_SECONDS,
                        upgrade_margin_bytes: int = DEFAULT_UPGRADE_MARGIN_BYTES,
                        budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                        options: PlanOptions = DEFAULT_OPTIONS) -> UpgradePlan:
    """upgrade_plan(), on arrays: `scores`, `tiers` and `shadowed`,
    (layers, pages), page i of layer l at [l, i], a tier as its index into
    TIERS, -1 for a page the cache does not hold.

    It computes the greedy by sorting, as plan_arrays does: each page's
    upgrades gain less, tier after tier up, so taking the largest of every
    page's next upgrade again and again takes every upgrade in order of
    gain, ties to the higher score, then the newest page, then the layer,
    then the lower tier first; and the plan stops at the first that does
    not fit. A page whose gains did not fall has each taken no sooner than
    the one before it: ordered at that one's gain, recorded at its own."""
    now_seconds = time.monotonic() if now_seconds is None else now_seconds
    if last_downgrade_seconds is not None and last_downgrade_seconds > now_seconds:
        raise ValueError(f"the last downgrade, at {last_downgrade_seconds} s, is after now, "
                         f"{now_seconds} s: both times must come from one clock, "
                         f"time.monotonic()")
    level = thresholds.classify(headroom_bytes)
    available = headroom_bytes - thresholds.yellow_below_bytes - upgrade_margin_bytes

    def held(reason: str) -> UpgradePlan:
        none, nothing = np.zeros(0, dtype=np.int64), np.zeros(0)
        return UpgradePlan(level=level, available_bytes=max(0, available), held_by=reason,
                           layers=none, pages=none, current=none, higher=none, taken=none,
                           gains=nothing, scores=nothing, seconds=nothing,
                           budget_seconds=budget_seconds, options=options)

    if level != GREEN:
        return held(f"the level is {level.value}; upgrades are made at GREEN only")
    if last_downgrade_seconds is not None and now_seconds - last_downgrade_seconds < cooldown_seconds:
        return held(f"cooldown: {now_seconds - last_downgrade_seconds:.2f} s since the last "
                    f"downgrade, {cooldown_seconds} s needed")
    if available <= 0:
        return held(f"headroom: {headroom_bytes} bytes leave none above T_high + "
                    f"{upgrade_margin_bytes} bytes")

    upgradable = (tiers > 0) & shadowed
    scored = scores[upgradable & ~np.isnan(scores)]
    neutral = float(scored.mean()) if scored.size else 1.0
    score = options.weighed(np.where(np.isnan(scores), neutral, scores))

    # Step k takes a page from tier k up to k - 1, for k from 3 down to 1.
    bytes_at = np.array([page_bytes[t] for t in TIERS], dtype=np.int64)
    error_at = np.array([errors[t] for t in TIERS], dtype=np.float64)
    taken_by = bytes_at[:-1] - bytes_at[1:]  # [k - 1]: what step k takes
    removed_by = error_at[1:] - error_at[:-1]  # [k - 1]: what step k removes
    seconds_by = np.array([move_seconds[(TIERS[k], TIERS[k - 1])] for k in range(1, len(TIERS))])
    k = np.arange(1, len(TIERS))[None, None, :]
    possible = k <= tiers[:, :, None]
    own = score[:, :, None] * removed_by[None, None, :] / taken_by
    # A page's later upgrades, to lower k, come no sooner than its earlier.
    rank = np.where(possible, own, np.inf)
    rank = np.minimum.accumulate(rank[:, :, ::-1], axis=2)[:, :, ::-1]
    li, pi, si = np.nonzero(possible & upgradable[:, :, None])
    steps = si + 1  # the tier each upgrade leaves
    gains, step_scores = rank[li, pi, si], score[li, pi]
    taken = taken_by[si]

    # Only the largest that could fit need sorting.
    need = min(len(gains), int(available // int(taken_by.min())) + 1)
    if need < len(gains):
        kth = -np.partition(-gains, need - 1)[need - 1]
        keep = np.nonzero(gains >= kth)[0]
    else:
        keep = np.arange(len(gains))
    order = keep[np.lexsort((-steps[keep], -li[keep], -pi[keep], -step_scores[keep],
                             -gains[keep]))]
    count = int(np.searchsorted(np.cumsum(taken[order]), available, side="right"))
    order = order[:count]
    leaving = steps[order].astype(np.int64)
    return UpgradePlan(level=level, available_bytes=available, held_by="",
                       layers=li[order].astype(np.int64), pages=pi[order].astype(np.int64),
                       current=leaving, higher=leaving - 1, taken=taken[order],
                       gains=own[li, pi, si][order], scores=step_scores[order],
                       seconds=seconds_by[leaving - 1], budget_seconds=budget_seconds,
                       options=options)


def logged_tier_errors(model: str, log: str | Path = benchlog.DEFAULT_LOG) -> dict[str, float]:
    """Each tier's error, for `model`, from the last kv-quantisation-roundtrip
    entry logged for it: the mean of the keys' and values' relative mean
    squared error. FP16's is 0."""
    errors = {"FP16": 0.0}
    for entry in benchlog.read(log):
        if entry["kind"] == "kv-quantisation-roundtrip" and entry["model"] == model:
            (tier,) = entry["precision_tiers"]
            r = entry["results"]
            errors[tier] = (r["keys"]["relative_rms"] ** 2 + r["values"]["relative_rms"] ** 2) / 2
    missing = set(TIERS) - set(errors)
    if missing:
        raise ValueError(f"no roundtrip logged for {model} at {sorted(missing)}")
    return errors


def logged_layer_weights(model: str,
                         log: str | Path = benchlog.DEFAULT_LOG) -> tuple[float, ...]:
    """Each layer's weight, for `model`, from the last layer-sensitivity
    entry logged for it (#145): the KL divergence from FP16 with that layer
    alone at INT2, divided by the layers' mean, so that the weights average
    1."""
    entries = [e for e in benchlog.read(log)
               if e["kind"] == "layer-sensitivity" and e["model"] == model]
    if not entries:
        raise ValueError(f"no layer-sensitivity logged for {model}; run "
                         f"tools/layer_sensitivity.py")
    kl = np.array(entries[-1]["results"]["kl"], dtype=np.float64)
    return tuple((kl / kl.mean()).tolist())


def logged_move_seconds(model: str | None,
                        log: str | Path = benchlog.DEFAULT_LOG) -> dict[tuple[str, str], float]:
    """Each move's median time, by (current, target) tier, for `model`, from
    the requantisation-latency entries of the last commit that logged them
    for it (#97). A plan does not know which pages hold a shadow, so a
    downgrade from FP16 takes the slower of a first downgrade's and one with
    the shadow held. With `model` None, any model's: an estimate for one not
    yet measured."""
    entries = [e for e in benchlog.read(log) if e["kind"] == "requantisation-latency"
               and (model is None or e["model"] == model)]
    if not entries:
        raise ValueError(f"no requantisation latency logged for {model or 'any model'}")
    last = [e for e in entries if e["git_commit"] == entries[-1]["git_commit"]]
    seconds: dict[tuple[str, str], float] = {}
    for entry in last:
        pair = (entry["config"]["from_tier"], entry["config"]["to_tier"])
        seconds[pair] = max(entry["results"]["seconds"]["median"], seconds.get(pair, 0.0))
    # A plan downgrades one tier at a time; the other pairs are an upgrade's.
    missing = set(zip(TIERS, TIERS[1:])) - set(seconds)
    if missing:
        raise ValueError(f"no requantisation latency logged for {model} at {sorted(missing)}")
    return seconds
