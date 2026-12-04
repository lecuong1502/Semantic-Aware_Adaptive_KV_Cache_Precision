"""The Qwen2 forward pass, as a sequence of device kernel calls.

Python sequences and does no arithmetic (ADR-0002): every line below that
touches a tensor is one launch on `_microinfer.device`, and the only values
computed here are sizes and offsets.

The KV cache here is the simple one the Milestone 0 checkpoint asks for (#12):
one contiguous FP16 buffer per layer for keys and one for values, sized for the
whole sequence up front. Paging replaces it in #14, and must be proven
equivalent to it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np

from . import _microinfer
from .config import ModelConfig

device = _microinfer.device
Tensor = _microinfer.DeviceTensor

#: Rows of logits computed per call. The LM head's fp32 output is 608 KiB a row
#: for Qwen2.5's vocabulary, so a whole 890-token prompt's worth would be
#: 541 MiB of device scratch at once. In chunks of 64 it is 39 MiB.
LOGIT_CHUNK_ROWS = 64


@dataclass(frozen=True)
class LayerWeights:
    """One decoder layer's tensors, each under the checkpoint's own name with
    the `model.layers.<i>.` prefix removed and dots as underscores. Built when
    the weights are loaded, so a missing or misspelt tensor fails there, not
    halfway through a forward pass."""

    input_layernorm_weight: Tensor
    self_attn_q_proj_weight: Tensor
    self_attn_q_proj_bias: Tensor | None
    self_attn_k_proj_weight: Tensor
    self_attn_k_proj_bias: Tensor | None
    self_attn_v_proj_weight: Tensor
    self_attn_v_proj_bias: Tensor | None
    self_attn_o_proj_weight: Tensor
    post_attention_layernorm_weight: Tensor
    mlp_gate_proj_weight: Tensor
    mlp_up_proj_weight: Tensor
    mlp_down_proj_weight: Tensor

    #: The projection biases, which Qwen2 has and Llama-3.2 does not (#209).
    BIASES = ("self_attn_q_proj_bias", "self_attn_k_proj_bias", "self_attn_v_proj_bias")

    @classmethod
    def from_tensors(cls, tensors: dict[str, Tensor], layer: int,
                     bias: bool = True) -> LayerWeights:
        """Layer `layer`'s tensors; without `bias`, the projection biases are
        None, not looked for."""
        prefix = f"model.layers.{layer}."
        found = {name[len(prefix):].replace(".", "_"): t
                 for name, t in tensors.items() if name.startswith(prefix)}
        names = {f.name for f in fields(cls)}
        wanted = names if bias else names - set(cls.BIASES)
        if missing := wanted - found.keys():
            raise KeyError(f"layer {layer} has no {', '.join(sorted(missing))}")
        return cls(**{name: found[name] if name in wanted else None for name in names})


@dataclass(frozen=True)
class Weights:
    """The checkpoint's tensors on the device, by role."""

    embed: Tensor
    layers: list[LayerWeights]
    norm: Tensor
    head: Tensor

    @classmethod
    def from_tensors(cls, cfg: ModelConfig, tensors: dict[str, Tensor]) -> Weights:
        embed = tensors["model.embed_tokens.weight"]
        # Qwen2.5-0.5B ties the LM head to the embedding and stores no
        # lm_head.weight; 1.5B does not tie.
        head = embed if cfg.tie_word_embeddings else tensors["lm_head.weight"]
        layers = [LayerWeights.from_tensors(tensors, i, cfg.attention_bias)
                  for i in range(cfg.num_hidden_layers)]
        return cls(embed=embed, layers=layers, norm=tensors["model.norm.weight"], head=head)


def rope_scaling(cfg: ModelConfig) -> _microinfer.RopeScaling:
    """The kernels' form of the config's rope_scaling (rope_scaling.h): none
    for Qwen2.5, llama3's four numbers for Llama-3.2 (#209). ModelConfig has
    refused any other kind already."""
    s = cfg.rope_scaling
    if s is None:
        return _microinfer.RopeScaling()
    return _microinfer.RopeScaling(
        factor=float(s["factor"]), low_freq_factor=float(s["low_freq_factor"]),
        high_freq_factor=float(s["high_freq_factor"]),
        original_max_position_embeddings=float(s["original_max_position_embeddings"]))


class _Cache:
    """What both caches share: the shape of the attention they serve, and the
    RoPE table that completes keys cached without their bias (ADR-0009).
    The table covers every position the cache holds, and is counted in its
    size, since it exists only because of how the keys are stored."""

    def __init__(self, cfg: ModelConfig):
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        self.rope = device.RopeTable(cfg.head_dim, cfg.rope_theta, rope_scaling(cfg))
        self.length = 0


class ContiguousCache(_Cache):
    """Contiguous FP16 keys and values, one buffer each per layer, sized for the
    whole sequence up front: the Milestone 0 cache (#12). The engine runs the
    paged cache; this one stays as the reference it is proven against (#14).

    Row t of a layer's buffer is token t's keys (or values) for every KV head,
    which is the layout attention reads: the first `length` rows are exactly its
    `(seq_k, kv_heads, head_dim)` operand.
    """

    def __init__(self, cfg: ModelConfig, capacity: int):
        super().__init__(cfg)
        self.capacity = capacity
        self.keys = [device.empty(capacity * self.kv_width) for _ in range(cfg.num_hidden_layers)]
        self.values = [device.empty(capacity * self.kv_width) for _ in range(cfg.num_hidden_layers)]
        self.rope.cover(capacity)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.keys + self.values) + self.rope.nbytes

    def reserve(self, tokens: int) -> None:
        if tokens > self.capacity:
            raise ValueError(f"the cache holds {self.capacity} tokens; {tokens} were asked for")

    def store(self, layer: int, keys, values, start: int, n: int) -> None:
        width = self.kv_width
        for source, buffers in ((keys, self.keys), (values, self.values)):
            device.copy(source, device.view(buffers[layer], start * width, n * width), n * width)

    def attend(self, layer: int, q, k_bias, out, seq_q: int, seq_k: int,
               keys=None, values=None, partials=None) -> None:
        """Attention for the last seq_q of seq_k positions. `keys` and
        `values` are the rows those queries just stored; a paged cache at a
        quantised tier reads each query's own page from them (ADR-0011).
        `partials`, the workspace's, let a long launch split its keys (#204)."""
        device.attention(q, self.keys[layer], self.values[layer], k_bias, self.rope, out,
                         seq_q, seq_k, self.heads, self.kv_heads, self.head_dim, partials)


def tier_page_bytes(cfg: ModelConfig, page_tokens: int | None = None) -> list[int]:
    """One page's bytes at each tier, indexed by Tier: FP16's, then each
    quantised tier's with its scale metadata (quant.h). What a PagedKVCache
    for this model is built with."""
    page_tokens = device.page_tokens if page_tokens is None else page_tokens
    kv_heads, head_dim = cfg.num_key_value_heads, cfg.head_dim
    Tier = _microinfer.Tier
    return [device.page_bytes(page_tokens, kv_heads * head_dim)] + [
        _microinfer.quantised_page_layout(t, kv_heads, head_dim, page_tokens)["page_bytes"]
        for t in (Tier.INT8, Tier.INT4, Tier.INT2)]


class PagedCache(_Cache):
    """Keys and values on pages of P positions (ADR-0004), allocated from the
    VMM allocator (ADR-0007) as the sequence grows (#14), at one precision
    tier chosen when the cache is made (#18), or at the tiers a tier map
    names (#92).

    Page i of layer l is the page table entry (l, i). Attention reads keys and
    values through the page table, resolved again after any allocator
    operation, so the allocator may move a page between launches without harm.

    At a quantised tier every page is allocated at that tier and sealed once,
    when its last position arrives; until then its positions are in one of
    the layer's two FP16 open pages (ADR-0005, ADR-0011). Attention reads a
    query's own page at FP16 and every page before it sealed, as decode does,
    however many positions a step brings. A page keeps the tier it is born
    at, unless it is downgraded (below).

    `tier_map`, if given, names the tier each page of positions is born at:
    row l for layer l, page i at [l][i], and `tier` beyond a row (kv_pages.h).
    A cache seals once any page is born at a quantised tier (ADR-0011,
    amended by #90), and attention reads each page at its own tier (#91).

    `halves` other than Both is a diagnostic (kv_pages.h): pages stored at
    FP16 with only keys, or only values, put through the tier's round trip.

    In a cache that seals, a page sealed at FP16 may be downgraded at runtime
    (KVPages.downgrade, #93). `always_seal` makes a cache seal however its
    pages are born, so that one born all at FP16 can downgrade them.

    The allocator reserves address space for the model's whole context window
    at every tier a page may be at (every tier, in a cache that can
    downgrade: one that seals, without a diagnostic halves), and for the
    open pages at FP16, and
    takes device memory only as pages are allocated. `nbytes` is therefore
    what the driver actually holds for the cache: whole granules in each
    tier's range, and the RoPE table beside them, and the scores below.

    With `scoring`, the cache keeps the importance score of every page
    (#99): each decode step's per-page attention mass, folded on the device
    into an EWMA with weight `alpha` (0.2 by default); or, with
    `score_every` R, every R-th step's, the fallback #88 allows where every
    step costs decode more than noise (#100). The scores and the
    mass they are folded from are counted in `nbytes`, since they exist only
    for the cache. Nothing is copied to the host until `scores.download()`.

    With `masses_to`, each step of one query's masses go there instead, and
    the cache keeps no scores: a probed pass's (microinfer.zipcache.ProbedMass),
    which copies them to the host, given by `fold` as ImportanceScores' is.
    """

    def __init__(self, cfg: ModelConfig, tier=None, halves=None, tier_map=None,
                 always_seal=False, scoring=False,
                 alpha=device.ImportanceScores.default_alpha, score_every=1, masses_to=None):
        super().__init__(cfg)
        self._cfg = cfg
        page_tokens = device.page_tokens
        layers = cfg.num_hidden_layers
        pages_per_layer = -(-cfg.context_window // page_tokens)
        self._make_pages(_microinfer.Tier.FP16 if tier is None else tier,
                         device.Halves.Both if halves is None else halves, tier_map or [],
                         always_seal)
        #: The positions the cache is made for, its generation's (#218).
        self.capacity: int | None = None
        #: The ids of the positions it holds, as each step fed them, if a
        #: restart is to prefill them again (#218); None if not.
        self.ids: list[np.ndarray] | None = None
        #: The importance scores, if the cache keeps them (#99): every decode
        #: step's per-page attention mass, folded in on the device. None if not.
        self.scores = None
        if scoring and masses_to is not None:
            raise ValueError("a cache's masses go into its scores or to masses_to, not both")
        self._masses_to = masses_to
        if score_every < 1:
            raise ValueError(f"score_every is a count of decode steps, at least 1; "
                             f"got {score_every}")
        self.score_every = score_every
        if scoring:
            self.scores = device.ImportanceScores(layers, pages_per_layer, alpha)
        #: A step's masses, as the attention kernel writes them, if taken.
        self._mass = (device.empty_f32(self.heads * pages_per_layer)
                      if scoring or masses_to is not None else None)
        #: Every layer's keys and values as stored, fp16 on the host, if the
        #: cache keeps them for a snapshot (#172); None if not.
        self.stored: list[list[np.ndarray]] | None = None

    def _make_pages(self, tier, halves, tier_map, always_seal) -> None:
        """The allocator and the pages on it, at `tier` (see the class)."""
        Tier = _microinfer.Tier
        cfg = self._cfg
        self.tier = tier
        page_tokens = device.page_tokens
        layers = cfg.num_hidden_layers
        pages_per_layer = -(-cfg.context_window // page_tokens)
        storage = self.tier if halves == device.Halves.Both else Tier.FP16
        seals = device.KVPages.seals_for(self.tier, tier_map, always_seal)
        held = {storage} | {t for row in tier_map for t in row}
        if seals and halves == device.Halves.Both:
            # Any page may be downgraded to any tier (#93). A downgrade's
            # staging page needs no room of its own: the page it replaces is
            # not at the target tier, so that tier is never full of this
            # cache's pages. Nor does the FP16 page a move from a shadow to a
            # quantised tier uploads to (#95, #96): the page it replaces is
            # then below FP16. An upgrade is the same move, the other way.
            held = set(Tier.__members__.values())
        capacity = [0] * 4
        for t in held:
            capacity[int(t)] = layers * pages_per_layer
        if seals:
            capacity[int(Tier.FP16)] += layers * len(device.open_pages)
        self.allocator = _microinfer.PagedKVCache(tier_page_bytes(cfg), capacity)
        self.pages = device.KVPages(self.allocator, layers, page_tokens, self.kv_heads,
                                    self.head_dim, self.tier, halves, tier_map, always_seal)

    def free_pages(self) -> None:
        """Give every page back to the driver, the cache then holding no
        position (#218): its pages first, then the allocator's address
        space and the memory mapped into it."""
        self.pages = None
        self.allocator = None
        self.length = 0

    def remake(self, tier) -> None:
        """Pages again, empty, at the one tier `tier`, after free_pages: a
        cache that ran out of memory made again lower (#218). Only for a
        cache of one tier, keeping no scores."""
        if self.pages is not None:
            raise RuntimeError("a cache is made again once its pages are freed")
        if self.scores is not None or self._masses_to is not None:
            raise ValueError("a cache made again keeps no scores")
        self._make_pages(tier, device.Halves.Both, [], False)

    def spill(self) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Every layer's keys and values over the positions held, fp16 on
        the host, as stored (#218): those it keeps, if it keeps them, else
        copied from its pages, which must then be FP16 in a cache that does
        not seal (KVPages.spill)."""
        if self.stored is not None:
            return self.take_stored()
        rows = [self.pages.spill(layer, self.length) for layer in range(self.pages.layers)]
        return tuple(k for k, _ in rows), tuple(v for _, v in rows)

    def readmit(self, keys: Sequence[np.ndarray], values: Sequence[np.ndarray]) -> None:
        """Store every layer's `keys` and `values`, fp16 rows from position
        0, into the empty cache, in one store a layer, quantised where its
        tier seals pages; and keep them, and every store after, on the host,
        for the next spill (#218)."""
        n = len(keys[0])
        self.reserve(n)
        for layer, (k, v) in enumerate(zip(keys, values) if n else ()):
            self.pages.store(layer, _microinfer.upload_fp16(k.astype(np.float32).ravel()),
                             _microinfer.upload_fp16(v.astype(np.float32).ravel()), 0, n)
        self.length = n
        self.stored = [[np.array(k), np.array(v)] for k, v in zip(keys, values)]

    @property
    def nbytes(self) -> int:
        scoring = sum(x.nbytes for x in (self.scores, self._mass) if x is not None)
        return (sum(self.allocator.mapped_bytes(t) for t in _microinfer.Tier.__members__.values())
                + self.rope.nbytes + scoring)

    def reserve(self, tokens: int) -> None:
        self.pages.reserve(tokens)
        self.rope.cover(tokens)

    def store(self, layer: int, keys, values, start: int, n: int) -> None:
        self.pages.store(layer, keys, values, start, n)
        if self.stored is not None:
            held = self.stored[layer]
            if len(held[0]) < start + n:  # room for a page's worth more at a time
                rows = -(-(start + n) // device.page_tokens) * device.page_tokens
                for i, old in enumerate(held):
                    held[i] = np.zeros((rows, self.kv_width), np.float16)
                    held[i][:len(old)] = old
            width = n * self.kv_width
            for half, tensor in zip(held, (keys, values)):
                half[start:start + n] = tensor.to_numpy()[:width].reshape(n, self.kv_width)

    def keep_stored(self) -> None:
        """Copy to the host, from now on, the keys and values each store
        writes: what a snapshot of the cache holds (#172)."""
        empty = np.zeros((0, self.kv_width), np.float16)
        self.stored = [[empty, empty] for _ in range(self.pages.layers)]

    def take_stored(self) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Every layer's keys and values kept, over the positions the cache
        holds, and stop keeping them: the host holds them once."""
        stored, self.stored = self.stored, None
        return (tuple(k[:self.length] for k, _ in stored),
                tuple(v[:self.length] for _, v in stored))

    def attend(self, layer: int, q, k_bias, out, seq_q: int, seq_k: int,
               keys=None, values=None, partials=None) -> None:
        # A step of one query's masses go into the scores: a decode step's,
        # or a prefill chunk's of one position, which is the same
        # computation, when the positions it attends number a multiple of
        # score_every; every layer of such a step alike. A longer prefill
        # chunk's are not taken.
        into = self.scores if self._masses_to is None else self._masses_to
        scored = into is not None and seq_q == 1 and seq_k % self.score_every == 0
        self.pages.attention(layer, q, k_bias, self.rope, out, seq_q, seq_k,
                             self.heads, self.kv_heads, self.head_dim, keys, values,
                             self._mass if scored else None, partials)
        if scored:
            into.fold(layer, self._mass, self.heads, -(-seq_k // device.page_tokens))


class Workspace:
    """Every activation buffer one step needs, for `rows` tokens at a time.

    Allocated once per step size and reused by every layer, so a forward pass
    makes a handful of allocations rather than one per kernel call.
    """

    def __init__(self, cfg: ModelConfig, rows: int):
        self.rows = rows
        q_width = cfg.num_attention_heads * cfg.head_dim
        kv_width = cfg.num_key_value_heads * cfg.head_dim
        hidden, intermediate = cfg.hidden_size, cfg.intermediate_size
        # fp32 (ADR-0010): projections add into it with no fp16 rounding.
        self.residual = device.empty_f32(rows * hidden)
        self.normed = device.empty(rows * hidden)
        self.q_raw = device.empty(rows * q_width)
        self.q = device.empty(rows * q_width)
        self.k_raw = device.empty(rows * kv_width)
        self.k = device.empty(rows * kv_width)
        self.v = device.empty(rows * kv_width)
        self.attended = device.empty(rows * q_width)
        self.gate = device.empty(rows * intermediate)
        self.up = device.empty(rows * intermediate)
        self.activated = device.empty(rows * intermediate)
        # Where attention splits a long launch's keys (#204): one size for a
        # step of one row, a decode step's, and one for any other (#213).
        self.partials = device.empty_f32(
            device.attention_partials(cfg.head_dim, one_query=rows == 1))
        self.scratch = device.empty(
            device.scratch_elements(min(rows, LOGIT_CHUNK_ROWS), cfg.vocab_size))

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in vars(self).values()
                   if isinstance(t, (Tensor, device.FloatTensor)))


@dataclass(frozen=True)
class Model:
    """A configuration and its weights on the device: what a forward pass runs."""

    cfg: ModelConfig
    weights: Weights

    def run(self, ws: Workspace, cache: ContiguousCache | PagedCache, token_ids: np.ndarray,
            hidden_states: list | None = None) -> None:
        """Feed `token_ids` through the model after the cache's current contents.

        Leaves the final-normed hidden states for these tokens in `ws.normed`,
        and extends the cache by them, reserving room first: a paged cache
        takes the pages these positions need and no more. With `hidden_states`, appends each
        layer's residual stream to it as a host array, in HuggingFace's
        `output_hidden_states` order: the embedding output, the output of every
        layer but the last, and then the last layer's output *after the final
        norm*. That is the order the golden reference stores, so index i
        compares with index i.
        """
        cfg, n, start = self.cfg, len(token_ids), cache.length
        heads, kv_heads, head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        hidden, intermediate = cfg.hidden_size, cfg.intermediate_size
        q_width, kv_width = heads * head_dim, kv_heads * head_dim
        eps = cfg.rms_norm_eps
        scaling = rope_scaling(cfg)

        ids = device.index(token_ids)
        positions = device.index(np.arange(start, start + n, dtype=np.int32))
        cache.reserve(start + n)

        def capture_state(tensor):
            if hidden_states is not None:
                hidden_states.append(tensor.to_numpy()[: n * hidden].reshape(n, hidden))

        # The residual stream is fp32 from here to the final norm (ADR-0010).
        # fp16 rounding of o_proj's output in layer 0, added into an fp16
        # residual, was the error that layers 2 and 3 amplified ~30x on
        # adversarial-00 (#36).
        device.embed_f32(ids, self.weights.embed, ws.residual, hidden, cfg.vocab_size)
        capture_state(ws.residual)

        for i, w in enumerate(self.weights.layers):
            # Attention block. The step's keys and values are formed in the
            # workspace and stored into the cache in one launch, whichever
            # layout the cache has.
            #
            # K goes into the cache *without* its bias (ADR-0009). Qwen2.5's key
            # bias reaches 147 against an input-dependent part of 5 to 11, and
            # at that magnitude fp16's ulp is as large as what distinguishes one
            # key from the next. Attention adds the bias back, rotated, in fp32.
            # Llama-3.2 has no bias (#209): its biases are None, and attention
            # then takes each key as whole.
            device.rmsnorm_f32(ws.residual, w.input_layernorm_weight, ws.normed, n, hidden, eps)
            device.linear(ws.normed, w.self_attn_q_proj_weight, w.self_attn_q_proj_bias,
                          ws.q_raw, n, hidden, q_width)
            device.linear(ws.normed, w.self_attn_k_proj_weight, None, ws.k_raw, n, hidden, kv_width)
            device.linear(ws.normed, w.self_attn_v_proj_weight, w.self_attn_v_proj_bias,
                          ws.v, n, hidden, kv_width)
            device.rope(ws.q_raw, positions, ws.q, n, heads, head_dim, cfg.rope_theta, scaling)
            device.rope(ws.k_raw, positions, ws.k, n, kv_heads, head_dim, cfg.rope_theta,
                        scaling)
            cache.store(i, ws.k, ws.v, start, n)
            cache.attend(i, ws.q, w.self_attn_k_proj_bias, ws.attended, n, start + n,
                         ws.k, ws.v, ws.partials)
            device.linear_accumulate(ws.attended, w.self_attn_o_proj_weight, ws.residual,
                                     n, q_width, hidden)

            # MLP block.
            device.rmsnorm_f32(ws.residual, w.post_attention_layernorm_weight, ws.normed, n,
                               hidden, eps)
            device.linear(ws.normed, w.mlp_gate_proj_weight, None, ws.gate, n, hidden, intermediate)
            device.linear(ws.normed, w.mlp_up_proj_weight, None, ws.up, n, hidden, intermediate)
            device.swiglu(ws.gate, ws.up, ws.activated, n * intermediate)
            device.linear_accumulate(ws.activated, w.mlp_down_proj_weight, ws.residual,
                                     n, intermediate, hidden)

            if i < cfg.num_hidden_layers - 1:
                capture_state(ws.residual)

        device.rmsnorm_f32(ws.residual, self.weights.norm, ws.normed, n, hidden, eps)
        capture_state(ws.normed)
        cache.length = start + n

    def logits(self, ws: Workspace, n: int) -> np.ndarray:
        """fp32 logits for the n rows in `ws.normed`, in chunks through the scratch."""
        cfg = self.cfg
        out = np.empty((n, cfg.vocab_size), dtype=np.float32)
        for first in range(0, n, LOGIT_CHUNK_ROWS):
            rows = min(LOGIT_CHUNK_ROWS, n - first)
            out[first:first + rows] = device.logits(ws.normed, self.weights.head, ws.scratch,
                                                    first, rows, cfg.hidden_size, cfg.vocab_size)
        return out

    def last_logits(self, ws: Workspace, n: int) -> np.ndarray:
        """fp32 logits after the last of the n rows in `ws.normed`, the row
        the next token is chosen from (#141)."""
        cfg = self.cfg
        return device.logits(ws.normed, self.weights.head, ws.scratch, n - 1, 1,
                             cfg.hidden_size, cfg.vocab_size)[0].copy()

    def greedy_last(self, ws: Workspace, n: int) -> int:
        """The argmax token after the last of the n rows in `ws.normed`."""
        return int(device.greedy(ws.normed, self.weights.head, ws.scratch, n - 1, 1,
                                 self.cfg.hidden_size, self.cfg.vocab_size)[0])
