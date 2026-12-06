# Related work a reviewer expects, and the bibliography at published venues (#222)

Checked 2026-12-06. This note records the works added to the paper's Section 2 and
the thesis's related work, what each claims, the assumption in each that does not
hold for MicroInfer's setting, and the source read. It also records the check of
every academic entry already in `docs/ICML_2027/references.bib` and
`graduation_thesis/reference.bib`, which are kept in step.

**MicroInfer's setting, against which "the assumption that does not hold" is
judged:** one session on a consumer laptop GPU whose video memory is taken, mid
session, by other processes the engine cannot see; the engine changes each cache
page's precision at runtime, returns the freed memory to the driver, and restores
the pages exactly when the pressure passes.

## Method and sources

- Venue, volume and pages: the publisher's own page wherever it could be read
  (proceedings.mlr.press, papers.nips.cc / proceedings.neurips.cc,
  proceedings.iclr.cc, proceedings.mlsys.org, aclanthology.org, usenix.org,
  colmweb.org).
- Claims and mechanisms: the paper itself, usually its arXiv HTML.
- Where the publisher's page refused an automated fetch (dl.acm.org, ScienceDirect
  and openreview.net answered 403 or a browser check; IEEE Xplore returned an empty
  page), the venue was taken from the metadata the publisher deposited with
  Crossref (`api.crossref.org/works/<DOI>`), and this note says so. dblp refused
  too (bot challenge), so it was not used anywhere. No refusal was worked around.

## The works added

| Work | Published at | Family in Section 2 |
|---|---|---|
| Quest (Tang et al.) | ICML 2024, PMLR 235:47901–47911 | Offloading the cache (page selection and recall) |
| SnapKV (Li et al.) | NeurIPS 2024, vol. 37, 22947–22970 | Attention-guided eviction |
| PyramidKV (Cai et al.) | COLM 2025 (no pages) | Attention-guided eviction |
| GEAR (Kang et al.) | 4th NeurIPS ENLSP Workshop, PMLR 262:305–321 | Uniform cache quantisation |
| QServe (Lin et al.) | MLSys 2025, vol. 7 (no pages) | Uniform cache quantisation |
| SKVQ (Duanmu et al.) | COLM 2024 (no pages) | Uniform cache quantisation |
| LLM in a Flash (Alizadeh et al.) | ACL 2024, vol. 1, 12562–12584 | Consumer and edge inference |
| PowerInfer-2 (Xue et al.) | arXiv 2406.06282 only | Consumer and edge inference |

ArkVale, InfiniGen and ShadowKV, also named in the issue, were already in both
documents from #217. The paper's families are six: offloading was added as the
sixth in #217, and the paper's "five families" now reads "six". The thesis's
Chapter 1 now has the same six categories, offloading as Category 3, and its
families table (Table `tab:families`) gains a row for it.

### Quest — `tang2024quest`

- **Source:** https://proceedings.mlr.press/v235/tang24l.html (venue, pages; PMLR
  prints the title as "QUEST"); content https://arxiv.org/html/2406.10774v2.
- **Claim:** a token's criticality "highly depends on the query", so Quest
  estimates each page's criticality from the current query and reads only the
  top-K pages. At 32K it reports a 7.03× self-attention latency reduction against
  FlashInfer, and 1.74× end to end with FP16 weights (2.23× with 4-bit weights).
  The PMLR abstract swaps the two figures; the paper's body is cited here.
- **Mechanism:** the cache is paged on the GPU with per-page min/max key metadata;
  at every decode step the query bounds each page's attention and only the top-K
  pages are read.
- **Assumption that does not hold:** it "retains all of the KV cache" (Sec. 2.2)
  and "does not discard KV cache" (Sec. 4.2.2). It saves bandwidth, not memory:
  the whole cache must stay on the device, so Quest has nothing to give back when
  another process takes memory.
- **Placement:** with offload and recall, as the issue placed it: the family that
  keeps every value and chooses what to read. Strictly, Quest is query-time
  selection without offload or eviction; the research leaned to the eviction
  family, and both texts say plainly that it saves bandwidth, not memory.

### SnapKV — `li2024snapkv`

- **Source:** https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract.html
  and the publisher's BibTeX (pages); content https://arxiv.org/html/2404.14469v2.
- **Claim:** each head attends consistently to particular prompt positions, which
  an observation window at the end of the prompt reveals; keeping only those gives
  a 3.6× faster generation and 8.2× memory efficiency at 16K.
- **Mechanism:** at prefill, the attention of the prompt's last tokens is pooled
  per head to choose which prompt positions to keep.
- **Assumption that does not hold:** the budget is set before the session (e.g.
  "We configured the prompt KV cache size to 1024", Sec. 5.1.1), the choice is
  made once at prefill, and dropped positions are gone (inferred from Listing 1).

### PyramidKV — `cai2025pyramidkv`

- **Source:** https://colmweb.org/2025/AcceptedPapers.html (Spotlight; COLM gives
  no proceedings name, volume or pages; OpenReview refused); content
  https://arxiv.org/html/2406.02069v4. Published 2025, not 2024.
- **Claim:** attention scatters in lower layers and narrows in higher ones, so
  lower layers get more cache; on LongBench it matches the full cache "while
  retaining only 12% of the KV cache".
- **Mechanism:** per-layer budgets on an arithmetic sequence under a fixed total;
  within a layer, SnapKV-style selection by the prompt's last tokens, at prefill.
- **Assumption that does not hold:** the total budget is fixed in advance, and
  "All other KV caches are discarded and will not be utilized in any subsequent
  computations" (Sec. 4.2.2).

### GEAR — `kang2024gear`

- **Source:** https://proceedings.mlr.press/v262/kang24a.html; content
  https://arxiv.org/html/2403.05527v4. The published version is a **workshop**
  paper, and its title differs from arXiv's ("An Efficient Error Reduction
  Framework for KV Cache Compression in LLM Inference"). No main-conference
  version was found.
- **Claim:** quantising most entries to ultra-low precision, then approximating
  the error with a low-rank matrix and outliers with a sparse one, is near
  lossless; up to 24.42% better than the baselines at 2 bits, peak memory down
  up to 2.39×.
- **Mechanism:** one backbone bit width for every token, error terms added, a
  streaming buffer compressed every 20 steps.
- **Assumption that does not hold:** one bit width chosen per run for every token;
  the compression ratio is a configuration, and the originals are replaced.

### QServe — `lin2025qserve`

- **Source:** https://proceedings.mlsys.org/paper_files/paper/2025/hash/fbe2b2f74a2ece8070d8fb073717bda6-Abstract-Conference.html
  (no pages: the publisher's BibTeX has `pages = {}`); content
  https://arxiv.org/html/2405.04532v3.
- **Claim:** W4A8KV4 quantisation with system co-design makes INT4 pay off in
  large-batch serving: 1.2–1.4× (Llama-3-8B) and 2.4–3.5× (Qwen1.5-72B) the
  throughput of TensorRT-LLM.
- **Mechanism:** a paged cache, every entry INT4 with per-head scales;
  SmoothAttention scales down outlier key channels.
- **Assumption that does not hold:** datacenter batch serving ("large-batch,
  cloud-based LLM serving"); one INT4 precision for the whole cache, never
  revised. Cited for its 4-bit cache only; weight quantisation is out of scope
  (#225).

### SKVQ — `duanmu2024skvq`

- **Source:** https://colmweb.org/2024/AcceptedPapers.html (Spotlight; OpenReview
  refused); content https://arxiv.org/html/2405.06219v3.
- **Claim:** clipped dynamic quantisation after channel reordering, with a
  full-precision window of recent tokens, reaches 2-bit keys and 1.5-bit values
  with minimal loss, and 1M tokens on an 80 GB GPU for a 7B model.
- **Mechanism:** channel groups from offline calibration; a token is quantised
  once, as it leaves the recent window; the first tokens are kept at high
  precision.
- **Assumption that does not hold:** precision depends on position (age and the
  sinks), not on measured importance, and the bit widths are fixed per
  configuration; nothing is raised again.
- **Placement:** uniform quantisation, as KIVI, whose full-precision residual
  window is the same device, is placed there.

### LLM in a Flash — `alizadeh2024flash`

- **Source:** https://aclanthology.org/2024.acl-long.678/ (DOI
  10.18653/v1/2024.acl-long.678); content https://arxiv.org/html/2312.11514v3.
- **Claim:** keeping parameters in flash and loading them on demand runs models up
  to twice the size of the available DRAM, 4–5× and 20–25× faster than naive
  loading on CPU and GPU.
- **Mechanism:** a low-rank predictor chooses which FFN rows to load at every
  token; windowing and row-column bundling cut flash reads.
- **Assumption that does not hold:** it manages weights, not the cache, which gets
  "a specific portion of DRAM" (Sec. 4.1); the memory budget is fixed per run.

### PowerInfer-2 — `xue2024powerinfer2`

- **Source:** https://arxiv.org/abs/2406.06282 (v3, 12 Dec 2024). **No peer-reviewed
  version found:** web searches for the title with USENIX, ACM, EuroSys, MobiSys
  and OSDI, and the MLSys 2025 index. dblp refused, and the USENIX and ACM sites
  were not searched directly, so a later venue is not ruled out.
- **Claim:** neuron-cluster execution and flash streaming run LLMs larger than a
  smartphone's memory, up to 27.8× faster than other frameworks, and a 47B model at
  11.68 tokens/s.
- **Mechanism:** a fixed region holds attention weights and the KV cache; hot and
  cold neuron regions; cold neurons read from flash on demand; an offline planner
  fixes the execution plan.
- **Assumption that does not hold:** it states the premise closest to ours, "In
  real-world scenarios, smartphones run multiple applications simultaneously"
  (Sec. 7.2.3), but meets it with a capacity set for each run (7–19 GB) and
  applies it to weights; the cache sits in the fixed region, and nothing reacts
  when memory changes mid session.

## The offloading works already cited (from #217)

ArkVale, InfiniGen and ShadowKV entered both documents in #217; the issue names
them, so they are recorded here too, with FlexGen, whose policy both texts
describe. Each was read from the publisher's copy.

### ArkVale — `chen2024arkvale`

- **Source:** https://proceedings.neurips.cc/paper_files/paper/2024/file/cd4b49379efac6e84186a3ffce108c37-Paper-Conference.pdf
- **Claim:** evicted pages can be recalled; "decoding latency up to 2.2×" and
  "batching throughput up to 4.6×" with "negligible accuracy loss under 2k∼4k
  cache budget".
- **Mechanism:** each page is copied to host memory once it fills, with a summary
  of its keys kept on the GPU (Sec. 5.1); "before each attention computation"
  pages are ranked by an estimated maximum q·k, the top-k attend, missing ones are
  recalled and low-ranked ones evicted. Attention is over the top-k pages only.
- **Assumption that does not hold:** the budget is set per run and fixed during
  it ("governed by the fixed cache budget", Sec. 6.5; budgets 512–4096 as
  settings, Sec. 6.3), on an A100 80 GB in batched serving. Its exact host copy
  and recall are the nearest thing to MicroInfer's restore, but what drives them
  is the query's importance under a fixed budget, not memory taken by others.

### InfiniGen — `lee2024infinigen`

- **Source:** https://www.usenix.org/conference/osdi24/presentation/lee and
  https://www.usenix.org/system/files/osdi24-lee.pdf
- **Claim:** "up to 3.00×" over prior cache management, and up to 32.6 points
  more accuracy.
- **Mechanism:** the whole cache sits in a host pool; the GPU keeps partial query
  weights and a partial key cache, and at layer i−1 of each step predicts layer
  i's attention and prefetches only the tokens scoring above "highest attention
  score minus alpha" (Sec. 4.3). Attention is approximate.
- **Assumption that does not hold:** what is fetched follows how concentrated
  attention is (alpha fixed per model, up to 20% of the cache per layer, Sec. 5.1),
  not device memory; the pressure it names is host memory ("under CPU memory
  pressure", Sec. 4.1); it runs on an RTX A6000 48 GB with batches of up to 20 and
  needs an offline change to the weights.

### ShadowKV — `sun2025shadowkv`

- **Source:** https://proceedings.mlr.press/v267/sun25b.html and its PDF.
- **Claim:** "up to 6× larger batch sizes and 3.04× higher throughput on an A100
  GPU".
- **Mechanism:** at prefill it keeps a low-rank key cache, per-chunk summary keys
  and a few outlier chunks on the GPU and moves values to host memory (Sec. 4.1);
  each step it picks the top-k chunks, fetches their values and rebuilds their
  keys. Attention is approximate twice over.
- **Assumption that does not hold:** "a fixed sparse budget of 1.56%" (Sec. 5.1;
  App. B.1), the split decided once at prefill, built for "real-world large batch
  serving scenarios".

### FlexGen — `sheng2023flexgen`

- **Source:** https://proceedings.mlr.press/v202/sheng23a.html and its PDF.
- **Finding:** the placement of weights, activations and cache is found before the
  run by profiling and a linear-programming policy search ("we run profiling on
  the hardware ... We then call the optimizer to get an offloading policy",
  Sec. 4.3), with GPU memory capacity a fixed constraint; the paper describes no
  re-planning during a run. Offloaded attention is exact ("we do not relax any
  computation", Sec. 4).

**Common thread, as the thesis states it (the paper, for space, keeps the last two points):** each keeps a host copy and reads
what it chooses; the share each keeps on the device is set for each run or
follows how concentrated attention is, never the memory the device has left; and
those that read only part of the cache are approximate. MicroInfer's B10 is the
exact, dense end: its offloaded pages are read at FP16 every step.

## The existing entries, checked

Every academic entry cited in either document was checked; the two files agree,
field for field, for every key present in both, before and after the change.
Changes made:

| Key | Change | Source |
|---|---|---|
| vaswani2017attention | pages 5998–6008 | papers.nips.cc metadata |
| su2021roformer | journal version: Neurocomputing 568, 127063 (2024); author order and name forms as deposited (Murtadha Ahmed second, "Wen Bo"), which differ from arXiv's ("Ahmed Murtadha" fourth, "Bo Wen") | Crossref deposit of 10.1016/j.neucom.2023.127063 (ScienceDirect refused the fetch); the order and name forms confirmed by the owner from the article page |
| ainslie2023gqa | pages 4895–4901 | aclanthology.org/2023.emnlp-main.298 |
| dao2022flashattention | vol. 35, 16344–16359 | papers.nips.cc |
| kwon2023pagedattention | pages 611–626 | Crossref deposit of 10.1145/3600006.3613165 (ACM refused) |
| liu2024kivi | PMLR 235:32332–32344; arXiv note dropped | proceedings.mlr.press/v235/liu24bz |
| hooper2024kvquant | vol. 37, 1270–1303; arXiv note dropped | papers.nips.cc |
| zhang2023h2o | vol. 36, 34661–34710 | papers.nips.cc |
| xiao2024streamingllm | pages 21875–21895 (ICLR 2024 is paginated) | proceedings.iclr.cc |
| feng2024adakv | NeurIPS 2025 confirmed; vol. 38, 113152–113188; note dropped | papers.nips.cc |
| dettmers2022llmint8 | published title "GPT3.int8(): 8-bit Matrix Multiplication for Transformers at Scale"; vol. 35, 30318–30332; note keeps "LLM.int8()" | papers.nips.cc |
| frantar2023gptq | ICLR 2023 lists it as "OPTQ: Accurate Quantization for Generative Pre-trained Transformers"; note keeps "GPTQ" (ICLR 2023 has no pages) | iclr.cc/virtual/2023/poster/10855 |
| lin2024awq | three missing authors added (Chen, Wang, Xiao); MLSys vol. 6, 87–100 | proceedings.mlsys.org |
| sheng2023flexgen | PMLR 202:31094–31116 | proceedings.mlr.press/v202/sheng23a |
| song2024powerinfer | pages 590–606 | Crossref deposit of 10.1145/3694715.3695964 |
| jain2019attention | pages 3543–3556, full booktitle | aclanthology.org/N19-1357 |
| wiegreffe2019attention | pages 11–20, full booktitle | aclanthology.org/D19-1002 |
| zheng2023mtbench | vol. 36, 46595–46623, Datasets and Benchmarks Track | papers.nips.cc |
| lin2004rouge | pages 74–81 | aclanthology.org/W04-1013 |
| kamradt2023needle | repository renamed to gkamradt/needle-in-a-haystack (the old URL redirects) | github.com |
| fineserve | pinned to arXiv:2509.06261**v2**: v3 (17 Nov 2026) replaced the paper with a different one, "JigSLO", so the bare id no longer leads to FineServe; no venue found | arxiv.org/abs/2509.06261v2 |
| morphserve | MLSys 2026 confirmed; vol. 8, 1056–1075; note dropped | proceedings.mlsys.org |
| mirage | published as "Elastic Memory Remapping for Multi-tenant LLM Serving", ACM SIGOPS Operating Systems Review 60(1):41–49 (2026), same seven authors, abstract presents Oneiros | Crossref deposit of 10.1145/3830422.3830427 (ACM refused) |
| ellm | DAC 2026 confirmed, article 375, pages 375:1–375:7; author list as published (adds Li, Zhu, Zhou; drops Shao, Wang, Yuan; Xiong before Zhang) | Crossref deposit of 10.1145/3770743.3804144 (ACM refused); the same 14 authors in the same order, and the article number, in the dblp record `conf/dac/XuXZGLZHWLZGLZZ26` the owner downloaded |
| he2024zipcache | arXiv replaced by NeurIPS 2024, vol. 37, 68287–68307 | papers.nips.cc |
| tao2025cocktail | DATE 2025 confirmed, pages 1–7; note dropped | Crossref deposit of 10.23919/DATE64628.2025.10992912 |
| hsieh2024ruler | COLM 2024 confirmed; booktitle "(COLM)" | colmweb.org/2024 |
| chen2024arkvale | vol. 37, 113134–113155 | papers.nips.cc |
| sun2025shadowkv | PMLR 267:57355–57373 | proceedings.mlr.press/v267/sun25b |

No change: kvtuner (PMLR 267 already), lee2024infinigen (OSDI pages already),
zhang2020bertscore (ICLR 2020, unpaged), and the arXiv-only qwen2024report,
llama3herd, shazeer2019mqa and yang2024mikv (no later venue in Crossref or the
NeurIPS, PMLR, ICLR and MLSys indexes). Software and vendor entries (llama.cpp,
Ollama, NVIDIA's) are not papers and were not checked here.

## Open, for the owner

- **Read from Crossref, not the publisher's page:** the Oneiros article in SIGOPS
  OSR. (eLLM's author list is settled, dblp's record agreeing with Crossref, and
  RoFormer's, the owner having read it on the article page.) Whether
  OSR's article was peer reviewed like a conference paper is not known; the bib
  cites it as the published version. A look at dl.acm.org and ScienceDirect in a
  browser would settle all three.
- **COLM booktitles:** COLM prints no proceedings name; the entries use
  "Conference on Language Modeling (COLM)", as RULER's did.
- **PowerInfer-2:** arXiv only as far as could be checked.
