# The pressure monitor sees contention in time

An ADR note: it records what Milestone 1's evaluation found, for the thesis's
RQ2 chapter, and the decision that follows from it. RQ2 asks whether a
runtime that cooperates with no scheduler can detect VRAM pressure fast
enough to act. The monitor of #61 and #62 polls headroom every 50 ms and
reports a level once it has held for K = 3 polls, at ADR-0013's thresholds:
RED below 512 MiB, YELLOW below 1024 MiB.

#64 and #65 scored it against a truth it has no part in: the recorder's
50 Hz trace of the same headroom, with the same thresholds applied
(`microinfer.evaluation`).

## What was measured

Two kinds of contention were played by the simulator while Qwen2.5-1.5B held
a generation with the monitor on:

- **A synthetic grid (#64).** 36 cells of pulses, 3 repeats each:
  - amplitudes of 768, 1152 and 1408 MiB;
  - ramps of 0, 0.25 and 1 s;
  - plateaus of 0.1, 0.2, 0.5 and 2 s.
- **RQ1's recordings replayed (#65).** The five with-engine scenarios, each
  from its first span after the engine's prefill to its end. The simulator
  played what the other processes held, on a base that left the original's
  headroom.

The summary is `monitor-summary` entry `9b896683…`, pooling the evaluation
entries it names. The grid's is #159's at K = 3 (see the amendment), which
supersedes #64's `6ea7e707…`:

| Workload | True RED episodes | Detectable | False negatives | Under K | Already RED | False positives | Latency median / P90 / max |
|---|---|---|---|---|---|---|---|
| Synthetic grid (`cdd31183…`) | 68 | 57 | **0** | 5 | 0 | **0** | 116 / 176 / 236 ms |
| Replayed RQ1 (5 recordings) | 30 | 27 | **0** | 0 | 4 | **0** | 114 / 134 / 143 ms |

Per replayed recording, from its `monitor-evaluation` entry:

| Recording | Entry | RED in the original | True RED in the replay | Latency median / max | Replay less original headroom, median (P10 / P90) |
|---|---|---|---|---|---|
| with-r1 | `627e70ae…` | 1 | 2 | 122 / 142 ms | +7 MiB (−56 / +18) |
| with-r2 | `e6f67d3f…` | 6 | 8 | 133 / 143 ms | −14 MiB (−36 / −4) |
| with-r3 | `6e266776…` | 5 | 7 | 119 / 129 ms | −16 MiB (−37 / 0) |
| with-r4 | `352df2df…` | 0 | 13 | 109 / 134 ms | −43 MiB (−112 / −6) |
| with-r5 | `d5fc9d09…` | 0 | 0 | — | +28 MiB (−10 / +63) |

The terms:

- **Detectable** episodes last at least (K + 1) polls and one recorder
  sample, 220 ms.
- **Under K** are false negatives shorter than that. ADR-0013's K cannot be
  sure to catch them, and they are counted apart.
- **Already RED** episodes began while the monitor was still RED from the
  one before. They need no event.

## Findings

- **No true RED episode that the monitor could catch went unreported, and
  no RED event was false,** in either kind of contention: 84 detectable
  episodes, 0 false negatives, 0 false positives.
- **Detection takes two to three polls after RED begins:**
  - a median of 114–116 ms, about 2.3 polls;
  - at most 236 ms, 4.7 polls.

  Most of the slowest were the grid's 0.25 s ramps. Headroom crosses RED part way
  up such a ramp, and settles below it only a few samples later.
- **Five episodes of 100–200 ms went unreported, by design.** Pulses with a
  sheer edge and a 0.1 or 0.2 s plateau, or a 0.25 s ramp and a 0.1 s
  plateau, leave RED episodes shorter than the K + 1 polls and a sample the
  monitor is sure to catch. RQ1's recordings had no RED episode that short
  to replay.
- **A replay reproduces its original to within tens of MiB, not exactly.**
  The median offset is −43 to +28 MiB. RQ1's with-engine headroom hovered
  at 490–510 MiB, close to RED, so an offset that size changes how many
  episodes a replay shows: with-r4 had none in the original and 13 in its
  replay. The monitor is scored against the replay's own truth, so its
  scores stand. What a replay does not give is the original's exact count
  of episodes.

## Decision

**The monitor, at ADR-0013's thresholds and a 50 ms poll, is the detector
Milestone 2's controller acts on.** Nothing it measured calls for a faster
poll or a smaller K. The controller can count on a RED event within about
250 ms of RED beginning, and on no RED event without it.

## Consequences

- **The controller's budget.** ADR-0013's YELLOW margin assumed detection
  within 200 ms, (K + 1) polls. Measured detection reaches 236 ms, on a
  sheer pulse, and 186 ms on the 0.25 s ramps, which are also the spikes
  that take longest to fill the margin.
  The margin is the whole P90 amplitude either way (ADR-0013), so it does
  not move. Milestone 2's measured plan time is what may.
- **What the evaluation does not cover:**
  - **The without-engine recording (#55) is not replayed.** Replaying its
    headroom, 5.6 GiB, is impossible beside an engine, and it had no RED.
  - **Contention outside RQ1's scenarios.** RQ1 has no passive sessions (#57).
  - **An idle desktop.** Chrome and VS Code were open during every run, and
    the entries record them among the other GPU processes. They add their
    own movement to both the truth and the monitor's readings. No false
    positive came of it.
- **#64's grid is superseded by #159's at K = 3.** Its base was set before
  the simulator's 82 MiB context was accounted for: it began about 1454 MiB
  of headroom, not the 1536 its entry logs (correction entry on
  `6ea7e707…`). #159's began from 1536, its base set after.
- **`tools/summarise_monitor.py` regenerates this table** from the log. A
  later evaluation, logged, supersedes the one it replays in the summary,
  and this note is then updated to match.

## Amendment (#159): K = 1 and K = 5

#159 ran the grid at K = 1, 3 and 5, one after another at the same code,
the thresholds ADR-0013's (`tools/evaluate_monitor.py grid --persist-polls`).
The comparison is `monitor-hysteresis-summary` entry `15a4d371…`
(`tools/summarise_monitor.py --hysteresis`):

| K | Entry | True RED episodes | Detectable | False negatives | Under K | Already RED | False positives | RED events | Latency median / P90 / max |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `e7f3d389…` | 68 | 66 | **0** | 0 | 11 | **0** | 72 | 28 / 38 / 48 ms |
| 3 | `cdd31183…` | 68 | 57 | **0** | 5 | 0 | **0** | 63 | 116 / 176 / 236 ms |
| 5 | `8b4ceb0a…` | 66 | 51 | **3** | 15 | 0 | **0** | 48 | 215 / 399 / 430 ms |

Detectable episodes last K + 1 polls and a sample: 120, 220 and 320 ms.

### Findings

- **K = 1 was faster on the grid and no less exact.**
  - It detected within one poll, a median of 28 ms.
  - It caught the five episodes that are false negatives under K at K = 3.
  - It raised no false RED.
  - Its 11 episodes already RED were reported before the recorder's first
    sample below RED. The poll that saw RED fell between two of the
    recorder's samples, 20 ms apart, so the episode was caught with no
    latency to count, and the median leaves them out.
  - It reported 328 transitions where K = 3 reported 297.
- **K = 5 was slower, with three false negatives among the detectable.**
  - Detection took a median of 215 ms, at most 430 ms.
  - Its three false negatives were 340 ms episodes, from the 1408 MiB
    pulses with a 0.25 s ramp and a 0.2 s plateau.
  - Their ramp kept headroom in YELLOW for five polls first. The monitor
    reported YELLOW, and then needed five polls of RED, longer than RED
    lasted. A climb through YELLOW can take up to 2K polls to report RED.
- **The per-cell scores were wrong until #159, the overall scores never.**
  - A pulse's cell began when the simulator's change returned. A sheer
    edge's true RED begins about 6 ms before that, while the allocator's
    calls run, so it fell in the cell of the pulse before: a false negative
    there, and in its own cell a RED event with no episode.
  - `evaluation.pulse_starts` now starts a cell when the change began.
  - The three grids were rescored from their files
    (`tools/evaluate_monitor.py rescore`). #64's per-cell scores, superseded
    and never reported, are left as logged.

Regenerate with `tools/evaluate_monitor.py grid --out data/monitor/grid-k1.csv.gz
--issue 159 --persist-polls 1`, the same at 3 and 5, then
`tools/evaluate_monitor.py rescore` and `tools/summarise_monitor.py
--hysteresis` (the rescore is needed only for entries scored before
`pulse_starts`).

### Decision

**K stays 3.** Every controller result was measured at it. The grid alone
does not show what K = 1 does on noisier contention, since RQ1's replays
were not run at it. On this evidence a smaller K costs nothing on the grid,
and a larger one costs detection.

## Amendment (#190): the contention scenarios of the survival matrix

The survival experiment (#108) met one kind of contention, S5's step. The
survival matrix runs it against S1 to S4 as well, under each of B1 to B6,
three runs a cell (`microinfer.survival_matrix`, `tools/survival_matrix.py`).
The rules were set before any run, from RQ1's log and the upgrade cooldown,
so that no parameter is chosen after its result is seen (the owner's
decisions, 2026-10-26).

- **When.** A 32K generation of Qwen2.5-1.5B, 32704 positions prefilled and
  64 decoded, meets its scenario when its cache reaches 16384 positions,
  where S5's step comes. The generation waits there until the simulator has
  taken its base. The cache grows on after it, about 448 MiB at FP16 to its
  full 32K.
- **The base.** S1 to S3 play on a base that leaves 1536 MiB of headroom
  then, in GREEN, as #159's grid began; S4's leaves the original
  recording's headroom, as #65's replays did. Headroom is counted as an
  FP16 engine would have it there (`survival.as_fp16`), so that a static
  INT4 or INT2 engine, whose cache holds less, faces the same bytes taken
  as every other condition. The same holds for S5's shortfall rule. The
  base is kept to the end of the run, after its schedule ends. Headroom
  already below what the base leaves, as S4's thin base can find it on a
  busier desktop, gets no base rather than no run; the entry logs what
  was left (`results.schedule.left_mib`).
- **S1, the pulse grid**: #64's 36 cells, 768, 1152 and 1408 MiB, ramps of
  0, 0.25 and 1 s, plateaus of 0.1 to 2 s, 3 repeats, 3 s apart and a
  seeded fraction of a poll more, after a 5 s lead; about 500 s, then the
  base alone to the end.
- **S2, a pulse train**: pulses of RQ1's P90 amplitude, 506 MiB, ramping
  up and down over its median rise, 1.09 s as measured, 1.36 s as a ramp.
  Each is kept for the upgrade cooldown, 5 s, and the next comes twice the
  cooldown, 10 s, after it has fallen: each gap lets the cooldown run out
  and the upgrades begin before the next pulse, so the train tests repeated
  plans and thrash.
- **S3, Poisson arrivals** at RQ1's rate, its 48 spikes that recovered or
  lasted over 132.5 minutes recorded, 0.36 a minute. Each arrival is one of
  them drawn whole, amplitude and ramps together: a recovered spike as it
  was measured, a lasting drop, 45 of the 48, kept to the end, as the
  applications of a desktop accumulate. The 15 to 30 minutes of a run after
  the take meet about 5 to 11, adding up: by about 16 minutes the drops of
  seed 0 hold more than the 1536 MiB the base left, before the cache's own
  growth, so a static FP16 engine is expected to run out under S3, by the
  rule rather than by a choice made after.
- **S4, RQ1's replays**: what the other processes held in a with-engine
  recording, from its first span after the original's prefill. Run k
  replays recording r(k + 1), so the three runs of a cell replay r1 to r3.
- **The end.** A run ends with its generation, and the simulator gives
  back what it holds then, cutting its schedule (`replay(cut_by_stop=)`).
  S2's and S3's schedules are made two hours long, longer than any run.
  An engine slowed by its own adaptation meets more of a schedule than a
  faster one; each entry logs how much it met (`results.schedule`).
- **What a run logs**, beside #108's ending, plans and every pressure
  event's wait for a step and time to its plan: the monitor's RED events
  scored against the recorder's trace, as RQ2 scored them
  (`survival.detection`), so that detection, the wait for a step, planning
  and application are each measured under every scenario. The truth runs
  from the take to the trace's end, a moment after the generation's.

### As measured (#191)

The 72 runs were made at one commit (dfc1885), every cell's first run before
any cell's second, and summarised with S5's and S6's cells by
`tools/summarise_survival.py` (`microinfer.survival_summary`), whose
"survival-summary" entry names every run it pools. Runs that completed every
token:

| Condition | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| B1, static FP16 | 0/3 | 3/3 | 1/3 | 3/3 |
| B2, static INT4 | 3/3 | 3/3 | 2/3 | 3/3 |
| B3, static INT2 | 3/3 | 3/3 | 2/3 | 3/3 |
| B4, adaptive, uniform | 3/3 | 3/3 | 3/3 | 3/3 |
| B5, adaptive, random | 3/3 | 3/3 | 2/3 | 3/3 |
| B6, adaptive, semantic | 3/3 | 3/3 | 2/3 | 3/3 |

- **S1** ran B1 out of memory in every run, at 28672 to 30720 positions;
  the adaptive engines returned 372 to 642 MiB and upgraded again after it.
- **S3** is its draw. Seed 0 accumulated 1886 MiB above the base, more than
  the 1536 MiB it left, as this amendment expected: every static engine ran
  out, B5 and B6 were exhausted, and B4 completed. Seed 1 reached 292 MiB,
  and every condition completed; seed 2 ended B1 alone.
- **Exposure.** In S3's seed 2 the adaptive engines played 1039 to 1296 s
  of the schedule, the static INT4 and INT2 engines 665 and 659 s, and met
  1786 MiB against 1376 MiB.
- **Detection.** No detectable RED episode was missed and no RED was false
  in any run; S1's 73 misses were all shorter than K polls, and S2's pulses
  reach YELLOW only.
- **The wait for a step** was 4.5 to 15.8 s at the median under B6 by
  scenario: chunks are sized by time only while pressure holds at a step
  boundary, and S1's and S2's pulses pass within one 512-position chunk.

S5's and S6's cells, one run each, were all survived but S5 under B1: B2,
B3, B4 and B5 completed S5's step, and B5 S6's pulse, restoring every page
557 s after the release, as B4 and B6 did in 541 and 532 s (#155).

Three runs a cell bound a rate loosely, a Wilson 95% interval of [44, 100]%
at 3/3, and do not separate B4 to B6.

---

## Amendment (#206): B8, a static INT8 engine, in the survival matrix

The survival matrix gains B8, an engine whose cache is at INT8 for the
whole session, beside B2 and B3. It runs S1 to S4, three runs a cell, and
S5, as the other conditions do. It asks whether a cache that starts at half
an FP16 cache's bytes survives the contention the adaptive engine survives.
B7 is RQ3's eviction, which holds no session of its own to survive. B8's
headroom is counted as an FP16 engine's would be, as B2's and B3's is, so
that it faces the same bytes taken.

---

## Amendment (#207): what a session's cache holds over time, and what it costs

The survival table says whether a session completes. It does not say what
the cache held while it ran, which is what separates the adaptive engine
from a static one: a static INT4 engine holds 4.63 effective bits for the
whole session, and the adaptive one holds 16 except under pressure. This
amendment fixes how that is measured, and what quality is set against it,
before any adaptive figure is computed.

#207 expected the survival entries to hold every plan's bytes and times.
They hold each plan's bytes, but not when its plan batches applied, and the
cache's positions only at pressure events. Bits over time cannot be
recovered from them. A timeline is logged from #207 on (the owner's
decision, 2026-11-15), and #216's re-run of the matrix gives the adaptive
figures.

**What a run logs.** Every survival run writes its timeline to a
`.timeline.jsonl` companion, as #155's pulse runs did: at each step it
reports, each prefill chunk and each decoded token, the cache's effective
bits over its full pages and its pages below FP16. It logs `results.held`
(`survival.held`):

- **Effective bits over time.** Each step's bits are held from its report
  to the next step's. They are averaged over the run's prefill and decode,
  from its first step with a full page to its last step.
- **The FP16 fraction.** The share of that time in which no page was below
  FP16.
- The lowest bits, the seconds, and the steps themselves as
  `[seconds held, bits]`, with neighbouring steps of equal bits merged.

A run that ran out of memory, or was exhausted, is measured over the steps
it ran. The survival table says that it did not finish.

**Static conditions, by construction.** Every page of a static engine is
born at its tier and never moves (ADR-0011). B1, B8, B2 and B3 therefore
hold 16, 8.63, 4.63 and 2.63 bits for the whole session, with FP16
fractions of 1, 0, 0 and 0. Their runs logged before #207, which have no
timeline, are given these values.

**Adaptive conditions** have figures only from runs with a timeline. None
of the matrix's runs before #207 has one.

**The rule for session-level quality**, fixed before any is computed:

- **The measure** is continuation fidelity (ADR-0017, #153). KL divergence
  from FP16 comes first and top-1 agreement second, both from the latest
  "continuation-summary" entry of Qwen2.5-1.5B. Continuation is the one
  task measured at each static tier and at each score source's levels, on
  the same passages. Needle accuracy is at its ceiling for most conditions
  and does not grade a tier.
- **Static conditions** take their tier's quality for the whole session.
  B1 takes FP16's, KL 0 and top-1 1. B8 takes `static-int8`'s, B2
  `static-int4`'s and B3 `static-int2`'s. B3's is not given until static
  INT2 has a continuation run.
- **Adaptive conditions** take, at each step, their source's quality at
  that step's effective bits. It is read from a curve through the points
  measured for the source:
  - FP16, at 16 bits;
  - the source's controlled plans at 70% and at 80%, at the effective bits
    their runs logged;
  - `static-int2`, at INT2's bits. There every page is at INT2, which is
    where every source's plans end.

  Between two neighbouring points, quality is linear in bits. The session
  figure is each step's quality, weighted by the time its bits are held,
  and averaged as the bits are.
- **Below the lowest measured point**, a step takes that point's quality,
  and the summary reports the share of the run's time spent there. Its KL
  is then a lower bound and its top-1 an upper bound, and both are marked
  as such. Until static INT2 has a continuation
  run, the lowest point is the 80% plan's.
- **Pooling.** A cell's figure is the mean of its runs' figures. A
  condition's figure over S1 to S4 is the mean of the cells' runs.
- **Perplexity** is given for the static tiers only, from #18's entries
  (WikiText-2, windows of 2048). It is reported beside the session figure,
  not in it, because no plan level has a perplexity of its own.

Two limits are stated with the figures:

- **Context.** The curve's points are measured on passages of 2048
  positions and applied to a cache of up to 32K. The curve maps effective
  bits to quality, not context to quality.
- **The straight line.** A straight line between two points is a choice.
  The planner takes the cheapest downgrades first, so KL is expected to
  rise faster as bits fall. If it does, the line lies above the curve in
  KL and overstates the adaptive engine's cost between points. This is
  expected, not measured.

### As measured (#207)

Static INT2 was run on the continuation passages, 50 of them, so that B3
has a session quality and every adaptive curve has its lowest point:
top-1 0.806 and KL 0.189, at 2.63 bits. The held table of the
"survival-summary" entry gives the static conditions by construction:

| Condition | Effective bits | At FP16 | Session KL | Top-1 | Perplexity |
|---|---|---|---|---|---|
| B1, static FP16 | 16.00 | 100% | 0 | 100% | 9.640 |
| B8, static INT8 | 8.63 | 0% | 2e-5 | 99.7% | 9.641 |
| B2, static INT4 | 4.63 | 0% | 0.0055 | 96.6% | 9.698 |
| B3, static INT2 | 2.63 | 0% | 0.19 | 80.6% | 11.541 |

B4 to B6 have no figure yet: their runs logged no timeline. #216's re-run
of the matrix gives them, and the paper and the thesis take the table then.

---

## Amendment (#211): llama.cpp under the same contention

llama.cpp's server runs the survival experiment's generation, 32704
positions and 64 tokens of Qwen2.5-1.5B with its weights at FP16, under S1
and S5, three runs a cell, its cache at f16, q8_0 and q4_0. Fixed before any
logged run; what it holds was measured first, unlogged, with no contention,
and one run of S5 a cache type was tried, unlogged, to check the tool.

**What was measured first** (build b12300, 32K context, RTX 4050). Its
buffers are allocated as it loads: 2945 MiB of weights and the whole cache
(896 MiB at f16, 476 at q8_0). Through a whole generation the device's free
memory fell about 30 MiB more. Its prefill of the 32704 positions took about
13 s and MicroInfer's about 206 s (#208).

Each run logs its buffers, its headroom loaded and at the contention, and
its timings, so that these figures come to be logged ones.

That fixes what can be asked of it. A cache that is held from the load has
nothing to grow under contention, so the failure that ends a static
MicroInfer, an allocation refused part way, has little to act on. What the
contention meets is the other side: memory the applications ask for that
llama.cpp holds and does not give back. A run therefore logs two things.

- **How it ended:** complete, out of memory or failed, at which position and
  how long after the take. Out of memory is read from what the server's log
  says since the completion it was lost in began, an allocation on the device
  refused, which ggml reports or ends the process on; a host allocation is
  not. A server lost before the contention came has met none, and is no run.
- **What the contention was refused:** the most the simulator asked for and
  was not given (`shortfall_bytes` of its events). A MicroInfer run's is in
  its own events, and the summary gives it beside, from the file its entry
  names by sha256.

**The protocol.**

- **When.** A completion of no tokens fills the cache to 16384 positions,
  exactly; the generation waits there until the simulator has taken its
  first level, as MicroInfer's waits at its chunk boundary.
- **The same bytes taken.** S5's shortfall, 256 MiB, and S1's base are set
  from the headroom as an FP16 MicroInfer would have it there
  (`survival.counted_as_fp16`): llama.cpp's, and the difference between what
  its whole cache holds and an FP16 cache of 16384 positions. The contention is the same bytes,
  whatever the engine holds.
- **S1 is played whole.** Its 494 s meet about 10 s of one llama.cpp
  generation. The generation is made again, the cache cut back to 16384
  positions, until the schedule has ended, and a run survives if every one
  completed. MicroInfer's runs end with their one generation, which on the
  engine before #204 lasted longer than S1; an engine that finishes sooner
  would meet less. S5's step is kept to the end of one generation.
- **Its settings** are one slot, every layer on the device, flash attention
  for every type, since a quantised value cache needs it, a batch of 512,
  MicroInfer's chunk, `--fit off`, so that it holds what it was asked to, no
  host-memory prompt cache, and no pings on its stream, so that a hung server
  is found by its silence.

**What it does not say.** A llama.cpp that loads while another process holds
memory may fail to load, or with `--fit on` take a smaller context; both are
at load, which this does not measure. Its quality at q8_0 and q4_0 is not
measured here. Its timings are in each run's entry; the two engines' speeds
are not compared from these runs.

**As measured (#211).** The build is `llamacpp-build` `8970966f`, the summary
`llamacpp-summary` `f5f7b4a0`, the runs at `d7cb760`. All 18 completed every
token of every generation, 57 to 64 generations a run of S1, each met whole.

| Engine | S1 survived | S1 refused (MiB) | S5 survived | S5 refused (MiB) |
|---|---|---|---|---|
| llama.cpp f16 | 3/3 | 364, 360, 340 | 3/3 | 302, 310, 310 |
| llama.cpp q8_0 | 3/3 | 0, 8, 0 | 3/3 | 0, 0, 0 |
| llama.cpp q4_0 | 3/3 | 0, 0, 0 | 3/3 | 0, 0, 0 |
| B1 | 0/3 | 274, 254, 244 | 0/1 | 0 |
| B2 | 3/3 | 0, 0, 0 | 1/1 | 0 |
| B4 | 3/3 | 0, 0, 0 | 1/1 | 0 |
| B6 | 3/3 | 0, 0, 130 | 1/1 | 0 |
| B8 (less of S1 met) | 3/3 | 0, 0, 0 | 1/1 | 0 |

At f16 some part of S1 was refused for 60 s of its 494 s. The buffers were the
2945 MiB, 896, 476 and 252 MiB expected; memory grew by 16 to 28 MiB from the
load to the contention. From the contention's position prefill ran at 2338 to
2620 positions a second and decoding at 34 to 42 tokens a second.

- The failure B1 meets is that of a cache allocated as it grows. Reserving it
  averts the failure, and the shortfall is the other process's.
- A narrower cache averts both in S1 and S5, as B2's and B8's do, for its precision
  throughout. The mechanism's claim against it is FP16 while there is room,
  not survival.
- B6 refused 130 MiB in one of three runs, more than q8_0 and q4_0 did in any.
- MicroInfer's rows are the engine before #204 (B8's after it), and are to be
  made again on one build by #216.

---

## Amendment (#212): a run against time is logged for the paper's figure

The log names a survival run's recordings by sha256 and does not hold them,
and git does not track them. A figure of a run against time, drawn from
them, could not be redrawn from what is published. `tools/summarise_survival_timeline.py`
reads what the figure plots from two runs' recordings
(`microinfer.survival_timeline`) and logs it as one "survival-timeline"
entry, which names both runs' entries. It runs no engine and measures nothing
anew. The figure's script reads the log alone.

- **Which runs.** An adaptive engine's and a static one's, under contention
  set alike: its position, shortfall and thresholds, the model and the
  context, or the tool refuses them. The paper's are B6's S6 run (#155) and
  B1's S5 run (#108), the runs its tables report. S6 is S5's step and its
  release. #216's runs replace them by their hashes.
- **The cache's bytes** of an adaptive run are its positions' FP16 bytes at
  the effective bits its steps report. A static run logged no steps before
  #207. Its cache is the engine's process memory as the driver reports it,
  less what the engine held besides an FP16 cache of the contention's
  position at the recording's first sample. That account holds through
  prefill, which the static run ends in; what an engine holds besides its
  cache falls by 70 MiB as decoding begins (B6's S6 run).
- **A downgrade** is marked at each step that found more pages below FP16
  than the step before it, since a run logs its plans' moves and not when
  each applied. A run's marks are then its downgrade plans as steps saw
  them: B6's S6 run has nine of each.
- **The headroom** is the lowest sample of each 0.25 s, to 620 s after the
  take.

---

## Note from #214: S5 and S6 again, on the present engine

#214 ran the survival experiment again after #204, #205 and #213, at the code of
839c7f2. S5: the static FP16 engine ran out of memory at 22,016 positions, 3.0 s
after the take (`survival` `5e819ea1…`); the semantic engine completed, 17
plans, 85,596 downgrades, 748 MiB returned and seen by the driver, plan by
plan to a granule (`1e099d65…`). S6: every source completed, and none restored
its cache to FP16 (ADR-0016, note from #214; #237). The survival matrix, S1 to
S4, was not run again: its protocol meets little of S1's 494 s on an engine
that finishes the positions after the take in some 15 s, which #216 is to
settle before it runs.

---

## Note from #237: S5 and S6 on the fixed upgrades

#237 fixed the upgrades' pace and margin, and a batch's costs that grew with
the cache (ADR-0016, amendment from #237), and ran S5 and S6 again at 018193a.
S5: the static FP16 engine ran out of memory at 21,504 positions, 2.6 s after
the take (`survival` `15927e16…`); the semantic engine completed, 34 plans,
85,596 downgrades, 748 MiB returned and seen by the driver, plan by plan to a
granule (`ad920f4f…`). S6: every source completed and restored its whole cache
to FP16, 9.0 to 9.8 s after the release (`pulse-release` `2635abe0…`,
`f0f9d1a8…`, `c37c16f2…`). The paper's survival figure is drawn from the
`survival-timeline` `c32e0517…`.

---

## Amendment (#216): the matrix's generation decodes the second half, five runs a cell

#216 runs the survival matrix again on the engine of #204, #205 and #213, so
that every result in the paper comes from one commit. On that engine the
generation of #190, 32704 positions prefilled and 64 decoded, goes from the
take at 16384 positions to its end in about 12 s, where #191's runs met 360 to
1300 s of their scenarios: S1's grid alone is about 494 s. Run as it was, the
matrix would measure almost nothing of S1 to S4. The rules below were fixed
before any run (the owner's decisions, 2026-11-14 and 2026-11-27).

- **The generation.** 16384 positions prefilled and 16384 tokens generated,
  to the same 32767 positions as before (`survival_matrix.GENERATION`; #191's
  is `PREFILLED`). The scenario still comes at 16384 positions, which is now
  where the decoding begins. After that the cache grows a position a step,
  as a chat session's does, so its pages are allocated throughout the
  scenario and not in a few seconds of prefill. Decoding near 32K under
  pressure runs at about 21 tokens a second (#237's S6 runs, 2047 tokens in
  96 s), and faster nearer 16K, so a run lasts 12 to 13 minutes. That covers
  S1's grid, and about as much of S2 to S4 as #191's runs met. A static FP16
  engine that runs out ends sooner.
- **Five runs a cell**, not three, as docs_research asks of a systems
  experiment (N ≥ 5). 3/3 gives a Wilson interval of [44, 100]%, and 5/5
  gives [57, 100]%. S4's five runs replay r1 to r5, every with-engine
  recording, once each.
- **S3, as fixed before the runs.** Seed by seed, the arrivals' level first
  exceeds the 1536 MiB that the base leaves at 503, 1874, 730, 1510 and 1790
  s after the take, before the cache's own growth. Seed 0 is expected to run
  a static FP16 engine out. Seed 2's crossing falls near the end of a run,
  so whether it counts depends on how fast that run decodes.
- **Which runs a summary pools.** The matrix tool takes up only runs logged
  at its code and on its generation (`survival_matrix.logged`).
  `tools/summarise_survival.py --this-code` pools only the runs logged at
  the code of the summary (`survival_summary.at_code`). S5 and S6 are run
  again at the same code: S5 on its own generation, PREFILLED
  (`survival_matrix.generation_of`), under all seven conditions, one run
  each; S6 as #155 ran it. Their cells are that code's too, and a summary
  with the flag does not mix in #108's, #191's or #237's runs. Without the
  flag, a matrix cell pools the latest entry of each run index, whatever its
  generation, as #191's summary did. #216's summary is therefore made with it.
- **Rejected.** One option was repeating the generation from the take until
  the schedule was played, as #211's llama.cpp runs did. Each repeat would
  need the cache taken back to the take's position, and every such cut
  frees the memory the scenario is pressing on, which a session that only
  grows never does. Keeping the old generation and
  reporting how little of each scenario it met was rejected too: S1 to S4
  would measure about 12 s each. A run paced to #191's speed would be
  artificial.
- **Unchanged**: the scenarios, their bases, the headroom counted as an
  FP16 engine's, the conditions B1 to B6 and B8, and what a run logs.

### As measured (#216)

The 140 matrix runs and S5's seven were logged at one code, the commit
3189e0f and the log-only commits after it, with no tracked file changed.
`tools/summarise_survival.py --this-code` pooled them with #216's S6 runs
into "survival-summary" `382d3eb2`, whose every named entry was checked to
be of that code. Runs that completed every token:

| Condition | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|---|
| B1, static FP16 | 0/5 | 5/5 | 3/5 | 5/5 | 0/1 | - |
| B2, static INT4 | 5/5 | 5/5 | 4/5 | 5/5 | 1/1 | - |
| B3, static INT2 | 5/5 | 5/5 | 5/5 | 5/5 | 1/1 | - |
| B4, adaptive, uniform | 5/5 | 5/5 | 5/5 | 5/5 | 1/1 | 1/1 |
| B5, adaptive, random | 5/5 | 5/5 | 4/5 | 5/5 | 1/1 | 1/1 |
| B6, adaptive, semantic | 5/5 | 5/5 | 4/5 | 5/5 | 1/1 | 1/1 |
| B8, static INT8 | 5/5 | 5/5 | 4/5 | 5/5 | 1/1 | - |

- **S1** ran B1 out of memory in every run, at 25792 to 27552 positions.
  The other conditions completed it.
- **S3's seed 0** rose 1886 MiB above its base, against the 1536 MiB the
  base left, as expected. It ran B1, B2 and B8 out of memory, at 28224,
  30111 and 30271 positions. Every adaptive engine was pressed to its
  floor, 2.68 effective bits, and was refused 64 to 70 MiB. From there B4
  completed, and B5 and B6 were exhausted at 32735 positions, 32 tokens
  short. B3 completed it. This is #191's pattern again, except that B3
  now completes and B8, which #206 ran on a faster build, does not.
- **S3's seed 2** ended B1 alone, at 30912 positions. Its crossing fell
  inside the static runs this time.
- **Bits over time.** Over S1 to S4 the adaptive engines held 12.55
  (B4), 12.45 (B5) and 12.34 (B6) effective bits, and were at FP16 61%,
  58% and 57% of the time. Their continuation KL, by #207's rule from
  "continuation-summary" `f833a377`, was 0.036 for each. B8 holds 8.63
  bits at KL 2e-5, and B2 4.63 bits at 0.0054.
- **Detection.** Over the 147 runs no detectable RED episode was missed
  and no RED was false. S1's 52 misses were all shorter than K polls.
- **The wait for a step** was 29 to 39 ms at the median by scenario, at
  most 219 ms.
- **The adaptive engines decoded more slowly than the static ones.** A run
  went 750 to 1500 s from the take to its end, against 550 to 640 s for a
  static engine that completed. Even while no page was below FP16 a
  token took 40 to 90 ms at the median, run by run, against B1's 32 to
  35 ms. The slowdown varied between runs of the same cell, from about 1.2
  to 2.5 times, and was not measured by #214, whose runs had no simulator
  and no replay beside them. Its cause is not known. The consequence is
  exposure: an adaptive engine met more of each schedule, up to 1972 MiB
  of S3's seed 0 against 1886.
- **S6**, one run a source from #155's pulse: every source restored the
  whole cache to FP16 9.4 (semantic), 8.9 (uniform) and 9.7 s (random)
  after the release (`9367439a`, `a19bcd68`, `f2a3c4a0`). The survival
  timeline of the paper's figure is `1bd7a5ec`: semantic's S6 run and
  B1's S5 run, `d99e0337`.

Five runs a cell still do not separate B4 to B6.

## Amendment (#217): B10, an engine that offloads, against S5

An adaptive engine may answer pressure by offloading pages to host memory
instead of downgrading them (`Engine.kv_response`, ADR-0017's amendment
#217). This is B10: the semantic source's plan for the event's bytes,
the pages it would downgrade most offloaded at once in its stead, for
those bytes, and read at FP16 from pinned host memory to the end.

- **What it does at each kind of plan.** An emergency plan offloads in the
  same way. A plan made because pressure persisted takes the pages sealed
  since. An offload needs no allocation, so it cannot fail for want of
  memory, as a downgrade's new page can.
- **No upgrades.** No upgrade brings an offloaded page back, so B10 is run
  against S5 alone, whose step is kept to the end. It is a condition of no
  cell of the matrix.
- **What it shows.** Whether exactness survives the same contention, and
  what every step after it costs. Its timeline logs the pages offloaded
  beside the effective bits the device holds. Its plans are counted apart
  from downgrades (`offloads_applied`).

    .venv/bin/python tools/survival_experiment.py adaptive --response offload \
        --out data/survival/offload-s5.csv.gz --issue 217

### As measured (#217)

One run, at the commit dd5cf41, a log-only commit after b879058
(`survival` `5c0c75a6`).

- **It survived.** B10 completed every token. The take left 1860 MiB of
  headroom and took 1588 MiB. The monitor saw RED after 91 ms. There was
  no false event and no emergency plan.
- **What it offloaded.** The first plan came at RED with 163 MiB of
  headroom. It offloaded 14,672 pages in 0.40 s and returned 458 MiB,
  0.58 s after the event. That was every page outside the recency floor:
  its target of 925 MiB was more than the cache held then. Its 43 later
  plans offloaded the pages the cache sealed as it grew, 2–14 MiB each
  in about 20 ms.
- **What it returned.** 890 MiB in all, every plan seen by the driver to
  within a granule. B6 returned 748 MiB downgrading (#237's run,
  `ad920f4f`). Free memory fell no lower than 161 MiB, against B6's 30:
  an offloaded page leaves nothing on the device. The run ended with
  28,532 pages in host memory, all the cache but its recency floor, at
  0.06 bits on the device.
- **What it cost.** Prefill from 16384 to 32704 positions took 34.7 s,
  against B6's 12.6. The 64 tokens decoded at 6.0 a second, against
  21.6. From the take to the end took 44.5 s, against 14.8.

## Amendment (#218): R1 and R2, the restart baselines, against S1 and S5

The simplest answer to running out of memory is to catch the error and
resume. A reviewer asks why that is not enough. R1 and R2 are that
answer, made as well as it can be made at the engine's seam
(`Engine.kv_on_oom`). Each is a static FP16 engine, B1, until an
allocation fails.

- **R1, restart.** Keep the token ids the cache holds, free the cache,
  and prefill them again into a cache a tier lower. The failed step then
  runs again. A prefill that failed goes on in its own workspace. A
  decode step that failed takes a prefill's workspace once the cache is
  freed.
- **R2, spill.** Copy the whole cache to host memory, free it, and
  re-admit its FP16 rows into a cache a tier lower, quantised there as a
  page born at that tier is (`KVPages::spill`, `PagedCache.readmit`). The
  failed step then runs again. From then on the cache keeps on the host
  what it stores, so that a second failure, below FP16, spills those rows
  and not its codes.
- **Which tier.** INT8, if the whole generation's cache fits there in
  what the driver has free once the FP16 cache is freed. Otherwise INT4,
  as the issue asks. A failure at INT8, or while prefilling or
  re-admitting there, goes to INT4. A failure at INT4 is B1's: the
  engine runs out. INT2 is not a restart's tier. Static INT2 kept 41 of
  50 needles and a KL of 0.19, so it is no answer a deployed engine would
  choose. The adaptive engine reaches it only for the pages its plan
  chooses.
- **What is logged.** Every restart, with:
  - the error and the position;
  - its tiers;
  - the bytes freed and the bytes free;
  - the time to copy, to prefill or re-admit, and in all;
  - its **stall**, the time from the failure to the next step the
    generation reported beyond that position, which is the wait a user
    sees (`survival.restarts`).

  Every run, of any condition, logs the longest time between two steps
  after the take (`survival.longest_step`). For the adaptive engine that
  is a plan's application, or a prefill chunk.
- **Quality afterwards.** A restart's session is read from what it held
  over time, as an adaptive one's is. Its curve runs from static INT4
  through static INT8 to FP16, at continuation fidelity's points. R1's
  cache after a restart is static INT8's or INT4's, prefilled at that
  tier. R2's pages before the failure were computed at FP16 and only
  quantised after it, so its KL is likely below the curve's. That
  difference is not measured.
- **Where it is run.** S5's step, one run each. S1's pulse grid, five
  runs each, which ended B1 in every run. R1 and R2 are named beside the
  matrix's conditions, and are not among its defaults. A failed CUDA
  allocation now clears the error it records (`cuda_check`). Otherwise
  an engine that goes on after running out read that error as its next
  kernel's failure.

  A failure while prefilling stalls until the chunk run again reports,
  not a token: in S5 the take comes during the prefill, and the first
  token after it is the prefill's end, whatever the engine.
- **GPU hours.** About 2.5. S5's two runs, each 32K prefilled and 64
  decoded, take a few minutes each with loading. S1's ten runs decode
  16K tokens at a static engine's 21–25 tokens a second near 32K, about
  13 minutes a run, as B2's and B8's did in #216.

    .venv/bin/python tools/survival_matrix.py --issue 218 --conditions R1 R2 \
        --scenarios S5 --runs 1 --out-dir data/survival/matrix-218
    .venv/bin/python tools/survival_matrix.py --issue 218 --conditions R1 R2 \
        --scenarios S1 --out-dir data/survival/matrix-218

### As measured (#218)

Twelve runs on Qwen2.5-1.5B: S5 one run each at `5494bea`, S1 five runs
each at `059f83a`, which changed only the log. The summary is
`survival-summary` `4b7393d1`.

- **Every run completed.** B1 completed none of the same cells. Each run
  restarted once, from FP16 to INT8. INT8 fitted every time, and the
  cache, at about half its bytes, outlasted every later pulse. No run
  reached INT4.
- **The stall.**
  - R1 failed while decoding at 26,464 to 27,776 positions in S1. It
    prefilled again in 12.6 to 13.3 s and stalled 12.6 to 13.4 s.
  - R2 failed at 26,752 to 27,776 positions. It spilled in 0.59 to 0.74 s,
    re-admitted in 1.9 to 2.2 s, and stalled 2.7 to 3.2 s.
  - In S5 the failure came while prefilling, at 20,992 and 21,504
    positions. R1 stalled 9.2 s and R2 2.7 s.
  - In #216's S1, B6 applied its downgrade plans in 7 ms at the median and
    0.36 s at most. No batch of B4's, B5's or B6's plans there, restores
    included, took over 0.33 s.
- **Quality.** Over S1, R1 held 13.20 effective bits and R2 12.99, at FP16
  for 59 to 62% of the session. By the curve above, their KL was 8 to
  9 × 10⁻⁶. The adaptive engines in the same cells held 10.7 to 11.4 bits
  at a KL of 0.053 to 0.059. Under S1 a restart loses less than a plan
  does. One tier down for the whole cache sufficed, where a plan takes the
  pages it chooses to INT2. What the restart pays is the stall, and a
  cache that never returns to FP16.
- **Free memory at the failure.** It differed with the response. R1 read
  it at once, inside the pulse that failed it, at 751 to 803 MiB. R2 read
  it after the 0.6 s copy, by which time S1's shorter pulses had passed,
  at 2033 to 2111 MiB. Both chose INT8.
- **Not measured.**
  - Repeated failures: no run restarted twice.
  - R2's own quality: the curve is an estimate that its pages before the
    failure, computed at FP16, likely beat.
  - The adaptive engine's longest step: it is logged from this code on.
    #216's runs predate it, so the comparison is with their plans'
    application times.

---

## Amendment (#219): the monitor on a day of natural use, held out

Two objections to RQ2 remain. First, the thresholds were tuned on the data
they were tested on: Table 2's replays are RQ1's own recordings. Second,
how often contention comes is unknown, which is the paper's "Rate"
limitation. #219 answers both with recordings of the owner's ordinary use,
made after the thresholds were fixed. The rules below are fixed before any
of those recordings is made.

- **The recording.** The recorder runs unattended in the background
  through one or more working days, as it ran for RQ1. It samples at
  50 Hz, the processes stream at 5 Hz, and listens for labels on a FIFO.
  There is no script. For part of the time the owner holds the engine,
  Qwen2.5-1.5B at 32K positions and FP16, with `tools/hold_engine.py
  --labels` on the recorder's FIFO.
  - A hold labels its **run**, from before it loads anything to its exit
    (`contention.run_action`), and its **held span**, from its cache's
    being full to its end (`contention.hold_action`), each with an action
    naming its pid. The held span's end is labelled whether the hold was
    stopped, ran out of memory or failed, before the cache is released. A
    hold can run out only while its cache still grows, so one that runs
    out has a run and, unless it ran out on a later pass, no held span.
  - On recording days no other GPU work of the project's runs: whatever
    it took would count as contention.
  - The laptop is kept from sleeping while the recorder runs.
- **Spikes.** The definition is unchanged (Appendix A, `spikes.py`'s
  defaults): 64 MiB below a rolling 5 s median for at least 100 ms.
- **The rate.** It is counted per hour of recorded time, gaps over 0.1 s
  left out, over #219's recordings pooled (`contention.pooled_rate`,
  `tools/summarise_contention.py --natural`).
  - **Spikes per hour** count the recovered spikes and the lasting drops,
    and give each kind's rate apart. A spike cut off by a gap or by the
    recording's end is counted, but not rated, as RQ1's pooled statistics
    left it out.
  - The engine's own spikes are counted apart: those whose attribution
    names a pid the engine's labels name, such as loading its weights and
    its prefill, whether or not the hold lived to fill its cache. They are
    not contention.
  - A recording analysed more than once counts once, as its latest entry.
  - The amplitudes of all spikes, of the recovered and of the lasting
    drops are given at P10, the median, P90 and the max.
  - Each recording is a `contention-trace` entry of its own. The pool is a
    `contention-rate-summary` entry.
- **The held-out evaluation.** Every held span is replayed whole: `tools/
  evaluate_monitor.py replay --hold K`, from its start to its end. This is
  #190's S4 path: `replay.held` and `replay.to_schedule`, as S4 and #65
  replay RQ1's recordings. The
  original engine is taken off by the pid its labels name, on a base that
  leaves the original's headroom, as #65's replays did.
  - The monitor runs at ADR-0013's thresholds and K = 3, which #219's
    recordings never set (ADR-0013, amendment #219).
  - It is scored as Table 2 scores, by `tools/summarise_monitor.py`. Its
    row is the workload `replayed natural use, held out`. No held span is
    left out after it has been looked at.
  - A hold never ended, its recorder stopped first, runs to the last
    process sample that lists its pid.
  - Outside a held span, the headroom is set by what the engine did not
    hold, not by contention, and nothing is replayed there.
- **If no true RED episode is met.** Ordinary use may never bring a held
  engine within 512 MiB of the end. The row then has no episode to detect.
  It tests false positives only, and the paper says so, rather than claim
  that the detection was held out.
- **What it costs.** A replay takes as long as its held span, plus about
  a minute to load the model. The held time chosen is the GPU time.
  - The recorder writes about 3.3 MB an hour: 2.55 MB of device trace,
    0.75 of processes stream and next to nothing of labels, as measured
    over RQ1's 2.2 hours of recordings. A ten-hour day is about 33 MB. The
    processes stream grows with the processes on the GPU, so the figure for
    natural use is an estimate until its recordings are made.
  - The recorder refuses an `--out` that exists, so that starting it again
    after a crash cannot overwrite the morning's recording.
  - It keeps its device samples in host memory at 40 bytes each, about
    7 MiB an hour (`recorder._Samples`). Before #219 it kept them as
    Python tuples, about 240 bytes each.
  - Analysing a ten-hour recording takes about 20 s and 1.5 GB of host
    memory, measured on a synthetic trace of that length.
- **As measured.** The owner recorded 1.6 hours of an ordinary evening,
  two recordings, the engine held at 32K positions for 86 minutes of the
  second (benchmark log, `contention-rate-summary` and `monitor-summary`
  of issue 219).
  - The rate: 3.8 spikes an hour, six in all. Four, 2.5 an hour, were
    lasting drops of 200 to 216 MiB, each the browser's GPU process. Two,
    1.3 an hour, recovered, of 72 and 94 MiB, neither attributed. The
    engine's four spikes while it loaded were labelled and set apart.
  - The 94 MiB spike came 30 s into the engine's run, before its hold,
    and no process gained a quarter of it. It may be the engine's own,
    too brief for the 5 Hz processes stream. The rules were fixed before
    the recordings, so it stays counted, and the paper names it.
  - The held span, replayed, held no true RED episode. Its headroom never
    fell below 1179 MiB, and the original's below 1176 MiB, above YELLOW
    too. The monitor stayed GREEN throughout, with no false positive. The
    row tests false positives only, as foreseen above.
  - The footprint over natural use: 2.62 MB an hour of device trace and
    0.79 MB of processes stream, 3.4 MB in all, as estimated from RQ1's.

## Amendment (#220): live runs against the real applications

Every survival result uses the simulator, which takes memory but runs no
kernel. A reviewer asks whether the engine survives the applications
themselves. A few live runs answer it, and the rules for them are fixed
here, before any is made.

- **The contention.** When the cache reaches 16,384 positions, the
  survival tool opens RQ1's applications for real, with RQ1's driver
  (`microinfer.scenario`) in RQ1's order and spans:
  - a browser with 1, 5 and 10 ordinary tabs;
  - YouTube at 2160p;
  - the WebGL page;
  - VLC playing the 2160p clip.

  Each span is 60 s, 10 s apart, as in RQ1. Every application then stays
  open, in one last span, `all-open`, until the generation ends, and the
  run closes them then. There is no base and nothing is simulated: the
  headroom is the desktop's. Chrome is the browser, as in RQ1's main
  pass. The video call needs a person, and RQ1 could not start it, so it
  is left out.
- **The generation.** The matrix's since #216: 16,384 positions
  prefilled, the other 16,383 decoded, the applications opening as the
  decoding begins. The take comes at the same position as in the
  matrix, and a run decodes for minutes after the last application
  opens.
- **The conditions.** B1 (static FP16), B8 (static INT8) and B6
  (adaptive, semantic), three live runs each. The engine's settings and
  thresholds are the matrix's.
- **The idle runs.** One per condition: the same generation with nothing
  opened. A step slows as the cache grows, so a live run's decode speed
  is set against the idle run's over the same positions, span by span.
  The **slowdown** of a span is one less the ratio of the two. For B1
  and B8 it is the applications' compute. For B6 it also includes its
  plans and the tiers they leave.
- **What is logged.** Each run is one `live-survival` entry, logged
  apart from the matrix so that no survival table pools it. It records:
  - its ending and plans, as a survival run's;
  - the monitor's detection against the run's trace;
  - its **clock**: decoded positions against seconds from the take,
    every 16th position, about a second of decode, so that a plan's
    stall stays in the span it fell in;
  - each span's times and what it opened, and any error that stopped
    the applications, the run going on;
  - the lowest headroom the recorder saw.

  The trace, its labels and the scenario's log are hashed with it.
  `tools/summarise_live.py` pools each run's latest entry by condition,
  as a `live-summary` entry.
- **What it may and may not show.** Live runs do not repeat exactly: the
  applications take what they take that day, and three runs bound
  nothing. They illustrate the simulator's results and do not replace
  them, and the paper says so. RQ1 measured the lowest headroom beside a
  32K FP16 engine at 377 MiB with these applications open. A static FP16
  engine may therefore survive them, and an adaptive one downgrade
  without need. Either is reported as it comes.
- **GPU hours.** About four. In #216's matrix a run took about 10
  minutes for B1 and B8, and 13 to 25 for B6. The applications' compute
  slows each run further. The idle runs add about 40 minutes.

### As measured (#220)

The owner ran the three idle runs and nine live runs on 2026-12-05,
each idle run beside its condition's first live run (`live-summary`
`39c22d27`).

- **Endings.** All nine live runs completed every token: B1, B8 and B6
  three of three. No plan failed and the monitor's thread raised nothing.
- **One partial run.** In B1's run 0 the browser closed its connection
  during the 5-tab span. Its other tabs, YouTube and the WebGL page did
  not open, and the run met VLC alone. It is kept as logged; the ranges
  below are of B1's two full runs.
- **Headroom.** The lowest free memory after the take was 66 and 184 MiB
  for B1, 272 to 516 for B8 and 528 to 601 for B6. B1 thus came within
  66 MiB of the device's limit and survived: on this day the
  applications left room for FP16, as the amendment allowed.
- **B6's plans.** 14, 58 and 131 plans returned 600 to 794 MiB. B6 held
  7.6 to 9.0 effective bits over the run, at FP16 24 to 38% of it. Since
  B1 survived, these downgrades were not needed to survive here.
- **Slowdown.** With every application open, decode ran 15 to 18%
  slower than the idle run over the same positions for B1, 19 to 22% for
  B8 and 22 to 40% for B6 with its plans. Over the whole generation, B1
  decoded at 24.4 to 24.7 tokens/s against 28.1 idle, B8 at 21.9 to 22.7
  against 26.3, and B6 at 14.7 to 17.7 against 22.2.
- **In the paper.** A paragraph after the restart baselines, a "Live"
  column in the matrix's table, an appendix table, and a sentence among
  the limitations: the live runs illustrate the simulator's results and
  do not replace them.
